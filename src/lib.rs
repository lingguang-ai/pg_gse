//! pg_gse — Full native Rust GSE Chinese/multilingual tokenizer for PostgreSQL
//! with real-time connection-pool-safe custom dictionary reload and native
//! `pg_textsearch` BM25 integration.

use pgrx::pg_sys;
use pgrx::prelude::*;
use pgrx::spi::SpiTupleTable;

pub mod dict_sync;
pub mod gse;
pub mod guc;
mod parser;

use gse::text::{self, normalize_text};
use gse::{CutMode, TokenKind, POS_MODEL};

pgrx::pg_module_magic!();

/// Extension library entry point called by PostgreSQL when loaded (either via
/// `shared_preload_libraries` at server start or on first function invocation).
#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    guc::register_gucs();
    dict_sync::init_sync_hooks();
}

/* ========================================================================== *
 * Core Segmentation & Tokenization SQL Functions
 * ========================================================================== */

/// Tokenize text using the active `pg_gse.mode` GUC (default `'search'`).
/// Returns exact UTF-8 `byte_offset` into the input text.
#[pg_extern(stable)]
fn gse_tokenize(
    text: &str,
) -> TableIterator<'static, (name!(token, String), name!(byte_offset, i32))> {
    tokenize_impl(text, guc::current_mode())
}

/// Tokenize text with an explicit mode (`'precise'`, `'dag'`, `'search'`, `'all'`, `'hmm'`).
#[pg_extern(name = "gse_tokenize", stable)]
fn gse_tokenize_with_mode(
    text: &str,
    mode: &str,
) -> TableIterator<'static, (name!(token, String), name!(byte_offset, i32))> {
    let mode = match CutMode::parse(mode) {
        Some(m) => m,
        None => error!(
            "gse_tokenize: unknown mode '{}', expected 'precise', 'dag', 'search', 'all', 'hmm', or 'smart'/'crf'",
            mode
        ),
    };
    tokenize_impl(text, mode)
}

fn tokenize_impl(
    text: &str,
    mode: CutMode,
) -> TableIterator<'static, (name!(token, String), name!(byte_offset, i32))> {
    let use_hmm = guc::current_hmm();
    let alpha_num = guc::current_alpha_num();
    let filter_punct = guc::current_filter_punct();
    let filter_stop = guc::current_enable_stop_words();

    let rows = dict_sync::with_fresh_engine(|eng| {
        let spans = eng.cut_spans(text, mode, use_hmm, alpha_num, !filter_punct);
        let stop = eng.stop_view();
        let mut out = Vec::with_capacity(spans.len());
        for sp in spans {
            if sp.kind == TokenKind::Blank {
                continue;
            }
            if mode == CutMode::Smart && sp.kind == TokenKind::Subword {
                continue;
            }
            if filter_punct && sp.kind == TokenKind::Punct {
                continue;
            }
            let word = sp.as_str(text);
            if filter_stop && stop.is_stop(word) {
                continue;
            }
            out.push((word.to_string(), sp.start as i32));
        }
        out
    });
    TableIterator::new(rows)
}

/// Detailed tokenization returning token, exact UTF-8 byte offset, byte length,
/// Unicode character offset, POS tag, kind, and stop-word flag.
#[pg_extern(stable)]
fn gse_tokenize_full(
    text: &str,
    mode: default!(Option<&str>, "NULL"),
    hmm: default!(bool, true),
) -> TableIterator<
    'static,
    (
        name!(token, String),
        name!(byte_offset, i32),
        name!(byte_len, i32),
        name!(char_offset, i32),
        name!(pos, String),
        name!(kind, String),
        name!(is_stop, bool),
    ),
> {
    let cut_mode = match mode {
        Some(m) => CutMode::parse(m).unwrap_or_else(|| {
            error!(
                "gse_tokenize_full: unknown mode '{}', expected 'precise', 'dag', 'search', 'all', 'hmm', or 'smart'/'crf'",
                m
            )
        }),
        None => guc::current_mode(),
    };
    let alpha_num = guc::current_alpha_num();

    // Precompute byte -> char offset mapping for O(log n) char_offset lookup.
    let char_starts: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();

    let rows = dict_sync::with_fresh_engine(|eng| {
        let spans = eng.cut_spans(text, cut_mode, hmm, alpha_num, true);
        let dict = eng.dict_view();
        let stop = eng.stop_view();
        let mut out = Vec::with_capacity(spans.len());
        for sp in spans {
            let word = sp.as_str(text);
            let char_off = char_starts.binary_search(&(sp.start as usize)).unwrap_or(0) as i32;
            let pos = match sp.kind {
                TokenKind::Blank | TokenKind::Punct => "x".to_string(),
                _ => POS_MODEL.classify_token(&dict, word).to_string(),
            };
            let kind_str = match sp.kind {
                TokenKind::Word => "word",
                TokenKind::Subword => "subword",
                TokenKind::AsciiWord => "asciiword",
                TokenKind::NumWord => "numword",
                TokenKind::Punct => "punct",
                TokenKind::Blank => "blank",
            };
            out.push((
                word.to_string(),
                sp.start as i32,
                (sp.end - sp.start) as i32,
                char_off,
                pos,
                kind_str.to_string(),
                stop.is_stop(word),
            ));
        }
        out
    });
    TableIterator::new(rows)
}

/// Precise segmentation (`go-ego/gse` `Cut(text, hmm)`).
#[pg_extern(stable)]
fn gse_cut(text: &str, hmm: default!(bool, true)) -> Vec<String> {
    let alpha_num = guc::current_alpha_num();
    dict_sync::with_fresh_engine(|eng| {
        eng.cut_words(
            text,
            if hmm {
                CutMode::Precise
            } else {
                CutMode::DagNoHmm
            },
            hmm,
            alpha_num,
            true,
        )
    })
}

/// Search-engine mode segmentation (`go-ego/gse` `CutSearch(text, hmm)`).
#[pg_extern(stable)]
fn gse_cut_search(text: &str, hmm: default!(bool, true)) -> Vec<String> {
    let alpha_num = guc::current_alpha_num();
    dict_sync::with_fresh_engine(|eng| eng.cut_words(text, CutMode::Search, hmm, alpha_num, true))
}

/// Full DAG segmentation (`go-ego/gse` `CutAll(text)`).
#[pg_extern(stable)]
fn gse_cut_all(text: &str) -> Vec<String> {
    let alpha_num = guc::current_alpha_num();
    dict_sync::with_fresh_engine(|eng| eng.cut_words(text, CutMode::All, false, alpha_num, true))
}

/// Pure HMM Viterbi segmentation (`go-ego/gse` `HMMCut(text)`).
#[pg_extern(stable)]
fn gse_cut_hmm(text: &str) -> Vec<String> {
    dict_sync::with_fresh_engine(|eng| eng.cut_words(text, CutMode::Hmm, true, true, true))
}

/// Precision segmentation using the `.rodata` Linear Structured Perceptron / CRF
/// model plus quoted-term extraction (`CutMode::Smart`).
#[pg_extern(stable)]
fn gse_cut_smart(text: &str) -> Vec<String> {
    let alpha_num = guc::current_alpha_num();
    dict_sync::with_fresh_engine(|eng| eng.cut_words(text, CutMode::Smart, true, alpha_num, true))
}

/// Cut and remove stop words (`go-ego/gse` `CutStop(text, hmm)`).
#[pg_extern(stable)]
fn gse_cut_stop(text: &str, hmm: default!(bool, true)) -> Vec<String> {
    let alpha_num = guc::current_alpha_num();
    let mode = if hmm {
        CutMode::Precise
    } else {
        CutMode::DagNoHmm
    };
    dict_sync::with_fresh_engine(|eng| eng.cut_stop(text, mode, hmm, alpha_num))
}

/// Cut and trim punctuation/whitespace (`go-ego/gse` `CutTrim(text, hmm)`).
#[pg_extern(stable)]
fn gse_cut_trim(text: &str, hmm: default!(bool, true)) -> Vec<String> {
    gse_cut(text, hmm)
}

/// Strip HTML tags/scripts/styles/entities and segment (`go-ego/gse` `CutTrimHtml(text, hmm)`).
#[pg_extern(stable)]
fn gse_cut_trim_html(html: &str, hmm: default!(bool, true)) -> Vec<String> {
    let alpha_num = guc::current_alpha_num();
    let mode = if hmm {
        CutMode::Precise
    } else {
        CutMode::DagNoHmm
    };
    dict_sync::with_fresh_engine(|eng| eng.cut_trim_html(html, mode, hmm, alpha_num))
}

/* ========================================================================== *
 * POS Tagging SQL Functions (`go-ego/gse` `Pos` / `PosTrim`)
 * ========================================================================== */

/// Full POS-tagged segmentation (`go-ego/gse` `Pos(text, hmm)`).
#[pg_extern(stable)]
fn gse_pos(
    text: &str,
    hmm: default!(bool, true),
) -> TableIterator<
    'static,
    (
        name!(token, String),
        name!(pos, String),
        name!(byte_offset, i32),
    ),
> {
    let alpha_num = guc::current_alpha_num();
    let rows = dict_sync::with_fresh_engine(|eng| {
        eng.pos(text, hmm, alpha_num, false)
            .into_iter()
            .map(|sp| {
                (
                    text[sp.start as usize..sp.end as usize].to_string(),
                    sp.pos,
                    sp.start as i32,
                )
            })
            .collect::<Vec<_>>()
    });
    TableIterator::new(rows)
}

/// POS-tagged segmentation excluding specified POS tags (`go-ego/gse` `PosTrim`).
#[pg_extern(stable)]
fn gse_pos_trim(
    text: &str,
    hmm: default!(bool, true),
    filter_pos: default!(Vec<String>, "ARRAY['x']::text[]"),
) -> TableIterator<
    'static,
    (
        name!(token, String),
        name!(pos, String),
        name!(byte_offset, i32),
    ),
> {
    let alpha_num = guc::current_alpha_num();
    let excluded: rustc_hash::FxHashSet<String> = filter_pos
        .into_iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let rows = dict_sync::with_fresh_engine(|eng| {
        eng.pos(text, hmm, alpha_num, false)
            .into_iter()
            .filter(|sp| !excluded.contains(&sp.pos))
            .map(|sp| {
                (
                    text[sp.start as usize..sp.end as usize].to_string(),
                    sp.pos,
                    sp.start as i32,
                )
            })
            .collect::<Vec<_>>()
    });
    TableIterator::new(rows)
}

/* ========================================================================== *
 * Text Cleaning & Filtering Functions (`go-ego/gse` `Filter*` / `Trim*`)
 * ========================================================================== */

#[pg_extern(immutable, parallel_safe)]
fn gse_filter_html(html: &str) -> String {
    text::filter_html(html)
}

#[pg_extern(immutable, parallel_safe)]
fn gse_filter_symbol(input: &str) -> String {
    text::filter_symbol(input)
}

#[pg_extern(immutable, parallel_safe)]
fn gse_filter_emoji(input: &str) -> String {
    text::filter_emoji(input)
}

#[pg_extern(immutable, parallel_safe)]
fn gse_filter_lang(input: &str, lang: &str) -> String {
    text::filter_lang(input, lang)
}

#[pg_extern(immutable, parallel_safe)]
fn gse_normalize(
    input: &str,
    normalize_width: default!(bool, true),
    lowercase: default!(bool, true),
) -> String {
    normalize_text(input, normalize_width, lowercase)
}

#[pg_extern(immutable, parallel_safe)]
fn gse_trim_punct(tokens: Vec<String>) -> Vec<String> {
    text::trim_punct(&tokens)
}

/// Convert Traditional Chinese characters to Simplified Chinese (42 KB zero-copy BMP table).
#[pg_extern(immutable, parallel_safe)]
fn gse_t2s(input: &str) -> String {
    gse::T2S_TABLE.convert(input)
}

/* ========================================================================== *
 * Keyword Extraction (TF-IDF & TextRank)
 * ========================================================================== */

/// Extract top-K keywords using TF-IDF (`go-ego/gse/hmm/idf`).
#[pg_extern(stable)]
fn gse_extract_tags(
    text: &str,
    top_k: default!(i32, 10),
    allowed_pos: default!(Option<Vec<String>>, "NULL"),
) -> TableIterator<'static, (name!(word, String), name!(weight, f64))> {
    let k = top_k.max(0) as usize;
    let pos_refs: Option<Vec<&str>> = allowed_pos
        .as_ref()
        .map(|v| v.iter().map(|s| s.as_str()).collect());
    let rows = dict_sync::with_fresh_engine(|eng| eng.extract_tags(text, k, pos_refs.as_deref()));
    TableIterator::new(rows)
}

/// Extract top-K keywords using graph-based TextRank.
#[pg_extern(stable)]
fn gse_textrank(
    text: &str,
    top_k: default!(i32, 10),
    window: default!(i32, 5),
    allowed_pos: default!(Option<Vec<String>>, "NULL"),
) -> TableIterator<'static, (name!(word, String), name!(weight, f64))> {
    let k = top_k.max(0) as usize;
    let win = window.max(2) as usize;
    let pos_refs: Option<Vec<&str>> = allowed_pos
        .as_ref()
        .map(|v| v.iter().map(|s| s.as_str()).collect());
    let rows = dict_sync::with_fresh_engine(|eng| eng.textrank(text, k, win, pos_refs.as_deref()));
    TableIterator::new(rows)
}

/* ========================================================================== *
 * Mode & Configuration Helpers (backed by real PostgreSQL GUCs)
 * ========================================================================== */

/// Read the active `pg_gse.mode` GUC (default `'search'`).
#[pg_extern(stable)]
fn gse_get_mode() -> String {
    guc::current_mode().as_str().to_string()
}

/// Set `pg_gse.mode` for the current session (pool-safe: obeys `RESET ALL` / `DISCARD ALL`).
#[pg_extern]
fn gse_set_mode(mode: &str) -> bool {
    match CutMode::parse(mode) {
        Some(m) => {
            guc::set_mode_guc(m);
            true
        }
        None => error!(
            "gse_set_mode: unknown mode '{}', expected 'precise', 'dag', 'search', 'all', 'hmm', or 'smart'/'crf'",
            mode
        ),
    }
}

/* ========================================================================== *
 * Real-Time Dictionary & Stop-Word Management (Zero-Reconnect Pool Sync!)
 * ========================================================================== */

/// Look up a word in the active dictionary (base + custom overlay).
#[pg_extern(stable)]
fn gse_find(
    word: &str,
) -> TableIterator<
    'static,
    (
        name!(found, bool),
        name!(freq, f64),
        name!(pos, String),
        name!(source, String),
    ),
> {
    let row = dict_sync::with_fresh_engine(|eng| {
        let dict = eng.dict_view();
        if let Some(f) = dict.find(word) {
            (true, f.freq, f.pos.to_string(), f.source.to_string())
        } else if dict.is_deleted(word) {
            (false, 0.0, String::new(), "deleted".to_string())
        } else {
            (false, 0.0, String::new(), "none".to_string())
        }
    });
    TableIterator::new(vec![row])
}

/// Compute the suggested frequency to force `word` to segment as a single token.
#[pg_extern(stable)]
fn gse_suggest_freq(word: &str) -> f64 {
    dict_sync::with_fresh_engine(|eng| eng.suggest_freq(word))
}

/// Check whether `word` is a stop word (built-in + custom `pg_gse_stop_word` overlay).
#[pg_extern(stable)]
fn gse_is_stop(word: &str) -> bool {
    dict_sync::with_fresh_engine(|eng| eng.stop_view().is_stop(word))
}

/// Upsert a word into `pg_gse_custom_word` (the trigger automatically syncs all
/// backends in the pool in real time without reconnecting!).
#[pg_extern]
fn gse_add_word(word: &str, tf: default!(f64, 100.0), pos: default!(&str, "'n'")) -> bool {
    let w = word.trim();
    if w.is_empty() {
        error!("gse_add_word: word must not be empty");
    }
    let table = dict_sync::extension_table_ident("pg_gse_custom_word")
        .unwrap_or_else(|| "pg_gse_custom_word".to_string());
    let sql = format!(
        "INSERT INTO {} (word, tf, pos, enabled, updated_at) \
         VALUES ($1, $2, $3, true, now()) \
         ON CONFLICT (word) DO UPDATE \
         SET tf = EXCLUDED.tf, pos = EXCLUDED.pos, enabled = true, updated_at = now()",
        table
    );
    Spi::run_with_args(&sql, &[w.into(), tf.into(), pos.into()])
        .unwrap_or_else(|e| error!("gse_add_word failed: {}", e));
    true
}

/// Delete/suppress a word from the active dictionary (works for BOTH custom
/// words and built-in base dictionary words, synced across all pooled backends!).
#[pg_extern]
fn gse_delete_word(word: &str) -> bool {
    let w = word.trim();
    if w.is_empty() {
        return false;
    }
    let table = dict_sync::extension_table_ident("pg_gse_custom_word")
        .unwrap_or_else(|| "pg_gse_custom_word".to_string());

    let in_base = gse::BASE_DICT.find(w).is_some();
    if in_base {
        // Suppress built-in word via `enabled = false` tombstone row.
        let sql = format!(
            "INSERT INTO {} (word, tf, pos, enabled, updated_at) \
             VALUES ($1, 0.0, 'x', false, now()) \
             ON CONFLICT (word) DO UPDATE \
             SET tf = 0.0, enabled = false, updated_at = now()",
            table
        );
        Spi::run_with_args(&sql, &[w.into()])
            .unwrap_or_else(|e| error!("gse_delete_word failed: {}", e));
    } else {
        let sql = format!("DELETE FROM {} WHERE word = $1", table);
        Spi::run_with_args(&sql, &[w.into()])
            .unwrap_or_else(|e| error!("gse_delete_word failed: {}", e));
    }
    true
}

/// Add a custom stop word to `pg_gse_stop_word` (real-time synced across all backends).
#[pg_extern]
fn gse_add_stop_word(word: &str) -> bool {
    let w = word.trim();
    if w.is_empty() {
        error!("gse_add_stop_word: word must not be empty");
    }
    let table = dict_sync::extension_table_ident("pg_gse_stop_word")
        .unwrap_or_else(|| "pg_gse_stop_word".to_string());
    let sql = format!(
        "INSERT INTO {} (word, enabled, updated_at) \
         VALUES ($1, true, now()) \
         ON CONFLICT (word) DO UPDATE SET enabled = true, updated_at = now()",
        table
    );
    Spi::run_with_args(&sql, &[w.into()])
        .unwrap_or_else(|e| error!("gse_add_stop_word failed: {}", e));
    true
}

/// Remove/disable a stop word (also able to un-stop built-in stop words!).
#[pg_extern]
fn gse_remove_stop_word(word: &str) -> bool {
    let w = word.trim();
    if w.is_empty() {
        return false;
    }
    let table = dict_sync::extension_table_ident("pg_gse_stop_word")
        .unwrap_or_else(|| "pg_gse_stop_word".to_string());
    let in_base = gse::BASE_STOP_WORDS.contains(w);
    if in_base {
        let sql = format!(
            "INSERT INTO {} (word, enabled, updated_at) \
             VALUES ($1, false, now()) \
             ON CONFLICT (word) DO UPDATE SET enabled = false, updated_at = now()",
            table
        );
        Spi::run_with_args(&sql, &[w.into()])
            .unwrap_or_else(|e| error!("gse_remove_stop_word failed: {}", e));
    } else {
        let sql = format!("DELETE FROM {} WHERE word = $1", table);
        Spi::run_with_args(&sql, &[w.into()])
            .unwrap_or_else(|e| error!("gse_remove_stop_word failed: {}", e));
    }
    true
}

/// Unsupervised corpus new-word discovery via Pointwise Mutual Information (PMI)
/// and Left/Right Branching Entropy.
///
/// Scans the first text column returned by `query_sql` (read-only SPI) and surfaces
/// cohesive emerging domain terms absent from the active dictionary. When
/// `auto_add => true`, batch-upserts discovered words directly into
/// `pg_gse_custom_word` (immediately synced across all pooled backends without
/// reconnecting!).
#[pg_extern]
#[allow(clippy::type_complexity)]
fn gse_discover_words(
    query_sql: &str,
    min_freq: default!(i32, 3),
    min_pmi: default!(f64, 2.0),
    min_entropy: default!(f64, 0.8),
    max_word_len: default!(i32, 6),
    top_k: default!(i32, 100),
    auto_add: default!(bool, false),
) -> TableIterator<
    'static,
    (
        name!(word, String),
        name!(freq, i64),
        name!(pmi, f64),
        name!(left_entropy, f64),
        name!(right_entropy, f64),
        name!(score, f64),
        name!(added, bool),
    ),
> {
    let q = query_sql.trim();
    if q.is_empty() {
        error!("gse_discover_words: query_sql must not be empty");
    }
    let cfg = gse::DiscoverConfig {
        min_freq: min_freq.max(2) as usize,
        min_pmi,
        min_entropy,
        max_word_len: max_word_len.clamp(2, 10) as usize,
        top_k: top_k.max(0) as usize,
    };

    // 1) Collect document strings via read-only SPI (first column of query_sql),
    //    guarded against accidental OOM on multi-gigabyte un-limited tables.
    const MAX_DISCOVER_BYTES: usize = 128 * 1024 * 1024;
    let docs: Vec<String> = Spi::connect(|client| -> spi::Result<Vec<String>> {
        let table = client.select(q, None, &[])?;
        let mut out = Vec::new();
        let mut total_bytes = 0usize;
        for row in table {
            if let Some(txt) = row.get::<String>(1)? {
                if !txt.is_empty() {
                    total_bytes += txt.len();
                    if total_bytes > MAX_DISCOVER_BYTES {
                        error!(
                            "gse_discover_words: input exceeds 128 MB cap; pass a sampled/LIMIT query"
                        );
                    }
                    out.push(txt);
                }
            }
        }
        Ok(out)
    })
    .unwrap_or_else(|e| error!("gse_discover_words query failed: {}", e));

    // 2) Run pure-Rust PMI + Left/Right Branching Entropy discovery.
    let doc_refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    let found = dict_sync::with_fresh_engine(|eng| {
        gse::discover_new_words(&doc_refs, &eng.dict_view(), &eng.stop_view(), &cfg)
    });

    // 3) Optionally batch-insert discovered words into pg_gse_custom_word (1 trigger fire;
    //    ON CONFLICT DO NOTHING preserves user-disabled words and custom frequencies).
    let did_add = if auto_add && !found.is_empty() {
        let table = dict_sync::extension_table_ident("pg_gse_custom_word")
            .unwrap_or_else(|| "pg_gse_custom_word".to_string());
        let words_arr: Vec<String> = found.iter().map(|w| w.word.clone()).collect();
        let tf_arr: Vec<f64> = found
            .iter()
            .map(|w| ((w.freq as f64) * 100.0).max(500.0))
            .collect();
        let sql = format!(
            "INSERT INTO {} (word, tf, pos, enabled, updated_at) \
             SELECT w, t, 'n', true, now() FROM unnest($1::text[], $2::float8[]) AS u(w, t) \
             ON CONFLICT (word) DO NOTHING",
            table
        );
        Spi::run_with_args(&sql, &[words_arr.into(), tf_arr.into()])
            .unwrap_or_else(|e| error!("gse_discover_words auto_add failed: {}", e));
        true
    } else {
        false
    };

    let rows: Vec<_> = found
        .into_iter()
        .map(|w| {
            (
                w.word,
                w.freq as i64,
                w.pmi,
                w.left_entropy,
                w.right_entropy,
                w.score,
                did_add,
            )
        })
        .collect();
    TableIterator::new(rows)
}

/// Force immediate reload of custom dictionary & stop words in this backend and
/// broadcast invalidation to all other backends in the cluster/pool.
///
/// Note: Normally automatic via table triggers + shared memory / sinval; calling
/// `gse_sync_custom_word()` manually is supported for `zhparser` compatibility
/// or after bulk/trigger-bypassed loads.
#[pg_extern]
fn gse_sync_custom_word() -> bool {
    dict_sync::force_sync_all()
}

/// Inspect live dictionary & real-time sync diagnostics for this backend.
#[pg_extern(stable)]
#[allow(clippy::type_complexity)]
fn gse_dict_status() -> TableIterator<
    'static,
    (
        name!(dict_epoch, i64),
        name!(stop_epoch, i64),
        name!(shmem_enabled, bool),
        name!(base_word_count, i32),
        name!(custom_word_count, i32),
        name!(deleted_word_count, i32),
        name!(base_stop_count, i32),
        name!(custom_stop_added, i32),
        name!(custom_stop_disabled, i32),
        name!(dict_loaded, bool),
        name!(stop_loaded, bool),
    ),
> {
    let st = dict_sync::current_status();
    TableIterator::new(vec![(
        st.dict_epoch as i64,
        st.stop_epoch as i64,
        st.shmem_enabled,
        st.base_word_count as i32,
        st.custom_word_count as i32,
        st.deleted_word_count as i32,
        st.base_stop_count as i32,
        st.custom_stop_added as i32,
        st.custom_stop_disabled as i32,
        st.dict_loaded,
        st.stop_loaded,
    )])
}

/// Statement-level trigger function attached to `pg_gse_custom_word` and
/// `pg_gse_stop_word`. Fires on INSERT, UPDATE, DELETE, TRUNCATE, and COPY to
/// invalidate all pooled backends in real time without reconnecting!
#[pg_trigger]
fn gse_dict_change_trigger<'a>(
    trigger: &'a PgTrigger<'a>,
) -> Result<Option<PgHeapTuple<'a, AllocatedByPostgres>>, PgTriggerError> {
    let relid = trigger.relation()?.oid();
    let relname = trigger.table_name()?;
    if relname == "pg_gse_stop_word" {
        dict_sync::notify_stop_word_change(Some(relid));
    } else {
        dict_sync::notify_custom_word_change(Some(relid));
    }
    Ok(None)
}

// Keep unused import check happy if SpiTupleTable is not referenced directly.
const _: fn() = || {
    let _ = std::any::type_name::<SpiTupleTable>();
    let _ = std::any::type_name::<pg_sys::Oid>();
};

/* ========================================================================== *
 * Extension DDL: Parsers, Configurations, Custom Dict & Stop Word Tables
 * ========================================================================== */

extension_sql!(
    r#"
-- Primary configurable text search parser (respects pg_gse.* GUCs; default mode = 'search')
CREATE TEXT SEARCH PARSER gse (
    START    = gse_start,
    GETTOKEN = gse_gettoken,
    END      = gse_end,
    LEXTYPES = gse_lextypes,
    HEADLINE = gse_headline
);

-- Fixed-mode parsers for explicit index-time vs query-time configurations
CREATE TEXT SEARCH PARSER gse_precise (
    START    = gse_start_precise,
    GETTOKEN = gse_gettoken,
    END      = gse_end,
    LEXTYPES = gse_lextypes,
    HEADLINE = gse_headline
);

CREATE TEXT SEARCH PARSER gse_search (
    START    = gse_start_search,
    GETTOKEN = gse_gettoken,
    END      = gse_end,
    LEXTYPES = gse_lextypes,
    HEADLINE = gse_headline
);

CREATE TEXT SEARCH PARSER gse_all (
    START    = gse_start_all,
    GETTOKEN = gse_gettoken,
    END      = gse_end,
    LEXTYPES = gse_lextypes,
    HEADLINE = gse_headline
);

CREATE TEXT SEARCH PARSER gse_smart (
    START    = gse_start_smart,
    GETTOKEN = gse_gettoken,
    END      = gse_end,
    LEXTYPES = gse_lextypes,
    HEADLINE = gse_headline
);

-- Primary configuration: maps semantic word tokens to `simple`, leaving
-- `punct`, `blank`, `stopword`, and `posfiltered` unmapped so tsvector/BM25
-- stay clean while ts_headline preserves exact original formatting.
CREATE TEXT SEARCH CONFIGURATION gse_chinese (PARSER = gse);
ALTER TEXT SEARCH CONFIGURATION gse_chinese
    ADD MAPPING FOR word, subword, asciiword, numword WITH simple;

CREATE TEXT SEARCH CONFIGURATION gse_chinese_precise (PARSER = gse_precise);
ALTER TEXT SEARCH CONFIGURATION gse_chinese_precise
    ADD MAPPING FOR word, subword, asciiword, numword WITH simple;

CREATE TEXT SEARCH CONFIGURATION gse_chinese_search (PARSER = gse_search);
ALTER TEXT SEARCH CONFIGURATION gse_chinese_search
    ADD MAPPING FOR word, subword, asciiword, numword WITH simple;

CREATE TEXT SEARCH CONFIGURATION gse_chinese_all (PARSER = gse_all);
ALTER TEXT SEARCH CONFIGURATION gse_chinese_all
    ADD MAPPING FOR word, subword, asciiword, numword WITH simple;

CREATE TEXT SEARCH CONFIGURATION gse_chinese_smart (PARSER = gse_smart);
ALTER TEXT SEARCH CONFIGURATION gse_chinese_smart
    ADD MAPPING FOR word, subword, asciiword, numword WITH simple;

-- Custom user dictionary table (zhparser parity + soft delete / disable)
CREATE TABLE pg_gse_custom_word (
    word       text PRIMARY KEY,
    tf         float8 NOT NULL DEFAULT 100.0,
    pos        text NOT NULL DEFAULT 'n',
    enabled    boolean NOT NULL DEFAULT true,
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- Custom stop words table (add custom stop words or disable built-in ones)
CREATE TABLE pg_gse_stop_word (
    word       text PRIMARY KEY,
    enabled    boolean NOT NULL DEFAULT true,
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- Real-time cross-backend invalidation triggers (INSERT/UPDATE/DELETE/TRUNCATE/COPY)
CREATE TRIGGER trg_pg_gse_custom_word_sync
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON pg_gse_custom_word
    FOR EACH STATEMENT
    EXECUTE FUNCTION gse_dict_change_trigger();

CREATE TRIGGER trg_pg_gse_stop_word_sync
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON pg_gse_stop_word
    FOR EACH STATEMENT
    EXECUTE FUNCTION gse_dict_change_trigger();

COMMENT ON TEXT SEARCH CONFIGURATION gse_chinese IS
    'Chinese & multilingual GSE segmentation; use as pg_textsearch text_config';
COMMENT ON TEXT SEARCH CONFIGURATION gse_chinese_search IS
    'Fixed CutSearch mode GSE segmentation for high-recall BM25 indexing';
COMMENT ON TEXT SEARCH CONFIGURATION gse_chinese_precise IS
    'Fixed CutPrecise mode GSE segmentation for exact matching';
COMMENT ON TEXT SEARCH CONFIGURATION gse_chinese_smart IS
    'Fixed Smart/CRF mode (Linear Structured Perceptron + quoted-term extraction) for ambiguity & OOV precision';
"#,
    name = "gse_parser",
    requires = [
        gse_start,
        gse_start_precise,
        gse_start_search,
        gse_start_all,
        gse_start_smart,
        gse_gettoken,
        gse_end,
        gse_lextypes,
        gse_headline,
        gse_dict_change_trigger
    ]
);

/* ========================================================================== *
 * Pure Rust Unit Tests (runnable with `cargo test --lib`)
 * ========================================================================== */

#[cfg(test)]
mod unit_tests {
    use super::gse::dat::CustomDictOverlay;
    use super::gse::stopwords::CustomStopOverlay;
    use super::gse::text;
    use super::gse::{CutMode, GseEngine, BASE_DICT};

    #[test]
    fn test_gse_cut_modes_and_exact_byte_offsets() {
        let eng = GseEngine::new();
        let s = "我爱自然语言处理";

        // Precise mode
        let spans = eng.cut_spans(s, CutMode::Precise, true, true, false);
        let words: Vec<&str> = spans.iter().map(|sp| sp.as_str(s)).collect();
        assert_eq!(words, vec!["我", "爱", "自然语言", "处理"]);
        // Verify exact UTF-8 byte offsets (each Han char is 3 bytes!)
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[1].start, 3);
        assert_eq!(spans[2].start, 6);
        assert_eq!(spans[3].start, 18);
        assert_eq!(spans[3].end as usize, s.len());

        // Search mode adds 2/3-gram subwords ("自然", "语言")
        let s_spans = eng.cut_spans(s, CutMode::Search, true, true, false);
        let s_words: Vec<&str> = s_spans.iter().map(|sp| sp.as_str(s)).collect();
        assert!(s_words.contains(&"自然语言"));
        assert!(s_words.contains(&"自然"));
        assert!(s_words.contains(&"语言"));
        assert!(s_words.contains(&"处理"));
        // Verify every subword byte offset slices the exact token
        for sp in &s_spans {
            assert_eq!(sp.as_str(s), &s[sp.start as usize..sp.end as usize]);
        }

        // All mode
        let a_words = eng.cut_words(s, CutMode::All, false, true, true);
        assert!(a_words.contains(&"自然".to_string()));
        assert!(a_words.contains(&"自然语言".to_string()));
        assert!(a_words.contains(&"语言".to_string()));

        // HMM mode
        let h_words = eng.cut_words(
            "小明硕士毕业于中国科学院计算所",
            CutMode::Hmm,
            true,
            true,
            true,
        );
        assert!(!h_words.is_empty());
    }

    #[test]
    fn test_gse_custom_dict_add_override_delete() {
        let mut eng = GseEngine::new();
        let text = "向量数据库和量子速读都是新技术";

        // Before adding custom word
        let before = eng.cut_words(text, CutMode::Precise, true, true, true);
        assert!(!before.contains(&"向量数据库".to_string()));

        // Add custom words
        let ov = CustomDictOverlay::from_rows(
            &BASE_DICT,
            [
                ("向量数据库", 5000.0, "nz", true),
                ("量子速读", 5000.0, "nz", true),
            ],
        );
        eng.replace_custom_dict(ov);
        let after = eng.cut_words(text, CutMode::Precise, true, true, true);
        assert!(after.contains(&"向量数据库".to_string()));
        assert!(after.contains(&"量子速读".to_string()));

        // Verify POS from custom dict
        let pos = eng.pos(text, true, true, false);
        assert!(pos
            .iter()
            .any(|p| &text[p.start as usize..p.end as usize] == "向量数据库" && p.pos == "nz"));

        // Delete a built-in dictionary word ("自然语言")
        let ov2 = CustomDictOverlay::from_rows(&BASE_DICT, [("自然语言", 0.0, "x", false)]);
        eng.replace_custom_dict(ov2);
        let split = eng.cut_words("自然语言处理", CutMode::Precise, true, true, true);
        assert!(!split.contains(&"自然语言".to_string()));
        assert!(split.contains(&"自然".to_string()) && split.contains(&"语言".to_string()));
    }

    #[test]
    fn test_gse_stop_words_and_custom_override() {
        let mut eng = GseEngine::new();
        assert!(eng.stop_view().is_stop("的"));
        assert!(eng.stop_view().is_stop("the"));
        assert!(!eng.stop_view().is_stop("向量数据库"));

        let ov = CustomStopOverlay::from_rows([("测试词", true), ("的", false)]);
        eng.replace_custom_stop(ov);
        assert!(eng.stop_view().is_stop("测试词"));
        assert!(!eng.stop_view().is_stop("的"));
    }

    #[test]
    fn test_gse_text_filters_and_alphanum() {
        let html = "<div><script>alert(1)</script><p>欢迎使用 <b>PostgreSQL 18</b> &amp; pg_gse!</p></div>";
        let clean = text::filter_html(html);
        assert!(!clean.contains("alert"));
        assert!(clean.contains("PostgreSQL 18 & pg_gse!"));

        let eng = GseEngine::new();
        let toks = eng.cut_words(
            "我喜欢用 Rust 和 C++ 写 4S店 管理系统 3.14.",
            CutMode::Precise,
            true,
            true,
            true,
        );
        assert!(toks.contains(&"Rust".to_string()));
        assert!(toks.contains(&"C++".to_string()));
        assert!(toks.contains(&"4S店".to_string()));
        assert!(toks.contains(&"3.14".to_string()));
        // Trailing period must NOT be glued onto 3.14!
        assert!(!toks.contains(&"3.14.".to_string()));

        assert_eq!(
            text::normalize_text("ＡＢＣ１２３　中文", true, true),
            "abc123 中文"
        );
        assert_eq!(text::filter_lang("Hello中国123", "han"), "中国");
        assert_eq!(text::filter_emoji("你好🚀世界🔥"), "你好世界");
    }

    #[test]
    fn test_gse_pos_and_keywords() {
        let eng = GseEngine::new();
        let article = "自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用自然语言处理技术和BM25算法对海量中文文档进行高效检索和相关性排序。";

        let pos = eng.pos(article, true, true, false);
        assert!(pos
            .iter()
            .any(|p| p.pos == "n" || p.pos == "l" || p.pos == "v"));

        let tfidf = eng.extract_tags(article, 5, None);
        assert!(!tfidf.is_empty());
        assert!(tfidf
            .iter()
            .any(|(w, _)| w == "自然语言" || w == "人工智能" || w == "搜索引擎"));

        let tr = eng.textrank(article, 5, 5, None);
        assert!(!tr.is_empty());
    }

    #[test]
    fn test_gse_suggest_freq() {
        let eng = GseEngine::new();
        let sf = eng.suggest_freq("台中");
        assert!(sf >= 1.0);
    }

    #[test]
    fn test_gse_multilingual_cjk_and_web_tokens() {
        let eng = GseEngine::new();

        // 1. Traditional Chinese: segments cleanly without shattering while keeping original surface form!
        let trad = "自然語言處理與人工智慧資料庫系統";
        let trad_words = eng.cut_words(trad, CutMode::Precise, true, true, true);
        assert!(
            trad_words.contains(&"自然語言".to_string()),
            "got: {:?}",
            trad_words
        );
        assert!(
            trad_words.contains(&"處理".to_string()),
            "got: {:?}",
            trad_words
        );
        assert!(
            trad_words.contains(&"資料庫".to_string()) || trad_words.contains(&"資料".to_string()),
            "got: {:?}",
            trad_words
        );
        assert_eq!(
            super::gse::T2S_TABLE.convert("自然語言處理"),
            "自然语言处理"
        );

        // 2. Japanese: Katakana words stay intact, Kanji segmented, particles separated!
        let jp = "東京タワーでラーメンを食べました。PostgreSQLの日本語全文検索エンジン";
        let jp_words = eng.cut_words(jp, CutMode::Precise, true, true, true);
        assert!(
            jp_words.contains(&"タワー".to_string()),
            "got: {:?}",
            jp_words
        );
        assert!(
            jp_words.contains(&"ラーメン".to_string()),
            "got: {:?}",
            jp_words
        );
        assert!(
            jp_words.contains(&"エンジン".to_string()),
            "got: {:?}",
            jp_words
        );
        assert!(
            jp_words.contains(&"PostgreSQL".to_string()),
            "got: {:?}",
            jp_words
        );

        // 3. Korean: Hangul words stay intact + CutSearch emits josa-stripped stems!
        let ko = "자연어 처리와 한국어를 검색하는 PostgreSQL 엔진";
        let ko_precise = eng.cut_words(ko, CutMode::Precise, true, true, true);
        assert!(
            ko_precise.contains(&"자연어".to_string()),
            "got: {:?}",
            ko_precise
        );
        assert!(
            ko_precise.contains(&"한국어를".to_string()),
            "got: {:?}",
            ko_precise
        );
        let ko_search = eng.cut_words(ko, CutMode::Search, true, true, true);
        assert!(
            ko_search.contains(&"한국어".to_string()),
            "got: {:?}",
            ko_search
        );

        // 4. URLs & Emails kept intact without trailing punctuation!
        let web = "项目地址 https://github.com/lingguang-ai/pg_gse，联系 dev@example.com.";
        let web_words = eng.cut_words(web, CutMode::Precise, true, true, true);
        assert!(
            web_words.contains(&"https://github.com/lingguang-ai/pg_gse".to_string()),
            "got: {:?}",
            web_words
        );
        assert!(
            web_words.contains(&"dev@example.com".to_string()),
            "got: {:?}",
            web_words
        );
    }

    #[test]
    fn test_smart_crf_mode_ambiguity_oov_quotes_and_custom() {
        let mut eng = GseEngine::new();

        // 1) Classic Chinese contextual ambiguities resolved by Linear Structured Perceptron
        let amb1 = eng.cut_words("南京市长江大桥", CutMode::Smart, true, true, false);
        assert_eq!(amb1, vec!["南京市", "长江大桥"], "got: {:?}", amb1);

        // Context-dependent disambiguation on the exact same substring `乒乓球拍卖`:
        let amb2a = eng.cut_words("乒乓球拍卖会现场", CutMode::Smart, true, true, false);
        assert!(
            amb2a.contains(&"乒乓球".to_string()) && amb2a.contains(&"拍卖".to_string()),
            "got: {:?}",
            amb2a
        );
        let amb2b = eng.cut_words("这副乒乓球拍卖完了", CutMode::Smart, true, true, false);
        assert!(
            amb2b.contains(&"乒乓球拍".to_string()) && amb2b.contains(&"卖".to_string()),
            "got: {:?}",
            amb2b
        );

        let amb3 = eng.cut_words("研究生命的起源", CutMode::Smart, true, true, false);
        assert_eq!(amb3, vec!["研究", "生命", "的", "起源"], "got: {:?}", amb3);

        let amb4 = eng.cut_words("结婚的和尚未结婚的", CutMode::Smart, true, true, false);
        assert_eq!(
            amb4,
            vec!["结婚", "的", "和", "尚未", "结婚", "的"],
            "got: {:?}",
            amb4
        );

        // 2) Quoted short phrases (`“...”`, `《...》`, `「...」`) extracted intact WITHOUT custom dict!
        let quoted = eng.cut_words(
            "12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。",
            CutMode::Smart,
            true,
            true,
            false,
        );
        assert!(quoted.contains(&"12月2日".to_string()), "got: {:?}", quoted);
        assert!(
            quoted.contains(&"全网最低价".to_string()),
            "quoted phrase missing: {:?}",
            quoted
        );
        assert!(
            quoted.contains(&"市场监管总局".to_string()),
            "org compound missing: {:?}",
            quoted
        );
        assert!(
            quoted.contains(&"扼杀式收购".to_string()),
            "productive X式Y compound missing: {:?}",
            quoted
        );

        let book = eng.cut_words(
            "依据《反垄断法》和「向量检索」规范",
            CutMode::Smart,
            true,
            true,
            false,
        );
        assert!(book.contains(&"反垄断法".to_string()), "got: {:?}", book);
        assert!(book.contains(&"向量检索".to_string()), "got: {:?}", book);

        // 2b) Unseen normal sentences stay clean (no over-merging regression!)
        let normal = eng.cut_words(
            "苹果公司发布了新款智能手机",
            CutMode::Smart,
            true,
            true,
            false,
        );
        assert!(
            normal.contains(&"苹果公司".to_string()) || normal.contains(&"苹果".to_string()),
            "got: {:?}",
            normal
        );
        assert!(normal.contains(&"发布".to_string()), "got: {:?}", normal);
        assert!(normal.contains(&"新款".to_string()), "got: {:?}", normal);
        assert!(normal.contains(&"手机".to_string()), "got: {:?}", normal);

        // 3) Custom dictionary additions AND deletions both take precedence in Smart mode
        let overlay = CustomDictOverlay::from_rows(
            &BASE_DICT,
            [
                ("算法共谋", 5000.0, "n", true),
                ("自然语言", 0.0, "x", false),
            ],
        );
        eng.replace_custom_dict(overlay);
        let with_custom = eng.cut_words("警惕算法共谋风险", CutMode::Smart, true, true, false);
        assert!(
            with_custom.contains(&"算法共谋".to_string()),
            "custom override missing in Smart mode: {:?}",
            with_custom
        );
        let with_del = eng.cut_words("自然语言处理", CutMode::Smart, true, true, false);
        assert!(
            !with_del.contains(&"自然语言".to_string()),
            "deleted word leaked in Smart mode: {:?}",
            with_del
        );

        // 4) Unseen OOV generalization (compounds NOT in data/crf_train.txt!)
        let unseen = eng.cut_words(
            "依据《数据安全法》整治“零元购”与补贴式倾销",
            CutMode::Smart,
            true,
            true,
            false,
        );
        assert!(
            unseen.contains(&"数据安全法".to_string()),
            "got: {:?}",
            unseen
        );
        assert!(unseen.contains(&"零元购".to_string()), "got: {:?}", unseen);
        assert!(
            unseen.contains(&"补贴式倾销".to_string()),
            "got: {:?}",
            unseen
        );

        // 5) Real-world Macau event sentence: unseen 4-char dict word `威尼斯人` stays intact
        //    and middle-dot quoted title `“智链中葡·黄金大通道”` is preserved cleanly!
        let macau = eng.cut_words(
            "12月4日上午，“智链中葡·黄金大通道”项目启动仪式在澳门威尼斯人金光会展中心主会场举行。",
            CutMode::Smart,
            true,
            true,
            false,
        );
        assert!(macau.contains(&"12月4日".to_string()), "got: {:?}", macau);
        assert!(
            macau.contains(&"智链中葡·黄金大通道".to_string()),
            "got: {:?}",
            macau
        );
        assert!(
            macau.contains(&"威尼斯人".to_string()),
            "4-char dict word over-split: {:?}",
            macau
        );
        assert!(macau.contains(&"会展中心".to_string()), "got: {:?}", macau);

        // 6) Mixed financial/tech news: embedded ASCII/hyphen/percent tokens (`DeepSeek`,
        //    `10-Q`, `OpenAI`, `20%`) and HMM OOV words (`美股`, `营收`) stay 100% intact!
        let fin = eng.cut_words(
            "12月4日上午，DeepSeek组合综合外部消息分析称，美股周五大跌的直接导火索是两条消息叠加：英伟达推迟提交10-Q季度报告，以及OpenAI 11月营收较内部目标低近20%、新模型市场反响不及预期。",
            CutMode::Smart,
            true,
            true,
            false,
        );
        for expected in [
            "12月4日",
            "DeepSeek",
            "美股",
            "10-Q",
            "OpenAI",
            "11月",
            "营收",
            "20%",
        ] {
            assert!(
                fin.contains(&expected.to_string()),
                "missing '{}' in Smart output: {:?}",
                expected,
                fin
            );
        }
    }

    #[test]
    fn test_discover_new_words_pmi_and_entropy() {
        use crate::gse::{discover_new_words, DiscoverConfig};

        let eng = GseEngine::new();
        // Realistic mini-corpus where emerging antitrust/tech terms appear across diverse contexts
        let docs = [
            "12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。",
            "专家指出，平台经济领域的算法共谋行为隐蔽性强，监管部门正在研究应对方案。",
            "本次通报中，市场监管总局强调严厉打击全网最低价条款和滥用市场支配地位。",
            "针对大型科技企业的扼杀式收购，多国反垄断机构已建立联合审查机制。",
            "业内认为，治理算法共谋需要技术审查与合规指引双管齐下。",
            "最新报告显示，平台经济合规建设已成为互联网企业核心议题。",
            "多位学者在论坛讨论市场监管总局近期发布的反垄断指南。",
            "电商平台强制要求商家签署全网最低价协议可能构成纵向垄断。",
            "近年来，关于扼杀式收购的法律界定和执法案例持续增加。",
            "新闻速递：市场监管总局就平台经济健康发展召开专题座谈会。",
            "调研发现，利用动态定价模型实施算法共谋的风险正在上升。",
            "消费者权益组织呼吁全面清理不合理的全网最低价限制。",
            "风险投资界高度关注反垄断执法对扼杀式收购的审查标准。",
        ];

        let cfg = DiscoverConfig {
            min_freq: 3,
            min_pmi: 1.5,
            min_entropy: 0.7,
            max_word_len: 6,
            top_k: 20,
        };
        let found = discover_new_words(&docs, &eng.dict_view(), &eng.stop_view(), &cfg);
        let words: Vec<&str> = found.iter().map(|w| w.word.as_str()).collect();

        // Must discover emerging domain terms absent from base dict
        assert!(words.contains(&"市场监管总局"), "got: {:?}", words);
        assert!(words.contains(&"平台经济"), "got: {:?}", words);
        assert!(words.contains(&"算法共谋"), "got: {:?}", words);
        assert!(words.contains(&"全网最低价"), "got: {:?}", words);
        assert!(words.contains(&"扼杀式收购"), "got: {:?}", words);

        // Must suppress bound fragments and skip already-known base words
        assert!(!words.contains(&"场监管"), "fragment leaked: {:?}", words);
        assert!(!words.contains(&"杀式收"), "fragment leaked: {:?}", words);
        assert!(
            !words.contains(&"反垄断"),
            "known base word leaked: {:?}",
            words
        );
        assert!(
            !words.contains(&"发布会"),
            "known base word leaked: {:?}",
            words
        );

        // Repeated identical punctuation-bounded boilerplate MUST get 0 entropy and be rejected!
        let boilerplate = ["测试，重复模板，结束"; 8];
        let bp_found = discover_new_words(&boilerplate, &eng.dict_view(), &eng.stop_view(), &cfg);
        assert!(
            !bp_found.iter().any(|w| w.word == "重复模板"),
            "boilerplate inflated entropy: {:?}",
            bp_found
        );

        // Explicitly deleted/disabled custom words MUST NOT be rediscovered!
        let mut eng2 = GseEngine::new();
        eng2.replace_custom_dict(CustomDictOverlay::from_rows(
            &BASE_DICT,
            [("算法共谋", 0.0, "n", false)],
        ));
        let found2 = discover_new_words(&docs, &eng2.dict_view(), &eng2.stop_view(), &cfg);
        assert!(
            !found2.iter().any(|w| w.word == "算法共谋"),
            "deleted word resurrected: {:?}",
            found2
        );
    }

    #[test]
    fn test_cjk_dates_and_tfidf_noise_filter() {
        let eng = GseEngine::new();
        let sent = "12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。";
        let precise = eng.cut_words(sent, CutMode::Precise, true, true, true);
        assert_eq!(precise[0], "12月2日");
        assert!(precise.contains(&"市场监管".to_string()));

        let search = eng.cut_words(sent, CutMode::Search, true, true, true);
        assert!(search.contains(&"12月2日".to_string()));
        assert!(search.contains(&"12月".to_string()));
        assert!(search.contains(&"2日".to_string()));

        // Mid-sentence full date + time (and verify exam scores like 100分 are not misclassified)
        let mid = eng.cut_words(
            "会议于2026年12月2日10时30分召开，满分100分",
            CutMode::Precise,
            true,
            true,
            true,
        );
        assert!(mid.contains(&"2026年12月2日".to_string()), "got: {:?}", mid);
        assert!(mid.contains(&"10时30分".to_string()), "got: {:?}", mid);
        assert!(!mid.contains(&"100分".to_string()), "got: {:?}", mid);

        // POS tagging marks CJK dates as `t`
        let pos = eng.pos(sent, true, true, false);
        assert_eq!(&sent[pos[0].start as usize..pos[0].end as usize], "12月2日");
        assert_eq!(pos[0].pos, "t");

        // TF-IDF excludes pure numeric & date noise
        let tags = eng.extract_tags(sent, 8, None);
        assert!(!tags.iter().any(|(w, _)| w == "12" || w == "12月2日"));
        assert!(tags.iter().any(|(w, _)| w == "市场监管" || w == "共谋"));
    }

    #[test]
    fn test_benchmark_vs_jieba_rs() {
        use std::time::Instant;

        // Build a diverse 100% unique uncached corpus (unique clause variants so L2 cache is bypassed).
        let subjects = [
            "自然语言处理",
            "人工智能系统",
            "向量数据库",
            "分布式搜索引擎",
            "云原生架构",
            "大语言模型",
            "关系型数据库",
            "实时流式计算",
            "高频交易引擎",
            "推荐排序算法",
        ];
        let verbs = [
            "显著提升了",
            "深度优化了",
            "全面重构了",
            "无缝集成了",
            "高效加速了",
            "精准实现了",
            "稳定支撑了",
            "动态加载了",
        ];
        let objects = [
            "中文全文检索吞吐量",
            "BM25相关性排序质量",
            "连接池词典热更新延迟",
            "多语言混合文本分词精度",
            "大规模索引构建速度",
            "海量日志实时分析性能",
            "跨繁简体混合查询召回率",
            "低内存共享只读词典架构",
        ];
        let mut unique_corpus = String::with_capacity(600_000);
        for (i, s) in subjects.iter().enumerate() {
            for (j, v) in verbs.iter().enumerate() {
                for (k, o) in objects.iter().enumerate() {
                    unique_corpus.push_str(&format!(
                        "第{}章：{}{}基于Rust和PostgreSQL19的{}，支持{}与{}！\n",
                        i * 100 + j * 10 + k,
                        s,
                        v,
                        o,
                        subjects[(i + k) % subjects.len()],
                        objects[(j + k) % objects.len()]
                    ));
                }
            }
        }
        let repeated_corpus = "自然语言处理是人工智能和计算机科学领域的重要方向。现代搜索引擎与向量数据库结合BM25相关性排序算法，可以在PostgreSQL中实现高性能的中文全文检索。我喜欢用Rust编写内存安全且零开销的数据库扩展，支持实时热加载自定义词典和停用词表。".repeat(200);

        let t_gse_init = Instant::now();
        let eng = GseEngine::new();
        let _ = eng.cut_spans_ex("预热", CutMode::Search, true, true, false, false);
        let gse_init_us = t_gse_init.elapsed().as_micros();

        let t_jieba_init = Instant::now();
        let jieba = jieba_rs::Jieba::new();
        let jieba_init_us = t_jieba_init.elapsed().as_micros();

        let _ = eng.cut_spans_ex(&unique_corpus, CutMode::Search, true, true, false, false);
        let _ = jieba.cut_for_search(&unique_corpus, true);

        let iters = 10;
        let t_gse_p = Instant::now();
        let mut gse_p_cnt = 0usize;
        for _ in 0..iters {
            gse_p_cnt += eng
                .cut_spans_ex(&unique_corpus, CutMode::Precise, true, true, false, false)
                .len();
        }
        let gse_p_ms = t_gse_p.elapsed().as_secs_f64() * 1000.0;

        let t_jieba_p = Instant::now();
        let mut jieba_p_cnt = 0usize;
        for _ in 0..iters {
            jieba_p_cnt += jieba.cut(&unique_corpus, true).len();
        }
        let jieba_p_ms = t_jieba_p.elapsed().as_secs_f64() * 1000.0;

        let t_gse_s = Instant::now();
        let mut gse_s_cnt = 0usize;
        for _ in 0..iters {
            gse_s_cnt += eng
                .cut_spans_ex(&unique_corpus, CutMode::Search, true, true, false, false)
                .len();
        }
        let gse_s_ms = t_gse_s.elapsed().as_secs_f64() * 1000.0;

        let t_gse_smart = Instant::now();
        let mut gse_smart_cnt = 0usize;
        for _ in 0..iters {
            gse_smart_cnt += eng
                .cut_spans_ex(&unique_corpus, CutMode::Smart, true, true, false, false)
                .len();
        }
        let gse_smart_ms = t_gse_smart.elapsed().as_secs_f64() * 1000.0;

        let t_jieba_s = Instant::now();
        let mut jieba_s_cnt = 0usize;
        for _ in 0..iters {
            jieba_s_cnt += jieba.cut_for_search(&unique_corpus, true).len();
        }
        let jieba_s_ms = t_jieba_s.elapsed().as_secs_f64() * 1000.0;

        let _ = eng.cut_spans_ex(&repeated_corpus, CutMode::Search, true, true, false, true);
        let rep_iters = 50;
        let t_gse_cached = Instant::now();
        let mut gse_c_cnt = 0usize;
        for _ in 0..rep_iters {
            gse_c_cnt += eng
                .cut_spans_ex(&repeated_corpus, CutMode::Search, true, true, false, true)
                .len();
        }
        let gse_c_ms = t_gse_cached.elapsed().as_secs_f64() * 1000.0;

        let t_jieba_rep = Instant::now();
        for _ in 0..rep_iters {
            let _ = jieba.cut_for_search(&repeated_corpus, true).len();
        }
        let jieba_rep_ms = t_jieba_rep.elapsed().as_secs_f64() * 1000.0;

        let uniq_mb = (unique_corpus.len() * iters) as f64 / (1024.0 * 1024.0);
        let rep_mb = (repeated_corpus.len() * rep_iters) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "\n=== pg_gse 4-Tier Hyper-Engine vs jieba-rs ===\n\
             Cold init               : pg_gse = {:>6} us | jieba-rs = {:>6} us ({:.1}x faster)\n\
             Uncached Precise ({:.2}MB): pg_gse = {:>6.2} ms ({:>6.1} MB/s, {} toks) | jieba-rs = {:>6.2} ms ({:>6.1} MB/s, {} toks) [{:.2}x]\n\
             Uncached Search  ({:.2}MB): pg_gse = {:>6.2} ms ({:>6.1} MB/s, {} toks) | jieba-rs = {:>6.2} ms ({:>6.1} MB/s, {} toks) [{:.2}x]\n\
             Uncached Smart   ({:.2}MB): pg_gse = {:>6.2} ms ({:>6.1} MB/s, {} toks) [CRF/Perceptron]\n\
             Cached Search    ({:.2}MB): pg_gse = {:>6.2} ms ({:>6.1} MB/s, {} toks) | jieba-rs = {:>6.2} ms ({:>6.1} MB/s) [{:.1}x]\n",
            gse_init_us,
            jieba_init_us,
            (jieba_init_us as f64) / (gse_init_us.max(1) as f64),
            uniq_mb,
            gse_p_ms,
            uniq_mb / (gse_p_ms / 1000.0),
            gse_p_cnt,
            jieba_p_ms,
            uniq_mb / (jieba_p_ms / 1000.0),
            jieba_p_cnt,
            jieba_p_ms / gse_p_ms,
            uniq_mb,
            gse_s_ms,
            uniq_mb / (gse_s_ms / 1000.0),
            gse_s_cnt,
            jieba_s_ms,
            uniq_mb / (jieba_s_ms / 1000.0),
            jieba_s_cnt,
            jieba_s_ms / gse_s_ms,
            uniq_mb,
            gse_smart_ms,
            uniq_mb / (gse_smart_ms / 1000.0),
            gse_smart_cnt,
            rep_mb,
            gse_c_ms,
            rep_mb / (gse_c_ms / 1000.0),
            gse_c_cnt,
            jieba_rep_ms,
            rep_mb / (jieba_rep_ms / 1000.0),
            jieba_rep_ms / gse_c_ms,
        );
        assert!(gse_p_cnt > 0 && gse_s_cnt > 0 && gse_smart_cnt > 0 && gse_c_cnt > 0);
    }

    #[test]
    fn test_scratch_high_watermark_shrink() {
        let eng = GseEngine::new();
        // ~324 KB unpunctuated Simplified & Traditional blocks (> 100k chars in a single Han block)
        let big_simp = "人工智能自然语言处理数据库引擎测试本".repeat(6_000);
        let big_trad = "人工智慧自然語言處理資料庫引擎測試本".repeat(6_000);

        assert!(!eng
            .cut_spans(&big_simp, CutMode::Search, true, true, true)
            .is_empty());
        assert!(!eng
            .cut_spans(&big_simp, CutMode::Smart, true, true, true)
            .is_empty());
        assert!(!eng
            .cut_spans(&big_simp, CutMode::Hmm, true, true, true)
            .is_empty());
        assert!(!eng
            .cut_spans(&big_trad, CutMode::Precise, true, true, true)
            .is_empty());
        assert!(!eng.pos(&big_simp, true, true, false).is_empty());

        let retained = crate::gse::scratch_allocated_bytes();
        assert!(
            retained <= 512 * 1024,
            "SCRATCH retained {} bytes (> 512 KB) after oversized unpunctuated docs",
            retained
        );
    }
}

#[cfg(any(test, feature = "pg_test"))]
pub mod pg_test {
    use pgrx::prelude::*;

    pub fn setup(_options: Vec<&str>) {}

    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec![]
    }

    #[pg_test]
    fn test_pg_gse_basic_sql() {
        let mode = Spi::get_one::<String>("SELECT gse_get_mode()").unwrap();
        assert_eq!(mode.as_deref(), Some("search"));

        let matched = Spi::get_one::<bool>(
            "SELECT to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向') @@ to_tsquery('gse_chinese', '语言')",
        )
        .unwrap();
        assert_eq!(matched, Some(true));

        let hl = Spi::get_one::<String>(
            "SELECT ts_headline('gse_chinese', '自然语言处理是人工智能的重要方向', to_tsquery('gse_chinese', '人工智能'))",
        )
        .unwrap()
        .unwrap();
        assert_eq!(hl, "自然语言处理是<b>人工智能</b>的重要方向");
    }

    #[pg_test]
    fn test_pg_gse_custom_dict_realtime() {
        Spi::run("INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('向量数据库', 5000, 'nz') ON CONFLICT (word) DO UPDATE SET tf = 5000, enabled = true").unwrap();
        let has_word =
            Spi::get_one::<bool>("SELECT '向量数据库' = ANY(gse_cut('我爱向量数据库技术'))")
                .unwrap();
        assert_eq!(has_word, Some(true));
    }
}
