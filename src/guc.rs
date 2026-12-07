//! PostgreSQL GUC settings for `pg_gse`.
//!
//! Storing configuration as real PostgreSQL GUCs (`GucContext::Userset`) makes
//! `pg_gse` 100% connection-pool safe: `SET`, `SET LOCAL`, `RESET ALL`, and
//! `DISCARD ALL` work natively with PgBouncer, pgpool-II, and app pools.

use core::ffi::CStr;
use std::ffi::CString;

use pgrx::guc::{GucContext, GucFlags, GucRegistry, GucSetting, PostgresGucEnum};
use pgrx::pg_sys;

use crate::gse::CutMode;

/// Enum GUC backing `pg_gse.mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PostgresGucEnum)]
pub enum GseModeGuc {
    #[name = c"precise"]
    Precise,
    #[name = c"dag"]
    Dag,
    #[name = c"search"]
    Search,
    #[name = c"all"]
    All,
    #[name = c"hmm"]
    Hmm,
    #[name = c"smart"]
    Smart,
    #[name = c"crf"]
    Crf,
}

impl From<GseModeGuc> for CutMode {
    #[inline]
    fn from(m: GseModeGuc) -> Self {
        match m {
            GseModeGuc::Precise => CutMode::Precise,
            GseModeGuc::Dag => CutMode::DagNoHmm,
            GseModeGuc::Search => CutMode::Search,
            GseModeGuc::All => CutMode::All,
            GseModeGuc::Hmm => CutMode::Hmm,
            GseModeGuc::Smart | GseModeGuc::Crf => CutMode::Smart,
        }
    }
}

/// Default segmentation mode (`search` = `CutSearch`, best recall for BM25).
pub static GUC_MODE: GucSetting<GseModeGuc> = GucSetting::<GseModeGuc>::new(GseModeGuc::Search);

/// Enable HMM Viterbi fallback for out-of-vocabulary CJK words.
pub static GUC_HMM: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Filter out stop words in the text-search parser (marks them as `stopword` lextype).
pub static GUC_ENABLE_STOP_WORDS: GucSetting<bool> = GucSetting::<bool>::new(false);

/// Filter out punctuation & symbols in `gse_tokenize` (parser always emits `punct` unmapped).
pub static GUC_FILTER_PUNCT: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Lowercase ASCII tokens during text-search parsing for case-insensitive search.
pub static GUC_LOWERCASE: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Normalize fullwidth ASCII/digits/spaces (NFKC) before segmentation.
pub static GUC_NORMALIZE_WIDTH: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Keep mixed CJK + ASCII/numeric dictionary terms intact (`go-ego/gse` `AlphaNum`).
pub static GUC_ALPHA_NUM: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Optional comma-separated list of POS tags to exclude in the text-search parser
/// (e.g. `'x,uj,y'`). Empty string disables POS filtering (zero overhead).
pub static GUC_POS_FILTER: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c""));

/// Automatically hot-reload `pg_gse_custom_word` and `pg_gse_stop_word` across
/// all backends in real time without reconnecting the connection pool.
pub static GUC_AUTO_SYNC: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Convert Traditional Chinese characters to Simplified Chinese before emitting
/// tokens in the text-search parser (enables cross-script Simplified <-> Traditional BM25 search).
pub static GUC_T2S: GucSetting<bool> = GucSetting::<bool>::new(false);

/// Enable the 4,096-slot L2 direct-mapped hot clause cache for repeated phrases.
pub static GUC_CLAUSE_CACHE: GucSetting<bool> = GucSetting::<bool>::new(true);

/// Register all `pg_gse.*` GUCs during `_PG_init()`.
pub fn register_gucs() {
    GucRegistry::define_enum_guc(
        c"pg_gse.mode",
        c"Default GSE segmentation mode (precise, dag, search, all, hmm, smart, crf).",
        c"Controls the default mode used by the gse text-search parser and gse_tokenize(text).",
        &GUC_MODE,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.hmm",
        c"Enable HMM Viterbi fallback for out-of-vocabulary Chinese words.",
        c"When true, unrecognized consecutive single characters are segmented using the BMES HMM model.",
        &GUC_HMM,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.enable_stop_words",
        c"Filter out built-in and custom stop words in the text-search parser.",
        c"When true, stop words are classified as unmapped 'stopword' lexemes so tsvector/BM25 skip them while ts_headline preserves them.",
        &GUC_ENABLE_STOP_WORDS,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.filter_punct",
        c"Filter punctuation and whitespace tokens in text-search parsing.",
        c"When true, punctuation tokens are emitted as unmapped 'punct' lexemes so tsvector/BM25 ignore them while ts_headline preserves them.",
        &GUC_FILTER_PUNCT,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.lowercase",
        c"Lowercase ASCII tokens before dictionary lookup and emission.",
        c"Improves search recall for mixed Chinese/English text.",
        &GUC_LOWERCASE,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.normalize_width",
        c"Normalize fullwidth ASCII/digits/spaces (NFKC) before segmentation.",
        c"Maps fullwidth forms like 'ＡＢＣ１２３' to 'ABC123' for consistent search indexing.",
        &GUC_NORMALIZE_WIDTH,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.alpha_num",
        c"Enable AlphaNum mixed CJK+ASCII compound segmentation (e.g. '4S店', 'A股', 'C++').",
        c"Mirrors go-ego/gse Segmenter.AlphaNum.",
        &GUC_ALPHA_NUM,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"pg_gse.pos_filter",
        c"Comma-separated list of POS tags to exclude in the text-search parser (e.g. 'x,uj,y').",
        c"Empty string disables POS filtering for maximum throughput.",
        &GUC_POS_FILTER,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.auto_sync",
        c"Enable real-time cross-backend custom dictionary and stop-word hot-reload.",
        c"Automatically reloads pg_gse_custom_word and pg_gse_stop_word on any backend without reconnecting.",
        &GUC_AUTO_SYNC,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.t2s",
        c"Convert Traditional Chinese to Simplified Chinese during text-search parsing.",
        c"When enabled, Traditional Chinese documents are indexed as Simplified lexemes so Simplified and Traditional queries match seamlessly.",
        &GUC_T2S,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"pg_gse.clause_cache",
        c"Enable L2 direct-mapped hot clause cache for repeated CJK clauses.",
        c"Accelerates repeated clauses/phrases across large indexing and search workloads.",
        &GUC_CLAUSE_CACHE,
        GucContext::Userset,
        GucFlags::default(),
    );
}

#[inline]
pub fn current_mode() -> CutMode {
    GUC_MODE.get().into()
}

#[inline]
pub fn current_hmm() -> bool {
    GUC_HMM.get()
}

#[inline]
pub fn current_enable_stop_words() -> bool {
    GUC_ENABLE_STOP_WORDS.get()
}

#[inline]
pub fn current_filter_punct() -> bool {
    GUC_FILTER_PUNCT.get()
}

#[inline]
pub fn current_lowercase() -> bool {
    GUC_LOWERCASE.get()
}

#[inline]
pub fn current_normalize_width() -> bool {
    GUC_NORMALIZE_WIDTH.get()
}

#[inline]
pub fn current_alpha_num() -> bool {
    GUC_ALPHA_NUM.get()
}

#[inline]
pub fn current_auto_sync() -> bool {
    GUC_AUTO_SYNC.get()
}

#[inline]
pub fn current_t2s() -> bool {
    GUC_T2S.get()
}

#[inline]
pub fn current_clause_cache() -> bool {
    GUC_CLAUSE_CACHE.get()
}

/// Return the parsed list of excluded POS tags from `pg_gse.pos_filter`, if non-empty.
pub fn current_pos_filter() -> Vec<String> {
    match GUC_POS_FILTER.get() {
        Some(cstr) => {
            let s = cstr.to_string_lossy();
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Vec::new()
            } else {
                trimmed
                    .split(',')
                    .map(|p| p.trim().to_ascii_lowercase())
                    .filter(|p| !p.is_empty())
                    .collect()
            }
        }
        None => Vec::new(),
    }
}

/// Set `pg_gse.mode` via PostgreSQL's `SetConfigOption` (backing `gse_set_mode()`),
/// so it obeys session/transaction scoping, `RESET ALL`, and `DISCARD ALL`.
pub fn set_mode_guc(mode: CutMode) {
    let val: &'static CStr = match mode {
        CutMode::Precise => c"precise",
        CutMode::DagNoHmm => c"dag",
        CutMode::Search => c"search",
        CutMode::All => c"all",
        CutMode::Hmm => c"hmm",
        CutMode::Smart => c"smart",
    };
    unsafe {
        pg_sys::SetConfigOption(
            c"pg_gse.mode".as_ptr(),
            val.as_ptr(),
            pg_sys::GucContext::PGC_USERSET,
            pg_sys::GucSource::PGC_S_SESSION,
        );
    }
}
