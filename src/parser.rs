//! PostgreSQL `TEXT SEARCH PARSER` FFI surface (zero-copy token emission,
//! multi-lextype classification, and deduplicated `CutSearch` headline handler).
//!
//! LexTypes emitted:
//!   1 (`word`)        — Primary CJK / dictionary / compound words (mapped to `simple`)
//!   2 (`subword`)     — Search-mode 2/3-gram subwords (mapped to `simple`, deduplicated in `gse_headline`)
//!   3 (`asciiword`)   — ASCII / Latin words (mapped to `simple`)
//!   4 (`numword`)     — Numeric / decimal / version tokens (mapped to `simple`)
//!   5 (`punct`)       — Punctuation & symbols (unmapped -> skipped in tsvector, preserved in ts_headline)
//!   6 (`blank`)       — Whitespace runs (unmapped -> skipped in tsvector, preserved in ts_headline)
//!   7 (`stopword`)    — Stop words when `pg_gse.enable_stop_words = on` (unmapped -> skipped in tsvector, preserved in ts_headline)
//!   8 (`posfiltered`) — Tokens excluded by `pg_gse.pos_filter` (unmapped -> skipped in tsvector, preserved in ts_headline)

use core::ffi::{c_char, c_int};

use pgrx::datum::Internal;
use pgrx::pg_sys;
use pgrx::prelude::*;
use rustc_hash::FxHashSet;

use crate::dict_sync;
use crate::gse::text::normalize_text;
use crate::gse::{CutMode, TokenKind, POS_MODEL};
use crate::guc;

pub const WORD_TOKID: c_int = 1;
pub const SUBWORD_TOKID: c_int = 2;
pub const ASCIIWORD_TOKID: c_int = 3;
pub const NUMWORD_TOKID: c_int = 4;
pub const PUNCT_TOKID: c_int = 5;
pub const BLANK_TOKID: c_int = 6;
pub const STOPWORD_TOKID: c_int = 7;
pub const POSFILTERED_TOKID: c_int = 8;

/// Per-parse state held inside PostgreSQL's parser memory context.
/// Zero per-token heap allocations: `tokens` stores compact `(start, end, tokid)`
/// byte spans pointing directly into `text`.
pub struct GseParserState {
    text: String,
    tokens: Vec<(u32, u32, c_int)>,
    cursor: usize,
}

#[inline]
fn needs_width_normalization(s: &str) -> bool {
    if s.is_ascii() {
        return false;
    }
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3000}'
                | '\u{FF10}'..='\u{FF19}'
                | '\u{FF21}'..='\u{FF3A}'
                | '\u{FF41}'..='\u{FF5A}'
                | '\u{FF61}'..='\u{FF9F}'
                | '\u{2460}'..='\u{24FF}'
        )
    })
}

fn start_with_mode(buf: Internal, len: i32, fixed_mode: Option<CutMode>) -> Internal {
    let raw_text = unsafe {
        let ptr = buf.get::<u8>().expect("parser buffer");
        let n = len.max(0) as usize;
        let bytes = core::slice::from_raw_parts(ptr, n);
        String::from_utf8_lossy(bytes).into_owned()
    };

    let norm_width = guc::current_normalize_width();
    let text = if norm_width && needs_width_normalization(&raw_text) {
        normalize_text(&raw_text, true, false)
    } else {
        raw_text
    };

    let mode = fixed_mode.unwrap_or_else(guc::current_mode);
    let use_hmm = guc::current_hmm();
    let alpha_num = guc::current_alpha_num();
    let filter_stop = guc::current_enable_stop_words();
    let filter_punct = guc::current_filter_punct();
    let pos_filter_list = guc::current_pos_filter();
    let has_pos_filter = !pos_filter_list.is_empty();

    let tokens: Vec<(u32, u32, c_int)> = dict_sync::with_fresh_engine(|eng| {
        let spans = eng.cut_spans(&text, mode, use_hmm, alpha_num, true);
        let stop = eng.stop_view();
        let dict = eng.dict_view();
        let pos_set: FxHashSet<&str> = if has_pos_filter {
            pos_filter_list.iter().map(|s| s.as_str()).collect()
        } else {
            FxHashSet::default()
        };

        let mut out = Vec::with_capacity(spans.len());
        for sp in spans {
            let tok = sp.as_str(&text);
            let tokid = match sp.kind {
                TokenKind::Blank => BLANK_TOKID,
                TokenKind::Punct => {
                    if filter_punct {
                        PUNCT_TOKID
                    } else {
                        WORD_TOKID
                    }
                }
                TokenKind::Subword => {
                    if filter_stop && stop.is_stop(tok) {
                        STOPWORD_TOKID
                    } else if has_pos_filter {
                        let tag = POS_MODEL.classify_token(&dict, tok);
                        if pos_set.contains(tag) {
                            POSFILTERED_TOKID
                        } else {
                            SUBWORD_TOKID
                        }
                    } else {
                        SUBWORD_TOKID
                    }
                }
                TokenKind::AsciiWord => {
                    if filter_stop && stop.is_stop(tok) {
                        STOPWORD_TOKID
                    } else if has_pos_filter && pos_set.contains("eng") {
                        POSFILTERED_TOKID
                    } else {
                        ASCIIWORD_TOKID
                    }
                }
                TokenKind::NumWord => {
                    if filter_stop && stop.is_stop(tok) {
                        STOPWORD_TOKID
                    } else if has_pos_filter && pos_set.contains("m") {
                        POSFILTERED_TOKID
                    } else {
                        NUMWORD_TOKID
                    }
                }
                TokenKind::Word => {
                    if filter_stop && stop.is_stop(tok) {
                        STOPWORD_TOKID
                    } else if has_pos_filter {
                        let tag = POS_MODEL.classify_token(&dict, tok);
                        if pos_set.contains(tag) {
                            POSFILTERED_TOKID
                        } else {
                            WORD_TOKID
                        }
                    } else {
                        WORD_TOKID
                    }
                }
            };
            out.push((sp.start, sp.end, tokid));
        }
        out
    });

    Internal::new(GseParserState {
        text,
        tokens,
        cursor: 0,
    })
}

/// START for default `gse` parser (respects `pg_gse.mode` GUC, default `search`).
#[pg_extern(immutable, parallel_safe)]
fn gse_start(buf: Internal, len: i32) -> Internal {
    start_with_mode(buf, len, None)
}

/// START for fixed-mode `gse_precise` parser (always `CutMode::Precise`).
#[pg_extern(immutable, parallel_safe)]
fn gse_start_precise(buf: Internal, len: i32) -> Internal {
    start_with_mode(buf, len, Some(CutMode::Precise))
}

/// START for fixed-mode `gse_search` parser (always `CutMode::Search`).
#[pg_extern(immutable, parallel_safe)]
fn gse_start_search(buf: Internal, len: i32) -> Internal {
    start_with_mode(buf, len, Some(CutMode::Search))
}

/// START for fixed-mode `gse_all` parser (always `CutMode::All`).
#[pg_extern(immutable, parallel_safe)]
fn gse_start_all(buf: Internal, len: i32) -> Internal {
    start_with_mode(buf, len, Some(CutMode::All))
}

/// GETTOKEN: zero-copy pointer handoff into `GseParserState::text`.
#[pg_extern(immutable, parallel_safe)]
fn gse_gettoken(mut state: Internal, mut t: Internal, mut tlen: Internal) -> Internal {
    let st = unsafe { state.get_mut::<GseParserState>() }.expect("parser state");
    if st.cursor >= st.tokens.len() {
        return Internal::from(Some(pg_sys::Datum::from(0)));
    }

    let (start, end, tokid) = st.tokens[st.cursor];
    st.cursor += 1;

    unsafe {
        let ptr = st.text.as_ptr().add(start as usize) as *mut c_char;
        let t_out = t.get_mut::<*mut c_char>().expect("t out-ptr");
        *t_out = ptr;
        let tlen_out = tlen.get_mut::<c_int>().expect("tlen out-ptr");
        *tlen_out = (end - start) as c_int;
    }

    Internal::from(Some(pg_sys::Datum::from(tokid)))
}

/// END: no-op — `Internal` drops `GseParserState` when Postgres resets the
/// parser memory context.
#[pg_extern(immutable, parallel_safe)]
fn gse_end(_state: Internal) {}

/// LEXTYPES: NULL(lexid 0)-terminated array of token categories.
#[pg_extern(immutable, parallel_safe)]
fn gse_lextypes(_internal: Internal) -> Internal {
    const TYPES: &[(c_int, &core::ffi::CStr, &core::ffi::CStr)] = &[
        (WORD_TOKID, c"word", c"GSE CJK or dictionary word"),
        (SUBWORD_TOKID, c"subword", c"GSE CutSearch 2/3-gram subword"),
        (ASCIIWORD_TOKID, c"asciiword", c"ASCII/Latin word"),
        (NUMWORD_TOKID, c"numword", c"Numeric or version token"),
        (PUNCT_TOKID, c"punct", c"Punctuation or symbol"),
        (BLANK_TOKID, c"blank", c"Whitespace"),
        (STOPWORD_TOKID, c"stopword", c"Filtered stop word"),
        (POSFILTERED_TOKID, c"posfiltered", c"POS-filtered token"),
    ];

    let descr = unsafe {
        pg_sys::palloc0(std::mem::size_of::<pg_sys::LexDescr>() * (TYPES.len() + 1))
            as *mut pg_sys::LexDescr
    };

    unsafe {
        for (i, &(id, alias, desc)) in TYPES.iter().enumerate() {
            let slot = descr.add(i);
            (*slot).lexid = id;
            (*slot).alias = pg_sys::pstrdup(alias.as_ptr());
            (*slot).descr = pg_sys::pstrdup(desc.as_ptr());
        }
    }

    Internal::from(Some(pg_sys::Datum::from(descr)))
}

/// HEADLINE: deduplicates overlapping `CutSearch` subwords (`SUBWORD_TOKID`)
/// while propagating any query operand match to the parent `WORD_TOKID`, then
/// delegates to PostgreSQL's `prsd_headline`.
///
/// This guarantees clean `ts_headline()` output with zero duplicated text even
/// when indexing/highlighting in `search` mode!
#[pg_extern(
    immutable,
    parallel_safe,
    sql = r#"
CREATE FUNCTION "gse_headline"(
    "prs" internal,
    "opts" internal,
    "query" tsquery
) RETURNS internal
IMMUTABLE STRICT PARALLEL SAFE
LANGUAGE c
AS 'MODULE_PATHNAME', 'gse_headline_wrapper';
"#
)]
fn gse_headline(mut prs: Internal, opts: Internal, query: Internal) -> Internal {
    unsafe {
        let hpt = prs
            .get_mut::<pg_sys::HeadlineParsedText>()
            .expect("HeadlineParsedText");
        let n = hpt.curwords as usize;
        if n > 0 && !hpt.words.is_null() {
            let words = std::slice::from_raw_parts_mut(hpt.words, n);
            let mut write_idx = 0usize;
            let mut pending_subword_item: *mut pg_sys::QueryOperand = std::ptr::null_mut();

            for read_idx in 0..n {
                let mut entry = words[read_idx];
                if entry.type_() == SUBWORD_TOKID as u32 {
                    // Remember if any overlapping subword matched the query so we
                    // can highlight the enclosing parent word cleanly!
                    if !entry.item.is_null() && pending_subword_item.is_null() {
                        pending_subword_item = entry.item;
                    }
                    continue;
                }
                if !pending_subword_item.is_null() && entry.type_() == WORD_TOKID as u32 {
                    if entry.item.is_null() {
                        entry.item = pending_subword_item;
                    }
                    pending_subword_item = std::ptr::null_mut();
                } else if entry.type_() != WORD_TOKID as u32 {
                    pending_subword_item = std::ptr::null_mut();
                }
                // Translate pg_gse lextype IDs into PostgreSQL `wparser_def.c`
                // IDs expected by `prsd_headline`: 12 = BLANK (spaces & punct,
                // preserved inside fragments), 2 = WORD (text tokens).
                if entry.type_() == BLANK_TOKID as u32 || entry.type_() == PUNCT_TOKID as u32 {
                    entry.set_type(12);
                } else {
                    entry.set_type(2);
                }
                words[write_idx] = entry;
                write_idx += 1;
            }
            hpt.curwords = write_idx as i32;
        }

        extern "C-unwind" {
            #[link_name = "prsd_headline"]
            fn pg_prsd_headline(fcinfo: pg_sys::FunctionCallInfo) -> pg_sys::Datum;
        }

        let res = pg_sys::DirectFunctionCall3Coll(
            Some(pg_prsd_headline),
            pg_sys::InvalidOid,
            prs.into_datum().unwrap(),
            opts.into_datum().unwrap(),
            query.into_datum().unwrap(),
        );
        Internal::from(Some(res))
    }
}
