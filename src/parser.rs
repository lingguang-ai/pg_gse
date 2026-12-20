//! PostgreSQL `TEXT SEARCH PARSER` FFI surface (zero-copy input borrowing,
//! pooled token buffer reuse, multi-lextype classification, and deduplicated
//! `CutSearch` headline handler).

use core::ffi::{c_char, c_int};
use std::cell::RefCell;

use pgrx::datum::Internal;
use pgrx::pg_sys;
use pgrx::prelude::*;
use rustc_hash::FxHashSet;

use crate::dict_sync;
use crate::gse::text::normalize_text;
use crate::gse::{CutMode, GseEngine, TokenKind, TokenSpan, POS_MODEL, T2S_TABLE};
use crate::guc;

pub const WORD_TOKID: c_int = 1;
pub const SUBWORD_TOKID: c_int = 2;
pub const ASCIIWORD_TOKID: c_int = 3;
pub const NUMWORD_TOKID: c_int = 4;
pub const PUNCT_TOKID: c_int = 5;
pub const BLANK_TOKID: c_int = 6;
pub const STOPWORD_TOKID: c_int = 7;
pub const POSFILTERED_TOKID: c_int = 8;

/// Zero-copy input storage: borrows PostgreSQL's `buf` directly whenever the
/// input is valid UTF-8 and requires no width or T2S rewriting!
enum ParserInput {
    Borrowed { ptr: *const u8, len: usize },
    Owned(String),
    Empty,
}

impl ParserInput {
    #[inline(always)]
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Borrowed { ptr, .. } => *ptr,
            Self::Owned(s) => s.as_ptr(),
            Self::Empty => core::ptr::null(),
        }
    }

    #[inline(always)]
    fn as_str(&self) -> &str {
        match self {
            Self::Borrowed { ptr, len } => unsafe {
                std::str::from_utf8_unchecked(core::slice::from_raw_parts(*ptr, *len))
            },
            Self::Owned(s) => s.as_str(),
            Self::Empty => "",
        }
    }
}

/// Per-parse state held inside PostgreSQL's parser memory context.
/// Zero per-token heap allocations AND zero document copy on the fast path!
pub struct GseParserState {
    input: ParserInput,
    tokens: Vec<(u32, u32, c_int)>,
    cursor: usize,
}

const MAX_POOL_CAP: usize = 65_536;
const SPAN_POOL_SHRINK_TARGET: usize = 1_024;

thread_local! {
    /// Reusable backend-local pools so steady-state `to_tsvector()` / BM25
    /// indexing performs ZERO heap allocations per document!
    static SPAN_POOL: RefCell<Vec<TokenSpan>> = RefCell::new(Vec::with_capacity(256));
    static TOK_POOL: RefCell<Vec<(u32, u32, c_int)>> = RefCell::new(Vec::with_capacity(256));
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
    let n = len.max(0) as usize;
    let ptr = unsafe { buf.get::<u8>().expect("parser buffer") };
    let bytes = unsafe { core::slice::from_raw_parts(ptr, n) };

    let norm_width = guc::current_normalize_width();
    let do_t2s = guc::current_t2s();

    // Fast path: valid UTF-8 with no width/T2S rewriting -> ZERO COPY!
    let input = match core::str::from_utf8(bytes) {
        Ok(s) => {
            let need_w = norm_width && needs_width_normalization(s);
            let need_t = do_t2s && T2S_TABLE.has_traditional(s);
            if !need_w && !need_t {
                ParserInput::Borrowed { ptr, len: n }
            } else {
                let mut owned = if need_w {
                    normalize_text(s, true, false)
                } else {
                    s.to_string()
                };
                if need_t {
                    owned = T2S_TABLE.convert(&owned);
                }
                ParserInput::Owned(owned)
            }
        }
        Err(_) => {
            let mut owned = String::from_utf8_lossy(bytes).into_owned();
            if norm_width && needs_width_normalization(&owned) {
                owned = normalize_text(&owned, true, false);
            }
            if do_t2s && T2S_TABLE.has_traditional(&owned) {
                owned = T2S_TABLE.convert(&owned);
            }
            ParserInput::Owned(owned)
        }
    };

    let mode = fixed_mode.unwrap_or_else(guc::current_mode);
    let use_hmm = guc::current_hmm();
    let alpha_num = guc::current_alpha_num();
    let use_cache = guc::current_clause_cache();
    let filter_stop = guc::current_enable_stop_words();
    let filter_punct = guc::current_filter_punct();
    let pos_filter_list = guc::current_pos_filter();

    let text = input.as_str();
    let mut out = TOK_POOL.with(|cell| {
        let mut v = cell.borrow_mut();
        if v.capacity() > 0 {
            let mut taken = std::mem::take(&mut *v);
            taken.clear();
            taken
        } else {
            Vec::with_capacity((text.len() / 4).max(16))
        }
    });

    dict_sync::with_fresh_engine(|eng| {
        tokenize_into_pool(
            eng,
            text,
            mode,
            use_hmm,
            alpha_num,
            use_cache,
            filter_stop,
            filter_punct,
            &pos_filter_list,
            &mut out,
        );
    });

    Internal::new(GseParserState {
        input,
        tokens: out,
        cursor: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn tokenize_into_pool(
    eng: &GseEngine,
    text: &str,
    mode: CutMode,
    use_hmm: bool,
    alpha_num: bool,
    use_cache: bool,
    filter_stop: bool,
    filter_punct: bool,
    pos_filter_list: &[String],
    out: &mut Vec<(u32, u32, c_int)>,
) {
    let has_pos_filter = !pos_filter_list.is_empty();
    SPAN_POOL.with(|scell| {
        struct SpanPoolGuard<'a>(&'a mut Vec<TokenSpan>);
        impl Drop for SpanPoolGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                if self.0.capacity() > MAX_POOL_CAP {
                    self.0.clear();
                    self.0.shrink_to(SPAN_POOL_SHRINK_TARGET);
                }
            }
        }

        let mut spans_ref = scell.borrow_mut();
        let guard = SpanPoolGuard(&mut spans_ref);
        let spans = &mut *guard.0;
        eng.cut_spans_into(text, mode, use_hmm, alpha_num, true, use_cache, spans);

        // Ultra-fast path when stop-word and POS filters are off (default for BM25).
        if !filter_stop && !has_pos_filter {
            out.reserve(spans.len());
            for sp in spans.iter() {
                let tokid = match sp.kind {
                    TokenKind::Word => WORD_TOKID,
                    TokenKind::Subword => SUBWORD_TOKID,
                    TokenKind::AsciiWord => ASCIIWORD_TOKID,
                    TokenKind::NumWord => NUMWORD_TOKID,
                    TokenKind::Punct => {
                        if filter_punct {
                            PUNCT_TOKID
                        } else {
                            WORD_TOKID
                        }
                    }
                    TokenKind::Blank => BLANK_TOKID,
                };
                out.push((sp.start, sp.end, tokid));
            }
            return;
        }

        let stop = eng.stop_view();
        let dict = eng.dict_view();
        let pos_set: FxHashSet<&str> = if has_pos_filter {
            pos_filter_list.iter().map(|s| s.as_str()).collect()
        } else {
            FxHashSet::default()
        };

        out.reserve(spans.len());
        for sp in spans.iter() {
            let tok = sp.as_str(text);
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
    });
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

/// START for fixed-mode `gse_smart` parser (always `CutMode::Smart`, Linear Structured Perceptron + quotes).
#[pg_extern(immutable, parallel_safe)]
fn gse_start_smart(buf: Internal, len: i32) -> Internal {
    start_with_mode(buf, len, Some(CutMode::Smart))
}

/// GETTOKEN: zero-copy pointer handoff directly into `ParserInput`.
#[pg_extern(immutable, parallel_safe)]
fn gse_gettoken(mut state: Internal, mut t: Internal, mut tlen: Internal) -> Internal {
    let st = unsafe { state.get_mut::<GseParserState>() }.expect("parser state");
    if st.cursor >= st.tokens.len() {
        return Internal::from(Some(pg_sys::Datum::from(0)));
    }

    let (start, end, tokid) = unsafe { *st.tokens.get_unchecked(st.cursor) };
    st.cursor += 1;

    unsafe {
        let ptr = st.input.as_ptr().add(start as usize) as *mut c_char;
        let t_out = t.get_mut::<*mut c_char>().expect("t out-ptr");
        *t_out = ptr;
        let tlen_out = tlen.get_mut::<c_int>().expect("tlen out-ptr");
        *tlen_out = (end - start) as c_int;
    }

    Internal::from(Some(pg_sys::Datum::from(tokid)))
}

impl GseParserState {
    #[inline]
    fn release_into_pool(&mut self) {
        // Release any owned normalized/T2S String immediately in gse_end rather
        // than waiting for PostgreSQL MemoryContext reset (reduces peak memory
        // during multi-call expressions and before make_tsvector allocation).
        self.input = ParserInput::Empty;
        self.cursor = 0;

        let mut toks = std::mem::take(&mut self.tokens);
        if toks.capacity() <= MAX_POOL_CAP {
            toks.clear();
            TOK_POOL.with(|cell| {
                let mut pool = cell.borrow_mut();
                if toks.capacity() > pool.capacity() {
                    *pool = toks;
                }
            });
        }
    }
}

/// END: return the token `Vec` capacity to the backend-local pool (up to 64k
/// capacity to avoid retaining giant outlier allocations) for zero-alloc reuse.
#[pg_extern(immutable, parallel_safe)]
fn gse_end(mut state: Internal) {
    if let Some(st) = unsafe { state.get_mut::<GseParserState>() } {
        st.release_into_pool();
    }
}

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

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_span_pool_high_watermark_both_paths() {
        let eng = GseEngine::new();
        // ~400 KB punctuated text producing > 80,000 CutSearch spans (> 65_536 cap)
        let big = "人工智能自然语言处理数据库引擎测试。".repeat(7_500);

        // 1) Default fast path (!filter_stop && !has_pos_filter) — previously hit early `return;`!
        let mut out_fast = Vec::new();
        tokenize_into_pool(
            &eng,
            &big,
            CutMode::Search,
            true,
            true,
            true,
            false,
            true,
            &[],
            &mut out_fast,
        );
        assert!(out_fast.len() > 65_536);
        let cap_after_fast = SPAN_POOL.with(|cell| cell.borrow().capacity());
        assert!(
            cap_after_fast <= 1_024,
            "SPAN_POOL retained capacity {} (> 1024) on default fast path",
            cap_after_fast
        );

        // 2) Filtered path (filter_stop = true)
        let mut out_filt = Vec::new();
        tokenize_into_pool(
            &eng,
            &big,
            CutMode::Search,
            true,
            true,
            true,
            true,
            true,
            &[],
            &mut out_filt,
        );
        assert!(out_filt.len() > 65_536);
        let cap_after_filt = SPAN_POOL.with(|cell| cell.borrow().capacity());
        assert!(
            cap_after_filt <= 1_024,
            "SPAN_POOL retained capacity {} (> 1024) on filtered path",
            cap_after_filt
        );
    }

    #[test]
    fn test_gse_end_releases_owned_input_and_caps_tok_pool() {
        let mut st = GseParserState {
            input: ParserInput::Owned("A".repeat(128 * 1024)),
            tokens: Vec::with_capacity(100_000),
            cursor: 42,
        };
        st.release_into_pool();

        assert!(
            st.input.as_str().is_empty(),
            "gse_end must release ParserInput::Owned(String) immediately"
        );
        assert!(st.tokens.is_empty());
        let tok_pool_cap = TOK_POOL.with(|cell| cell.borrow().capacity());
        assert!(
            tok_pool_cap <= 65_536,
            "TOK_POOL must not retain oversized capacity {}",
            tok_pool_cap
        );
    }
}
