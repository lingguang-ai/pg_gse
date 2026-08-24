//! The PostgreSQL `TEXT SEARCH PARSER` FFI surface.
//!
//! Postgres drives a parser through four C-callable functions. Reference
//! implementations: `src/backend/tsearch/wparser_def.c` (prsd_*) and
//! zhparser / pg_jieba. The C contract is:
//!
//!   START    (buffer *char, len int4)  -> Pointer   // build + stash state
//!   GETTOKEN (state, &t, &tlen)        -> int32     // token type id, 0 = done
//!   END      (state)                   -> void      // free state
//!   LEXTYPES ()                        -> LexDescr* // NULL(lexid 0)-terminated
//!
//! We implement them with pgrx. `Internal` (pgrx's `internal` datum wrapper)
//! carries our state between calls and drops it in the current memory
//! context, which keeps this almost entirely safe Rust.
//!
//! NOTE: written to be *structurally correct* against the C contract. Verify
//! exact `pgrx-pg-sys` symbol names against your pinned version
//! (`tsearch/ts_public.h` defines `LexDescr { lexid, alias, descr }`).

use core::ffi::{c_char, c_int};
use pgrx::datum::Internal;
use pgrx::pg_sys;
use pgrx::prelude::*;

use crate::segmenter::{Segmenter, Token};
use crate::cut_mode;

/// The single token type id we emit. Postgres token ids are 1-based and must
/// line up with the LEXTYPES array returned by [`gse_lextypes`].
pub const WORD_TOKID: c_int = 1;

/// Per-parse state. `Internal` gives it back to us as `&mut GseParserState`.
pub struct GseParserState {
    /// Tokens produced up-front by the segmenter, in order.
    tokens: Vec<Token>,
    /// Index of the next token to emit.
    cursor: usize,
    /// Scratch buffer for the current token's bytes, reused each call.
    scratch: Vec<c_char>,
}

/// START: read the raw (ptr, len) args, segment, and stash state.
#[pg_extern(immutable, parallel_safe)]
fn gse_start(buf: Internal, len: i32) -> Internal {
    let text = unsafe {
        let ptr = buf.get::<u8>().expect("parser buffer");
        let bytes = core::slice::from_raw_parts(ptr, len as usize);
        // Server encoding is assumed UTF-8 (document/enforce in README).
        String::from_utf8_lossy(bytes).into_owned()
    };

    // Tokenize with the mode chosen by `gse_set_mode()` (default: precise).
    let tokens = crate::segmenter().cut(&text, cut_mode());
    Internal::new(GseParserState {
        tokens,
        cursor: 0,
        scratch: Vec::new(),
    })
}

/// GETTOKEN: write the next token into `*t`/`*tlen` and return its type id
/// (0 = done). The out-args arrive as `internal`; we treat them as the
/// `char**`/`int*` Postgres passes (`prsd_nexttoken` style). Postgres's
/// catalog validation requires the SQL return type to be `internal`;
/// semantically the value is the token type id (0 = done), read back with
/// `DatumGetInt32`.
#[pg_extern(immutable)]
fn gse_gettoken(mut state: Internal, mut t: Internal, mut tlen: Internal) -> Internal {
    let st = unsafe { state.get_mut::<GseParserState>() }.expect("parser state");
    if st.cursor >= st.tokens.len() {
        return Internal::from(Some(pg_sys::Datum::from(0)));
    }

    let tok = st.tokens[st.cursor].word.clone();
    st.cursor += 1;

    // Stage the token bytes in our own scratch buffer so the pointer we hand
    // Postgres stays valid for the duration of this call.
    st.scratch.clear();
    st.scratch.extend(tok.as_bytes().iter().map(|b| *b as c_char));

    unsafe {
        // `t` is `char **`, `tlen` is `int *`.
        let t_out = t.get_mut::<*mut c_char>().expect("t out-ptr");
        *t_out = st.scratch.as_mut_ptr();
        let tlen_out = tlen.get_mut::<c_int>().expect("tlen out-ptr");
        *tlen_out = tok.len() as c_int;
    }

    Internal::from(Some(pg_sys::Datum::from(WORD_TOKID)))
}

/// END: nothing to do — the `Internal` drops `GseParserState` (and its
/// `Vec`s) when the memory context is reset. Kept as a no-op because
/// `CREATE TEXT SEARCH PARSER` requires an END function.
#[pg_extern(immutable)]
fn gse_end(_state: Internal) {}

/// LEXTYPES: NULL(lexid 0)-terminated array describing our token types.
#[pg_extern(immutable, parallel_safe)]
fn gse_lextypes(_internal: Internal) -> Internal {
    // Two entries: our "word" type + a zeroed terminator.
    let descr = unsafe {
        pg_sys::palloc0(std::mem::size_of::<pg_sys::LexDescr>() * 2)
            as *mut pg_sys::LexDescr
    };

    unsafe {
        let alias = pg_sys::pstrdup(c"word".as_ptr());
        let desc = pg_sys::pstrdup(c"GSE-segmented word".as_ptr());
        (*descr.add(0)).lexid = WORD_TOKID;
        (*descr.add(0)).alias = alias;
        (*descr.add(0)).descr = desc;
        // entry 1 stays zeroed => lexid 0 terminator
    }

    Internal::from(Some(pg_sys::Datum::from(descr)))
}
