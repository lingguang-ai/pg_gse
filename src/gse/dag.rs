//! Core GSE segmentation algorithms: zero-regex block scanning, reusable
//! flat Sparse DAG, dynamic programming shortest-path routing, HMM OOV
//! fallback, `Cut`, `CutSearch`, `CutAll`, `CutHMM`, `Pos`, and `SuggestFreq`.

use crate::gse::dat::DictView;
use crate::gse::hmm::{is_hmm_han, HmmModel, HmmScratch};
use crate::gse::pos::{classify_non_dict_pos, PosModel, PosScratch};
use crate::gse::text::{is_all_punct, is_all_whitespace, is_cjk_or_kana, is_han};

/// Segmentation mode mirroring `go-ego/gse`'s full cut family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutMode {
    /// DAG + DP + HMM (`go-ego/gse` `Cut(text, true)`).
    Precise,
    /// DAG + DP without HMM (`go-ego/gse` `Cut(text, false)`).
    DagNoHmm,
    /// Precise cut + frequency-filtered 2/3-gram subwords (`go-ego/gse` `CutSearch`).
    Search,
    /// All dictionary matches in DAG (`go-ego/gse` `CutAll`).
    All,
    /// Pure HMM Viterbi segmentation (`go-ego/gse` `HMMCut`).
    Hmm,
}

impl CutMode {
    /// Parse a mode name (case-insensitive, common aliases accepted).
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "precise" | "cut" | "accurate" | "default" => Self::Precise,
            "dag" | "dag_no_hmm" | "nohmm" | "no_hmm" => Self::DagNoHmm,
            "search" | "searching" | "cutsearch" | "cut_search" => Self::Search,
            "all" | "full" | "cutall" | "cut_all" => Self::All,
            "hmm" | "cuthmm" | "cut_hmm" | "hmmcut" => Self::Hmm,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Precise => "precise",
            Self::DagNoHmm => "dag",
            Self::Search => "search",
            Self::All => "all",
            Self::Hmm => "hmm",
        }
    }
}

/// Semantic category of an emitted token span.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    /// Primary CJK / dictionary / mixed word.
    Word = 1,
    /// Search-mode 2/3-gram subword emitted by `CutSearch`.
    Subword = 2,
    /// Pure ASCII / Latin word (e.g. `Rust`, `PostgreSQL`, `C++`).
    AsciiWord = 3,
    /// Numeric / decimal / version / percentage token (e.g. `2026`, `3.14`, `100%`).
    NumWord = 4,
    /// Punctuation or symbol (e.g. `，`, `。`, `!`).
    Punct = 5,
    /// Whitespace run (` `, `\t`, `\n`).
    Blank = 6,
}

/// Compact zero-copy span into the segmented input string (12 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSpan {
    pub start: u32,
    pub end: u32,
    pub kind: TokenKind,
}

impl TokenSpan {
    #[inline]
    pub fn as_str<'a>(&self, text: &'a str) -> &'a str {
        &text[self.start as usize..self.end as usize]
    }
}

/// Token with POS tag and exact byte offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PosSpan {
    pub start: u32,
    pub end: u32,
    pub pos: String,
    pub kind: TokenKind,
}

/// Reusable scratch buffers held in thread-local storage for near-zero
/// allocation steady-state tokenization.
#[derive(Default)]
pub struct SegmenterScratch {
    char_offsets: Vec<usize>,
    route_prob: Vec<f32>,
    route_next: Vec<u32>,
    pub hmm: HmmScratch,
    pub pos: PosScratch,
    temp_spans: Vec<TokenSpan>,
}

/// Classify a non-empty token slice into `Word` / `AsciiWord` / `NumWord` / `Punct` / `Blank`.
#[inline]
pub fn classify_span_kind(s: &str) -> TokenKind {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return TokenKind::Blank;
    }
    // Fast ASCII path.
    if s.is_ascii() {
        let mut all_ws = true;
        let mut has_alpha = false;
        let mut has_digit = false;
        let mut has_alnum = false;
        for &b in bytes {
            if !b.is_ascii_whitespace() {
                all_ws = false;
            }
            if b.is_ascii_alphabetic() {
                has_alpha = true;
                has_alnum = true;
            } else if b.is_ascii_digit() {
                has_digit = true;
                has_alnum = true;
            }
        }
        if all_ws {
            return TokenKind::Blank;
        }
        if !has_alnum {
            return TokenKind::Punct;
        }
        if has_digit && !has_alpha {
            return TokenKind::NumWord;
        }
        return TokenKind::AsciiWord;
    }
    if is_all_whitespace(s) {
        return TokenKind::Blank;
    }
    if is_all_punct(s) {
        return TokenKind::Punct;
    }
    TokenKind::Word
}

/// Check if byte at `i` is a valid interior connector inside an ASCII/alnum compound
/// (e.g. `C++`, `C#`, `AT&T`, `Node.js`, `3.14`, `100%`, `pg_gse`, `gpt-4o`).
/// Avoids swallowing trailing sentence periods like `"world."`.
#[inline]
fn is_alnum_connector(bytes: &[u8], i: usize) -> bool {
    let b = bytes[i];
    let prev_is_alnum = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
    let prev_is_alpha = i > 0 && bytes[i - 1].is_ascii_alphabetic();
    let prev_is_digit = i > 0 && bytes[i - 1].is_ascii_digit();
    let next_is_alnum = i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphanumeric();
    let next_is_alpha = i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic();

    match b {
        b'.' | b'-' | b'_' => prev_is_alnum && next_is_alnum,
        b'+' => prev_is_alpha || (i > 0 && bytes[i - 1] == b'+'),
        b'#' => prev_is_alpha,
        b'&' => prev_is_alpha && next_is_alpha,
        b'%' => prev_is_digit,
        _ => false,
    }
}

/// Returns true if the character at `byte_idx` belongs to a Han/AlphaNum block
/// suitable for DAG segmentation. Fast-paths 3-byte CJK BMP (`U+4E00..=U+9FFF`)
/// without full UTF-8 char decoding.
#[inline(always)]
fn is_dag_block_char(text: &str, bytes: &[u8], byte_idx: usize, alpha_num: bool) -> (bool, usize) {
    let b = unsafe { *bytes.get_unchecked(byte_idx) };
    if b < 0x80 {
        if !alpha_num {
            return (false, 1);
        }
        if b.is_ascii_alphanumeric() {
            return (true, 1);
        }
        if is_alnum_connector(bytes, byte_idx) {
            return (true, 1);
        }
        return (false, 1);
    }
    // Fast path for U+4E00..=U+9FFF (UTF-8: E4 B8 80 .. E9 BF BF).
    if (0xE5..=0xE9).contains(&b) {
        return (true, 3);
    }
    if b == 0xE4
        && byte_idx + 1 < bytes.len()
        && unsafe { *bytes.get_unchecked(byte_idx + 1) } >= 0xB8
    {
        return (true, 3);
    }
    let ch = text[byte_idx..].chars().next().unwrap();
    let clen = ch.len_utf8();
    (is_cjk_or_kana(ch), clen)
}

/// Segment `text` into zero-copy `TokenSpan`s written into `out`.
///
/// Always preserves exact UTF-8 byte offsets `[start..end]`, and optionally emits
/// `Blank` and `Punct` spans (needed by PostgreSQL `TEXT SEARCH PARSER` so
/// `ts_headline` reconstructs original spacing & punctuation verbatim!).
#[allow(clippy::too_many_arguments)]
pub fn segment_into(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    text: &str,
    mode: CutMode,
    use_hmm: bool,
    alpha_num: bool,
    include_non_words: bool,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    out.clear();
    if text.is_empty() {
        return;
    }

    match mode {
        CutMode::Hmm => {
            segment_hmm_full(hmm, text, include_non_words, &mut scratch.hmm, out);
        }
        CutMode::Search => {
            // First compute primary precise spans into scratch.temp_spans (or separate vec),
            // then expand 2/3-gram subwords.
            let mut primary = std::mem::take(&mut scratch.temp_spans);
            primary.clear();
            segment_dag_blocks(
                dict,
                hmm,
                text,
                use_hmm,
                false,
                alpha_num,
                include_non_words,
                scratch,
                &mut primary,
            );

            for span in &primary {
                if span.kind == TokenKind::Word {
                    let word = span.as_str(text);
                    emit_search_subwords(dict, word, span.start as usize, out);
                }
                out.push(*span);
            }
            scratch.temp_spans = primary;
        }
        CutMode::All => {
            segment_dag_blocks(
                dict,
                hmm,
                text,
                false,
                true,
                alpha_num,
                include_non_words,
                scratch,
                out,
            );
        }
        CutMode::DagNoHmm => {
            segment_dag_blocks(
                dict,
                hmm,
                text,
                false,
                false,
                alpha_num,
                include_non_words,
                scratch,
                out,
            );
        }
        CutMode::Precise => {
            segment_dag_blocks(
                dict,
                hmm,
                text,
                use_hmm,
                false,
                alpha_num,
                include_non_words,
                scratch,
                out,
            );
        }
    }
}

/// Fast UTF-8 character byte length from its leading byte.
#[inline(always)]
fn utf8_char_len(first_byte: u8) -> usize {
    if first_byte < 0x80 {
        1
    } else if first_byte < 0xE0 {
        2
    } else if first_byte < 0xF0 {
        3
    } else {
        4
    }
}

/// Fast span classification for tokens already known to come from a Han/AlphaNum block:
/// non-ASCII words are immediately `TokenKind::Word` without re-scanning for whitespace/punct!
#[inline(always)]
fn classify_block_token_kind(s: &str) -> TokenKind {
    let bytes = s.as_bytes();
    if bytes[0] >= 0x80 {
        return TokenKind::Word;
    }
    classify_span_kind(s)
}

/// Emit 2-char and 3-char dictionary subwords for `CutSearch` (exact `go-ego/gse` rule).
#[inline]
fn emit_search_subwords(
    dict: &DictView<'_>,
    word: &str,
    base_byte: usize,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = word.as_bytes();
    let len = bytes.len();
    // Fast skip: a 2-char CJK word is 6 bytes, 2-char ASCII is 2 bytes.
    if len <= 2 || (bytes[0] >= 0xE0 && len <= 6) {
        return;
    }
    let mut offsets = [0usize; 32];
    let mut char_count = 0usize;
    let mut heap_offsets: Vec<usize> = Vec::new();
    let mut pos = 0usize;
    while pos < len {
        if char_count < offsets.len() {
            offsets[char_count] = pos;
        } else {
            if heap_offsets.is_empty() {
                heap_offsets.extend_from_slice(&offsets);
            }
            heap_offsets.push(pos);
        }
        char_count += 1;
        pos += utf8_char_len(unsafe { *bytes.get_unchecked(pos) });
    }
    if char_count <= 2 {
        return;
    }

    let get_off = |k: usize, offsets: &[usize; 32], heap: &Vec<usize>| -> usize {
        if k == char_count {
            len
        } else if heap.is_empty() {
            offsets[k]
        } else {
            heap[k]
        }
    };

    // 2-gram subwords
    for i in 0..=(char_count - 2) {
        let s = get_off(i, &offsets, &heap_offsets);
        let e = get_off(i + 2, &offsets, &heap_offsets);
        if dict.has_freq(&word[s..e]) {
            out.push(TokenSpan {
                start: (base_byte + s) as u32,
                end: (base_byte + e) as u32,
                kind: TokenKind::Subword,
            });
        }
    }

    // 3-gram subwords
    if char_count > 3 {
        for i in 0..=(char_count - 3) {
            let s = get_off(i, &offsets, &heap_offsets);
            let e = get_off(i + 3, &offsets, &heap_offsets);
            if dict.has_freq(&word[s..e]) {
                out.push(TokenSpan {
                    start: (base_byte + s) as u32,
                    end: (base_byte + e) as u32,
                    kind: TokenKind::Subword,
                });
            }
        }
    }
}

/// Split text into DAG blocks and non-DAG gaps (whitespace, punctuation, or
/// standalone ASCII runs when `alpha_num == false`), segmenting each block.
#[allow(clippy::too_many_arguments)]
fn segment_dag_blocks(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    text: &str,
    use_hmm: bool,
    cut_all: bool,
    alpha_num: bool,
    include_non_words: bool,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let (in_block, clen) = is_dag_block_char(text, bytes, i, alpha_num);
        if in_block {
            let block_start = i;
            let mut has_non_ascii = bytes[i] >= 0x80;
            i += clen;
            while i < len {
                let (ok, step) = is_dag_block_char(text, bytes, i, alpha_num);
                if !ok {
                    break;
                }
                if bytes[i] >= 0x80 {
                    has_non_ascii = true;
                }
                i += step;
            }
            let block = &text[block_start..i];

            // Ultra-fast path for pure ASCII words/numbers (e.g. "Rust", "BM25", "3.14", "PostgreSQL"):
            // Avoids DAG construction entirely unless `cut_all` or a custom dict splits it.
            if !has_non_ascii && !cut_all && (dict.overlay.is_empty() || dict.find(block).is_some())
            {
                let kind = classify_span_kind(block);
                out.push(TokenSpan {
                    start: block_start as u32,
                    end: i as u32,
                    kind,
                });
            } else if cut_all {
                cut_block_all(dict, block, block_start, scratch, out);
            } else if use_hmm {
                cut_block_dag_hmm(dict, hmm, block, block_start, scratch, out);
            } else {
                cut_block_dag_no_hmm(dict, block, block_start, scratch, out);
            }
        } else {
            // Non-block characters: group contiguous whitespace into one Blank span,
            // ASCII alnum (when alpha_num == false) into AsciiWord/NumWord, and
            // punctuation/symbols individually.
            let b = bytes[i];
            if b < 0x80 && b.is_ascii_whitespace() {
                let ws_start = i;
                i += 1;
                while i < len && bytes[i] < 0x80 && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if include_non_words {
                    out.push(TokenSpan {
                        start: ws_start as u32,
                        end: i as u32,
                        kind: TokenKind::Blank,
                    });
                }
            } else if !alpha_num && b < 0x80 && b.is_ascii_alphanumeric() {
                let a_start = i;
                i += 1;
                while i < len
                    && bytes[i] < 0x80
                    && (bytes[i].is_ascii_alphanumeric() || is_alnum_connector(bytes, i))
                {
                    i += 1;
                }
                let tok = &text[a_start..i];
                out.push(TokenSpan {
                    start: a_start as u32,
                    end: i as u32,
                    kind: classify_span_kind(tok),
                });
            } else {
                let ch = text[i..].chars().next().unwrap();
                let start = i;
                i += ch.len_utf8();
                if include_non_words {
                    let kind = if ch.is_whitespace() || ch == '\u{3000}' {
                        TokenKind::Blank
                    } else {
                        TokenKind::Punct
                    };
                    out.push(TokenSpan {
                        start: start as u32,
                        end: i as u32,
                        kind,
                    });
                }
            }
        }
    }
}

/// Single-pass reverse DP shortest-path routing over `block`.
/// Computes `route_prob` and `route_next` directly during the backwards scan
/// without materializing an intermediate DAG edge buffer!
fn build_dag_and_route(dict: &DictView<'_>, block: &str, scratch: &mut SegmenterScratch) {
    let bytes = block.as_bytes();
    let n_bytes = bytes.len();

    scratch.char_offsets.clear();
    let mut pos = 0usize;
    while pos < n_bytes {
        scratch.char_offsets.push(pos);
        pos += utf8_char_len(unsafe { *bytes.get_unchecked(pos) });
    }
    let n_chars = scratch.char_offsets.len();
    scratch.char_offsets.push(n_bytes);

    if scratch.route_prob.len() <= n_bytes {
        scratch.route_prob.resize(n_bytes + 1, 0.0);
    }
    if scratch.route_next.len() <= n_bytes {
        scratch.route_next.resize(n_bytes + 1, 0);
    }
    scratch.route_prob[n_bytes] = 0.0;
    scratch.route_next[n_bytes] = n_bytes as u32;

    let fallback_log_prob = -(dict.effective_log_total as f32);
    let route_prob = &mut scratch.route_prob;
    let route_next = &mut scratch.route_next;

    for k in (0..n_chars).rev() {
        let start_b = unsafe { *scratch.char_offsets.get_unchecked(k) };
        let next_b = unsafe { *scratch.char_offsets.get_unchecked(k + 1) };

        let mut best_prob = f32::NEG_INFINITY;
        let mut best_end = next_b as u32;
        let mut saw_single = false;

        dict.common_prefix_matches_f32(&bytes[start_b..], |match_len, log_prob| {
            let end_b = start_b + match_len;
            if end_b == next_b {
                saw_single = true;
            }
            let cand = log_prob + unsafe { *route_prob.get_unchecked(end_b) };
            let end_u32 = end_b as u32;
            if cand > best_prob || (cand == best_prob && end_u32 > best_end) {
                best_prob = cand;
                best_end = end_u32;
            }
        });

        if !saw_single {
            let cand = fallback_log_prob + unsafe { *route_prob.get_unchecked(next_b) };
            let next_u32 = next_b as u32;
            if cand > best_prob || (cand == best_prob && next_u32 > best_end) {
                best_prob = cand;
                best_end = next_u32;
            }
        }

        unsafe {
            *route_prob.get_unchecked_mut(start_b) = best_prob;
            *route_next.get_unchecked_mut(start_b) = best_end;
        }
    }
}

/// DAG + DP without HMM fallback. Groups contiguous ASCII/alnum single-chars cleanly.
fn cut_block_dag_no_hmm(
    dict: &DictView<'_>,
    block: &str,
    base_byte: usize,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    build_dag_and_route(dict, block, scratch);
    let n_bytes = block.len();
    let mut x = 0usize;
    let mut buf_start: Option<usize> = None;

    while x < n_bytes {
        let y = unsafe { *scratch.route_next.get_unchecked(x) } as usize;
        let word = &block[x..y];
        let is_ascii_single = word.len() == 1 && word.as_bytes()[0].is_ascii();
        if is_ascii_single {
            if buf_start.is_none() {
                buf_start = Some(x);
            }
        } else {
            if let Some(bs) = buf_start.take() {
                let s = &block[bs..x];
                out.push(TokenSpan {
                    start: (base_byte + bs) as u32,
                    end: (base_byte + x) as u32,
                    kind: classify_block_token_kind(s),
                });
            }
            out.push(TokenSpan {
                start: (base_byte + x) as u32,
                end: (base_byte + y) as u32,
                kind: classify_block_token_kind(word),
            });
        }
        x = y;
    }
    if let Some(bs) = buf_start {
        let s = &block[bs..n_bytes];
        out.push(TokenSpan {
            start: (base_byte + bs) as u32,
            end: (base_byte + n_bytes) as u32,
            kind: classify_block_token_kind(s),
        });
    }
}

/// DAG + DP + HMM Viterbi fallback for consecutive single-character OOV runs.
fn cut_block_dag_hmm(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    block: &str,
    base_byte: usize,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    build_dag_and_route(dict, block, scratch);
    let bytes = block.as_bytes();
    let n_bytes = bytes.len();
    let mut x = 0usize;
    let mut buf_start: Option<usize> = None;
    let mut buf_chars: usize = 0;

    let flush_buf = |bs: usize,
                     be: usize,
                     bchars: usize,
                     hmm_scratch: &mut HmmScratch,
                     out: &mut Vec<TokenSpan>| {
        let buf = &block[bs..be];
        if bchars == 1 {
            out.push(TokenSpan {
                start: (base_byte + bs) as u32,
                end: (base_byte + be) as u32,
                kind: classify_block_token_kind(buf),
            });
        } else if !dict.has_freq(buf) {
            hmm.cut_text(buf, base_byte + bs, hmm_scratch, |s, e| {
                let tok = &block[(s - base_byte)..(e - base_byte)];
                out.push(TokenSpan {
                    start: s as u32,
                    end: e as u32,
                    kind: classify_block_token_kind(tok),
                });
            });
        } else {
            for (rel, ch) in buf.char_indices() {
                let s = base_byte + bs + rel;
                let e = s + ch.len_utf8();
                let tok = &buf[rel..rel + ch.len_utf8()];
                out.push(TokenSpan {
                    start: s as u32,
                    end: e as u32,
                    kind: classify_block_token_kind(tok),
                });
            }
        }
    };

    while x < n_bytes {
        let y = unsafe { *scratch.route_next.get_unchecked(x) } as usize;
        let first_clen = utf8_char_len(unsafe { *bytes.get_unchecked(x) });
        let is_single_char = (y - x) == first_clen;
        if is_single_char {
            if buf_start.is_none() {
                buf_start = Some(x);
                buf_chars = 0;
            }
            buf_chars += 1;
        } else {
            if let Some(bs) = buf_start.take() {
                flush_buf(bs, x, buf_chars, &mut scratch.hmm, out);
                buf_chars = 0;
            }
            let word = &block[x..y];
            out.push(TokenSpan {
                start: (base_byte + x) as u32,
                end: (base_byte + y) as u32,
                kind: classify_block_token_kind(word),
            });
        }
        x = y;
    }

    if let Some(bs) = buf_start {
        flush_buf(bs, n_bytes, buf_chars, &mut scratch.hmm, out);
    }
}

/// Full mode (`CutAll`): emit every dictionary word present in the DAG.
fn cut_block_all(
    dict: &DictView<'_>,
    block: &str,
    base_byte: usize,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = block.as_bytes();
    scratch.char_offsets.clear();
    for (idx, _) in block.char_indices() {
        scratch.char_offsets.push(idx);
    }
    let n_chars = scratch.char_offsets.len();
    scratch.char_offsets.push(bytes.len());

    let mut old_end = 0usize;
    let mut matches: Vec<usize> = Vec::with_capacity(8);

    for k in 0..n_chars {
        let start_b = scratch.char_offsets[k];
        let next_b = scratch.char_offsets[k + 1];
        matches.clear();
        dict.common_prefix_ends(&bytes[start_b..], |mlen| {
            matches.push(start_b + mlen);
        });

        if matches.is_empty() {
            if start_b >= old_end {
                let tok = &block[start_b..next_b];
                out.push(TokenSpan {
                    start: (base_byte + start_b) as u32,
                    end: (base_byte + next_b) as u32,
                    kind: classify_span_kind(tok),
                });
                old_end = next_b;
            }
            continue;
        }

        let has_longer = matches.iter().any(|&e| e > next_b);
        for &end_b in &matches {
            // Avoid emitting an already-covered single character when a previous longer word covered it.
            if end_b == next_b && (start_b < old_end || has_longer) {
                continue;
            }
            let tok = &block[start_b..end_b];
            out.push(TokenSpan {
                start: (base_byte + start_b) as u32,
                end: (base_byte + end_b) as u32,
                kind: classify_span_kind(tok),
            });
            if end_b > old_end {
                old_end = end_b;
            }
        }
    }
}

/// Pure HMM mode (`HMMCut`).
fn segment_hmm_full(
    hmm: &HmmModel,
    text: &str,
    include_non_words: bool,
    scratch: &mut HmmScratch,
    out: &mut Vec<TokenSpan>,
) {
    hmm.cut_text(text, 0, scratch, |s, e| {
        let tok = &text[s..e];
        let kind = classify_span_kind(tok);
        if include_non_words || !matches!(kind, TokenKind::Blank | TokenKind::Punct) {
            out.push(TokenSpan {
                start: s as u32,
                end: e as u32,
                kind,
            });
        }
    });
}

/// Perform full POS-tagged segmentation (`go-ego/gse` `Pos(text, hmm)`).
///
/// Uses dictionary POS tags for in-vocabulary words and the 64-tag × 4-state
/// POS HMM Viterbi decoder for out-of-vocabulary CJK runs.
pub fn pos_segment(
    dict: &DictView<'_>,
    pos_model: &PosModel,
    text: &str,
    use_hmm: bool,
    alpha_num: bool,
    include_non_words: bool,
    scratch: &mut SegmenterScratch,
) -> Vec<PosSpan> {
    let mut out = Vec::new();
    if text.is_empty() {
        return out;
    }

    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let (in_block, clen) = is_dag_block_char(text, bytes, i, alpha_num);
        if in_block {
            let block_start = i;
            let mut has_non_ascii = bytes[i] >= 0x80;
            i += clen;
            while i < len {
                let (ok, step) = is_dag_block_char(text, bytes, i, alpha_num);
                if !ok {
                    break;
                }
                if bytes[i] >= 0x80 {
                    has_non_ascii = true;
                }
                i += step;
            }
            let block = &text[block_start..i];
            if !has_non_ascii {
                let kind = classify_span_kind(block);
                let pos = pos_model.classify_token(dict, block).to_string();
                out.push(PosSpan {
                    start: block_start as u32,
                    end: i as u32,
                    pos,
                    kind,
                });
                continue;
            }

            build_dag_and_route(dict, block, scratch);
            let n_bytes = block.len();
            let mut x = 0usize;
            let mut buf_start: Option<usize> = None;
            let mut buf_chars = 0usize;

            let flush_pos_buf = |bs: usize,
                                 be: usize,
                                 bchars: usize,
                                 pos_scratch: &mut PosScratch,
                                 out: &mut Vec<PosSpan>| {
                let buf = &block[bs..be];
                if bchars == 1 {
                    let pos = pos_model.classify_token(dict, buf).to_string();
                    out.push(PosSpan {
                        start: (block_start + bs) as u32,
                        end: (block_start + be) as u32,
                        pos,
                        kind: classify_span_kind(buf),
                    });
                } else if use_hmm && !dict.has_freq(buf) {
                    // Run POS HMM on contiguous Han slices inside `buf`, heuristic on ASCII runs.
                    let mut p = 0usize;
                    while p < buf.len() {
                        let ch = buf[p..].chars().next().unwrap();
                        if is_hmm_han(ch) {
                            let hs = p;
                            p += ch.len_utf8();
                            while p < buf.len() {
                                let c = buf[p..].chars().next().unwrap();
                                if is_hmm_han(c) {
                                    p += c.len_utf8();
                                } else {
                                    break;
                                }
                            }
                            pos_model.viterbi_pos(
                                &buf[hs..p],
                                block_start + bs + hs,
                                pos_scratch,
                                |s, e, tag| {
                                    let tok = &text[s..e];
                                    out.push(PosSpan {
                                        start: s as u32,
                                        end: e as u32,
                                        pos: tag.to_string(),
                                        kind: classify_span_kind(tok),
                                    });
                                },
                            );
                        } else if ch.is_ascii_alphanumeric() {
                            let as_ = p;
                            p += 1;
                            while p < buf.len() {
                                let bb = buf.as_bytes()[p];
                                if bb.is_ascii_alphanumeric()
                                    || (bb == b'.'
                                        && p + 1 < buf.len()
                                        && buf.as_bytes()[p + 1].is_ascii_digit())
                                {
                                    p += 1;
                                } else {
                                    break;
                                }
                            }
                            if p < buf.len() && buf.as_bytes()[p] == b'%' {
                                p += 1;
                            }
                            let tok = &buf[as_..p];
                            out.push(PosSpan {
                                start: (block_start + bs + as_) as u32,
                                end: (block_start + bs + p) as u32,
                                pos: classify_non_dict_pos(tok).to_string(),
                                kind: classify_span_kind(tok),
                            });
                        } else {
                            let s = p;
                            p += ch.len_utf8();
                            let tok = &buf[s..p];
                            out.push(PosSpan {
                                start: (block_start + bs + s) as u32,
                                end: (block_start + bs + p) as u32,
                                pos: classify_non_dict_pos(tok).to_string(),
                                kind: classify_span_kind(tok),
                            });
                        }
                    }
                } else {
                    for (rel, ch) in buf.char_indices() {
                        let tok = &buf[rel..rel + ch.len_utf8()];
                        let pos = pos_model.classify_token(dict, tok).to_string();
                        out.push(PosSpan {
                            start: (block_start + bs + rel) as u32,
                            end: (block_start + bs + rel + ch.len_utf8()) as u32,
                            pos,
                            kind: classify_span_kind(tok),
                        });
                    }
                }
            };

            while x < n_bytes {
                let y = scratch.route_next[x] as usize;
                let word = &block[x..y];
                let is_single = word.chars().count() == 1;
                if is_single && use_hmm {
                    if buf_start.is_none() {
                        buf_start = Some(x);
                        buf_chars = 0;
                    }
                    buf_chars += 1;
                } else {
                    if let Some(bs) = buf_start.take() {
                        flush_pos_buf(bs, x, buf_chars, &mut scratch.pos, &mut out);
                        buf_chars = 0;
                    }
                    let pos = pos_model.classify_token(dict, word).to_string();
                    out.push(PosSpan {
                        start: (block_start + x) as u32,
                        end: (block_start + y) as u32,
                        pos,
                        kind: classify_span_kind(word),
                    });
                }
                x = y;
            }
            if let Some(bs) = buf_start {
                flush_pos_buf(bs, n_bytes, buf_chars, &mut scratch.pos, &mut out);
            }
        } else {
            let b = bytes[i];
            if b < 0x80 && b.is_ascii_whitespace() {
                let ws_start = i;
                i += 1;
                while i < len && bytes[i] < 0x80 && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if include_non_words {
                    out.push(PosSpan {
                        start: ws_start as u32,
                        end: i as u32,
                        pos: "x".to_string(),
                        kind: TokenKind::Blank,
                    });
                }
            } else {
                let ch = text[i..].chars().next().unwrap();
                let start = i;
                i += ch.len_utf8();
                if include_non_words {
                    let kind = if ch.is_whitespace() || ch == '\u{3000}' {
                        TokenKind::Blank
                    } else {
                        TokenKind::Punct
                    };
                    out.push(PosSpan {
                        start: start as u32,
                        end: i as u32,
                        pos: "x".to_string(),
                        kind,
                    });
                }
            }
        }
    }

    // Ensure Han single-chars without dict entries don't all collapse to empty pos.
    for span in &mut out {
        if span.pos.is_empty() {
            let tok = &text[span.start as usize..span.end as usize];
            span.pos = if tok.chars().any(is_han) {
                "n".to_string()
            } else {
                classify_non_dict_pos(tok).to_string()
            };
        }
    }

    out
}

/// Calculate the suggested frequency to make `word` be segmented as a single
/// token (`go-ego/gse` `SuggestFreq`).
pub fn suggest_freq(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    word: &str,
    scratch: &mut SegmenterScratch,
) -> f64 {
    if word.is_empty() {
        return 1.0;
    }
    let mut spans = Vec::new();
    segment_into(
        dict,
        hmm,
        word,
        CutMode::DagNoHmm,
        false,
        true,
        false,
        scratch,
        &mut spans,
    );
    let mut ftotal = 1.0f64;
    let total = dict.effective_total;
    for sp in &spans {
        let seg = sp.as_str(word);
        let freq = dict.find(seg).map(|f| f.freq).unwrap_or(1.0);
        ftotal *= freq / total;
    }
    let current = dict.find(word).map(|f| f.freq).unwrap_or(0.0);
    let suggested = (ftotal * total).floor() + 1.0;
    suggested.max(current).max(1.0)
}
