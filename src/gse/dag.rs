//! Hyper-speed multilingual CJK segmentation engine:
//! - 3-Tier zero-copy dictionary lookup (`first_char` -> `bigram_table` -> `seg_dat`)
//! - Single-pass reverse DP with reusable thread-local scratch buffers
//! - Transparent Traditional Chinese segmentation (auto-T2S lookup preserving exact spans)
//! - Japanese Katakana/Kanji/Hiragana script-boundary & particle segmentation
//! - Korean Hangul syllable word preservation + `CutSearch` josa subword stemming
//! - URL, email, version, and `AlphaNum` compound preservation
//! - Optional 4,096-slot L2 direct-mapped hot clause cache (zero allocation on hit)

use crate::gse::crf::{cut_block_crf, CrfModel, CrfScratch};
use crate::gse::dat::DictView;
use crate::gse::hmm::{is_hmm_han, HmmModel, HmmScratch};
use crate::gse::pos::{classify_non_dict_pos, PosModel, PosScratch};
use crate::gse::t2s::T2sTable;
use crate::gse::text::{
    is_all_punct, is_all_whitespace, is_han, is_hangul, is_hiragana, is_katakana,
};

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
    /// Linear Structured Perceptron / CRF precision mode + quoted-term extraction.
    Smart,
}

impl CutMode {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "precise" | "cut" | "accurate" | "default" => Self::Precise,
            "dag" | "dag_no_hmm" | "nohmm" | "no_hmm" => Self::DagNoHmm,
            "search" | "searching" | "cutsearch" | "cut_search" => Self::Search,
            "all" | "full" | "cutall" | "cut_all" => Self::All,
            "hmm" | "cuthmm" | "cut_hmm" | "hmmcut" => Self::Hmm,
            "smart" | "crf" | "perceptron" => Self::Smart,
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
            Self::Smart => "smart",
        }
    }
}

/// Semantic category of an emitted token span.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Word = 1,
    Subword = 2,
    AsciiWord = 3,
    NumWord = 4,
    Punct = 5,
    Blank = 6,
}

impl TokenKind {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Word,
            2 => Self::Subword,
            3 => Self::AsciiWord,
            4 => Self::NumWord,
            5 => Self::Punct,
            _ => Self::Blank,
        }
    }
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

/* ========================================================================== *
 * L2-Resident Direct-Mapped Clause Cache (4096 slots, zero heap alloc on hit)
 * ========================================================================== */

const CLAUSE_CACHE_SLOTS: usize = 2048;
const CLAUSE_CACHE_MASK: usize = CLAUSE_CACHE_SLOTS - 1;
const CLAUSE_MAX_BYTES: usize = 160;
const CLAUSE_MAX_SPANS: usize = 64;

#[derive(Clone, Copy)]
struct ClauseCacheSlot {
    hash: u64,
    dict_gen: u64,
    flags: u8,
    byte_len: u8,
    span_count: u8,
    bytes: [u8; CLAUSE_MAX_BYTES],
    /// Relative `(start_u8, end_u8, kind_u8)` per span.
    spans: [(u8, u8, u8); CLAUSE_MAX_SPANS],
}

impl Default for ClauseCacheSlot {
    fn default() -> Self {
        Self {
            hash: 0,
            dict_gen: u64::MAX,
            flags: 0,
            byte_len: 0,
            span_count: 0,
            bytes: [0u8; CLAUSE_MAX_BYTES],
            spans: [(0, 0, 0); CLAUSE_MAX_SPANS],
        }
    }
}

#[derive(Default)]
pub struct ClauseCache {
    slots: Vec<ClauseCacheSlot>,
}

impl ClauseCache {
    #[inline]
    fn ensure_init(&mut self) {
        if self.slots.is_empty() {
            self.slots = vec![ClauseCacheSlot::default(); CLAUSE_CACHE_SLOTS];
        }
    }

    #[inline(always)]
    fn hash_clause(bytes: &[u8], flags: u8) -> u64 {
        // Ultra-fast FxHash64 over u64 chunks.
        const K: u64 = 0x517cc1b727220a95;
        let mut h = (bytes.len() as u64).wrapping_mul(K) ^ (flags as u64);
        let mut i = 0usize;
        while i + 8 <= bytes.len() {
            let chunk = u64::from_ne_bytes(unsafe { *(bytes.as_ptr().add(i) as *const [u8; 8]) });
            h = (h.rotate_left(5) ^ chunk).wrapping_mul(K);
            i += 8;
        }
        if i + 4 <= bytes.len() {
            let chunk =
                u32::from_ne_bytes(unsafe { *(bytes.as_ptr().add(i) as *const [u8; 4]) }) as u64;
            h = (h.rotate_left(5) ^ chunk).wrapping_mul(K);
            i += 4;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ (unsafe { *bytes.get_unchecked(i) } as u64)).wrapping_mul(K);
            i += 1;
        }
        h
    }

    #[inline(always)]
    fn lookup(
        &mut self,
        bytes: &[u8],
        flags: u8,
        dict_gen: u64,
        base_byte: usize,
        out: &mut Vec<TokenSpan>,
    ) -> Option<u64> {
        let len = bytes.len();
        if len == 0 || len > CLAUSE_MAX_BYTES {
            return None;
        }
        self.ensure_init();
        let h = Self::hash_clause(bytes, flags) | 1;
        let idx = (h as usize) & CLAUSE_CACHE_MASK;
        let slot = unsafe { self.slots.get_unchecked(idx) };
        if slot.hash == h
            && slot.dict_gen == dict_gen
            && slot.flags == flags
            && slot.byte_len as usize == len
            && &slot.bytes[..len] == bytes
        {
            let cnt = slot.span_count as usize;
            let base_u32 = base_byte as u32;
            out.reserve(cnt);
            for k in 0..cnt {
                let (s, e, kind) = unsafe { *slot.spans.get_unchecked(k) };
                out.push(TokenSpan {
                    start: base_u32 + s as u32,
                    end: base_u32 + e as u32,
                    kind: TokenKind::from_u8(kind),
                });
            }
            return Some(0); // Signal cache hit!
        }
        Some(h) // Signal cache miss with precomputed hash `h` (non-zero or 1).
    }

    #[inline(always)]
    fn insert(
        &mut self,
        hash: u64,
        bytes: &[u8],
        flags: u8,
        dict_gen: u64,
        base_byte: usize,
        emitted: &[TokenSpan],
    ) {
        let len = bytes.len();
        if len == 0 || len > CLAUSE_MAX_BYTES || emitted.len() > CLAUSE_MAX_SPANS {
            return;
        }
        let idx = (hash as usize) & CLAUSE_CACHE_MASK;
        let slot = unsafe { self.slots.get_unchecked_mut(idx) };
        slot.hash = hash;
        slot.dict_gen = dict_gen;
        slot.flags = flags;
        slot.byte_len = len as u8;
        slot.span_count = emitted.len() as u8;
        slot.bytes[..len].copy_from_slice(bytes);
        let base_u32 = base_byte as u32;
        for (k, sp) in emitted.iter().enumerate() {
            slot.spans[k] = (
                (sp.start - base_u32) as u8,
                (sp.end - base_u32) as u8,
                sp.kind as u8,
            );
        }
    }
}

/// Reusable scratch buffers held in thread-local storage for near-zero
/// allocation steady-state tokenization.
#[derive(Default)]
pub struct SegmenterScratch {
    char_offsets: Vec<usize>,
    route_prob: Vec<f32>,
    pub(crate) route_next: Vec<u32>,
    pub hmm: HmmScratch,
    pub pos: PosScratch,
    pub crf: CrfScratch,
    temp_spans: Vec<TokenSpan>,
    t2s_buf: String,
    pub clause_cache: ClauseCache,
}

impl SegmenterScratch {
    /// Shrink oversized outlier buffers so a single giant document cannot pin
    /// tens or hundreds of megabytes permanently in a pooled backend's TLS.
    /// Fixed-size `clause_cache` (2,048 slots) is intentionally left intact.
    #[inline]
    pub(crate) fn maybe_shrink(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>, max_cap: usize, keep_cap: usize) {
            if v.capacity() > max_cap {
                v.clear();
                v.shrink_to(keep_cap);
            }
        }

        shrink_vec(&mut self.char_offsets, 16_384, 1_024);
        shrink_vec(&mut self.route_prob, 16_384, 1_024);
        shrink_vec(&mut self.route_next, 16_384, 1_024);
        shrink_vec(&mut self.temp_spans, 16_384, 1_024);
        if self.t2s_buf.capacity() > 65_536 {
            self.t2s_buf.clear();
            self.t2s_buf.shrink_to(4_096);
        }
        self.hmm.maybe_shrink();
        self.pos.maybe_shrink();
        self.crf.maybe_shrink();
    }
}

#[cfg(test)]
impl SegmenterScratch {
    /// Total heap bytes held by variable-size scratch buffers (excluding the
    /// fixed-size L2 `ClauseCache`).
    pub fn allocated_bytes(&self) -> usize {
        self.char_offsets.capacity() * core::mem::size_of::<usize>()
            + self.route_prob.capacity() * core::mem::size_of::<f32>()
            + self.route_next.capacity() * core::mem::size_of::<u32>()
            + self.temp_spans.capacity() * core::mem::size_of::<TokenSpan>()
            + self.t2s_buf.capacity()
            + self.hmm.allocated_bytes()
            + self.pos.allocated_bytes()
            + self.crf.allocated_bytes()
    }
}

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

#[inline]
pub fn classify_span_kind(s: &str) -> TokenKind {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return TokenKind::Blank;
    }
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

#[inline(always)]
fn classify_block_token_kind(s: &str) -> TokenKind {
    let bytes = s.as_bytes();
    if bytes[0] >= 0x80 {
        return TokenKind::Word;
    }
    classify_span_kind(s)
}

#[inline]
fn is_alnum_connector(bytes: &[u8], i: usize) -> bool {
    let b = bytes[i];
    let prev_is_alnum = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
    let prev_is_alpha = i > 0 && bytes[i - 1].is_ascii_alphabetic();
    let prev_is_digit = i > 0 && bytes[i - 1].is_ascii_digit();
    let next_is_alnum = i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphanumeric();
    let next_is_alpha = i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic();

    match b {
        b'.' | b'-' | b'_' | b'@' => prev_is_alnum && next_is_alnum,
        b'+' => prev_is_alpha || (i > 0 && bytes[i - 1] == b'+'),
        b'#' => prev_is_alpha,
        b'&' => prev_is_alpha && next_is_alpha,
        b'%' => prev_is_digit,
        _ => false,
    }
}

/// Match a CJK date or time entity starting at `bytes[i..]` (e.g. `2026年12月2日`,
/// `12月2日`, `2026年`, `12月`, `10时30分`).
///
/// Returns `(total_bytes, components, comp_count)` on the stack (zero allocations).
/// Guarded by a 1-cycle `bytes[i].is_ascii_digit()` check so non-digit CJK text pays zero cost.
#[inline]
pub(crate) fn match_cjk_date_components(
    bytes: &[u8],
    i: usize,
) -> (usize, [(usize, usize); 3], usize) {
    let empty = (0, [(0, 0); 3], 0);
    let len = bytes.len();
    if i >= len || !bytes[i].is_ascii_digit() {
        return empty;
    }
    // Don't split inside an alphanumeric/decimal token like `v2.12月` or `A3年`.
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'.') {
        return empty;
    }

    // UTF-8 constants for CJK date/time units:
    // 年 = E5 B9 B4, 月 = E6 9C 88, 日 = E6 97 A5, 号 = E5 8F B7, 號 = E8 99 9F
    // 时 = E6 97 B6, 時 = E6 99 82, 点 = E7 82 B9, 點 = E9 BB 9E, 分 = E5 88 86, 秒 = E7 A7 92
    let scan_digits = |pos: usize, max_d: usize| -> (usize, u32) {
        let mut p = pos;
        let mut val = 0u32;
        let mut cnt = 0usize;
        while p < len && bytes[p].is_ascii_digit() {
            cnt += 1;
            if cnt > max_d {
                return (0, 0);
            }
            val = val * 10 + (bytes[p] - b'0') as u32;
            p += 1;
        }
        (cnt, val)
    };

    let mut comps = [(0usize, 0usize); 3];
    let mut count = 0usize;
    let mut cur = i;

    // 1) Try Date: [YYYY年][MM月][DD日|号|號]
    // Year (1..4 digits + 年)
    {
        let (dc, _) = scan_digits(cur, 4);
        if dc >= 1 && cur + dc + 3 <= len && &bytes[cur + dc..cur + dc + 3] == "年".as_bytes() {
            comps[count] = (cur, cur + dc + 3);
            count += 1;
            cur += dc + 3;
        }
    }
    // Month (1..2 digits, 1..=12 + 月)
    {
        let (dc, val) = scan_digits(cur, 2);
        if dc >= 1
            && (1..=12).contains(&val)
            && cur + dc + 3 <= len
            && &bytes[cur + dc..cur + dc + 3] == "月".as_bytes()
        {
            comps[count] = (cur, cur + dc + 3);
            count += 1;
            cur += dc + 3;
        }
    }
    // Day (1..2 digits, 1..=31 + 日|号|號)
    {
        let (dc, val) = scan_digits(cur, 2);
        if dc >= 1
            && (1..=31).contains(&val)
            && cur + dc + 3 <= len
            && (&bytes[cur + dc..cur + dc + 3] == "日".as_bytes()
                || &bytes[cur + dc..cur + dc + 3] == "号".as_bytes()
                || &bytes[cur + dc..cur + dc + 3] == "號".as_bytes())
        {
            comps[count] = (cur, cur + dc + 3);
            count += 1;
            cur += dc + 3;
        }
    }
    if count > 0 {
        return (cur - i, comps, count);
    }

    // 2) Try Time: [HH时|時|点|點][MM分][SS秒]
    // Require either Hour+Minute or Minute+Second (or explicit HH时/時) so scores like `50分` are not misclassified.
    cur = i;
    let mut has_hour = false;
    {
        let (dc, val) = scan_digits(cur, 2);
        if dc >= 1
            && val <= 24
            && cur + dc + 3 <= len
            && (&bytes[cur + dc..cur + dc + 3] == "时".as_bytes()
                || &bytes[cur + dc..cur + dc + 3] == "時".as_bytes()
                || &bytes[cur + dc..cur + dc + 3] == "点".as_bytes()
                || &bytes[cur + dc..cur + dc + 3] == "點".as_bytes())
        {
            let is_shi = &bytes[cur + dc..cur + dc + 3] == "时".as_bytes()
                || &bytes[cur + dc..cur + dc + 3] == "時".as_bytes();
            comps[count] = (cur, cur + dc + 3);
            count += 1;
            cur += dc + 3;
            has_hour = is_shi;
        }
    }
    {
        let (dc, val) = scan_digits(cur, 2);
        if dc >= 1
            && val <= 59
            && cur + dc + 3 <= len
            && &bytes[cur + dc..cur + dc + 3] == "分".as_bytes()
        {
            comps[count] = (cur, cur + dc + 3);
            count += 1;
            cur += dc + 3;
        }
    }
    {
        let (dc, val) = scan_digits(cur, 2);
        if dc >= 1
            && val <= 59
            && cur + dc + 3 <= len
            && &bytes[cur + dc..cur + dc + 3] == "秒".as_bytes()
        {
            comps[count] = (cur, cur + dc + 3);
            count += 1;
            cur += dc + 3;
        }
    }
    if count >= 2 || has_hour {
        return (cur - i, comps, count);
    }

    empty
}

/// Match a short CJK quoted term/title (`“...”`, `‘...’`, `「...」`, `『...』`, `《...》`)
/// containing `2..=12` CJK/ASCII-alphanumeric characters (optionally separated by middle
/// dot `·`) with no inner sentence punctuation or spaces.
///
/// Returns `(open_len, inner_end, total_len)` on match, or `(0, 0, 0)`.
#[inline]
fn match_quoted_cjk_term(text: &str, bytes: &[u8], i: usize) -> (usize, usize, usize) {
    let rest = &bytes[i..];
    if rest.len() < 9 {
        return (0, 0, 0);
    }
    let close_pat: &[u8] = if rest.starts_with("“".as_bytes()) {
        "”".as_bytes()
    } else if rest.starts_with("‘".as_bytes()) {
        "’".as_bytes()
    } else if rest.starts_with("「".as_bytes()) {
        "」".as_bytes()
    } else if rest.starts_with("『".as_bytes()) {
        "』".as_bytes()
    } else if rest.starts_with("《".as_bytes()) {
        "》".as_bytes()
    } else {
        return (0, 0, 0);
    };
    let open_len = 3usize;
    let close_len = close_pat.len();
    let mut pos = i + open_len;
    let mut n_chars = 0usize;
    let mut has_cjk = false;

    while pos < bytes.len() {
        if bytes[pos..].starts_with(close_pat) {
            if (2..=12).contains(&n_chars) && has_cjk {
                return (open_len, pos, (pos - i) + close_len);
            }
            return (0, 0, 0);
        }
        let ch = text[pos..].chars().next().unwrap();
        if is_han(ch) {
            has_cjk = true;
        } else if !ch.is_ascii_alphanumeric() && ch != '·' {
            return (0, 0, 0);
        }
        n_chars += 1;
        if n_chars > 12 {
            return (0, 0, 0);
        }
        pos += ch.len_utf8();
    }
    (0, 0, 0)
}

/// Detect `http://...` or `https://...` URL starting at `bytes[i..]`.
#[inline]
fn match_url_len(bytes: &[u8], i: usize) -> usize {
    let rest = &bytes[i..];
    let prefix_len = if rest.starts_with(b"https://") {
        8
    } else if rest.starts_with(b"http://") {
        7
    } else {
        return 0;
    };
    let mut end = prefix_len;
    while end < rest.len() {
        let b = rest[end];
        if b > 0x20
            && b < 0x7F
            && !matches!(b, b'<' | b'>' | b'"' | b'\'' | b'(' | b')' | b'[' | b']')
        {
            end += 1;
        } else {
            break;
        }
    }
    // Trim trailing sentence punctuation from URLs.
    while end > prefix_len && matches!(rest[end - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
        end -= 1;
    }
    if end > prefix_len {
        end
    } else {
        0
    }
}

/// Script category for multilingual CJK + ASCII block scanning.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScriptClass {
    /// Han / Kanji + AlphaNum compounds (goes through 3-tier GSE DAG + HMM)
    HanBlock,
    /// Japanese Katakana (+ prolonged sound mark `ー`)
    Katakana,
    /// Japanese Hiragana
    Hiragana,
    /// Korean Hangul syllable blocks
    Hangul,
    /// Non-word (whitespace / punctuation / other)
    Other,
}

#[inline(always)]
fn classify_char_script(
    text: &str,
    bytes: &[u8],
    byte_idx: usize,
    alpha_num: bool,
) -> (ScriptClass, usize) {
    let b = unsafe { *bytes.get_unchecked(byte_idx) };
    if b < 0x80 {
        if !alpha_num {
            return (ScriptClass::Other, 1);
        }
        if b.is_ascii_alphanumeric() || is_alnum_connector(bytes, byte_idx) {
            return (ScriptClass::HanBlock, 1);
        }
        return (ScriptClass::Other, 1);
    }
    // Fast path: U+4E00..=U+9FFF (UTF-8: E4 B8 80 .. E9 BF BF).
    if (0xE5..=0xE9).contains(&b) {
        return (ScriptClass::HanBlock, 3);
    }
    if b == 0xE4
        && byte_idx + 1 < bytes.len()
        && unsafe { *bytes.get_unchecked(byte_idx + 1) } >= 0xB8
    {
        return (ScriptClass::HanBlock, 3);
    }
    let ch = text[byte_idx..].chars().next().unwrap();
    let clen = ch.len_utf8();
    let cls = if is_han(ch) {
        ScriptClass::HanBlock
    } else if is_katakana(ch) && ch != '\u{30FB}' {
        ScriptClass::Katakana
    } else if is_hiragana(ch) {
        ScriptClass::Hiragana
    } else if is_hangul(ch) {
        ScriptClass::Hangul
    } else {
        ScriptClass::Other
    };
    (cls, clen)
}

/// Segment `text` into zero-copy `TokenSpan`s written into `out`.
#[allow(clippy::too_many_arguments)]
pub fn segment_into(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    crf: &CrfModel,
    t2s: &T2sTable,
    text: &str,
    mode: CutMode,
    use_hmm: bool,
    alpha_num: bool,
    include_non_words: bool,
    use_cache: bool,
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
            segment_multilingual_blocks(
                dict,
                hmm,
                crf,
                t2s,
                text,
                use_hmm,
                true,
                false,
                false,
                alpha_num,
                include_non_words,
                use_cache,
                scratch,
                out,
            );
        }
        CutMode::All => {
            segment_multilingual_blocks(
                dict,
                hmm,
                crf,
                t2s,
                text,
                false,
                false,
                true,
                false,
                alpha_num,
                include_non_words,
                false,
                scratch,
                out,
            );
        }
        CutMode::DagNoHmm => {
            segment_multilingual_blocks(
                dict,
                hmm,
                crf,
                t2s,
                text,
                false,
                false,
                false,
                false,
                alpha_num,
                include_non_words,
                use_cache,
                scratch,
                out,
            );
        }
        CutMode::Precise => {
            segment_multilingual_blocks(
                dict,
                hmm,
                crf,
                t2s,
                text,
                use_hmm,
                false,
                false,
                false,
                alpha_num,
                include_non_words,
                use_cache,
                scratch,
                out,
            );
        }
        CutMode::Smart => {
            segment_multilingual_blocks(
                dict,
                hmm,
                crf,
                t2s,
                text,
                use_hmm,
                false,
                false,
                true,
                alpha_num,
                include_non_words,
                use_cache,
                scratch,
                out,
            );
        }
    }
}

/// Korean trailing josa particles stripped as search-mode noun stems (sorted longest-first).
const KOREAN_JOSA: &[&str] = &[
    "에서", "으로", "부터", "까지", "에게", "한테", "처럼", "보다", "은", "는", "이", "가", "을",
    "를", "의", "에", "로", "와", "과", "도", "만",
];

/// Emit 2-char and 3-char dictionary subwords for `CutSearch` (plus Korean josa
/// noun stems for Korean Hangul words!).
#[inline]
fn emit_search_subwords(
    dict: &DictView<'_>,
    lookup_word: &str,
    base_byte: usize,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = lookup_word.as_bytes();
    let len = bytes.len();
    if len <= 2 || (bytes[0] >= 0xE0 && len <= 6) {
        return;
    }

    // Korean Hangul josa stem recall: e.g. `한국어를` -> emit stem `한국어` as Subword!
    if (0xEA..=0xED).contains(&bytes[0]) {
        for &josa in KOREAN_JOSA {
            if let Some(stem) = lookup_word.strip_suffix(josa) {
                if stem.len() >= 6 {
                    out.push(TokenSpan {
                        start: base_byte as u32,
                        end: (base_byte + stem.len()) as u32,
                        kind: TokenKind::Subword,
                    });
                    break;
                }
            }
        }
        return;
    }

    // Fast unrolled path for 3-char (9-byte) and 4-char (12-byte) pure CJK words
    // (~98% of all words entering `emit_search_subwords`!).
    if bytes[0] >= 0xE0 && (len == 9 || len == 12) {
        let b3 = unsafe { *bytes.get_unchecked(3) };
        let b6 = unsafe { *bytes.get_unchecked(6) };
        if len == 9 && b3 >= 0xE0 && b6 >= 0xE0 {
            if dict.has_freq(&lookup_word[0..6]) {
                out.push(TokenSpan {
                    start: base_byte as u32,
                    end: (base_byte + 6) as u32,
                    kind: TokenKind::Subword,
                });
            }
            if dict.has_freq(&lookup_word[3..9]) {
                out.push(TokenSpan {
                    start: (base_byte + 3) as u32,
                    end: (base_byte + 9) as u32,
                    kind: TokenKind::Subword,
                });
            }
            return;
        }
        if len == 12 && b3 >= 0xE0 && b6 >= 0xE0 && unsafe { *bytes.get_unchecked(9) } >= 0xE0 {
            for &(s, e) in &[(0usize, 6usize), (3, 9), (6, 12), (0, 9), (3, 12)] {
                if dict.has_freq(&lookup_word[s..e]) {
                    out.push(TokenSpan {
                        start: (base_byte + s) as u32,
                        end: (base_byte + e) as u32,
                        kind: TokenKind::Subword,
                    });
                }
            }
            return;
        }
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

    // 2-gram subwords (O(1) Tier 2 Fibonacci hash probe!)
    for i in 0..=(char_count - 2) {
        let s = get_off(i, &offsets, &heap_offsets);
        let e = get_off(i + 2, &offsets, &heap_offsets);
        if dict.has_freq(&lookup_word[s..e]) {
            out.push(TokenSpan {
                start: (base_byte + s) as u32,
                end: (base_byte + e) as u32,
                kind: TokenKind::Subword,
            });
        }
    }

    // 3-gram subwords (flat Tier 3 cache-line lookup!)
    if char_count > 3 {
        for i in 0..=(char_count - 3) {
            let s = get_off(i, &offsets, &heap_offsets);
            let e = get_off(i + 3, &offsets, &heap_offsets);
            if dict.has_freq(&lookup_word[s..e]) {
                out.push(TokenSpan {
                    start: (base_byte + s) as u32,
                    end: (base_byte + e) as u32,
                    kind: TokenKind::Subword,
                });
            }
        }
    }
}

/// Japanese Hiragana single-character grammatical particles used for clean splitting.
#[inline]
fn is_jp_particle(ch: char) -> bool {
    matches!(
        ch,
        'は' | 'が' | 'を' | 'に' | 'で' | 'と' | 'の' | 'も' | 'へ' | 'や'
    )
}

/// Segment a contiguous Hiragana run cleanly around Japanese particles.
fn emit_hiragana_run(block: &str, base_byte: usize, out: &mut Vec<TokenSpan>) {
    let mut start = 0usize;
    for (idx, ch) in block.char_indices() {
        let clen = ch.len_utf8();
        if is_jp_particle(ch) {
            if idx > start {
                out.push(TokenSpan {
                    start: (base_byte + start) as u32,
                    end: (base_byte + idx) as u32,
                    kind: TokenKind::Word,
                });
            }
            out.push(TokenSpan {
                start: (base_byte + idx) as u32,
                end: (base_byte + idx + clen) as u32,
                kind: TokenKind::Word,
            });
            start = idx + clen;
        }
    }
    if start < block.len() {
        out.push(TokenSpan {
            start: (base_byte + start) as u32,
            end: (base_byte + block.len()) as u32,
            kind: TokenKind::Word,
        });
    }
}

/// Split text into multilingual script blocks (Han/AlphaNum, Katakana, Hiragana,
/// Hangul, URLs, whitespace, punctuation) and segment each with its optimal engine.
#[allow(clippy::too_many_arguments)]
fn segment_multilingual_blocks(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    crf: &CrfModel,
    t2s: &T2sTable,
    text: &str,
    use_hmm: bool,
    cut_search: bool,
    cut_all: bool,
    use_crf: bool,
    alpha_num: bool,
    include_non_words: bool,
    use_cache: bool,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let cache_flags: u8 = (if use_hmm { 1 } else { 0 })
        | (if alpha_num { 2 } else { 0 })
        | (if cut_search { 4 } else { 0 })
        | (if use_crf { 8 } else { 0 });
    let dict_gen = dict.overlay.generation;

    while i < len {
        // Quoted short CJK term extraction in Smart/CRF mode (`“全网最低价”`, `《反垄断法》`, `「向量检索」`).
        if use_crf && (bytes[i] == 0xE2 || bytes[i] == 0xE3) {
            let (open_len, inner_end, total_len) = match_quoted_cjk_term(text, bytes, i);
            if total_len > 0 {
                let inner_start = i + open_len;
                let inner = &text[inner_start..inner_end];
                if include_non_words {
                    out.push(TokenSpan {
                        start: i as u32,
                        end: inner_start as u32,
                        kind: TokenKind::Punct,
                    });
                }
                // Emit inner constituent subwords (splitting on `·` if present, respecting T2S
                // & `use_hmm`, for unquoted query recall in tsvector/BM25; deduplicated by
                // `gse_headline` and omitted from `gse_cut_smart()` and `gse_tokenize`).
                let mut tmp = std::mem::take(&mut scratch.temp_spans);
                tmp.clear();
                let mut seg_off = 0usize;
                for part in inner.split('·') {
                    if !part.is_empty() {
                        let part_start = inner_start + seg_off;
                        if t2s.has_traditional(part) {
                            let mut t2s_buf = std::mem::take(&mut scratch.t2s_buf);
                            t2s.convert_into(part, &mut t2s_buf);
                            if use_hmm {
                                cut_block_dag_hmm_fast(
                                    dict, hmm, &t2s_buf, part_start, false, scratch, &mut tmp,
                                );
                            } else {
                                cut_block_dag_no_hmm_fast(
                                    dict, &t2s_buf, part_start, false, scratch, &mut tmp,
                                );
                            }
                            scratch.t2s_buf = t2s_buf;
                        } else if use_hmm {
                            cut_block_dag_hmm_fast(
                                dict, hmm, part, part_start, false, scratch, &mut tmp,
                            );
                        } else {
                            cut_block_dag_no_hmm_fast(
                                dict, part, part_start, false, scratch, &mut tmp,
                            );
                        }
                    }
                    seg_off += part.len() + '·'.len_utf8();
                }
                if tmp.len() > 1 {
                    for sp in &tmp {
                        out.push(TokenSpan {
                            start: sp.start,
                            end: sp.end,
                            kind: TokenKind::Subword,
                        });
                    }
                }
                scratch.temp_spans = tmp;

                out.push(TokenSpan {
                    start: inner_start as u32,
                    end: inner_end as u32,
                    kind: TokenKind::Word,
                });
                if include_non_words {
                    out.push(TokenSpan {
                        start: inner_end as u32,
                        end: (i + total_len) as u32,
                        kind: TokenKind::Punct,
                    });
                }
                i += total_len;
                continue;
            }
        }

        // Fast check for http:// or https:// URLs.
        if bytes[i] == b'h' {
            let url_len = match_url_len(bytes, i);
            if url_len > 0 {
                out.push(TokenSpan {
                    start: i as u32,
                    end: (i + url_len) as u32,
                    kind: TokenKind::AsciiWord,
                });
                i += url_len;
                continue;
            }
        }

        // Fast check for CJK date/time entities (`2026年12月2日`, `12月2日`, `10时30分`).
        if alpha_num && bytes[i].is_ascii_digit() {
            let (dlen, comps, cnt) = match_cjk_date_components(bytes, i);
            if dlen > 0 {
                if (cut_search || cut_all) && cnt >= 2 {
                    for &(cs, ce) in &comps[..cnt] {
                        out.push(TokenSpan {
                            start: cs as u32,
                            end: ce as u32,
                            kind: TokenKind::Subword,
                        });
                    }
                }
                out.push(TokenSpan {
                    start: i as u32,
                    end: (i + dlen) as u32,
                    kind: TokenKind::Word,
                });
                i += dlen;
                continue;
            }
        }

        let (cls, clen) = classify_char_script(text, bytes, i, alpha_num);
        match cls {
            ScriptClass::HanBlock => {
                let block_start = i;
                let mut has_non_ascii = false;
                let mut has_trad = false;
                let mut char_offsets_ready = false;

                if use_cache && !cut_all {
                    // Cache-first ultra-fast 2-instruction byte scan (zero char_offsets/t2s work on cache HIT!).
                    {
                        let b = unsafe { *bytes.get_unchecked(i) };
                        if b >= 0x80 {
                            has_non_ascii = true;
                        }
                        i += clen;
                    }
                    while i < len {
                        let b = unsafe { *bytes.get_unchecked(i) };
                        if (0xE5..=0xE9).contains(&b)
                            || (b == 0xE4
                                && i + 1 < len
                                && unsafe { *bytes.get_unchecked(i + 1) } >= 0xB8)
                        {
                            has_non_ascii = true;
                            i += 3;
                            continue;
                        }
                        if alpha_num
                            && b.is_ascii_digit()
                            && match_cjk_date_components(bytes, i).0 > 0
                        {
                            break;
                        }
                        let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                        if next_cls != ScriptClass::HanBlock {
                            break;
                        }
                        if b >= 0x80 {
                            has_non_ascii = true;
                        }
                        i += step;
                    }
                } else {
                    // Uncached path: fuse char_offsets + L1 t2s bitset check into the single forward scan!
                    char_offsets_ready = true;
                    scratch.char_offsets.clear();
                    {
                        let b = unsafe { *bytes.get_unchecked(i) };
                        if b >= 0x80 {
                            has_non_ascii = true;
                            if (0xE4..=0xE9).contains(&b) && i + 2 < len {
                                let cp = unsafe {
                                    crate::gse::dat::decode_3byte_utf8_unchecked(bytes, i)
                                };
                                if t2s.is_trad_cp(cp) {
                                    has_trad = true;
                                }
                            }
                        }
                        scratch.char_offsets.push(0);
                        i += clen;
                    }
                    while i < len {
                        let b = unsafe { *bytes.get_unchecked(i) };
                        if alpha_num
                            && b.is_ascii_digit()
                            && match_cjk_date_components(bytes, i).0 > 0
                        {
                            break;
                        }
                        let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                        if next_cls != ScriptClass::HanBlock {
                            break;
                        }
                        if b >= 0x80 {
                            has_non_ascii = true;
                            if !has_trad && (0xE4..=0xE9).contains(&b) && i + 2 < len {
                                let cp = unsafe {
                                    crate::gse::dat::decode_3byte_utf8_unchecked(bytes, i)
                                };
                                if t2s.is_trad_cp(cp) {
                                    has_trad = true;
                                }
                            }
                        }
                        scratch.char_offsets.push(i - block_start);
                        i += step;
                    }
                    scratch.char_offsets.push(i - block_start);
                }
                let block = &text[block_start..i];

                // Ultra-fast path for pure ASCII words/numbers/emails/versions.
                if !has_non_ascii
                    && !cut_all
                    && (dict.overlay.is_empty() || dict.find(block).is_some())
                {
                    out.push(TokenSpan {
                        start: block_start as u32,
                        end: i as u32,
                        kind: classify_span_kind(block),
                    });
                    continue;
                }

                // Optional L2 direct-mapped hot clause cache (checked BEFORE any t2s/DAG work!).
                let cache_miss_hash = if use_cache && !cut_all {
                    match scratch.clause_cache.lookup(
                        block.as_bytes(),
                        cache_flags,
                        dict_gen,
                        block_start,
                        out,
                    ) {
                        Some(0) => continue,
                        Some(h) => Some(h),
                        None => None,
                    }
                } else {
                    None
                };

                if !char_offsets_ready {
                    has_trad = t2s.has_traditional(block);
                }

                let out_before = out.len();

                let mut primary = if cut_search {
                    let mut p = std::mem::take(&mut scratch.temp_spans);
                    p.clear();
                    Some(p)
                } else {
                    None
                };

                let target_vec: &mut Vec<TokenSpan> = primary.as_mut().unwrap_or(out);

                if has_trad {
                    let mut t2s_buf = std::mem::take(&mut scratch.t2s_buf);
                    t2s.convert_into(block, &mut t2s_buf);
                    if cut_all {
                        cut_block_all(dict, &t2s_buf, block_start, scratch, target_vec);
                    } else if use_crf {
                        let mut base_spans = std::mem::take(&mut scratch.temp_spans);
                        base_spans.clear();
                        if use_hmm {
                            cut_block_dag_hmm_fast(
                                dict,
                                hmm,
                                &t2s_buf,
                                block_start,
                                char_offsets_ready,
                                scratch,
                                &mut base_spans,
                            );
                        } else {
                            cut_block_dag_no_hmm_fast(
                                dict,
                                &t2s_buf,
                                block_start,
                                char_offsets_ready,
                                scratch,
                                &mut base_spans,
                            );
                        }
                        cut_block_crf(
                            dict,
                            crf,
                            &t2s_buf,
                            block_start,
                            &base_spans,
                            &mut scratch.crf,
                            target_vec,
                        );
                        scratch.temp_spans = base_spans;
                    } else if use_hmm {
                        cut_block_dag_hmm_fast(
                            dict,
                            hmm,
                            &t2s_buf,
                            block_start,
                            char_offsets_ready,
                            scratch,
                            target_vec,
                        );
                    } else {
                        cut_block_dag_no_hmm_fast(
                            dict,
                            &t2s_buf,
                            block_start,
                            char_offsets_ready,
                            scratch,
                            target_vec,
                        );
                    }
                    if let Some(p) = primary {
                        for sp in &p {
                            if sp.kind == TokenKind::Word {
                                let rel_s = (sp.start as usize) - block_start;
                                let rel_e = (sp.end as usize) - block_start;
                                emit_search_subwords(
                                    dict,
                                    &t2s_buf[rel_s..rel_e],
                                    sp.start as usize,
                                    out,
                                );
                            }
                            out.push(*sp);
                        }
                        scratch.temp_spans = p;
                    }
                    scratch.t2s_buf = t2s_buf;
                } else {
                    if cut_all {
                        cut_block_all(dict, block, block_start, scratch, target_vec);
                    } else if use_crf {
                        let mut base_spans = std::mem::take(&mut scratch.temp_spans);
                        base_spans.clear();
                        if use_hmm {
                            cut_block_dag_hmm_fast(
                                dict,
                                hmm,
                                block,
                                block_start,
                                char_offsets_ready,
                                scratch,
                                &mut base_spans,
                            );
                        } else {
                            cut_block_dag_no_hmm_fast(
                                dict,
                                block,
                                block_start,
                                char_offsets_ready,
                                scratch,
                                &mut base_spans,
                            );
                        }
                        cut_block_crf(
                            dict,
                            crf,
                            block,
                            block_start,
                            &base_spans,
                            &mut scratch.crf,
                            target_vec,
                        );
                        scratch.temp_spans = base_spans;
                    } else if use_hmm {
                        cut_block_dag_hmm_fast(
                            dict,
                            hmm,
                            block,
                            block_start,
                            char_offsets_ready,
                            scratch,
                            target_vec,
                        );
                    } else {
                        cut_block_dag_no_hmm_fast(
                            dict,
                            block,
                            block_start,
                            char_offsets_ready,
                            scratch,
                            target_vec,
                        );
                    }
                    if let Some(p) = primary {
                        for sp in &p {
                            if sp.kind == TokenKind::Word {
                                emit_search_subwords(dict, sp.as_str(text), sp.start as usize, out);
                            }
                            out.push(*sp);
                        }
                        scratch.temp_spans = p;
                    }
                }

                if let Some(h) = cache_miss_hash {
                    scratch.clause_cache.insert(
                        h,
                        block.as_bytes(),
                        cache_flags,
                        dict_gen,
                        block_start,
                        &out[out_before..],
                    );
                }
            }
            ScriptClass::Katakana => {
                let start = i;
                i += clen;
                while i < len {
                    let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                    if next_cls != ScriptClass::Katakana {
                        break;
                    }
                    i += step;
                }
                out.push(TokenSpan {
                    start: start as u32,
                    end: i as u32,
                    kind: TokenKind::Word,
                });
            }
            ScriptClass::Hiragana => {
                let start = i;
                i += clen;
                while i < len {
                    let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                    if next_cls != ScriptClass::Hiragana {
                        break;
                    }
                    i += step;
                }
                emit_hiragana_run(&text[start..i], start, out);
            }
            ScriptClass::Hangul => {
                let start = i;
                i += clen;
                while i < len {
                    let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                    if next_cls != ScriptClass::Hangul {
                        break;
                    }
                    i += step;
                }
                if cut_search {
                    emit_search_subwords(dict, &text[start..i], start, out);
                }
                out.push(TokenSpan {
                    start: start as u32,
                    end: i as u32,
                    kind: TokenKind::Word,
                });
            }
            ScriptClass::Other => {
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
}

/// Single-pass reverse DP shortest-path routing over `block`.
/// When `char_offsets_ready` is true, `scratch.char_offsets` was already fused
/// into the initial forward scan (eliminating a full pass over `block`).
fn build_dag_and_route_inner(
    dict: &DictView<'_>,
    block: &str,
    scratch: &mut SegmenterScratch,
    char_offsets_ready: bool,
) {
    let bytes = block.as_bytes();
    let n_bytes = bytes.len();

    if !char_offsets_ready {
        scratch.char_offsets.clear();
        let mut pos = 0usize;
        while pos < n_bytes {
            scratch.char_offsets.push(pos);
            pos += utf8_char_len(unsafe { *bytes.get_unchecked(pos) });
        }
        scratch.char_offsets.push(n_bytes);
    }
    let n_chars = scratch.char_offsets.len() - 1;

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

fn build_dag_and_route(dict: &DictView<'_>, block: &str, scratch: &mut SegmenterScratch) {
    build_dag_and_route_inner(dict, block, scratch, false);
}

fn cut_block_dag_no_hmm_fast(
    dict: &DictView<'_>,
    block: &str,
    base_byte: usize,
    char_offsets_ready: bool,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    build_dag_and_route_inner(dict, block, scratch, char_offsets_ready);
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

fn cut_block_dag_hmm_fast(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    block: &str,
    base_byte: usize,
    char_offsets_ready: bool,
    scratch: &mut SegmenterScratch,
    out: &mut Vec<TokenSpan>,
) {
    build_dag_and_route_inner(dict, block, scratch, char_offsets_ready);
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
        } else if buf.is_ascii() {
            // Fast path: contiguous ASCII run inside mixed HanBlock (e.g. "Rust", "PostgreSQL19", "BM25")
            // needs zero dictionary lookup and zero HMM Viterbi!
            out.push(TokenSpan {
                start: (base_byte + bs) as u32,
                end: (base_byte + be) as u32,
                kind: classify_span_kind(buf),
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
                    kind: classify_block_token_kind(tok),
                });
                old_end = next_b;
            }
            continue;
        }

        let has_longer = matches.iter().any(|&e| e > next_b);
        for &end_b in &matches {
            if end_b == next_b && (start_b < old_end || has_longer) {
                continue;
            }
            let tok = &block[start_b..end_b];
            out.push(TokenSpan {
                start: (base_byte + start_b) as u32,
                end: (base_byte + end_b) as u32,
                kind: classify_block_token_kind(tok),
            });
            if end_b > old_end {
                old_end = end_b;
            }
        }
    }
}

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
#[allow(clippy::too_many_arguments)]
pub fn pos_segment(
    dict: &DictView<'_>,
    pos_model: &PosModel,
    t2s: &T2sTable,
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
        if alpha_num && bytes[i].is_ascii_digit() {
            let (dlen, _, _) = match_cjk_date_components(bytes, i);
            if dlen > 0 {
                out.push(PosSpan {
                    start: i as u32,
                    end: (i + dlen) as u32,
                    pos: "t".to_string(),
                    kind: TokenKind::Word,
                });
                i += dlen;
                continue;
            }
        }
        let (cls, clen) = classify_char_script(text, bytes, i, alpha_num);
        match cls {
            ScriptClass::HanBlock => {
                let block_start = i;
                let mut has_non_ascii = bytes[i] >= 0x80;
                i += clen;
                while i < len {
                    if alpha_num
                        && bytes[i].is_ascii_digit()
                        && match_cjk_date_components(bytes, i).0 > 0
                    {
                        break;
                    }
                    let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                    if next_cls != ScriptClass::HanBlock {
                        break;
                    }
                    if bytes[i] >= 0x80 {
                        has_non_ascii = true;
                    }
                    i += step;
                }
                let raw_block = &text[block_start..i];
                if !has_non_ascii {
                    let kind = classify_span_kind(raw_block);
                    let pos = pos_model.classify_token(dict, raw_block).to_string();
                    out.push(PosSpan {
                        start: block_start as u32,
                        end: i as u32,
                        pos,
                        kind,
                    });
                    continue;
                }

                let simp_owned;
                let block = if t2s.has_traditional(raw_block) {
                    simp_owned = t2s.convert(raw_block);
                    simp_owned.as_str()
                } else {
                    raw_block
                };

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
                            kind: classify_block_token_kind(buf),
                        });
                    } else if use_hmm && !dict.has_freq(buf) {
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
                                            kind: classify_block_token_kind(tok),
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
                                kind: classify_block_token_kind(tok),
                            });
                        }
                    }
                };

                while x < n_bytes {
                    let y = unsafe { *scratch.route_next.get_unchecked(x) } as usize;
                    let word = &block[x..y];
                    let is_single = (y - x) == utf8_char_len(block.as_bytes()[x]);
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
                            kind: classify_block_token_kind(word),
                        });
                    }
                    x = y;
                }
                if let Some(bs) = buf_start {
                    flush_pos_buf(bs, n_bytes, buf_chars, &mut scratch.pos, &mut out);
                }
            }
            ScriptClass::Katakana | ScriptClass::Hangul => {
                let start = i;
                i += clen;
                while i < len {
                    let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                    if next_cls != cls {
                        break;
                    }
                    i += step;
                }
                out.push(PosSpan {
                    start: start as u32,
                    end: i as u32,
                    pos: "n".to_string(),
                    kind: TokenKind::Word,
                });
            }
            ScriptClass::Hiragana => {
                let start = i;
                i += clen;
                while i < len {
                    let (next_cls, step) = classify_char_script(text, bytes, i, alpha_num);
                    if next_cls != ScriptClass::Hiragana {
                        break;
                    }
                    i += step;
                }
                let mut spans = Vec::new();
                emit_hiragana_run(&text[start..i], start, &mut spans);
                for sp in spans {
                    let w = sp.as_str(text);
                    let pos = if w.chars().count() == 1 && is_jp_particle(w.chars().next().unwrap())
                    {
                        "uj"
                    } else {
                        "n"
                    };
                    out.push(PosSpan {
                        start: sp.start,
                        end: sp.end,
                        pos: pos.to_string(),
                        kind: sp.kind,
                    });
                }
            }
            ScriptClass::Other => {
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
    }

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

/// Calculate the suggested frequency to make `word` be segmented as a single token.
pub fn suggest_freq(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    t2s: &T2sTable,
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
        &crate::gse::CRF_MODEL,
        t2s,
        word,
        CutMode::DagNoHmm,
        false,
        true,
        false,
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
