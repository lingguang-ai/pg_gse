//! 4-Tier Hyper-Speed Zero-Copy Static Dictionary + Dynamic Custom Overlay.
//!
//! Hot segmentation path touches ONLY `.rodata` read-only pages (0 MB heap/conn):
//! - Tier 1: `first_char_table` (`[FirstCharEntry; 20992]`, 168 KB, L2 resident)
//! - Tier 2: `bigram_table` (`[BigramSlot; 524288]`, 4.19 MB, 34% load Fibonacci hash)
//!   and `ext_table` (`[BigramExt; ~104k]`, 833 KB)
//! - Tier 3: `suffix34` (`[Suffix34; ~216k]`, 1.73 MB flat 3- & 4-char CJK words)
//! - Tier 4: `long_dat` (~7,100 5+ char & non-CJK words, inline f32 `log_prob`)
//!
//! Cold `lookup_dat` + `WordMeta` (for `find()` / `pos()` / `suggest_freq()`) live at
//! the tail of `base_dict.bin` and are never paged into CPU cache during hot cuts.

use rustc_hash::{FxHashMap, FxHashSet};

const CJK_BMP_START: u32 = 0x4E00;
const CJK_BMP_END: u32 = 0x9FFF;
const CJK_BMP_LEN: usize = (CJK_BMP_END - CJK_BMP_START + 1) as usize;
const BIGRAM_SHIFT: u32 = 32 - 19; // 524,288 = 2^19 (34% load, ~1.15 avg probes!)

/// A single Double-Array Trie node (8 bytes, little-endian).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DatNode {
    pub base: i32,
    pub check: i32,
}

/// Tier 1 direct-indexed entry for a CJK BMP character (`U+4E00..=U+9FFF`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FirstCharEntry {
    pub single_log_prob: f32,
    /// Bit 0: has 2+ char pure-CJK continuation; Bit 1: has mixed CJK+non-CJK continuation.
    pub flags: u32,
}

/// Tier 2 flat open-addressed Fibonacci hash slot (8 bytes -> 8 slots per cache line).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BigramSlot {
    /// Packed `((c0 - 0x4E00) << 15) | (c1 - 0x4E00)`, or `u32::MAX` if empty.
    pub key: u32,
    /// `< 0`: pure 2-char word (`f32::from_bits(val as u32)` = exact `log_prob`, no 3+ ext).
    /// `>= 0`: index into `ext_table` (has 3+ char continuations in `seg_dat`).
    pub val: i32,
}

/// Tier 2b extension record for bigrams that also have 3+ char dictionary words.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BigramExt {
    pub bigram_log_prob: f32,
    /// Bits 0..20 = start index in `suffix34`, bits 20..31 = count, bit 31 = has_long (5+ char).
    pub meta: u32,
}

/// Tier 3 flat contiguous suffix entry for ALL 3-char and 4-char pure-CJK words (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Suffix34 {
    /// `((c2 - 0x4E00) << 15) | (c3 - 0x4E00)` for 4-char, or `((c2 - 0x4E00) << 15) | 0x7FFF` for 3-char.
    pub key: u32,
    pub log_prob: f32,
}

/// Cold word metadata record (8 bytes, little-endian).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WordMeta {
    pub freq: u32,
    pub pos_id: u16,
    pub _pad: u16,
}

/// Decode a 3-byte UTF-8 sequence starting at `bytes[off]` into a Unicode scalar value.
///
/// # Safety
/// Caller must ensure `off + 2 < bytes.len()` and `bytes[off..=off + 2]` is a valid
/// 3-byte UTF-8 sequence (e.g., lead byte in `0xE4..=0xE9`).
#[inline(always)]
pub unsafe fn decode_3byte_utf8_unchecked(bytes: &[u8], off: usize) -> u32 {
    let b0 = *bytes.get_unchecked(off) as u32;
    let b1 = *bytes.get_unchecked(off + 1) as u32;
    let b2 = *bytes.get_unchecked(off + 2) as u32;
    ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
}

#[inline(always)]
fn bigram_hash(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9) >> BIGRAM_SHIFT) as usize
}

/// Zero-copy view over a Static Double-Array Trie in `.rodata`.
#[derive(Clone, Copy)]
pub struct StaticDat {
    nodes: &'static [DatNode],
}

impl StaticDat {
    pub fn from_aligned_bytes(bytes: &'static [u8], node_count: usize) -> Self {
        let expected_bytes = node_count * std::mem::size_of::<DatNode>();
        assert!(
            bytes.len() >= expected_bytes,
            "StaticDat truncated: {} < {}",
            bytes.len(),
            expected_bytes
        );
        #[allow(clippy::manual_is_multiple_of)]
        {
            assert!(
                (bytes.as_ptr() as usize) % std::mem::align_of::<DatNode>() == 0,
                "StaticDat misaligned"
            );
        }
        #[cfg(target_endian = "little")]
        let nodes =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const DatNode, node_count) };
        #[cfg(not(target_endian = "little"))]
        compile_error!("pg_gse StaticDat zero-copy requires a little-endian target");
        Self { nodes }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Exact lookup for ID-encoded DATs (`base = -(word_id + 1)`).
    #[inline(always)]
    pub fn get(&self, key: &[u8]) -> Option<u32> {
        let raw = self.get_raw_from(0, key)?;
        Some((-raw - 1) as u32)
    }

    /// Exact lookup returning raw negative leaf payload from an arbitrary starting state.
    #[inline(always)]
    pub fn get_raw_from(&self, mut state: usize, key: &[u8]) -> Option<i32> {
        let nodes = self.nodes;
        let n_len = nodes.len();
        if n_len == 0 || key.is_empty() {
            return None;
        }
        for &b in key {
            let base = unsafe { nodes.get_unchecked(state).base };
            if base < 0 {
                return None;
            }
            let next = (base as usize) + (b as usize) + 1;
            if next >= n_len {
                return None;
            }
            let check = unsafe { nodes.get_unchecked(next).check };
            if check != state as i32 {
                return None;
            }
            state = next;
        }
        let base = unsafe { nodes.get_unchecked(state).base };
        if base < 0 {
            return Some(base);
        }
        let leaf = base as usize;
        if leaf < n_len {
            let leaf_node = unsafe { *nodes.get_unchecked(leaf) };
            if leaf_node.check == state as i32 && leaf_node.base < 0 {
                return Some(leaf_node.base);
            }
        }
        None
    }

    /// Hyper-fast prefix search starting from `start_state` (e.g. byte 6 after a
    /// Tier 2 bigram jump!), yielding `(base_offset + consumed_len, f32_log_prob)`
    /// directly from inline leaf payloads with unrolled 3-byte UTF-8 transitions!
    #[inline(always)]
    pub fn common_prefix_logprob_from<F>(
        &self,
        mut state: usize,
        bytes: &[u8],
        base_offset: usize,
        mut f: F,
    ) where
        F: FnMut(usize, f32),
    {
        let nodes = self.nodes;
        let n_len = nodes.len();
        let b_len = bytes.len();
        let mut i: usize = 0;

        while i < b_len {
            let b0 = unsafe { *bytes.get_unchecked(i) };
            if b0 >= 0xE0 && i + 2 < b_len {
                // Unrolled 3-byte UTF-8 CJK transition: zero mid-char leaf checks!
                let base0 = unsafe { nodes.get_unchecked(state).base };
                if base0 < 0 {
                    break;
                }
                let s1 = (base0 as usize) + (b0 as usize) + 1;
                if s1 >= n_len {
                    break;
                }
                let n1 = unsafe { *nodes.get_unchecked(s1) };
                if n1.check != state as i32 || n1.base < 0 {
                    break;
                }
                let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                let s2 = (n1.base as usize) + (b1 as usize) + 1;
                if s2 >= n_len {
                    break;
                }
                let n2 = unsafe { *nodes.get_unchecked(s2) };
                if n2.check != s1 as i32 || n2.base < 0 {
                    break;
                }
                let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                let s3 = (n2.base as usize) + (b2 as usize) + 1;
                if s3 >= n_len {
                    break;
                }
                let n3 = unsafe { *nodes.get_unchecked(s3) };
                if n3.check != s2 as i32 {
                    break;
                }
                state = s3;
                i += 3;

                let next_base = n3.base;
                if next_base < 0 {
                    f(base_offset + i, f32::from_bits(next_base as u32));
                    break;
                }
                let leaf = next_base as usize;
                if leaf < n_len {
                    let leaf_node = unsafe { *nodes.get_unchecked(leaf) };
                    if leaf_node.check == state as i32 && leaf_node.base < 0 {
                        f(base_offset + i, f32::from_bits(leaf_node.base as u32));
                    }
                }
            } else {
                // ASCII / 2-byte / 4-byte UTF-8 transition.
                let base = unsafe { nodes.get_unchecked(state).base };
                if base < 0 {
                    break;
                }
                let next = (base as usize) + (b0 as usize) + 1;
                if next >= n_len {
                    break;
                }
                let next_node = unsafe { *nodes.get_unchecked(next) };
                if next_node.check != state as i32 {
                    break;
                }
                state = next;
                i += 1;

                let next_base = next_node.base;
                if next_base < 0 {
                    f(base_offset + i, f32::from_bits(next_base as u32));
                    break;
                }
                if i == b_len || (unsafe { *bytes.get_unchecked(i) } & 0xC0) != 0x80 {
                    let leaf = next_base as usize;
                    if leaf < n_len {
                        let leaf_node = unsafe { *nodes.get_unchecked(leaf) };
                        if leaf_node.check == state as i32 && leaf_node.base < 0 {
                            f(base_offset + i, f32::from_bits(leaf_node.base as u32));
                        }
                    }
                }
            }
        }
    }
}

/// Zero-copy 4-tier base dictionary compiled from `data/dict.txt.gz` (v4).
/// Total hot working set: ~7.0 MB (168 KB first_char + 4.19 MB bigrams + 833 KB ext + 1.73 MB suffix34 + ~200 KB long_dat).
pub struct BaseDict {
    first_char: &'static [FirstCharEntry],
    bigrams: &'static [BigramSlot],
    bigram_mask: usize,
    ext_table: &'static [BigramExt],
    suffix34: &'static [Suffix34],
    long_dat: StaticDat,
    /// 128-bit mask of ASCII bytes that start at least one entry in `long_dat`.
    ascii_start_mask: u128,
    // Cold region (only touched by `find()`, `pos()`, `suggest_freq()`)
    lookup_dat: StaticDat,
    log_probs: &'static [f32],
    meta: &'static [WordMeta],
    pos_offsets: &'static [u32],
    pos_blob: &'static [u8],
    pub total_freq: f64,
    pub log_total: f64,
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_f64_le(b: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

impl BaseDict {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(&bytes[0..4], b"GSED", "invalid base_dict.bin magic");
        let version = read_u32_le(bytes, 4);
        assert_eq!(version, 4, "unsupported base_dict.bin version");
        let long_dat_len = read_u32_le(bytes, 8) as usize;
        let lookup_dat_len = read_u32_le(bytes, 12) as usize;
        let word_count = read_u32_le(bytes, 16) as usize;
        let bigram_cap = read_u32_le(bytes, 20) as usize;
        let ext_count = read_u32_le(bytes, 24) as usize;
        let suffix34_count = read_u32_le(bytes, 28) as usize;
        let pos_count = read_u32_le(bytes, 32) as usize;
        let pos_blob_len = read_u32_le(bytes, 36) as usize;
        let total_freq = read_f64_le(bytes, 40);
        let log_total = read_f64_le(bytes, 48);

        let mut off = 56;
        let first_char = unsafe {
            std::slice::from_raw_parts(
                bytes.as_ptr().add(off) as *const FirstCharEntry,
                CJK_BMP_LEN,
            )
        };
        off += CJK_BMP_LEN * std::mem::size_of::<FirstCharEntry>();

        let bigrams = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const BigramSlot, bigram_cap)
        };
        off += bigram_cap * std::mem::size_of::<BigramSlot>();

        let ext_table = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const BigramExt, ext_count)
        };
        off += ext_count * std::mem::size_of::<BigramExt>();

        let suffix34 = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const Suffix34, suffix34_count)
        };
        off += suffix34_count * std::mem::size_of::<Suffix34>();

        let long_dat_bytes = long_dat_len * std::mem::size_of::<DatNode>();
        let long_dat =
            StaticDat::from_aligned_bytes(&bytes[off..off + long_dat_bytes], long_dat_len);
        off += long_dat_bytes;

        // Cold region
        #[allow(clippy::manual_is_multiple_of)]
        {
            assert!((bytes.as_ptr() as usize + off) % 4 == 0);
        }
        let pos_offsets = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, pos_count + 1)
        };
        off = align_up(off + (pos_count + 1) * 4, 8);

        let pos_blob = &bytes[off..off + pos_blob_len];
        off = align_up(off + pos_blob_len, 8);

        let lookup_dat_bytes = lookup_dat_len * std::mem::size_of::<DatNode>();
        let lookup_dat =
            StaticDat::from_aligned_bytes(&bytes[off..off + lookup_dat_bytes], lookup_dat_len);
        off += lookup_dat_bytes;

        let log_probs = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const f32, word_count)
        };
        off = align_up(off + word_count * 4, 8);

        let meta = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const WordMeta, word_count)
        };

        // Precompute 128-bit mask of ASCII starting bytes present in `long_dat` (1-cycle reject!).
        let mut ascii_start_mask = 0u128;
        if !long_dat.is_empty() {
            let root_base = long_dat.nodes[0].base;
            if root_base >= 0 {
                for b in 0u8..128 {
                    let next = (root_base as usize) + (b as usize) + 1;
                    if next < long_dat.nodes.len() && long_dat.nodes[next].check == 0 {
                        ascii_start_mask |= 1u128 << b;
                    }
                }
            }
        }

        Self {
            first_char,
            bigrams,
            bigram_mask: bigram_cap - 1,
            ext_table,
            suffix34,
            long_dat,
            ascii_start_mask,
            lookup_dat,
            log_probs,
            meta,
            pos_offsets,
            pos_blob,
            total_freq,
            log_total,
        }
    }

    #[inline]
    pub fn word_count(&self) -> usize {
        self.meta.len()
    }

    #[inline]
    pub fn log_prob(&self, word_id: u32) -> f32 {
        unsafe { *self.log_probs.get_unchecked(word_id as usize) }
    }

    #[inline]
    pub fn meta(&self, word_id: u32) -> WordMeta {
        unsafe { *self.meta.get_unchecked(word_id as usize) }
    }

    #[inline]
    pub fn pos_str(&self, pos_id: u16) -> &'static str {
        let idx = pos_id as usize;
        if idx + 1 >= self.pos_offsets.len() {
            return "";
        }
        let s = self.pos_offsets[idx] as usize;
        let e = self.pos_offsets[idx + 1] as usize;
        unsafe { std::str::from_utf8_unchecked(&self.pos_blob[s..e]) }
    }

    #[inline]
    pub fn find(&self, word: &str) -> Option<(u32, WordMeta)> {
        let id = self.lookup_dat.get(word.as_bytes())?;
        Some((id, self.meta[id as usize]))
    }

    /// O(1) Tier 2 Fibonacci hash lookup for a packed CJK BMP bigram key.
    #[inline(always)]
    fn lookup_bigram(&self, key: u32) -> Option<i32> {
        let mask = self.bigram_mask;
        let mut slot = bigram_hash(key) & mask;
        loop {
            let entry = unsafe { *self.bigrams.get_unchecked(slot) };
            if entry.key == key {
                return Some(entry.val);
            }
            if entry.key == u32::MAX {
                return None;
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Scan the flat sorted `suffix34` slice (avg 2.1 entries = 1 cache line!)
    /// matching 3-char (`c2`) and 4-char (`c2, c3`) CJK BMP continuations.
    #[inline(always)]
    fn scan_suffix34<F>(&self, start: usize, count: usize, bytes: &[u8], f: &mut F)
    where
        F: FnMut(usize, f32),
    {
        if count == 0 || bytes.len() < 9 {
            return;
        }
        let b6 = unsafe { *bytes.get_unchecked(6) };
        if !(0xE4..=0xE9).contains(&b6) {
            return;
        }
        let cp2 = unsafe { decode_3byte_utf8_unchecked(bytes, 6) };
        if !(CJK_BMP_START..=CJK_BMP_END).contains(&cp2) {
            return;
        }
        let idx2 = cp2 - CJK_BMP_START;
        let k3 = (idx2 << 15) | 0x7FFF;
        let k4_opt = if bytes.len() >= 12 {
            let b9 = unsafe { *bytes.get_unchecked(9) };
            if (0xE4..=0xE9).contains(&b9) {
                let cp3 = unsafe { decode_3byte_utf8_unchecked(bytes, 9) };
                if (CJK_BMP_START..=CJK_BMP_END).contains(&cp3) {
                    Some((idx2 << 15) | (cp3 - CJK_BMP_START))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let slice = unsafe { self.suffix34.get_unchecked(start..start + count) };
        if count <= 10 {
            // Fast sequential cache-line scan (95%+ of all prefixes have <= 10 suffixes!)
            for entry in slice {
                let ek = entry.key;
                if ek > k3 {
                    break;
                }
                if ek == k3 {
                    f(9, entry.log_prob);
                } else if let Some(k4) = k4_opt {
                    if ek == k4 {
                        f(12, entry.log_prob);
                    }
                }
            }
        } else {
            // Binary search for high-fanout prefixes.
            let lo = slice.partition_point(|e| (e.key >> 15) < idx2);
            for entry in &slice[lo..] {
                let ek = entry.key;
                if ek > k3 {
                    break;
                }
                if ek == k3 {
                    f(9, entry.log_prob);
                } else if let Some(k4) = k4_opt {
                    if ek == k4 {
                        f(12, entry.log_prob);
                    }
                }
            }
        }
    }

    /// Hyper-fast 4-tier prefix search on `bytes`, invoking `f(end_byte_len, log_prob: f32)`
    /// for every matching base dictionary word with `freq > 0`.
    #[inline(always)]
    pub fn common_prefix_fast<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize, f32),
    {
        let len = bytes.len();
        if len == 0 {
            return;
        }
        let b0 = unsafe { *bytes.get_unchecked(0) };
        if (0xE4..=0xE9).contains(&b0) && len >= 3 {
            let cp0 = unsafe { decode_3byte_utf8_unchecked(bytes, 0) };
            if (CJK_BMP_START..=CJK_BMP_END).contains(&cp0) {
                let idx0 = (cp0 - CJK_BMP_START) as usize;
                let fc = unsafe { *self.first_char.get_unchecked(idx0) };
                if fc.single_log_prob.is_finite() {
                    f(3, fc.single_log_prob);
                }
                if fc.flags == 0 || len < 4 {
                    return;
                }
                let b3 = unsafe { *bytes.get_unchecked(3) };
                if (fc.flags & 1) != 0 && (0xE4..=0xE9).contains(&b3) && len >= 6 {
                    let cp1 = unsafe { decode_3byte_utf8_unchecked(bytes, 3) };
                    if (CJK_BMP_START..=CJK_BMP_END).contains(&cp1) {
                        let key = ((cp0 - CJK_BMP_START) << 15) | (cp1 - CJK_BMP_START);
                        if let Some(val) = self.lookup_bigram(key) {
                            if val < 0 {
                                f(6, f32::from_bits(val as u32));
                            } else {
                                let ext = unsafe { *self.ext_table.get_unchecked(val as usize) };
                                if ext.bigram_log_prob.is_finite() {
                                    f(6, ext.bigram_log_prob);
                                }
                                let start = (ext.meta & 0xF_FFFF) as usize;
                                let count = ((ext.meta >> 20) & 0x7FF) as usize;
                                self.scan_suffix34(start, count, bytes, &mut f);
                                if (ext.meta & (1u32 << 31)) != 0 && len > 6 {
                                    self.long_dat
                                        .common_prefix_logprob_from(0, bytes, 0, &mut f);
                                }
                            }
                        }
                        return;
                    }
                }
                if (fc.flags & 2) != 0 {
                    self.long_dat
                        .common_prefix_logprob_from(0, bytes, 0, &mut f);
                }
                return;
            }
        }
        if b0 < 0x80 && (self.ascii_start_mask & (1u128 << b0)) == 0 {
            return;
        }
        self.long_dat.common_prefix_logprob_from(0, bytes, 0, f);
    }

    /// Hyper-fast membership test (`freq > 0`) used by `CutSearch` subwords and HMM flush.
    #[inline(always)]
    pub fn has_freq_fast(&self, bytes: &[u8]) -> bool {
        let len = bytes.len();
        if len == 0 {
            return false;
        }
        let b0 = unsafe { *bytes.get_unchecked(0) };
        if (0xE4..=0xE9).contains(&b0) && len >= 3 {
            let cp0 = unsafe { decode_3byte_utf8_unchecked(bytes, 0) };
            if (CJK_BMP_START..=CJK_BMP_END).contains(&cp0) {
                if len == 3 {
                    let fc = unsafe {
                        *self
                            .first_char
                            .get_unchecked((cp0 - CJK_BMP_START) as usize)
                    };
                    return fc.single_log_prob.is_finite();
                }
                let b3 = unsafe { *bytes.get_unchecked(3) };
                if (0xE4..=0xE9).contains(&b3) && len >= 6 {
                    let cp1 = unsafe { decode_3byte_utf8_unchecked(bytes, 3) };
                    if (CJK_BMP_START..=CJK_BMP_END).contains(&cp1) {
                        let key = ((cp0 - CJK_BMP_START) << 15) | (cp1 - CJK_BMP_START);
                        let Some(val) = self.lookup_bigram(key) else {
                            return false;
                        };
                        if len == 6 {
                            return val < 0
                                || unsafe { self.ext_table.get_unchecked(val as usize) }
                                    .bigram_log_prob
                                    .is_finite();
                        }
                        if val < 0 {
                            return false;
                        }
                        let ext = unsafe { *self.ext_table.get_unchecked(val as usize) };
                        if len == 9 || len == 12 {
                            let b6 = unsafe { *bytes.get_unchecked(6) };
                            if (0xE4..=0xE9).contains(&b6) {
                                let cp2 = unsafe { decode_3byte_utf8_unchecked(bytes, 6) };
                                if (CJK_BMP_START..=CJK_BMP_END).contains(&cp2) {
                                    let idx2 = cp2 - CJK_BMP_START;
                                    let target = if len == 9 {
                                        (idx2 << 15) | 0x7FFF
                                    } else {
                                        let b9 = unsafe { *bytes.get_unchecked(9) };
                                        if !(0xE4..=0xE9).contains(&b9) {
                                            return self.long_dat.get_raw_from(0, bytes).is_some();
                                        }
                                        let cp3 = unsafe { decode_3byte_utf8_unchecked(bytes, 9) };
                                        if !(CJK_BMP_START..=CJK_BMP_END).contains(&cp3) {
                                            return self.long_dat.get_raw_from(0, bytes).is_some();
                                        }
                                        (idx2 << 15) | (cp3 - CJK_BMP_START)
                                    };
                                    let start = (ext.meta & 0xF_FFFF) as usize;
                                    let count = ((ext.meta >> 20) & 0x7FF) as usize;
                                    let slice = unsafe {
                                        self.suffix34.get_unchecked(start..start + count)
                                    };
                                    return if count <= 10 {
                                        slice.iter().any(|e| e.key == target)
                                    } else {
                                        slice.binary_search_by_key(&target, |e| e.key).is_ok()
                                    };
                                }
                            }
                        }
                        return (ext.meta & (1u32 << 31)) != 0
                            && self.long_dat.get_raw_from(0, bytes).is_some();
                    }
                }
            }
        }
        self.long_dat.get_raw_from(0, bytes).is_some()
    }
}

/* ========================================================================== *
 * Dynamic Custom Dictionary Overlay (fast compact byte-trie + delete mask)
 * ========================================================================== */

#[derive(Clone, Debug)]
pub struct CustomWordEntry {
    pub word: String,
    pub freq: f64,
    pub log_freq: f64,
    pub pos: String,
    pub base_id: Option<u32>,
}

#[derive(Default, Clone)]
struct OverlayNode {
    children: Vec<(u8, u32)>,
    entry_idx: Option<u32>,
}

/// Overlay holding user additions, frequency/POS overrides, and deletions on top
/// of the immutable [`BaseDict`].
#[derive(Clone)]
pub struct CustomDictOverlay {
    nodes: Vec<OverlayNode>,
    entries: Vec<CustomWordEntry>,
    /// UTF-8 bytes of base words that are overridden or deleted in this overlay,
    /// so the 3-tier hot lookup can skip them cleanly without touching cold `lookup_dat`.
    masked_bytes: FxHashSet<Box<[u8]>>,
    deleted_words: FxHashSet<String>,
    entry_map: FxHashMap<String, u32>,
    pub delta_freq: f64,
    /// Monotonic local generation bumped on every overlay replacement (used for clause cache).
    pub generation: u64,
}

impl Default for CustomDictOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl CustomDictOverlay {
    pub fn new() -> Self {
        Self {
            nodes: vec![OverlayNode::default()],
            entries: Vec::new(),
            masked_bytes: FxHashSet::default(),
            deleted_words: FxHashSet::default(),
            entry_map: FxHashMap::default(),
            delta_freq: 0.0,
            generation: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.deleted_words.is_empty()
    }

    #[inline]
    pub fn custom_word_count(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn deleted_word_count(&self) -> usize {
        self.deleted_words.len()
    }

    pub fn from_rows<'a, I>(base: &BaseDict, rows: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, f64, &'a str, bool)>,
    {
        let mut ov = Self::new();
        for (word, freq, pos, enabled) in rows {
            let word = word.trim();
            if word.is_empty() {
                continue;
            }
            if !enabled || freq <= 0.0 {
                ov.delete_word(base, word);
            } else {
                ov.upsert_word(base, word, freq, pos);
            }
        }
        ov
    }

    pub fn upsert_word(&mut self, base: &BaseDict, word: &str, freq: f64, pos: &str) {
        if word.is_empty() || freq <= 0.0 {
            return;
        }
        if self.deleted_words.remove(word) {
            if let Some((_, rec)) = base.find(word) {
                self.delta_freq += rec.freq as f64;
                self.masked_bytes.remove(word.as_bytes());
            }
        }

        if let Some(&idx) = self.entry_map.get(word) {
            let e = &mut self.entries[idx as usize];
            self.delta_freq += freq - e.freq;
            e.freq = freq;
            e.log_freq = freq.max(1.0).ln();
            if !pos.is_empty() {
                e.pos = pos.to_string();
            }
            return;
        }

        let base_match = base.find(word);
        let base_id = base_match.map(|(id, _)| id);
        let base_freq = base_match.map(|(_, r)| r.freq as f64).unwrap_or(0.0);
        let resolved_pos = if !pos.is_empty() {
            pos.to_string()
        } else if let Some((_, rec)) = base_match {
            base.pos_str(rec.pos_id).to_string()
        } else {
            "n".to_string()
        };

        if base_id.is_some() {
            self.masked_bytes
                .insert(word.as_bytes().to_vec().into_boxed_slice());
        }
        self.delta_freq += freq - base_freq;

        let entry_idx = self.entries.len() as u32;
        self.entries.push(CustomWordEntry {
            word: word.to_string(),
            freq,
            log_freq: freq.max(1.0).ln(),
            pos: resolved_pos,
            base_id,
        });
        self.entry_map.insert(word.to_string(), entry_idx);
        self.insert_trie(word.as_bytes(), entry_idx);
    }

    pub fn delete_word(&mut self, base: &BaseDict, word: &str) {
        if word.is_empty() {
            return;
        }
        if let Some(&idx) = self.entry_map.get(word) {
            let e = &mut self.entries[idx as usize];
            if e.freq > 0.0 {
                self.delta_freq -= e.freq;
                e.freq = 0.0;
                e.log_freq = f64::NEG_INFINITY;
            }
        }
        if self.deleted_words.insert(word.to_string()) {
            if let Some((_, rec)) = base.find(word) {
                if self
                    .masked_bytes
                    .insert(word.as_bytes().to_vec().into_boxed_slice())
                {
                    self.delta_freq -= rec.freq as f64;
                }
            }
        }
    }

    fn insert_trie(&mut self, bytes: &[u8], entry_idx: u32) {
        let mut cur = 0usize;
        for &b in bytes {
            let res = self.nodes[cur]
                .children
                .binary_search_by_key(&b, |&(ch, _)| ch);
            match res {
                Ok(pos) => {
                    cur = self.nodes[cur].children[pos].1 as usize;
                }
                Err(ins) => {
                    let next_idx = self.nodes.len() as u32;
                    self.nodes.push(OverlayNode::default());
                    self.nodes[cur].children.insert(ins, (b, next_idx));
                    cur = next_idx as usize;
                }
            }
        }
        self.nodes[cur].entry_idx = Some(entry_idx);
    }

    #[inline]
    pub fn common_prefix_search<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize, &CustomWordEntry),
    {
        if self.entries.is_empty() || bytes.is_empty() {
            return;
        }
        let mut cur = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            let children = &self.nodes[cur].children;
            let next = if children.len() <= 8 {
                children.iter().find(|&&(ch, _)| ch == b).map(|&(_, id)| id)
            } else {
                children
                    .binary_search_by_key(&b, |&(ch, _)| ch)
                    .ok()
                    .map(|p| children[p].1)
            };
            match next {
                Some(id) => cur = id as usize,
                None => break,
            }
            if let Some(entry_idx) = self.nodes[cur].entry_idx {
                let entry = &self.entries[entry_idx as usize];
                if entry.freq > 0.0 {
                    f(i + 1, entry);
                }
            }
        }
    }
}

/* ========================================================================== *
 * Unified DictView (3-Tier BaseDict + CustomDictOverlay)
 * ========================================================================== */

#[derive(Clone, Debug)]
pub struct FoundWord<'a> {
    pub freq: f64,
    pub log_prob: f64,
    pub pos: &'a str,
    pub source: &'static str,
}

#[derive(Clone, Copy)]
pub struct DictView<'a> {
    pub base: &'a BaseDict,
    pub overlay: &'a CustomDictOverlay,
    pub effective_total: f64,
    pub effective_log_total: f64,
    pub base_log_shift: f64,
}

impl<'a> DictView<'a> {
    #[inline]
    pub fn new(base: &'a BaseDict, overlay: &'a CustomDictOverlay) -> Self {
        if overlay.is_empty() {
            Self {
                base,
                overlay,
                effective_total: base.total_freq,
                effective_log_total: base.log_total,
                base_log_shift: 0.0,
            }
        } else {
            let effective_total = (base.total_freq + overlay.delta_freq).max(1.0);
            let effective_log_total = effective_total.ln();
            Self {
                base,
                overlay,
                effective_total,
                effective_log_total,
                base_log_shift: base.log_total - effective_log_total,
            }
        }
    }

    #[inline]
    pub fn find(&self, word: &str) -> Option<FoundWord<'a>> {
        if !self.overlay.is_empty() {
            if self.overlay.deleted_words.contains(word) {
                return None;
            }
            if let Some(&idx) = self.overlay.entry_map.get(word) {
                let e = &self.overlay.entries[idx as usize];
                if e.freq > 0.0 {
                    return Some(FoundWord {
                        freq: e.freq,
                        log_prob: e.log_freq - self.effective_log_total,
                        pos: e.pos.as_str(),
                        source: "custom",
                    });
                }
                return None;
            }
        }
        let (id, meta) = self.base.find(word)?;
        if meta.freq == 0 {
            return None;
        }
        Some(FoundWord {
            freq: meta.freq as f64,
            log_prob: (self.base.log_prob(id) as f64) + self.base_log_shift,
            pos: self.base.pos_str(meta.pos_id),
            source: "base",
        })
    }

    #[inline]
    pub fn is_deleted(&self, word: &str) -> bool {
        self.overlay.deleted_words.contains(word)
    }

    #[inline(always)]
    pub fn has_freq(&self, word: &str) -> bool {
        if self.overlay.is_empty() {
            return self.base.has_freq_fast(word.as_bytes());
        }
        if self.overlay.deleted_words.contains(word) {
            return false;
        }
        if let Some(&idx) = self.overlay.entry_map.get(word) {
            return self.overlay.entries[idx as usize].freq > 0.0;
        }
        self.base.has_freq_fast(word.as_bytes())
    }

    /// Hyper-fast 3-tier prefix search yielding `(end_byte_len, log_prob: f32)`.
    #[inline(always)]
    pub fn common_prefix_matches_f32<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize, f32),
    {
        if self.overlay.is_empty() {
            self.base.common_prefix_fast(bytes, f);
        } else {
            let shift = self.base_log_shift as f32;
            let masked = &self.overlay.masked_bytes;
            let has_masked = !masked.is_empty();
            self.base.common_prefix_fast(bytes, |end_len, lp| {
                if has_masked && masked.contains(&bytes[..end_len]) {
                    return;
                }
                f(end_len, lp + shift);
            });
            let log_total = self.effective_log_total;
            self.overlay.common_prefix_search(bytes, |end_len, entry| {
                f(end_len, (entry.log_freq - log_total) as f32);
            });
        }
    }

    /// Visit all active prefix match end byte lengths (used by `CutAll`).
    #[inline(always)]
    pub fn common_prefix_ends<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize),
    {
        self.common_prefix_matches_f32(bytes, |end_len, _| f(end_len));
    }
}
