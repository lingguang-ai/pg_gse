//! Zero-copy Static Double-Array Trie (DAT) + Dynamic Custom Dictionary Overlay.
//!
//! The base Chinese dictionary (~349k words) is compiled at build time into an
//! 8-byte-aligned binary blob embedded in `.rodata`. Every PostgreSQL backend
//! shares the same read-only OS memory pages with sub-millisecond startup and
//! zero heap allocations for the base dictionary.
//!
//! User words from `pg_gse_custom_word` (additions, frequency/POS overrides, and
//! deletions) live in a tiny dynamic overlay trie that rebuilds in microseconds
//! whenever any session updates the table.

use rustc_hash::{FxHashMap, FxHashSet};

/// A single Double-Array Trie node (8 bytes, little-endian).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DatNode {
    pub base: i32,
    pub check: i32,
}

/// Cold word metadata record in `base_dict.bin` (8 bytes, little-endian).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WordMeta {
    pub freq: u32,
    pub pos_id: u16,
    pub _pad: u16,
}

/// Zero-copy view over a Static Double-Array Trie in `.rodata`.
#[derive(Clone, Copy)]
pub struct StaticDat {
    nodes: &'static [DatNode],
}

impl StaticDat {
    /// Construct from an 8-byte-aligned slice of raw little-endian bytes.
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

    /// Exact lookup of a UTF-8 byte key. Returns the associated `word_id`.
    #[inline(always)]
    pub fn get(&self, key: &[u8]) -> Option<u32> {
        let nodes = self.nodes;
        let n_len = nodes.len();
        if n_len == 0 || key.is_empty() {
            return None;
        }
        let mut state: usize = 0;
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
            return Some((-base - 1) as u32);
        }
        let leaf = base as usize;
        if leaf < n_len {
            let leaf_node = unsafe { *nodes.get_unchecked(leaf) };
            if leaf_node.check == state as i32 && leaf_node.base < 0 {
                return Some((-leaf_node.base - 1) as u32);
            }
        }
        None
    }

    /// Visit all prefix matches of `bytes` in ascending length order.
    /// Calls `f(end_byte_len, word_id)` for each matched dictionary word.
    ///
    /// Optimized for UTF-8: pure leaves match immediately and terminate, and
    /// internal-node `label == 0` checks are only performed on UTF-8 character
    /// boundaries (skipping continuation bytes `0x80..=0xBF`).
    #[inline(always)]
    pub fn common_prefix_search<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize, u32),
    {
        let nodes = self.nodes;
        let n_len = nodes.len();
        let b_len = bytes.len();
        if n_len == 0 || b_len == 0 {
            return;
        }
        let mut state: usize = 0;
        let mut i: usize = 0;
        while i < b_len {
            let base = unsafe { nodes.get_unchecked(state).base };
            if base < 0 {
                break;
            }
            let b = unsafe { *bytes.get_unchecked(i) };
            let next = (base as usize) + (b as usize) + 1;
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
                f(i, (-next_base - 1) as u32);
                break;
            }
            if i == b_len || (unsafe { *bytes.get_unchecked(i) } & 0xC0) != 0x80 {
                let leaf = next_base as usize;
                if leaf < n_len {
                    let leaf_node = unsafe { *nodes.get_unchecked(leaf) };
                    if leaf_node.check == state as i32 && leaf_node.base < 0 {
                        f(i, (-leaf_node.base - 1) as u32);
                    }
                }
            }
        }
    }
}

/// Zero-copy base dictionary compiled from `data/dict.txt.gz`.
/// Separates hot `log_probs` (~1.4 MB) from cold `meta` (freq + POS) for peak cache density.
pub struct BaseDict {
    dat: StaticDat,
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
        assert_eq!(version, 2, "unsupported base_dict.bin version");
        let dat_len = read_u32_le(bytes, 8) as usize;
        let word_count = read_u32_le(bytes, 12) as usize;
        let total_freq = read_f64_le(bytes, 16);
        let log_total = read_f64_le(bytes, 24);
        let pos_count = read_u32_le(bytes, 32) as usize;
        let pos_blob_len = read_u32_le(bytes, 36) as usize;

        let mut off = 40;
        let pos_offsets_bytes = (pos_count + 1) * 4;
        #[allow(clippy::manual_is_multiple_of)]
        {
            assert!((bytes.as_ptr() as usize + off) % 4 == 0);
        }
        let pos_offsets = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, pos_count + 1)
        };
        off = align_up(off + pos_offsets_bytes, 8);

        let pos_blob = &bytes[off..off + pos_blob_len];
        off = align_up(off + pos_blob_len, 8);

        let dat_bytes_len = dat_len * std::mem::size_of::<DatNode>();
        let dat = StaticDat::from_aligned_bytes(&bytes[off..off + dat_bytes_len], dat_len);
        off += dat_bytes_len;

        let lp_bytes_len = word_count * 4;
        assert!(bytes.len() >= off + lp_bytes_len);
        let log_probs = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const f32, word_count)
        };
        off = align_up(off + lp_bytes_len, 8);

        let meta_bytes_len = word_count * std::mem::size_of::<WordMeta>();
        assert!(bytes.len() >= off + meta_bytes_len);
        let meta = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const WordMeta, word_count)
        };

        Self {
            dat,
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
    pub fn dat(&self) -> StaticDat {
        self.dat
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
        // SAFETY: built from valid UTF-8 strings in build.rs.
        unsafe { std::str::from_utf8_unchecked(&self.pos_blob[s..e]) }
    }

    #[inline]
    pub fn find(&self, word: &str) -> Option<(u32, WordMeta)> {
        let id = self.dat.get(word.as_bytes())?;
        Some((id, self.meta[id as usize]))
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
    /// If this custom word overrides a base dictionary entry, store its base `word_id`.
    pub base_id: Option<u32>,
}

#[derive(Default, Clone)]
struct OverlayNode {
    /// Sorted `(byte, child_node_idx)`. Small fanout -> very cache-friendly.
    children: Vec<(u8, u32)>,
    /// Index into `CustomDictOverlay::entries` if a custom word ends here.
    entry_idx: Option<u32>,
}

/// Overlay holding user additions, frequency/POS overrides, and deletions on top
/// of the immutable [`BaseDict`].
#[derive(Clone)]
pub struct CustomDictOverlay {
    nodes: Vec<OverlayNode>,
    entries: Vec<CustomWordEntry>,
    /// Base `word_id`s that are overridden or deleted in this overlay, so prefix
    /// search on `BaseDict` skips them in O(1) without string hashing!
    masked_base_ids: FxHashSet<u32>,
    /// Deleted words (both base and non-base) for `find()` / diagnostics.
    deleted_words: FxHashSet<String>,
    /// Lookup map `word -> entry_idx` for O(1) `find()`.
    entry_map: FxHashMap<String, u32>,
    /// Net frequency change relative to `BaseDict::total_freq`.
    pub delta_freq: f64,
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
            masked_base_ids: FxHashSet::default(),
            deleted_words: FxHashSet::default(),
            entry_map: FxHashMap::default(),
            delta_freq: 0.0,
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

    #[inline]
    pub fn is_base_masked(&self, base_id: u32) -> bool {
        !self.masked_base_ids.is_empty() && self.masked_base_ids.contains(&base_id)
    }

    /// Build a fresh overlay from `(word, freq, pos, enabled)` rows.
    ///
    /// Rows with `enabled == false` or `freq <= 0.0` suppress/delete that word
    /// (including words from the built-in base dictionary).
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

    /// Add or override a word in the overlay.
    pub fn upsert_word(&mut self, base: &BaseDict, word: &str, freq: f64, pos: &str) {
        if word.is_empty() || freq <= 0.0 {
            return;
        }
        // If previously marked deleted, undo deletion.
        if self.deleted_words.remove(word) {
            if let Some((base_id, rec)) = base.find(word) {
                self.delta_freq += rec.freq as f64;
                self.masked_base_ids.remove(&base_id);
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

        if let Some(id) = base_id {
            self.masked_base_ids.insert(id);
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

    /// Suppress/delete a word (whether from base dict or previously added).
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
            if let Some((base_id, rec)) = base.find(word) {
                if self.masked_base_ids.insert(base_id) {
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
    pub fn get_entry(&self, idx: u32) -> &CustomWordEntry {
        &self.entries[idx as usize]
    }

    /// Visit all active (non-deleted) custom prefix matches of `bytes`.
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
 * Unified DictView (BaseDict + CustomDictOverlay)
 * ========================================================================== */

#[derive(Clone, Debug)]
pub struct FoundWord<'a> {
    pub freq: f64,
    pub log_prob: f64,
    pub pos: &'a str,
    pub source: &'static str, // "base" or "custom"
}

/// Unified read-only view combining the static base dictionary and the active
/// custom dictionary overlay.
#[derive(Clone, Copy)]
pub struct DictView<'a> {
    pub base: &'a BaseDict,
    pub overlay: &'a CustomDictOverlay,
    pub effective_total: f64,
    pub effective_log_total: f64,
    /// `base.log_total - effective_log_total`: added to `WordRecord.log_prob`
    /// so we never compute `ln()` inside the DP loop.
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

    /// Look up exact word in overlay first, then base dict (respecting deletions).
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

    /// Check whether `word` was explicitly deleted/suppressed by the custom overlay.
    #[inline]
    pub fn is_deleted(&self, word: &str) -> bool {
        self.overlay.deleted_words.contains(word)
    }

    /// Ultra-fast check if `word` exists with `freq > 0` (used in `CutSearch` subword checks
    /// and HMM OOV flushing — touches ONLY the DAT + hot `log_probs`, never `pos_str`).
    #[inline(always)]
    pub fn has_freq(&self, word: &str) -> bool {
        if self.overlay.is_empty() {
            if let Some(id) = self.base.dat.get(word.as_bytes()) {
                return self.base.log_prob(id).is_finite();
            }
            return false;
        }
        if self.overlay.deleted_words.contains(word) {
            return false;
        }
        if let Some(&idx) = self.overlay.entry_map.get(word) {
            return self.overlay.entries[idx as usize].freq > 0.0;
        }
        if let Some(id) = self.base.dat.get(word.as_bytes()) {
            return self.base.log_prob(id).is_finite();
        }
        false
    }

    /// Visit all prefix matches of `bytes` from both base DAT and custom overlay,
    /// yielding `(end_byte_len, log_prob: f32)` directly for zero-conversion DP.
    #[inline(always)]
    pub fn common_prefix_matches_f32<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize, f32),
    {
        let log_probs = self.base.log_probs;
        if self.overlay.is_empty() {
            self.base.dat.common_prefix_search(bytes, |end_len, id| {
                let lp = unsafe { *log_probs.get_unchecked(id as usize) };
                if lp.is_finite() {
                    f(end_len, lp);
                }
            });
        } else {
            let shift = self.base_log_shift as f32;
            let masked = &self.overlay.masked_base_ids;
            let has_masked = !masked.is_empty();
            self.base.dat.common_prefix_search(bytes, |end_len, id| {
                if has_masked && masked.contains(&id) {
                    return;
                }
                let lp = unsafe { *log_probs.get_unchecked(id as usize) };
                if lp.is_finite() {
                    f(end_len, lp + shift);
                }
            });
            let log_total = self.effective_log_total;
            self.overlay.common_prefix_search(bytes, |end_len, entry| {
                f(end_len, (entry.log_freq - log_total) as f32);
            });
        }
    }

    /// Visit all prefix matches of `bytes` from both base DAT and custom overlay.
    /// Calls `f(end_byte_len, log_prob)` for every active word with `freq > 0`.
    #[inline(always)]
    pub fn common_prefix_matches<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize, f64),
    {
        let log_probs = self.base.log_probs;
        if self.overlay.is_empty() {
            // Fast path: touches ONLY StaticDat + compact 1.4MB log_probs array!
            self.base.dat.common_prefix_search(bytes, |end_len, id| {
                let lp = unsafe { *log_probs.get_unchecked(id as usize) };
                if lp.is_finite() {
                    f(end_len, lp as f64);
                }
            });
        } else {
            let shift = self.base_log_shift;
            let masked = &self.overlay.masked_base_ids;
            let has_masked = !masked.is_empty();
            self.base.dat.common_prefix_search(bytes, |end_len, id| {
                if has_masked && masked.contains(&id) {
                    return;
                }
                let lp = unsafe { *log_probs.get_unchecked(id as usize) };
                if lp.is_finite() {
                    f(end_len, (lp as f64) + shift);
                }
            });
            let log_total = self.effective_log_total;
            self.overlay.common_prefix_search(bytes, |end_len, entry| {
                f(end_len, entry.log_freq - log_total);
            });
        }
    }

    /// Visit all prefix matches of `bytes`, also yielding `end_byte_len` for `CutAll`.
    #[inline(always)]
    pub fn common_prefix_ends<F>(&self, bytes: &[u8], mut f: F)
    where
        F: FnMut(usize),
    {
        let log_probs = self.base.log_probs;
        if self.overlay.is_empty() {
            self.base.dat.common_prefix_search(bytes, |end_len, id| {
                if unsafe { *log_probs.get_unchecked(id as usize) }.is_finite() {
                    f(end_len);
                }
            });
        } else {
            let masked = &self.overlay.masked_base_ids;
            let has_masked = !masked.is_empty();
            self.base.dat.common_prefix_search(bytes, |end_len, id| {
                if has_masked && masked.contains(&id) {
                    return;
                }
                if unsafe { *log_probs.get_unchecked(id as usize) }.is_finite() {
                    f(end_len);
                }
            });
            self.overlay.common_prefix_search(bytes, |end_len, _| {
                f(end_len);
            });
        }
    }
}
