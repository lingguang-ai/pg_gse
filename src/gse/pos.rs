//! Zero-copy 64-tag × 4-state POS Tagging HMM Model + Viterbi decoder.
//!
//! Combines dictionary POS tags (base + custom overlay) with a full 256-state
//! (BMES × 64 ICTCLAS POS tags) Viterbi decoder for out-of-vocabulary CJK runs,
//! plus fast zero-regex classification for ASCII words (`eng`), numbers (`m`),
//! and punctuation/symbols (`x`).

use crate::gse::dat::DictView;

const MIN_FLOAT: f64 = -3.14e100;
const CJK_BMP_START: u32 = 0x4E00;
const CJK_BMP_END: u32 = 0x9FFF;
const CJK_BMP_LEN: usize = (CJK_BMP_END - CJK_BMP_START + 1) as usize;

/// Zero-copy view over `pos_model.bin`.
pub struct PosModel {
    tag_offsets: &'static [u32],
    tag_blob: &'static [u8],
    start_probs: &'static [f64],
    trans_offsets: &'static [u32],
    trans_targets: &'static [u8],
    trans_probs: &'static [f64],
    bmp_emit_offsets: &'static [u32],
    extra_chars: &'static [u32],
    extra_emit_offsets: &'static [u32],
    emit_states: &'static [u8],
    emit_probs: &'static [f64],
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

impl PosModel {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(&bytes[0..4], b"GSEP", "invalid pos_model.bin magic");
        let tag_count = read_u32_le(bytes, 4) as usize;
        let trans_edge_count = read_u32_le(bytes, 8) as usize;
        let extra_char_count = read_u32_le(bytes, 12) as usize;
        let emit_entry_count = read_u32_le(bytes, 16) as usize;
        let tag_blob_len = read_u32_le(bytes, 20) as usize;

        let mut off = 24;
        let tag_offsets = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, tag_count + 1)
        };
        off += (tag_count + 1) * 4;

        let tag_blob = &bytes[off..off + tag_blob_len];
        off = align_up(off + tag_blob_len, 8);

        let start_probs =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const f64, 256) };
        off += 256 * 8;

        let trans_offsets =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, 257) };
        off = align_up(off + 257 * 4, 8);

        let trans_targets = &bytes[off..off + trans_edge_count];
        off = align_up(off + trans_edge_count, 8);

        let trans_probs = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const f64, trans_edge_count)
        };
        off += trans_edge_count * 8;

        let bmp_emit_offsets = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, CJK_BMP_LEN + 1)
        };
        off += (CJK_BMP_LEN + 1) * 4;

        let extra_chars = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, extra_char_count)
        };
        off += extra_char_count * 4;

        let extra_emit_offsets = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, extra_char_count + 1)
        };
        off = align_up(off + (extra_char_count + 1) * 4, 8);

        let emit_states = &bytes[off..off + emit_entry_count];
        off = align_up(off + emit_entry_count, 8);

        let emit_probs = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const f64, emit_entry_count)
        };

        Self {
            tag_offsets,
            tag_blob,
            start_probs,
            trans_offsets,
            trans_targets,
            trans_probs,
            bmp_emit_offsets,
            extra_chars,
            extra_emit_offsets,
            emit_states,
            emit_probs,
        }
    }

    #[inline]
    pub fn tag_str(&self, tag_idx: u8) -> &'static str {
        let idx = tag_idx as usize;
        if idx + 1 >= self.tag_offsets.len() {
            return "x";
        }
        let s = self.tag_offsets[idx] as usize;
        let e = self.tag_offsets[idx + 1] as usize;
        unsafe { std::str::from_utf8_unchecked(&self.tag_blob[s..e]) }
    }

    #[inline]
    fn char_emit_range(&self, ch: char) -> (usize, usize) {
        let cp = ch as u32;
        if (CJK_BMP_START..=CJK_BMP_END).contains(&cp) {
            let idx = (cp - CJK_BMP_START) as usize;
            (
                self.bmp_emit_offsets[idx] as usize,
                self.bmp_emit_offsets[idx + 1] as usize,
            )
        } else if let Ok(idx) = self.extra_chars.binary_search(&cp) {
            (
                self.extra_emit_offsets[idx] as usize,
                self.extra_emit_offsets[idx + 1] as usize,
            )
        } else {
            (0, 0)
        }
    }

    #[inline]
    fn trans_prob(&self, from: u8, to: u8) -> Option<f64> {
        let s = self.trans_offsets[from as usize] as usize;
        let e = self.trans_offsets[from as usize + 1] as usize;
        let targets = &self.trans_targets[s..e];
        match targets.binary_search(&to) {
            Ok(pos) => Some(self.trans_probs[s + pos]),
            Err(_) => None,
        }
    }

    /// Run 256-state POS Viterbi on an OOV CJK slice, invoking `emit(start_byte, end_byte, pos_tag)`.
    pub fn viterbi_pos<F>(
        &self,
        text: &str,
        base_byte_offset: usize,
        scratch: &mut PosScratch,
        mut emit: F,
    ) where
        F: FnMut(usize, usize, &'static str),
    {
        scratch.chars.clear();
        scratch.chars.extend(text.char_indices());
        let n = scratch.chars.len();
        if n == 0 {
            return;
        }

        scratch.clear_layers(n);

        // t = 0
        let (s0, e0) = self.char_emit_range(scratch.chars[0].1);
        if s0 < e0 {
            for k in s0..e0 {
                let st = self.emit_states[k];
                let sp = self.start_probs[st as usize];
                if sp > MIN_FLOAT * 0.5 {
                    let score = sp + self.emit_probs[k];
                    scratch.push_layer_state(0, st, score, 0);
                }
            }
        }
        // Fallback if no known start state for first char.
        if scratch.layer_len(0) == 0 {
            // S + "x" (tag 59 = "x" or scan) -> use BMES=3 (Single), tag=25 ("n") / 59 ("x")
            let fallback_st = (3u8 << 6) | 59u8; // S, x
            scratch.push_layer_state(0, fallback_st, MIN_FLOAT, 0);
        }

        // t = 1..n
        for t in 1..n {
            let (cs, ce) = self.char_emit_range(scratch.chars[t].1);
            let prev_start = scratch.layer_offsets[t - 1];
            let prev_end = scratch.layer_offsets[t];

            if cs < ce {
                for k in cs..ce {
                    let to_st = self.emit_states[k];
                    let em_p = self.emit_probs[k];
                    let mut best_score = f64::NEG_INFINITY;
                    let mut best_prev_idx = 0u16;
                    let mut found = false;

                    for pi in prev_start..prev_end {
                        let from_st = scratch.states[pi];
                        let from_score = scratch.scores[pi];
                        if let Some(tp) = self.trans_prob(from_st, to_st) {
                            let cand = from_score + tp + em_p;
                            if !found || cand > best_score {
                                best_score = cand;
                                best_prev_idx = (pi - prev_start) as u16;
                                found = true;
                            }
                        }
                    }
                    if found {
                        scratch.push_layer_state(t, to_st, best_score, best_prev_idx);
                    }
                }
            }

            // Fallback when no transition connects prev layer to current char.
            if scratch.layer_len(t) == 0 {
                // Find best prev state and emit Single "x" or first allowed Single state.
                let mut best_pi = 0usize;
                let mut best_sc = f64::NEG_INFINITY;
                for (pi, &sc) in scratch
                    .scores
                    .iter()
                    .enumerate()
                    .take(prev_end)
                    .skip(prev_start)
                {
                    if sc > best_sc {
                        best_sc = sc;
                        best_pi = pi - prev_start;
                    }
                }
                let fallback_st = if cs < ce {
                    // Prefer an S state (bmes == 3) if available for this char.
                    self.emit_states[cs..ce]
                        .iter()
                        .copied()
                        .find(|&s| (s >> 6) == 3)
                        .unwrap_or((3u8 << 6) | 59u8)
                } else {
                    (3u8 << 6) | 59u8
                };
                scratch.push_layer_state(t, fallback_st, best_sc + MIN_FLOAT, best_pi as u16);
            }
        }

        // Backtrack from final layer (prefer End=2 or Single=3).
        let last_start = scratch.layer_offsets[n - 1];
        let last_end = scratch.layer_offsets[n];
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        let mut found_terminal = false;
        for pi in last_start..last_end {
            let bmes = scratch.states[pi] >> 6;
            if (bmes == 2 || bmes == 3) && (!found_terminal || scratch.scores[pi] > best_score) {
                best_score = scratch.scores[pi];
                best_idx = pi - last_start;
                found_terminal = true;
            }
        }
        if !found_terminal {
            for (pi, &sc) in scratch
                .scores
                .iter()
                .enumerate()
                .take(last_end)
                .skip(last_start)
            {
                if sc > best_score {
                    best_score = sc;
                    best_idx = pi - last_start;
                }
            }
        }

        scratch.path.resize(n, 0);
        let mut cur_local = best_idx;
        for t in (0..n).rev() {
            let abs = scratch.layer_offsets[t] + cur_local;
            scratch.path[t] = scratch.states[abs];
            cur_local = scratch.prev_idx[abs] as usize;
        }

        // Emit segments with their POS tags. (In posseg.txt: B=0, M=1, E=2, S=3)
        let mut begin_byte = 0usize;
        let mut next_byte = 0usize;
        for t in 0..n {
            let (char_start, ch) = scratch.chars[t];
            let char_end = char_start + ch.len_utf8();
            let st = scratch.path[t];
            let bmes = st >> 6;
            let tag = self.tag_str(st & 0x3F);
            match bmes {
                0 => {
                    // Begin
                    begin_byte = char_start;
                }
                2 => {
                    // End
                    emit(
                        base_byte_offset + begin_byte,
                        base_byte_offset + char_end,
                        tag,
                    );
                    next_byte = char_end;
                }
                3 => {
                    // Single
                    emit(
                        base_byte_offset + char_start,
                        base_byte_offset + char_end,
                        tag,
                    );
                    next_byte = char_end;
                }
                _ => {
                    // Middle
                }
            }
        }
        if next_byte < text.len() {
            let last_tag = self.tag_str(scratch.path[n - 1] & 0x3F);
            emit(
                base_byte_offset + next_byte,
                base_byte_offset + text.len(),
                last_tag,
            );
        }
    }

    /// Infer a sensible POS tag for a single token when it is already segmented
    /// (dictionary lookup first, then ASCII/number/punct heuristics, then POS HMM).
    #[inline]
    pub fn classify_token<'a>(&self, dict: &DictView<'a>, word: &str) -> &'a str {
        if let Some(found) = dict.find(word) {
            if !found.pos.is_empty() {
                return found.pos;
            }
        }
        classify_non_dict_pos(word)
    }
}

/// Fast zero-regex POS classifier for non-dictionary tokens (ASCII, numbers, punct).
#[inline]
pub fn classify_non_dict_pos(word: &str) -> &'static str {
    let bytes = word.as_bytes();
    if bytes.is_empty() {
        return "x";
    }
    let mut has_digit = false;
    let mut has_alpha = false;
    let mut all_num_chars = true;
    let mut all_ascii_word = true;

    for &b in bytes {
        if b.is_ascii_digit() {
            has_digit = true;
        } else if b.is_ascii_alphabetic() {
            has_alpha = true;
            all_num_chars = false;
        } else if matches!(b, b'.' | b',' | b'%' | b'+' | b'-') {
            all_ascii_word = false;
        } else if matches!(b, b'_' | b'\'') {
            all_num_chars = false;
        } else {
            all_num_chars = false;
            all_ascii_word = false;
        }
    }

    if has_digit && all_num_chars {
        return "m";
    }
    if has_alpha && (all_ascii_word || bytes.iter().all(|b| b.is_ascii_graphic())) {
        return "eng";
    }
    if word.chars().all(|c| !c.is_alphanumeric()) {
        return "x";
    }
    "n"
}

/// Reusable scratch memory for POS Viterbi decoding.
#[derive(Default)]
pub struct PosScratch {
    chars: Vec<(usize, char)>,
    layer_offsets: Vec<usize>,
    states: Vec<u8>,
    scores: Vec<f64>,
    prev_idx: Vec<u16>,
    path: Vec<u8>,
}

impl PosScratch {
    fn clear_layers(&mut self, n: usize) {
        self.layer_offsets.clear();
        self.layer_offsets.resize(n + 1, 0);
        self.states.clear();
        self.scores.clear();
        self.prev_idx.clear();
    }

    #[inline]
    fn push_layer_state(&mut self, t: usize, state: u8, score: f64, prev: u16) {
        self.states.push(state);
        self.scores.push(score);
        self.prev_idx.push(prev);
        self.layer_offsets[t + 1] = self.states.len();
    }

    #[inline]
    fn layer_len(&self, t: usize) -> usize {
        self.layer_offsets[t + 1] - self.layer_offsets[t]
    }

    #[inline]
    pub(crate) fn maybe_shrink(&mut self) {
        if self.chars.capacity() > 16_384 {
            self.chars.clear();
            self.chars.shrink_to(1_024);
        }
        if self.layer_offsets.capacity() > 16_384 {
            self.layer_offsets.clear();
            self.layer_offsets.shrink_to(1_024);
        }
        if self.states.capacity() > 65_536 {
            self.states.clear();
            self.states.shrink_to(4_096);
        }
        if self.scores.capacity() > 65_536 {
            self.scores.clear();
            self.scores.shrink_to(4_096);
        }
        if self.prev_idx.capacity() > 65_536 {
            self.prev_idx.clear();
            self.prev_idx.shrink_to(4_096);
        }
        if self.path.capacity() > 16_384 {
            self.path.clear();
            self.path.shrink_to(1_024);
        }
    }

    #[cfg(test)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.chars.capacity() * core::mem::size_of::<(usize, char)>()
            + self.layer_offsets.capacity() * core::mem::size_of::<usize>()
            + self.states.capacity()
            + self.scores.capacity() * core::mem::size_of::<f64>()
            + self.prev_idx.capacity() * core::mem::size_of::<u16>()
            + self.path.capacity()
    }
}
