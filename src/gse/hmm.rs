//! Zero-copy BMES Hidden Markov Model + Viterbi decoder for out-of-vocabulary
//! (OOV) CJK segmentation.
//!
//! Uses a direct-indexed `[[f64; 4]; 20992]` lookup table for the entire CJK
//! Unified Ideographs BMP range (`U+4E00..=U+9FFF`) so emission lookup is a
//! single O(1) array load with zero hashing, plus a tiny sorted fallback slice
//! for any code points outside that range.

const MIN_FLOAT: f64 = -3.14e100;
const CJK_BMP_START: u32 = 0x4E00;
const CJK_BMP_END: u32 = 0x9FFF;
const CJK_BMP_LEN: usize = (CJK_BMP_END - CJK_BMP_START + 1) as usize;

/// BMES state indices matching `data/hmm.model`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bmes {
    Begin = 0,
    End = 1,
    Middle = 2,
    Single = 3,
}

/// Allowed previous states for each state (B=0, E=1, M=2, S=3).
const PREV_STATES: [[usize; 2]; 4] = [
    [1, 3], // Begin  <- End, Single
    [0, 2], // End    <- Begin, Middle
    [2, 0], // Middle <- Middle, Begin
    [3, 1], // Single <- Single, End
];

/// Zero-copy view over `hmm_model.bin`.
pub struct HmmModel {
    prob_start: [f64; 4],
    prob_trans: [[f64; 4]; 4],
    emit_bmp: &'static [[f64; 4]],
    extra_chars: &'static [u32],
    extra_emits: &'static [[f64; 4]],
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

impl HmmModel {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(&bytes[0..4], b"GSEH", "invalid hmm_model.bin magic");
        let extra_count = read_u32_le(bytes, 4) as usize;

        let mut off = 8;
        let mut prob_start = [MIN_FLOAT; 4];
        for p in &mut prob_start {
            *p = read_f64_le(bytes, off);
            off += 8;
        }
        let mut prob_trans = [[MIN_FLOAT; 4]; 4];
        for row in &mut prob_trans {
            for p in row.iter_mut() {
                *p = read_f64_le(bytes, off);
                off += 8;
            }
        }

        #[allow(clippy::manual_is_multiple_of)]
        {
            assert!((bytes.as_ptr() as usize + off) % 8 == 0);
        }
        let emit_bmp = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const [f64; 4], CJK_BMP_LEN)
        };
        off += CJK_BMP_LEN * 32;

        let extra_chars = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const u32, extra_count)
        };
        off = align_up(off + extra_count * 4, 8);

        let extra_emits = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const [f64; 4], extra_count)
        };

        Self {
            prob_start,
            prob_trans,
            emit_bmp,
            extra_chars,
            extra_emits,
        }
    }

    #[inline(always)]
    pub fn emit_probs(&self, ch: char) -> [f64; 4] {
        let cp = ch as u32;
        if (CJK_BMP_START..=CJK_BMP_END).contains(&cp) {
            // SAFETY: range check guarantees index < CJK_BMP_LEN.
            unsafe { *self.emit_bmp.get_unchecked((cp - CJK_BMP_START) as usize) }
        } else if let Ok(idx) = self.extra_chars.binary_search(&cp) {
            self.extra_emits[idx]
        } else {
            [MIN_FLOAT; 4]
        }
    }

    /// Run Viterbi BMES decoding on a contiguous CJK slice `text` starting at
    /// `base_byte_offset`, invoking `emit(start_byte, end_byte)` for each
    /// segmented word.
    pub fn viterbi_cut<F>(
        &self,
        text: &str,
        base_byte_offset: usize,
        scratch: &mut HmmScratch,
        mut emit: F,
    ) where
        F: FnMut(usize, usize),
    {
        scratch.chars.clear();
        scratch.chars.extend(text.char_indices());
        let n = scratch.chars.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            emit(base_byte_offset, base_byte_offset + text.len());
            return;
        }

        let needed = n * 4;
        if scratch.v.len() < needed {
            scratch.v.resize(needed, 0.0);
        }
        if scratch.prev.len() < needed {
            scratch.prev.resize(needed, 0);
        }
        if scratch.path.len() < n {
            scratch.path.resize(n, 0);
        }

        let v = &mut scratch.v[..needed];
        let prev = &mut scratch.prev[..needed];

        // t = 0
        let em0 = self.emit_probs(scratch.chars[0].1);
        for s in 0..4 {
            v[s] = self.prob_start[s] + em0[s];
            prev[s] = 0;
        }

        // t = 1..n
        for (t, &(_, ch)) in scratch.chars.iter().enumerate().take(n).skip(1) {
            let em = self.emit_probs(ch);
            let prev_row = (t - 1) * 4;
            let cur_row = t * 4;
            for y in 0..4 {
                let p0 = PREV_STATES[y][0];
                let p1 = PREV_STATES[y][1];
                let score0 = v[prev_row + p0] + self.prob_trans[p0][y];
                let score1 = v[prev_row + p1] + self.prob_trans[p1][y];
                if score1 > score0 {
                    v[cur_row + y] = score1 + em[y];
                    prev[cur_row + y] = p1 as u8;
                } else {
                    v[cur_row + y] = score0 + em[y];
                    prev[cur_row + y] = p0 as u8;
                }
            }
        }

        // Backtrack from final char: must end in End (1) or Single (3).
        let last_row = (n - 1) * 4;
        let mut best_state = if v[last_row + 3] > v[last_row + 1] {
            3u8
        } else {
            1u8
        };
        let path = &mut scratch.path[..n];
        for t in (0..n).rev() {
            path[t] = best_state;
            best_state = prev[t * 4 + best_state as usize];
        }

        // Emit spans from BMES path.
        let mut begin_byte = 0usize;
        let mut next_byte = 0usize;
        for (t, &st) in path.iter().enumerate().take(n) {
            let (char_start, ch) = scratch.chars[t];
            let char_end = char_start + ch.len_utf8();
            match st {
                0 => {
                    // Begin
                    begin_byte = char_start;
                }
                1 => {
                    // End
                    emit(base_byte_offset + begin_byte, base_byte_offset + char_end);
                    next_byte = char_end;
                }
                3 => {
                    // Single
                    emit(base_byte_offset + char_start, base_byte_offset + char_end);
                    next_byte = char_end;
                }
                _ => {
                    // Middle
                }
            }
        }
        if next_byte < text.len() {
            emit(base_byte_offset + next_byte, base_byte_offset + text.len());
        }
    }

    /// Cut an arbitrary text string using pure HMM (handling mixed Han + ASCII/number/punct).
    pub fn cut_text<F>(
        &self,
        text: &str,
        base_byte_offset: usize,
        scratch: &mut HmmScratch,
        mut emit: F,
    ) where
        F: FnMut(usize, usize),
    {
        let mut i = 0usize;
        let bytes = text.as_bytes();
        while i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            if is_hmm_han(ch) {
                let start = i;
                i += ch.len_utf8();
                while i < bytes.len() {
                    let c = text[i..].chars().next().unwrap();
                    if is_hmm_han(c) {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                self.viterbi_cut(
                    &text[start..i],
                    base_byte_offset + start,
                    scratch,
                    &mut emit,
                );
            } else if ch.is_ascii_alphanumeric() {
                // Keep ASCII words / numbers / decimals / percentages intact (re_skip_hmm).
                let start = i;
                i += 1;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b.is_ascii_alphanumeric()
                        || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
                    {
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i < bytes.len() && bytes[i] == b'%' {
                    i += 1;
                }
                emit(base_byte_offset + start, base_byte_offset + i);
            } else {
                let start = i;
                i += ch.len_utf8();
                emit(base_byte_offset + start, base_byte_offset + i);
            }
        }
    }
}

#[inline(always)]
pub fn is_hmm_han(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FD5}')
}

/// Reusable scratch buffers for zero-allocation steady-state HMM decoding.
#[derive(Default)]
pub struct HmmScratch {
    chars: Vec<(usize, char)>,
    v: Vec<f64>,
    prev: Vec<u8>,
    path: Vec<u8>,
}

impl HmmScratch {
    #[inline]
    pub(crate) fn maybe_shrink(&mut self) {
        if self.chars.capacity() > 16_384 {
            self.chars.clear();
            self.chars.shrink_to(1_024);
        }
        if self.v.capacity() > 65_536 {
            self.v.clear();
            self.v.shrink_to(4_096);
        }
        if self.prev.capacity() > 65_536 {
            self.prev.clear();
            self.prev.shrink_to(4_096);
        }
        if self.path.capacity() > 16_384 {
            self.path.clear();
            self.path.shrink_to(1_024);
        }
    }
}

#[cfg(test)]
impl HmmScratch {
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.chars.capacity() * core::mem::size_of::<(usize, char)>()
            + self.v.capacity() * core::mem::size_of::<f64>()
            + self.prev.capacity()
            + self.path.capacity()
    }
}
