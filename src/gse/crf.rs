//! Zero-copy `.rodata` Linear Structured Perceptron / CRF precision segmenter.
//!
//! Uses a build-time trained 65,536-bucket dense feature-hashing weight table
//! (`[[i16; 4]; 65536]`, 512 KB in `.rodata`, L2 cache resident, 0 MB heap/conn)
//! plus a 4×4 integer BMES transition matrix (`[[i32; 4]; 4]`).
//!
//! Inference runs on top of the 4-tier DAG + BMES HMM + ASCII-run spans, running
//! pure integer `i64` Viterbi BMES decoding (overflow-safe on arbitrarily long
//! blocks) with zero floating-point ops and zero per-call heap allocations.

use crate::gse::crf_features::{
    char_affix_class, extract_char_features, CRF_BUCKETS, STATE_B, STATE_E, STATE_M, STATE_S,
    VALID_TRANS,
};
use crate::gse::dag::{classify_span_kind, TokenSpan};
use crate::gse::dat::DictView;

const INVALID_DP: i64 = i64::MIN / 4;
const HARD_LOCK: i64 = 250_000;

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// Zero-copy view over `crf_model.bin` embedded in `.rodata`.
pub struct CrfModel {
    trans: [[i64; 4]; 4],
    weights: &'static [[i16; 4]],
}

impl CrfModel {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(
            (bytes.as_ptr() as usize) % 8,
            0,
            "crf_model.bin must be 8-byte aligned"
        );
        assert!(bytes.len() >= 72, "crf_model.bin header truncated");
        assert_eq!(&bytes[0..4], b"GSEC", "invalid crf_model.bin magic");
        let buckets = read_u32_le(bytes, 4) as usize;
        assert_eq!(buckets, CRF_BUCKETS, "crf_model.bin bucket count mismatch");

        let mut trans = [[0i64; 4]; 4];
        let mut off = 8usize;
        for (r, row) in trans.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = if VALID_TRANS[r][c] {
                    read_i32_le(bytes, off) as i64
                } else {
                    INVALID_DP
                };
                off += 4;
            }
        }
        debug_assert_eq!(off, 72);
        let weight_bytes = buckets * 8;
        assert!(bytes.len() >= off + weight_bytes, "crf_model.bin truncated");
        let weights = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(off) as *const [i16; 4], buckets)
        };
        Self { trans, weights }
    }

    #[inline(always)]
    fn eval_emit(
        &self,
        chars: &[u32],
        dag_tags: &[u8],
        dict_bmes: &[u8],
        affix_cls: &[u8],
        lock_bonus: Option<&[[i64; 4]]>,
        t: usize,
    ) -> [i64; 4] {
        let feats = extract_char_features(chars, dag_tags, dict_bmes, affix_cls, t);
        let mut emit = [0i64; 4];
        for &bk in &feats {
            let w = unsafe { *self.weights.get_unchecked(bk) };
            emit[0] += w[0] as i64;
            emit[1] += w[1] as i64;
            emit[2] += w[2] as i64;
            emit[3] += w[3] as i64;
        }
        if let Some(bonus) = lock_bonus {
            let b = bonus[t];
            emit[0] += b[0];
            emit[1] += b[1];
            emit[2] += b[2];
            emit[3] += b[3];
        }
        emit
    }
}

/// Reusable scratch buffers for zero-allocation CRF / Smart segmentation.
#[derive(Default)]
pub struct CrfScratch {
    pub char_offsets: Vec<usize>,
    pub chars: Vec<u32>,
    pub dag_tags: Vec<u8>,
    pub dict_bmes: Vec<u8>,
    pub affix_cls: Vec<u8>,
    pub lock_bonus: Vec<[i64; 4]>,
    pub backptr: Vec<[u8; 4]>,
    pub states: Vec<u8>,
}

impl CrfScratch {
    #[inline]
    pub(crate) fn maybe_shrink(&mut self) {
        #[inline]
        fn shrink<T>(v: &mut Vec<T>) {
            if v.capacity() > 16_384 {
                v.clear();
                v.shrink_to(1_024);
            }
        }
        shrink(&mut self.char_offsets);
        shrink(&mut self.chars);
        shrink(&mut self.dag_tags);
        shrink(&mut self.dict_bmes);
        shrink(&mut self.affix_cls);
        shrink(&mut self.lock_bonus);
        shrink(&mut self.backptr);
        shrink(&mut self.states);
    }
}

#[cfg(test)]
impl CrfScratch {
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.char_offsets.capacity() * core::mem::size_of::<usize>()
            + self.chars.capacity() * core::mem::size_of::<u32>()
            + self.dag_tags.capacity()
            + self.dict_bmes.capacity()
            + self.affix_cls.capacity()
            + self.lock_bonus.capacity() * core::mem::size_of::<[i64; 4]>()
            + self.backptr.capacity() * core::mem::size_of::<[u8; 4]>()
            + self.states.capacity()
    }
}

/// Segment a Han/AlphaNum `block` using our `.rodata` Linear Structured Perceptron
/// refined on top of `base_spans` (from 4-tier DAG + BMES HMM + ASCII coalescing),
/// locking intact ASCII/version/percent tokens (`DeepSeek`, `10-Q`, `OpenAI`, `20%`)
/// and honoring custom dictionary additions and deletions.
#[allow(clippy::too_many_arguments)]
pub fn cut_block_crf(
    dict: &DictView<'_>,
    crf: &CrfModel,
    block: &str,
    base_byte: usize,
    base_spans: &[TokenSpan],
    scratch: &mut CrfScratch,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = block.as_bytes();
    let n_bytes = bytes.len();
    if n_bytes == 0 {
        return;
    }

    // 1) Index characters & morphological affix classes in one pass.
    scratch.char_offsets.clear();
    scratch.chars.clear();
    scratch.affix_cls.clear();
    for (off, ch) in block.char_indices() {
        scratch.char_offsets.push(off);
        let cp = ch as u32;
        scratch.chars.push(cp);
        scratch.affix_cls.push(char_affix_class(cp));
    }
    scratch.char_offsets.push(n_bytes);
    let n = scratch.chars.len();
    if n == 1 {
        out.push(TokenSpan {
            start: base_byte as u32,
            end: (base_byte + n_bytes) as u32,
            kind: classify_span_kind(block),
        });
        return;
    }

    // 2) Derive BMES `dag_tags[0..n]` from `base_spans` (DAG + HMM + ASCII coalescing).
    //    Also lock pure-ASCII / mixed-alnum runs (`DeepSeek`, `10-Q`, `OpenAI`, `20%`, `4S店`)
    //    so the Chinese character perceptron never shatters Latin/numeric tokens!
    scratch.dag_tags.clear();
    scratch.dag_tags.resize(n, STATE_S as u8);
    let has_custom = !dict.overlay.is_empty();
    let mut has_locks = has_custom;
    if has_locks {
        scratch.lock_bonus.clear();
        scratch.lock_bonus.resize(n, [0i64; 4]);
    }

    {
        let mut ci = 0usize;
        for sp in base_spans {
            let rel_s = (sp.start as usize) - base_byte;
            let rel_e = (sp.end as usize) - base_byte;
            while ci < n && scratch.char_offsets[ci] < rel_s {
                ci += 1;
            }
            let start_ci = ci;
            while ci < n && scratch.char_offsets[ci] < rel_e {
                ci += 1;
            }
            let span_chars = ci - start_ci;
            if span_chars == 0 {
                continue;
            }
            let tok = &block[rel_s..rel_e];
            let lock_ascii = tok.as_bytes().iter().any(|b| b.is_ascii_alphanumeric());

            if span_chars == 1 {
                scratch.dag_tags[start_ci] = STATE_S as u8;
                if lock_ascii {
                    if !has_locks {
                        scratch.lock_bonus.clear();
                        scratch.lock_bonus.resize(n, [0i64; 4]);
                        has_locks = true;
                    }
                    scratch.lock_bonus[start_ci][STATE_S] += HARD_LOCK;
                }
            } else {
                scratch.dag_tags[start_ci] = STATE_B as u8;
                for tag in &mut scratch.dag_tags[(start_ci + 1)..(ci - 1)] {
                    *tag = STATE_M as u8;
                }
                scratch.dag_tags[ci - 1] = STATE_E as u8;

                if lock_ascii {
                    if !has_locks {
                        scratch.lock_bonus.clear();
                        scratch.lock_bonus.resize(n, [0i64; 4]);
                        has_locks = true;
                    }
                    scratch.lock_bonus[start_ci][STATE_B] += HARD_LOCK;
                    for bonus in &mut scratch.lock_bonus[(start_ci + 1)..(ci - 1)] {
                        bonus[STATE_M] += HARD_LOCK;
                    }
                    scratch.lock_bonus[ci - 1][STATE_E] += HARD_LOCK;
                }
            }
        }
    }

    // 3) Compute dictionary span overlap bitmask (`dict_bmes[0..n]`) and custom-dict locks/penalties.
    scratch.dict_bmes.clear();
    scratch.dict_bmes.resize(n, 0);
    let has_deletions = dict.overlay.deleted_word_count() > 0;

    for i in 0..n {
        let start_b = scratch.char_offsets[i];
        dict.common_prefix_matches_f32(&bytes[start_b..], |match_len, _| {
            let end_b = start_b + match_len;
            let mut j = i + 1;
            while j < n && scratch.char_offsets[j] < end_b {
                j += 1;
            }
            if j <= n && scratch.char_offsets[j] == end_b {
                let clen = j - i;
                if clen == 1 {
                    scratch.dict_bmes[i] |= 1 << STATE_S;
                } else {
                    scratch.dict_bmes[i] |= 1 << STATE_B;
                    for bm in &mut scratch.dict_bmes[(i + 1)..(j - 1)] {
                        *bm |= 1 << STATE_M;
                    }
                    scratch.dict_bmes[j - 1] |= 1 << STATE_E;
                }
            }
        });

        // Respect custom dictionary additions AND explicit deletions (`gse_delete_word`).
        if has_custom {
            dict.overlay
                .common_prefix_search(&bytes[start_b..], |match_len, _| {
                    let end_b = start_b + match_len;
                    let mut j = i + 1;
                    while j < n && scratch.char_offsets[j] < end_b {
                        j += 1;
                    }
                    if j <= n && scratch.char_offsets[j] == end_b {
                        if j - i == 1 {
                            scratch.lock_bonus[i][STATE_S] += HARD_LOCK;
                        } else {
                            scratch.lock_bonus[i][STATE_B] += HARD_LOCK;
                            for bonus in &mut scratch.lock_bonus[(i + 1)..(j - 1)] {
                                bonus[STATE_M] += HARD_LOCK;
                            }
                            scratch.lock_bonus[j - 1][STATE_E] += HARD_LOCK;
                        }
                    }
                });

            if has_deletions {
                let max_j = (i + 8).min(n);
                for j in (i + 2)..=max_j {
                    let candidate = &block[start_b..scratch.char_offsets[j]];
                    if dict.is_deleted(candidate) {
                        scratch.lock_bonus[i][STATE_B] -= HARD_LOCK;
                        for bonus in &mut scratch.lock_bonus[(i + 1)..(j - 1)] {
                            bonus[STATE_M] -= HARD_LOCK;
                        }
                        scratch.lock_bonus[j - 1][STATE_E] -= HARD_LOCK;
                    }
                }
            }
        }
    }

    // 4) Exact pure-integer `i64` 4-state BMES Viterbi decoding (overflow-safe).
    if scratch.backptr.len() < n {
        scratch.backptr.resize(n, [0u8; 4]);
    }
    let bonus_opt = if has_locks {
        Some(scratch.lock_bonus.as_slice())
    } else {
        None
    };

    let mut prev_dp = [INVALID_DP; 4];
    {
        let emit = crf.eval_emit(
            &scratch.chars,
            &scratch.dag_tags,
            &scratch.dict_bmes,
            &scratch.affix_cls,
            bonus_opt,
            0,
        );
        prev_dp[STATE_B] = emit[STATE_B];
        prev_dp[STATE_S] = emit[STATE_S];
    }

    for t in 1..n {
        let emit = crf.eval_emit(
            &scratch.chars,
            &scratch.dag_tags,
            &scratch.dict_bmes,
            &scratch.affix_cls,
            bonus_opt,
            t,
        );
        let mut curr_dp = [INVALID_DP; 4];
        let mut bp = [0u8; 4];
        for curr in 0..4 {
            let mut best_score = INVALID_DP;
            let mut best_prev = 0u8;
            for prev in 0..4 {
                if !VALID_TRANS[prev][curr] || prev_dp[prev] <= INVALID_DP / 2 {
                    continue;
                }
                let cand = prev_dp[prev] + crf.trans[prev][curr] + emit[curr];
                if cand > best_score {
                    best_score = cand;
                    best_prev = prev as u8;
                }
            }
            curr_dp[curr] = best_score;
            bp[curr] = best_prev;
        }
        scratch.backptr[t] = bp;
        prev_dp = curr_dp;
    }

    // Backtrack from best valid end state (E or S).
    scratch.states.clear();
    scratch.states.resize(n, STATE_S as u8);
    let mut cur_state = if prev_dp[STATE_E] >= prev_dp[STATE_S] {
        STATE_E as u8
    } else {
        STATE_S as u8
    };
    scratch.states[n - 1] = cur_state;
    for t in (1..n).rev() {
        cur_state = scratch.backptr[t][cur_state as usize];
        scratch.states[t - 1] = cur_state;
    }

    // 5) Emit TokenSpans from BMES sequence.
    let mut word_start = 0usize;
    for t in 0..n {
        let st = scratch.states[t] as usize;
        if st == STATE_B || st == STATE_S {
            word_start = t;
        }
        if st == STATE_E || st == STATE_S || t + 1 == n {
            let bs = scratch.char_offsets[word_start];
            let be = scratch.char_offsets[t + 1];
            let tok = &block[bs..be];
            out.push(TokenSpan {
                start: (base_byte + bs) as u32,
                end: (base_byte + be) as u32,
                kind: classify_span_kind(tok),
            });
            word_start = t + 1;
        }
    }
}
