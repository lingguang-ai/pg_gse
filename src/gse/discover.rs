//! Unsupervised CJK New-Word Discovery via Pointwise Mutual Information (PMI)
//! and Left/Right Branching Entropy (Matrix67 / HanLP algorithm).
//!
//! Two-pass memory-efficient design:
//! - Pass 1: counts all CJK BMP n-grams (`1..=max_word_len`) using compact integer
//!   counters and zero-copy `&str` slices into the caller's documents.
//! - Pass 2: computes Left/Right Shannon branching entropy ONLY for n-grams that
//!   pass `min_freq`, `min_pmi`, dictionary novelty, and edge-particle checks.
//! - Sub-fragment suppression eliminates nested partial spans (`监管总局` inside
//!   `市场监管总局`) whose occurrences are explained by a stronger superstring.

use rustc_hash::FxHashMap;

use crate::gse::dat::DictView;
use crate::gse::stopwords::StopWordsView;

const CJK_BMP_START: u32 = 0x4E00;
const CJK_BMP_END: u32 = 0x9FFF;
const CJK_BMP_LEN: usize = (CJK_BMP_END - CJK_BMP_START + 1) as usize;

/// Configuration for unsupervised new-word discovery.
#[derive(Clone, Debug)]
pub struct DiscoverConfig {
    pub min_freq: usize,
    pub min_pmi: f64,
    pub min_entropy: f64,
    pub max_word_len: usize,
    pub top_k: usize,
}

impl Default for DiscoverConfig {
    fn default() -> Self {
        Self {
            min_freq: 3,
            min_pmi: 2.0,
            min_entropy: 0.8,
            max_word_len: 6,
            top_k: 100,
        }
    }
}

/// A newly discovered candidate domain word with statistical cohesion metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscoveredWord {
    pub word: String,
    pub freq: u64,
    pub pmi: f64,
    pub left_entropy: f64,
    pub right_entropy: f64,
    pub score: f64,
}

#[inline(always)]
fn is_cjk_bmp_at(bytes: &[u8], i: usize) -> bool {
    let b = bytes[i];
    (0xE5..=0xE9).contains(&b) || (b == 0xE4 && i + 1 < bytes.len() && bytes[i + 1] >= 0xB8)
}

#[inline(always)]
fn decode_cjk_bmp(bytes: &[u8], i: usize) -> u32 {
    (((bytes[i] & 0x0F) as u32) << 12)
        | (((bytes[i + 1] & 0x3F) as u32) << 6)
        | ((bytes[i + 2] & 0x3F) as u32)
}

/// Pure grammatical function particles that should not begin or end a discovered
/// noun/verb domain compound.
#[inline]
fn is_boundary_particle(cp: u32) -> bool {
    matches!(
        char::from_u32(cp),
        Some(
            '的' | '了'
                | '着'
                | '过'
                | '和'
                | '与'
                | '及'
                | '或'
                | '在'
                | '是'
                | '为'
                | '有'
                | '对'
                | '把'
                | '被'
                | '从'
                | '将'
                | '由'
                | '以'
                | '之'
                | '其'
                | '也'
                | '都'
                | '就'
                | '而'
                | '但'
                | '并'
                | '这'
                | '那'
                | '于'
                | '等'
                | '啊'
                | '吗'
                | '呢'
                | '吧'
                | '呀'
                | '哦'
                | '嘛'
                | '很'
                | '更'
                | '已'
                | '正'
        )
    )
}

/// Iterate over contiguous pure 3-byte CJK BMP slices (`U+4E00..=U+9FFF`) in `text`,
/// also supplying the actual Unicode scalar value immediately preceding (`left_ctx`)
/// and immediately following (`right_ctx`) the run (`DOC_BOS`/`DOC_EOS` for doc edges).
#[inline]
fn for_each_cjk_run<'a, F: FnMut(&'a str, u32, u32)>(text: &'a str, mut f: F) {
    const DOC_BOS: u32 = 0x11_0001;
    const DOC_EOS: u32 = 0x11_0002;
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut prev_cp = DOC_BOS;
    while i < len {
        if is_cjk_bmp_at(bytes, i) {
            let start = i;
            let left_ctx = prev_cp;
            i += 3;
            while i + 2 < len && is_cjk_bmp_at(bytes, i) {
                i += 3;
            }
            let right_ctx = if i < len {
                text[i..]
                    .chars()
                    .next()
                    .map(|c| c as u32)
                    .unwrap_or(DOC_EOS)
            } else {
                DOC_EOS
            };
            f(&text[start..i], left_ctx, right_ctx);
            prev_cp = decode_cjk_bmp(bytes, i - 3);
        } else {
            let ch = text[i..].chars().next().unwrap();
            prev_cp = ch as u32;
            i += ch.len_utf8();
        }
    }
}

#[inline]
fn shannon_entropy(counts: &FxHashMap<u32, u32>, total: u32) -> f64 {
    if total == 0 || counts.len() <= 1 {
        return 0.0;
    }
    let inv_total = 1.0 / (total as f64);
    let mut h = 0.0f64;
    for &c in counts.values() {
        let p = (c as f64) * inv_total;
        h -= p * p.ln();
    }
    h
}

/// Discover emerging CJK words from `docs` that are absent from `dict`.
pub fn discover_new_words(
    docs: &[&str],
    dict: &DictView<'_>,
    stop_words: &StopWordsView<'_>,
    cfg: &DiscoverConfig,
) -> Vec<DiscoveredWord> {
    let max_len = cfg.max_word_len.clamp(2, 10);
    let min_freq = cfg.min_freq.max(2) as u32;
    if docs.is_empty() || cfg.top_k == 0 {
        return Vec::new();
    }

    // Pass 1: count all 1-char CJK frequencies + 2..=max_len n-grams (zero-copy &str keys).
    let mut unigram_counts = vec![0u32; CJK_BMP_LEN];
    let mut ngram_counts: FxHashMap<&str, u32> = FxHashMap::default();
    let mut total_chars: u64 = 0;

    for &doc in docs {
        for_each_cjk_run(doc, |run, _, _| {
            let b = run.as_bytes();
            let n = b.len() / 3;
            total_chars += n as u64;
            for c_idx in 0..n {
                let cp = decode_cjk_bmp(b, c_idx * 3);
                unigram_counts[(cp - CJK_BMP_START) as usize] += 1;
            }
            for s in 0..n {
                let max_e = (s + max_len).min(n);
                for e in (s + 2)..=max_e {
                    let slice = &run[s * 3..e * 3];
                    *ngram_counts.entry(slice).or_insert(0) += 1;
                }
            }
        });
    }

    if total_chars == 0 {
        return Vec::new();
    }
    let total_f = total_chars as f64;

    let get_count = |s: &str| -> u32 {
        if s.len() == 3 {
            let cp = decode_cjk_bmp(s.as_bytes(), 0);
            unigram_counts[(cp - CJK_BMP_START) as usize]
        } else {
            ngram_counts.get(s).copied().unwrap_or(0)
        }
    };

    // Pre-filter candidates by frequency, dictionary novelty, edge particles, and min-split PMI.
    let mut pmi_survivors: FxHashMap<&str, (u32, f64)> = FxHashMap::default();
    for (&word, &freq) in &ngram_counts {
        if freq < min_freq {
            continue;
        }
        let b = word.as_bytes();
        let n_chars = b.len() / 3;
        let first_cp = decode_cjk_bmp(b, 0);
        let last_cp = decode_cjk_bmp(b, (n_chars - 1) * 3);
        if is_boundary_particle(first_cp) || is_boundary_particle(last_cp) {
            continue;
        }
        if stop_words.is_stop(word) || dict.find(word).is_some() || dict.is_deleted(word) {
            continue;
        }

        // Minimum binary-split PMI across all k in 1..n_chars.
        let mut min_pmi = f64::INFINITY;
        let freq_f = freq as f64;
        for k in 1..n_chars {
            let lc = get_count(&word[..k * 3]) as f64;
            let rc = get_count(&word[k * 3..]) as f64;
            if lc <= 0.0 || rc <= 0.0 {
                min_pmi = f64::NEG_INFINITY;
                break;
            }
            let pmi_k = ((freq_f * total_f) / (lc * rc)).ln();
            if pmi_k < min_pmi {
                min_pmi = pmi_k;
            }
        }
        if min_pmi >= cfg.min_pmi {
            pmi_survivors.insert(word, (freq, min_pmi));
        }
    }

    if pmi_survivors.is_empty() {
        return Vec::new();
    }

    // Pass 2: collect left/right neighbor distributions ONLY for PMI-surviving candidates.
    struct NeighborStats {
        left: FxHashMap<u32, u32>,
        right: FxHashMap<u32, u32>,
        total: u32,
    }
    let mut neighbors: FxHashMap<&str, NeighborStats> =
        FxHashMap::with_capacity_and_hasher(pmi_survivors.len(), Default::default());

    for &doc in docs {
        for_each_cjk_run(doc, |run, left_ctx, right_ctx| {
            let b = run.as_bytes();
            let n = b.len() / 3;
            for s in 0..n {
                let max_e = (s + max_len).min(n);
                for e in (s + 2)..=max_e {
                    let slice = &run[s * 3..e * 3];
                    if !pmi_survivors.contains_key(slice) {
                        continue;
                    }
                    // Record actual preceding/following Unicode scalar value (including
                    // punctuation or BOS/EOS), so repeated identical boilerplate (`，某词，`)
                    // gets 0 entropy while genuinely diverse contexts score high!
                    let l_key = if s > 0 {
                        decode_cjk_bmp(b, (s - 1) * 3)
                    } else {
                        left_ctx
                    };
                    let r_key = if e < n {
                        decode_cjk_bmp(b, e * 3)
                    } else {
                        right_ctx
                    };
                    let st = neighbors.entry(slice).or_insert_with(|| NeighborStats {
                        left: FxHashMap::default(),
                        right: FxHashMap::default(),
                        total: 0,
                    });
                    *st.left.entry(l_key).or_insert(0) += 1;
                    *st.right.entry(r_key).or_insert(0) += 1;
                    st.total += 1;
                }
            }
        });
    }

    // Filter by branching entropy.
    let mut candidates: Vec<DiscoveredWord> = Vec::new();
    for (&word, &(freq, pmi)) in &pmi_survivors {
        if let Some(st) = neighbors.get(word) {
            let h_l = shannon_entropy(&st.left, st.total);
            let h_r = shannon_entropy(&st.right, st.total);
            let min_h = h_l.min(h_r);
            if min_h >= cfg.min_entropy {
                let score = (freq as f64).ln_1p() * pmi * (min_h + 0.1);
                candidates.push(DiscoveredWord {
                    word: word.to_string(),
                    freq: freq as u64,
                    pmi,
                    left_entropy: h_l,
                    right_entropy: h_r,
                    score,
                });
            }
        }
    }

    // Sub-fragment suppression: longer strong candidates subsume nested fragments
    // whose frequency is mostly explained by the enclosing compound.
    candidates.sort_by(|a, b| {
        b.word
            .len()
            .cmp(&a.word.len())
            .then_with(|| b.freq.cmp(&a.freq))
            .then_with(|| b.score.total_cmp(&a.score))
    });

    let mut accepted: Vec<DiscoveredWord> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let subsumed = accepted.iter().any(|sup| {
            sup.word.len() > cand.word.len()
                && sup.word.contains(cand.word.as_str())
                && (cand.freq as f64) <= (sup.freq as f64) * 1.35
        });
        if !subsumed {
            accepted.push(cand);
        }
    }

    accepted.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.freq.cmp(&a.freq))
            .then_with(|| a.word.cmp(&b.word))
    });
    accepted.truncate(cfg.top_k);
    accepted
}
