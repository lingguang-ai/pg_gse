//! Keyword extraction: TF-IDF (`go-ego/gse/hmm/idf`) and TextRank.
//!
//! Uses the build-time compiled `idf_table.bin` (270k terms in a zero-copy
//! Static Double-Array Trie) for O(word_len) IDF lookups with zero startup cost.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::gse::dag::{
    match_cjk_date_components, pos_segment, segment_into, CutMode, SegmenterScratch, TokenKind,
};
use crate::gse::dat::{DictView, StaticDat};
use crate::gse::hmm::HmmModel;
use crate::gse::pos::PosModel;
use crate::gse::stopwords::StopWordsView;
use crate::gse::t2s::T2sTable;

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// Zero-copy IDF table compiled from `data/idf.txt.gz`.
pub struct IdfTable {
    dat: StaticDat,
    values: &'static [f32],
    pub median_idf: f32,
}

impl IdfTable {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(&bytes[0..4], b"GSEI", "invalid idf_table.bin magic");
        let dat_len = read_u32_le(bytes, 4) as usize;
        let word_count = read_u32_le(bytes, 8) as usize;
        let median_idf = read_f32_le(bytes, 12);

        let off = 16;
        let dat_bytes = dat_len * 8;
        let dat = StaticDat::from_aligned_bytes(&bytes[off..off + dat_bytes], dat_len);
        let val_off = off + dat_bytes;
        let values = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(val_off) as *const f32, word_count)
        };
        Self {
            dat,
            values,
            median_idf,
        }
    }

    #[inline]
    pub fn idf(&self, word: &str) -> f64 {
        if let Some(id) = self.dat.get(word.as_bytes()) {
            self.values[id as usize] as f64
        } else {
            self.median_idf as f64
        }
    }
}

/// Return true for pure numeric or CJK date/time tokens (e.g. `12`, `3.14`, `12月2日`, `2026年`)
/// that should not dominate default TF-IDF keyword extraction.
#[inline]
fn is_numeric_or_date_noise(kind: TokenKind, w: &str) -> bool {
    if kind == TokenKind::NumWord {
        return true;
    }
    let b = w.as_bytes();
    !b.is_empty() && b[0].is_ascii_digit() && match_cjk_date_components(b, 0).0 == b.len()
}

/// Extract top-K keywords via TF-IDF (`go-ego/gse/hmm/idf` parity).
#[allow(clippy::too_many_arguments)]
pub fn extract_tags_tfidf(
    dict: &DictView<'_>,
    hmm: &HmmModel,
    pos_model: &PosModel,
    t2s: &T2sTable,
    idf_table: &IdfTable,
    stop_words: &StopWordsView<'_>,
    text: &str,
    top_k: usize,
    allowed_pos: Option<&[&str]>,
    scratch: &mut SegmenterScratch,
) -> Vec<(String, f64)> {
    if text.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut freq: FxHashMap<String, f64> = FxHashMap::default();
    let mut total = 0.0f64;

    if let Some(pos_list) = allowed_pos {
        let allowed: FxHashSet<&str> = pos_list.iter().copied().collect();
        let spans = pos_segment(dict, pos_model, t2s, text, true, true, false, scratch);
        for sp in spans {
            if matches!(sp.kind, TokenKind::Blank | TokenKind::Punct) {
                continue;
            }
            if !allowed.contains(sp.pos.as_str()) {
                continue;
            }
            let w = &text[sp.start as usize..sp.end as usize];
            let trimmed = w.trim();
            if trimmed.chars().count() < 2 || stop_words.is_stop(trimmed) {
                continue;
            }
            let key = if trimmed.is_ascii() {
                trimmed.to_ascii_lowercase()
            } else {
                trimmed.to_string()
            };
            *freq.entry(key).or_insert(0.0) += 1.0;
            total += 1.0;
        }
    } else {
        let mut spans = Vec::new();
        segment_into(
            dict,
            hmm,
            &crate::gse::CRF_MODEL,
            t2s,
            text,
            CutMode::Precise,
            true,
            true,
            false,
            true,
            scratch,
            &mut spans,
        );
        for sp in spans {
            if matches!(sp.kind, TokenKind::Blank | TokenKind::Punct) {
                continue;
            }
            let w = sp.as_str(text).trim();
            if w.chars().count() < 2
                || is_numeric_or_date_noise(sp.kind, w)
                || stop_words.is_stop(w)
            {
                continue;
            }
            let key = if w.is_ascii() {
                w.to_ascii_lowercase()
            } else {
                w.to_string()
            };
            *freq.entry(key).or_insert(0.0) += 1.0;
            total += 1.0;
        }
    }

    if total == 0.0 {
        return Vec::new();
    }

    let mut scored: Vec<(String, f64)> = freq
        .into_iter()
        .map(|(w, cnt)| {
            let tf = cnt / total;
            let idf = idf_table.idf(&w);
            (w, tf * idf)
        })
        .collect();

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

/// Extract top-K keywords via graph-based TextRank (PageRank over a sliding
/// co-occurrence window of content words).
#[allow(clippy::too_many_arguments)]
pub fn extract_tags_textrank(
    dict: &DictView<'_>,
    pos_model: &PosModel,
    t2s: &T2sTable,
    stop_words: &StopWordsView<'_>,
    text: &str,
    top_k: usize,
    window: usize,
    allowed_pos: Option<&[&str]>,
    scratch: &mut SegmenterScratch,
) -> Vec<(String, f64)> {
    if text.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let default_pos = ["ns", "n", "vn", "v", "nz", "nr", "nt", "eng"];
    let pos_slice = allowed_pos.unwrap_or(&default_pos);
    let allowed: FxHashSet<&str> = pos_slice.iter().copied().collect();

    let spans = pos_segment(dict, pos_model, t2s, text, true, true, false, scratch);
    let mut words: Vec<String> = Vec::with_capacity(spans.len());
    for sp in spans {
        if matches!(sp.kind, TokenKind::Blank | TokenKind::Punct) {
            continue;
        }
        if !allowed.contains(sp.pos.as_str()) {
            continue;
        }
        let w = text[sp.start as usize..sp.end as usize].trim();
        if w.chars().count() < 2 || stop_words.is_stop(w) {
            continue;
        }
        words.push(if w.is_ascii() {
            w.to_ascii_lowercase()
        } else {
            w.to_string()
        });
    }

    if words.is_empty() {
        return Vec::new();
    }

    // Map unique words to dense node IDs.
    let mut id_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut vocab: Vec<String> = Vec::new();
    let mut seq: Vec<usize> = Vec::with_capacity(words.len());
    for w in words {
        let id = if let Some(&id) = id_map.get(&w) {
            id
        } else {
            let id = vocab.len();
            vocab.push(w.clone());
            id_map.insert(w, id);
            id
        };
        seq.push(id);
    }

    let n = vocab.len();
    if n == 1 {
        return vec![(vocab.remove(0), 1.0)];
    }

    // Build undirected weighted co-occurrence graph over sliding window.
    let span = window.max(2);
    let mut adj: Vec<FxHashMap<usize, f64>> = vec![FxHashMap::default(); n];
    for i in 0..seq.len() {
        let u = seq[i];
        let limit = (i + span).min(seq.len());
        for &v in &seq[(i + 1)..limit] {
            if u != v {
                *adj[u].entry(v).or_insert(0.0) += 1.0;
                *adj[v].entry(u).or_insert(0.0) += 1.0;
            }
        }
    }

    let out_sum: Vec<f64> = adj.iter().map(|m| m.values().sum()).collect();
    let damping = 0.85f64;
    let mut ws = vec![1.0 / (n as f64); n];
    let mut next_ws = vec![0.0f64; n];

    for _ in 0..20 {
        for u in 0..n {
            let mut s = 0.0f64;
            for (&v, &w_uv) in &adj[u] {
                if out_sum[v] > 0.0 {
                    s += (w_uv / out_sum[v]) * ws[v];
                }
            }
            next_ws[u] = (1.0 - damping) + damping * s;
        }
        std::mem::swap(&mut ws, &mut next_ws);
    }

    let max_w = ws.iter().copied().fold(0.0f64, f64::max).max(1e-12);
    let mut ranked: Vec<(String, f64)> = vocab
        .into_iter()
        .zip(ws)
        .map(|(w, score)| (w, score / max_w))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_k);
    ranked
}
