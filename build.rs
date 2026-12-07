//! Compile-time dictionary and statistical model builder for `pg_gse`.
//!
//! Compiles the embedded GSE/Jieba dictionaries in `data/` into zero-copy
//! 8-byte-aligned binary tables in `OUT_DIR`:
//! - `base_dict.bin` (v4):
//!   - Tier 1: `first_char_table` (`[FirstCharEntry; 20992]`, 168 KB, L2 cache)
//!   - Tier 2: `bigram_table` (`[BigramSlot; 524288]`, 4.19 MB, 34% load Fibonacci hash)
//!     and `ext_table` (`[BigramExt; ~104k]`, 833 KB)
//!   - Tier 3: `suffix34` (`[Suffix34; ~216k]`, 1.73 MB flat 3- & 4-char CJK words)
//!   - Tier 4: `long_dat` (~7,100 5+ char & non-CJK words, inline f32 `log_prob`)
//!   - Cold: `lookup_dat` + `WordMeta` (only touched by `find()`/`pos()`, never in hot cut)
//! - `hmm_model.bin`: BMES Hidden Markov Model with direct-indexed CJK BMP table
//! - `pos_model.bin`: 64-tag × 4-state POS HMM in CSR format
//! - `idf_table.bin`: Static Double-Array Trie + IDF weights for TF-IDF extraction
//! - `stop_words.bin`: Static Double-Array Trie of built-in Chinese & English stop words
//! - `t2s.bin`: 2.6 KB L1 bitset + 42 KB direct-indexed Traditional -> Simplified BMP table
//! - `crf_model.bin`: 512 KB zero-copy `.rodata` Linear Structured Perceptron (`Smart`/`CRF` mode)

#[path = "src/gse/crf_features.rs"]
mod crf_features;

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use libflate::gzip::Decoder;
use rustc_hash::FxHashMap;

const MIN_FLOAT: f64 = -3.14e100;
const CJK_BMP_START: u32 = 0x4E00;
const CJK_BMP_END: u32 = 0x9FFF;
const CJK_BMP_LEN: usize = (CJK_BMP_END - CJK_BMP_START + 1) as usize; // 20992
const BIGRAM_CAP: usize = 524_288; // 2^19 (34% load, ~1.15 avg probes!)
const BIGRAM_SHIFT: u32 = 32 - 19; // 13

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let data_dir = manifest_dir.join("data");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/gse/crf_features.rs");
    for f in [
        "dict.txt.gz",
        "hmm.model.gz",
        "posseg.txt.gz",
        "idf.txt.gz",
        "stop_words.txt",
        "t2s.txt",
        "crf_train.txt",
    ] {
        println!("cargo:rerun-if-changed={}", data_dir.join(f).display());
    }

    let (base_word_lp, base_log_total) = build_base_dict(
        &data_dir.join("dict.txt.gz"),
        &out_dir.join("base_dict.bin"),
    );
    build_hmm_model(
        &data_dir.join("hmm.model.gz"),
        &out_dir.join("hmm_model.bin"),
    );
    build_pos_model(
        &data_dir.join("posseg.txt.gz"),
        &out_dir.join("pos_model.bin"),
    );
    build_idf_table(&data_dir.join("idf.txt.gz"), &out_dir.join("idf_table.bin"));
    build_stop_words(
        &data_dir.join("stop_words.txt"),
        &out_dir.join("stop_words.bin"),
    );
    build_t2s_table(&data_dir.join("t2s.txt"), &out_dir.join("t2s.bin"));
    build_crf_model(
        &data_dir.join("crf_train.txt"),
        &base_word_lp,
        base_log_total,
        &out_dir.join("crf_model.bin"),
    );
}

/* ========================================================================== *
 * Static Double-Array Trie (Darts-style, pure-leaf packed, arbitrary negative leaf)
 * ========================================================================== */

#[derive(Clone, Copy)]
struct DatNode {
    base: i32,
    check: i32,
}

struct DatBuilder<'a> {
    /// Sorted unique non-empty keys with strictly-negative leaf payloads.
    keys: &'a [(&'a [u8], i32)],
    nodes: Vec<DatNode>,
    used: Vec<bool>,
    next_check_pos: usize,
}

impl<'a> DatBuilder<'a> {
    fn build_id_dat(keys: &'a [(&'a [u8], u32)]) -> Vec<DatNode> {
        let neg: Vec<(&[u8], i32)> = keys.iter().map(|&(k, id)| (k, -(id as i32) - 1)).collect();
        Self::build_raw(&neg)
    }

    fn build_raw(keys: &[(&[u8], i32)]) -> Vec<DatNode> {
        if keys.is_empty() {
            return vec![DatNode { base: 0, check: -2 }];
        }
        let init_cap = (keys.len() * 3).max(1024);
        let mut b = DatBuilder {
            keys,
            nodes: vec![DatNode { base: 0, check: -1 }; init_cap],
            used: vec![false; init_cap],
            next_check_pos: 1,
        };
        b.nodes[0] = DatNode { base: 1, check: -2 };
        b.used[0] = true;

        b.insert(0, keys.len(), 0, 0);

        let mut last_used = 0;
        for (i, &u) in b.used.iter().enumerate() {
            if u {
                last_used = i;
            }
        }
        b.nodes.truncate(last_used + 1);
        b.nodes
    }

    #[inline]
    fn ensure_len(&mut self, needed: usize) {
        if needed > self.nodes.len() {
            let new_len = (needed + 1024).max(self.nodes.len() * 2);
            self.nodes.resize(new_len, DatNode { base: 0, check: -1 });
            self.used.resize(new_len, false);
        }
    }

    fn insert(&mut self, left: usize, right: usize, depth: usize, parent: usize) {
        let mut children: Vec<(usize, usize, usize, Option<i32>)> = Vec::new();
        let mut cur = left;

        if self.keys[cur].0.len() == depth {
            let val = self.keys[cur].1;
            debug_assert!(val < 0, "DAT leaf payload must be strictly negative");
            children.push((0, cur, cur + 1, Some(val)));
            cur += 1;
        }

        while cur < right {
            let byte = self.keys[cur].0[depth];
            let label = (byte as usize) + 1;
            let start = cur;
            cur += 1;
            while cur < right && self.keys[cur].0[depth] == byte {
                cur += 1;
            }
            children.push((label, start, cur, None));
        }

        if children.is_empty() {
            return;
        }

        // Pure-leaf fast packing: store leaf payload directly in `nodes[parent].base`.
        if children.len() == 1 {
            if let Some(val) = children[0].3 {
                if parent != 0 {
                    self.nodes[parent].base = val;
                    return;
                }
            }
        }

        let first_label = children[0].0;
        let last_label = children[children.len() - 1].0;
        let mut pos = (first_label + 1).max(self.next_check_pos);
        let mut nonzero_num = 0usize;
        let mut first = true;

        let begin = loop {
            self.ensure_len(pos + (last_label - first_label) + 1);
            if self.used[pos] {
                nonzero_num += 1;
                pos += 1;
                continue;
            }
            if first {
                self.next_check_pos = pos;
                first = false;
            }
            let cand_begin = pos - first_label;
            debug_assert!(cand_begin >= 1);

            let mut ok = true;
            for &(label, _, _, _) in &children {
                if self.used[cand_begin + label] {
                    ok = false;
                    break;
                }
            }
            if ok {
                if (nonzero_num as f64) / ((pos - self.next_check_pos + 1) as f64) >= 0.95 {
                    self.next_check_pos = pos;
                }
                break cand_begin;
            }
            pos += 1;
        };

        self.nodes[parent].base = begin as i32;
        for &(label, _, _, leaf_val) in &children {
            let slot = begin + label;
            self.used[slot] = true;
            self.nodes[slot].check = parent as i32;
            if let Some(val) = leaf_val {
                self.nodes[slot].base = val;
            }
        }

        for (label, sub_l, sub_r, leaf_val) in children {
            if leaf_val.is_none() {
                self.insert(sub_l, sub_r, depth + 1, begin + label);
            }
        }
    }
}

fn dat_walk_state(nodes: &[DatNode], prefix: &[u8]) -> Option<usize> {
    let mut state: usize = 0;
    for &b in prefix {
        let base = nodes[state].base;
        if base < 0 {
            return None;
        }
        let next = (base as usize) + (b as usize) + 1;
        if next >= nodes.len() || nodes[next].check != state as i32 {
            return None;
        }
        state = next;
    }
    Some(state)
}

fn verify_raw_dat(nodes: &[DatNode], keys: &[(&[u8], i32)]) {
    for &(key, expected) in keys {
        let state = dat_walk_state(nodes, key).unwrap_or_else(|| {
            panic!(
                "DAT verification failed for key {:?}",
                String::from_utf8_lossy(key)
            )
        });
        let base = nodes[state].base;
        let got = if base < 0 {
            base
        } else {
            let leaf = base as usize;
            assert!(
                leaf < nodes.len() && nodes[leaf].check == state as i32,
                "DAT leaf missing for key {:?}",
                String::from_utf8_lossy(key)
            );
            nodes[leaf].base
        };
        assert_eq!(got, expected, "DAT value mismatch");
    }
}

fn verify_id_dat(nodes: &[DatNode], keys: &[(&[u8], u32)]) {
    let raw: Vec<(&[u8], i32)> = keys.iter().map(|&(k, id)| (k, -(id as i32) - 1)).collect();
    verify_raw_dat(nodes, &raw);
}

/* ========================================================================== *
 * Binary writer helpers
 * ========================================================================== */

fn pad_to(w: &mut BufWriter<File>, written: &mut usize, align: usize) {
    let rem = *written % align;
    if rem != 0 {
        let pad = align - rem;
        let zeros = [0u8; 8];
        w.write_all(&zeros[..pad]).unwrap();
        *written += pad;
    }
}

fn write_bytes(w: &mut BufWriter<File>, written: &mut usize, data: &[u8]) {
    w.write_all(data).unwrap();
    *written += data.len();
}

fn write_u32(w: &mut BufWriter<File>, written: &mut usize, v: u32) {
    write_bytes(w, written, &v.to_le_bytes());
}

fn write_i32(w: &mut BufWriter<File>, written: &mut usize, v: i32) {
    write_bytes(w, written, &v.to_le_bytes());
}

fn write_u16(w: &mut BufWriter<File>, written: &mut usize, v: u16) {
    write_bytes(w, written, &v.to_le_bytes());
}

fn write_f32(w: &mut BufWriter<File>, written: &mut usize, v: f32) {
    write_bytes(w, written, &v.to_le_bytes());
}

fn write_f64(w: &mut BufWriter<File>, written: &mut usize, v: f64) {
    write_bytes(w, written, &v.to_le_bytes());
}

fn open_gzip_reader(path: &Path) -> BufReader<Decoder<BufReader<File>>> {
    let f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {}", path.display(), e));
    let dec = Decoder::new(BufReader::new(f))
        .unwrap_or_else(|e| panic!("failed to init gzip decoder for {}: {}", path.display(), e));
    BufReader::new(dec)
}

#[inline]
fn is_cjk_bmp(c: char) -> bool {
    (CJK_BMP_START..=CJK_BMP_END).contains(&(c as u32))
}

#[inline]
fn pack_bigram_key(c0: char, c1: char) -> u32 {
    let i0 = (c0 as u32) - CJK_BMP_START;
    let i1 = (c1 as u32) - CJK_BMP_START;
    (i0 << 15) | i1
}

#[inline]
fn bigram_hash(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9) >> BIGRAM_SHIFT) as usize
}

/* ========================================================================== *
 * 1. 3-Tier Hyper-Speed Base Dictionary -> base_dict.bin (v3)
 * ========================================================================== */

fn build_base_dict(in_path: &Path, out_path: &Path) -> (FxHashMap<String, f32>, f32) {
    let reader = open_gzip_reader(in_path);
    let mut pos_map: FxHashMap<String, u16> = FxHashMap::default();
    let mut pos_list: Vec<String> = Vec::new();
    let mut intern_pos = |pos: &str| -> u16 {
        if let Some(&id) = pos_map.get(pos) {
            id
        } else {
            let id = pos_list.len() as u16;
            pos_list.push(pos.to_string());
            pos_map.insert(pos.to_string(), id);
            id
        }
    };
    intern_pos("");

    let mut word_map: FxHashMap<String, (u32, u16)> = FxHashMap::default();
    word_map.reserve(360_000);

    for line in reader.lines() {
        let line = line.expect("read dict line");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let word = match parts.next() {
            Some(w) if !w.is_empty() => w,
            _ => continue,
        };
        let freq: u32 = parts
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(1);
        let pos = parts.next().unwrap_or("");
        let pos_id = intern_pos(pos);
        word_map.insert(word.to_string(), (freq, pos_id));
    }

    let mut entries: Vec<(String, u32, u16)> =
        word_map.into_iter().map(|(w, (f, p))| (w, f, p)).collect();
    entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let total_freq: f64 = entries.iter().map(|(_, f, _)| *f as f64).sum();
    let log_total: f64 = total_freq.ln();

    // Compute per-word f32 log_prob (strictly negative for all freq > 0).
    let log_probs: Vec<f32> = entries
        .iter()
        .map(|(_, freq, _)| {
            if *freq == 0 {
                f32::NEG_INFINITY
            } else {
                let lp = ((*freq as f64).ln() - log_total) as f32;
                // Guard against pathological freq >= total_freq (impossible in real dict).
                if lp >= 0.0 {
                    -1e-6
                } else {
                    lp
                }
            }
        })
        .collect();

    // Cold full lookup DAT (all 349k words -> word_id) for `find()` / `pos()` / `suggest_freq()`.
    let lookup_keys: Vec<(&[u8], u32)> = entries
        .iter()
        .enumerate()
        .map(|(idx, (w, _, _))| (w.as_bytes(), idx as u32))
        .collect();
    let lookup_dat = DatBuilder::build_id_dat(&lookup_keys);
    verify_id_dat(&lookup_dat, &lookup_keys);

    // Tier 1: first_char_table ([FirstCharEntry; 20992], 168 KB)
    // Tier 2: bigram_table ([BigramSlot; 524_288], 4.19 MB) + ext_table ([BigramExt; ~104k], 833 KB)
    // Tier 3: suffix34 ([Suffix34; ~216k], 1.73 MB) — ALL 3-char & 4-char CJK words in flat cache lines!
    // Tier 4: long_dat (~7,100 5+ char & non-CJK words, ~200 KB) — inline f32 log_prob!
    let mut first_single_lp = vec![f32::NEG_INFINITY; CJK_BMP_LEN];
    let mut first_flags = vec![0u32; CJK_BMP_LEN];

    type BigramEntry = (Option<f32>, Vec<(u32, f32)>, bool);
    // Map packed bigram key -> (Option<bigram_lp>, Vec<(suffix34_key, lp)>, has_long)
    let mut bigram_info: FxHashMap<u32, BigramEntry> = FxHashMap::default();
    bigram_info.reserve(200_000);

    let mut long_dat_entries: Vec<(&[u8], i32)> = Vec::with_capacity(10_000);

    for (idx, (word, freq, _)) in entries.iter().enumerate() {
        if *freq == 0 {
            continue;
        }
        let lp = log_probs[idx];
        let lp_bits = lp.to_bits() as i32;
        assert!(lp_bits < 0, "log_prob must be strictly negative f32");

        let mut chars = word.chars();
        let c0 = chars.next().unwrap();
        let c1_opt = chars.next();
        let c2_opt = chars.next();
        let c3_opt = chars.next();
        let c4_opt = chars.next();

        if is_cjk_bmp(c0) {
            let idx0 = (c0 as u32 - CJK_BMP_START) as usize;
            match (c1_opt, c2_opt, c3_opt, c4_opt) {
                (None, _, _, _) => {
                    first_single_lp[idx0] = lp;
                }
                (Some(c1), None, _, _) if is_cjk_bmp(c1) => {
                    first_flags[idx0] |= 1;
                    let key = pack_bigram_key(c0, c1);
                    let e = bigram_info
                        .entry(key)
                        .or_insert_with(|| (None, Vec::new(), false));
                    e.0 = Some(lp);
                }
                (Some(c1), Some(c2), None, _) if is_cjk_bmp(c1) && is_cjk_bmp(c2) => {
                    // 3-char pure CJK BMP word -> flat suffix34!
                    first_flags[idx0] |= 1;
                    let key = pack_bigram_key(c0, c1);
                    let s_key = (((c2 as u32) - CJK_BMP_START) << 15) | 0x7FFF;
                    let e = bigram_info
                        .entry(key)
                        .or_insert_with(|| (None, Vec::new(), false));
                    e.1.push((s_key, lp));
                }
                (Some(c1), Some(c2), Some(c3), None)
                    if is_cjk_bmp(c1) && is_cjk_bmp(c2) && is_cjk_bmp(c3) =>
                {
                    // 4-char pure CJK BMP word -> flat suffix34!
                    first_flags[idx0] |= 1;
                    let key = pack_bigram_key(c0, c1);
                    let s_key =
                        (((c2 as u32) - CJK_BMP_START) << 15) | ((c3 as u32) - CJK_BMP_START);
                    let e = bigram_info
                        .entry(key)
                        .or_insert_with(|| (None, Vec::new(), false));
                    e.1.push((s_key, lp));
                }
                (Some(c1), Some(_), _, _) if is_cjk_bmp(c1) => {
                    // 5+ char CJK word (or 3/4 char with non-BMP tail) -> long_dat!
                    first_flags[idx0] |= 1;
                    let key = pack_bigram_key(c0, c1);
                    let e = bigram_info
                        .entry(key)
                        .or_insert_with(|| (None, Vec::new(), false));
                    e.2 = true;
                    long_dat_entries.push((word.as_bytes(), lp_bits));
                }
                _ => {
                    // CJK char 0 followed by non-CJK char -> flag fallback + long_dat!
                    first_flags[idx0] |= 2;
                    long_dat_entries.push((word.as_bytes(), lp_bits));
                }
            }
        } else {
            long_dat_entries.push((word.as_bytes(), lp_bits));
        }
    }

    let long_dat = DatBuilder::build_raw(&long_dat_entries);
    verify_raw_dat(&long_dat, &long_dat_entries);

    // Populate Tier 2 Fibonacci hash table + ext_table + flat suffix34 array.
    let mut bigram_keys = vec![u32::MAX; BIGRAM_CAP];
    let mut bigram_vals = vec![0i32; BIGRAM_CAP];
    let mut ext_table: Vec<(f32, u32)> = Vec::with_capacity(110_000);
    let mut suffix34: Vec<(u32, f32)> = Vec::with_capacity(225_000);

    let mut bigram_sorted: Vec<(u32, BigramEntry)> = bigram_info.into_iter().collect();
    bigram_sorted.sort_unstable_by_key(|(k, _)| *k);

    let mask = BIGRAM_CAP - 1;
    for (key, (lp_opt, mut sufs, has_long)) in bigram_sorted {
        let val: i32 = if sufs.is_empty() && !has_long {
            let lp = lp_opt.expect("non-ext bigram must have log_prob");
            let bits = lp.to_bits() as i32;
            assert!(bits < 0);
            bits
        } else {
            sufs.sort_unstable_by_key(|&(sk, _)| sk);
            let start = suffix34.len() as u32;
            let count = sufs.len() as u32;
            assert!(start < (1 << 20), "suffix34 start overflow: {}", start);
            assert!(count < (1 << 11), "suffix34 count overflow: {}", count);
            suffix34.extend_from_slice(&sufs);
            let meta = start | (count << 20) | (if has_long { 1u32 << 31 } else { 0 });
            let ext_idx = ext_table.len() as i32;
            ext_table.push((lp_opt.unwrap_or(f32::NEG_INFINITY), meta));
            ext_idx
        };

        let mut slot = bigram_hash(key) & mask;
        while bigram_keys[slot] != u32::MAX {
            slot = (slot + 1) & mask;
        }
        bigram_keys[slot] = key;
        bigram_vals[slot] = val;
    }

    // Build POS string blob + offsets.
    let mut pos_offsets: Vec<u32> = Vec::with_capacity(pos_list.len() + 1);
    let mut pos_blob: Vec<u8> = Vec::new();
    for p in &pos_list {
        pos_offsets.push(pos_blob.len() as u32);
        pos_blob.extend_from_slice(p.as_bytes());
    }
    pos_offsets.push(pos_blob.len() as u32);

    let f = File::create(out_path).expect("create base_dict.bin");
    let mut w = BufWriter::new(f);
    let mut written = 0usize;

    // Header (64 bytes, 8-byte aligned)
    write_bytes(&mut w, &mut written, b"GSED");
    write_u32(&mut w, &mut written, 4);
    write_u32(&mut w, &mut written, long_dat.len() as u32);
    write_u32(&mut w, &mut written, lookup_dat.len() as u32);
    write_u32(&mut w, &mut written, entries.len() as u32);
    write_u32(&mut w, &mut written, BIGRAM_CAP as u32);
    write_u32(&mut w, &mut written, ext_table.len() as u32);
    write_u32(&mut w, &mut written, suffix34.len() as u32);
    write_u32(&mut w, &mut written, pos_list.len() as u32);
    write_u32(&mut w, &mut written, pos_blob.len() as u32);
    write_f64(&mut w, &mut written, total_freq);
    write_f64(&mut w, &mut written, log_total);
    pad_to(&mut w, &mut written, 8);

    // Hot Tier 1: first_char_table (168 KB)
    for i in 0..CJK_BMP_LEN {
        write_f32(&mut w, &mut written, first_single_lp[i]);
        write_u32(&mut w, &mut written, first_flags[i]);
    }

    // Hot Tier 2: bigram_table (4.19 MB)
    for i in 0..BIGRAM_CAP {
        write_u32(&mut w, &mut written, bigram_keys[i]);
        write_i32(&mut w, &mut written, bigram_vals[i]);
    }

    // Hot Tier 2b: ext_table (~833 KB)
    for &(lp, meta) in &ext_table {
        write_f32(&mut w, &mut written, lp);
        write_u32(&mut w, &mut written, meta);
    }

    // Hot Tier 3: flat suffix34 array (~1.73 MB — zero pointer chasing for ALL 3 & 4 char words!)
    for &(sk, lp) in &suffix34 {
        write_u32(&mut w, &mut written, sk);
        write_f32(&mut w, &mut written, lp);
    }

    // Hot Tier 4: tiny long_dat (~200 KB — only 5+ char & non-CJK words!)
    for node in &long_dat {
        write_i32(&mut w, &mut written, node.base);
        write_i32(&mut w, &mut written, node.check);
    }

    // ---- Cold region below (never touched by Cut/CutSearch/to_tsvector/BM25!) ----
    for off in &pos_offsets {
        write_u32(&mut w, &mut written, *off);
    }
    pad_to(&mut w, &mut written, 8);
    write_bytes(&mut w, &mut written, &pos_blob);
    pad_to(&mut w, &mut written, 8);

    for node in &lookup_dat {
        write_i32(&mut w, &mut written, node.base);
        write_i32(&mut w, &mut written, node.check);
    }

    for &lp in &log_probs {
        write_f32(&mut w, &mut written, lp);
    }
    pad_to(&mut w, &mut written, 8);

    for (_, freq, pos_id) in &entries {
        write_u32(&mut w, &mut written, *freq);
        write_u16(&mut w, &mut written, *pos_id);
        write_u16(&mut w, &mut written, 0);
    }
    w.flush().unwrap();

    let mut word_lp: FxHashMap<String, f32> =
        FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
    for (idx, (word, freq, _)) in entries.into_iter().enumerate() {
        if freq > 0 {
            word_lp.insert(word, log_probs[idx]);
        }
    }
    (word_lp, log_total as f32)
}

/* ========================================================================== *
 * 2. BMES HMM Model -> hmm_model.bin
 * ========================================================================== */

fn build_hmm_model(in_path: &Path, out_path: &Path) {
    let reader = open_gzip_reader(in_path);
    let mut non_comment_lines: Vec<String> = Vec::new();
    for line in reader.lines() {
        let line = line.expect("read hmm line");
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        non_comment_lines.push(trimmed.to_string());
    }
    assert!(
        non_comment_lines.len() >= 9,
        "hmm.model expected >= 9 data lines, got {}",
        non_comment_lines.len()
    );

    let mut prob_start = [MIN_FLOAT; 4];
    for (i, tok) in non_comment_lines[0].split_whitespace().enumerate().take(4) {
        prob_start[i] = tok.parse::<f64>().expect("parse prob_start");
    }

    let mut prob_trans = [[MIN_FLOAT; 4]; 4];
    for r in 0..4 {
        for (c, tok) in non_comment_lines[1 + r]
            .split_whitespace()
            .enumerate()
            .take(4)
        {
            prob_trans[r][c] = tok.parse::<f64>().expect("parse prob_trans");
        }
    }

    let mut emit_bmp = vec![[MIN_FLOAT; 4]; CJK_BMP_LEN];
    let mut extra_map: FxHashMap<u32, [f64; 4]> = FxHashMap::default();

    for state in 0..4 {
        for pair in non_comment_lines[5 + state].split(',') {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }
            if let Some((ch_str, val_str)) = pair.split_once(':') {
                if let Some(ch) = ch_str.chars().next() {
                    let val: f64 = val_str.trim().parse().expect("parse hmm emit");
                    let cp = ch as u32;
                    if (CJK_BMP_START..=CJK_BMP_END).contains(&cp) {
                        emit_bmp[(cp - CJK_BMP_START) as usize][state] = val;
                    } else {
                        extra_map.entry(cp).or_insert([MIN_FLOAT; 4])[state] = val;
                    }
                }
            }
        }
    }

    let mut extra: Vec<(u32, [f64; 4])> = extra_map.into_iter().collect();
    extra.sort_unstable_by_key(|&(cp, _)| cp);

    let f = File::create(out_path).expect("create hmm_model.bin");
    let mut w = BufWriter::new(f);
    let mut written = 0usize;

    write_bytes(&mut w, &mut written, b"GSEH");
    write_u32(&mut w, &mut written, extra.len() as u32);
    for &p in &prob_start {
        write_f64(&mut w, &mut written, p);
    }
    for row in &prob_trans {
        for &p in row {
            write_f64(&mut w, &mut written, p);
        }
    }
    for row in &emit_bmp {
        for &p in row {
            write_f64(&mut w, &mut written, p);
        }
    }
    for &(cp, _) in &extra {
        write_u32(&mut w, &mut written, cp);
    }
    pad_to(&mut w, &mut written, 8);
    for &(_, row) in &extra {
        for p in row {
            write_f64(&mut w, &mut written, p);
        }
    }
    w.flush().unwrap();
}

/* ========================================================================== *
 * 3. POS Tagging HMM Model -> pos_model.bin
 * ========================================================================== */

fn build_pos_model(in_path: &Path, out_path: &Path) {
    let reader = open_gzip_reader(in_path);
    #[derive(PartialEq, Eq)]
    enum Section {
        None,
        Tags,
        Start,
        Trans,
        Emit,
        CharState,
    }
    let mut sec = Section::None;
    let mut tags: Vec<String> = Vec::new();
    let mut start_probs = [MIN_FLOAT; 256];
    let mut trans_lists: Vec<Vec<(u8, f64)>> = vec![Vec::new(); 256];
    let mut char_emits: FxHashMap<u32, FxHashMap<u8, f64>> = FxHashMap::default();
    let mut char_allowed: FxHashMap<u32, Vec<u8>> = FxHashMap::default();

    let encode_state = |bmes: u8, tag_idx: u8| -> u8 { (bmes << 6) | (tag_idx & 0x3F) };

    for line in reader.lines() {
        let line = line.expect("read posseg line");
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        match trimmed {
            "@TAGS" => {
                sec = Section::Tags;
                continue;
            }
            "@START" => {
                sec = Section::Start;
                continue;
            }
            "@TRANS" => {
                sec = Section::Trans;
                continue;
            }
            "@EMIT" => {
                sec = Section::Emit;
                continue;
            }
            "@CHAR_STATE" => {
                sec = Section::CharState;
                continue;
            }
            _ => {}
        }

        match sec {
            Section::Tags => {
                tags = trimmed.split(',').map(|s| s.to_string()).collect();
                assert_eq!(tags.len(), 64, "expected 64 POS tags");
            }
            Section::Start => {
                let mut it = trimmed.split(',');
                let bmes: u8 = it.next().unwrap().parse().unwrap();
                let tag: u8 = it.next().unwrap().parse().unwrap();
                let prob: f64 = it.next().unwrap().parse().unwrap();
                start_probs[encode_state(bmes, tag) as usize] = prob;
            }
            Section::Trans => {
                let mut parts = trimmed.split('|');
                let from_str = parts.next().unwrap();
                let (fb, ft) = from_str.split_once(',').unwrap();
                let from_st = encode_state(fb.parse().unwrap(), ft.parse().unwrap()) as usize;
                for item in parts {
                    let mut it = item.split(',');
                    let tb: u8 = it.next().unwrap().parse().unwrap();
                    let tt: u8 = it.next().unwrap().parse().unwrap();
                    let prob: f64 = it.next().unwrap().parse().unwrap();
                    trans_lists[from_st].push((encode_state(tb, tt), prob));
                }
            }
            Section::Emit => {
                let mut parts = trimmed.split('|');
                let st_str = parts.next().unwrap();
                let (sb, st) = st_str.split_once(',').unwrap();
                let state = encode_state(sb.parse().unwrap(), st.parse().unwrap());
                for item in parts {
                    if let Some((ch_s, p_s)) = item.rsplit_once(',') {
                        if let Some(ch) = ch_s.chars().next() {
                            let prob: f64 = p_s.parse().unwrap();
                            char_emits.entry(ch as u32).or_default().insert(state, prob);
                        }
                    }
                }
            }
            Section::CharState => {
                let mut parts = trimmed.split('|');
                let ch_s = parts.next().unwrap();
                if let Some(ch) = ch_s.chars().next() {
                    let cp = ch as u32;
                    let vec = char_allowed.entry(cp).or_default();
                    for item in parts {
                        if let Some((b_s, t_s)) = item.split_once(',') {
                            let st = encode_state(b_s.parse().unwrap(), t_s.parse().unwrap());
                            vec.push(st);
                        }
                    }
                    vec.sort_unstable();
                    vec.dedup();
                }
            }
            Section::None => {}
        }
    }

    let mut trans_offsets: Vec<u32> = Vec::with_capacity(257);
    let mut trans_targets: Vec<u8> = Vec::new();
    let mut trans_probs: Vec<f64> = Vec::new();
    for list in &mut trans_lists {
        list.sort_unstable_by_key(|&(to, _)| to);
        trans_offsets.push(trans_targets.len() as u32);
        for &(to, prob) in list.iter() {
            trans_targets.push(to);
            trans_probs.push(prob);
        }
    }
    trans_offsets.push(trans_targets.len() as u32);

    let mut bmp_emit_offsets: Vec<u32> = Vec::with_capacity(CJK_BMP_LEN + 1);
    let mut emit_states: Vec<u8> = Vec::new();
    let mut emit_probs: Vec<f64> = Vec::new();

    for cp in CJK_BMP_START..=CJK_BMP_END {
        bmp_emit_offsets.push(emit_states.len() as u32);
        if let Some(allowed) = char_allowed.get(&cp) {
            let emap = char_emits.get(&cp);
            for &st in allowed {
                emit_states.push(st);
                let prob = emap.and_then(|m| m.get(&st).copied()).unwrap_or(MIN_FLOAT);
                emit_probs.push(prob);
            }
        }
    }
    bmp_emit_offsets.push(emit_states.len() as u32);

    let mut extra_cps: Vec<u32> = char_allowed
        .keys()
        .copied()
        .filter(|&cp| !(CJK_BMP_START..=CJK_BMP_END).contains(&cp))
        .collect();
    extra_cps.sort_unstable();

    let mut extra_emit_offsets: Vec<u32> = Vec::with_capacity(extra_cps.len() + 1);
    for &cp in &extra_cps {
        extra_emit_offsets.push(emit_states.len() as u32);
        if let Some(allowed) = char_allowed.get(&cp) {
            let emap = char_emits.get(&cp);
            for &st in allowed {
                emit_states.push(st);
                let prob = emap.and_then(|m| m.get(&st).copied()).unwrap_or(MIN_FLOAT);
                emit_probs.push(prob);
            }
        }
    }
    extra_emit_offsets.push(emit_states.len() as u32);

    let mut tag_offsets: Vec<u32> = Vec::with_capacity(tags.len() + 1);
    let mut tag_blob: Vec<u8> = Vec::new();
    for t in &tags {
        tag_offsets.push(tag_blob.len() as u32);
        tag_blob.extend_from_slice(t.as_bytes());
    }
    tag_offsets.push(tag_blob.len() as u32);

    let f = File::create(out_path).expect("create pos_model.bin");
    let mut w = BufWriter::new(f);
    let mut written = 0usize;

    write_bytes(&mut w, &mut written, b"GSEP");
    write_u32(&mut w, &mut written, tags.len() as u32);
    write_u32(&mut w, &mut written, trans_targets.len() as u32);
    write_u32(&mut w, &mut written, extra_cps.len() as u32);
    write_u32(&mut w, &mut written, emit_states.len() as u32);
    write_u32(&mut w, &mut written, tag_blob.len() as u32);

    for off in &tag_offsets {
        write_u32(&mut w, &mut written, *off);
    }
    write_bytes(&mut w, &mut written, &tag_blob);
    pad_to(&mut w, &mut written, 8);

    for &p in &start_probs {
        write_f64(&mut w, &mut written, p);
    }
    for &off in &trans_offsets {
        write_u32(&mut w, &mut written, off);
    }
    pad_to(&mut w, &mut written, 8);
    write_bytes(&mut w, &mut written, &trans_targets);
    pad_to(&mut w, &mut written, 8);
    for &p in &trans_probs {
        write_f64(&mut w, &mut written, p);
    }

    for &off in &bmp_emit_offsets {
        write_u32(&mut w, &mut written, off);
    }
    for &cp in &extra_cps {
        write_u32(&mut w, &mut written, cp);
    }
    for &off in &extra_emit_offsets {
        write_u32(&mut w, &mut written, off);
    }
    pad_to(&mut w, &mut written, 8);
    write_bytes(&mut w, &mut written, &emit_states);
    pad_to(&mut w, &mut written, 8);
    for &p in &emit_probs {
        write_f64(&mut w, &mut written, p);
    }
    w.flush().unwrap();
}

/* ========================================================================== *
 * 4. IDF Table -> idf_table.bin
 * ========================================================================== */

fn build_idf_table(in_path: &Path, out_path: &Path) {
    let reader = open_gzip_reader(in_path);
    let mut map: FxHashMap<String, f32> = FxHashMap::default();
    map.reserve(280_000);

    for line in reader.lines() {
        let line = line.expect("read idf line");
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let word = match parts.next() {
            Some(w) if !w.is_empty() => w,
            _ => continue,
        };
        if let Some(val_s) = parts.next() {
            if let Ok(val) = val_s.parse::<f32>() {
                map.insert(word.to_string(), val);
            }
        }
    }

    let mut entries: Vec<(String, f32)> = map.into_iter().collect();
    entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut sorted_vals: Vec<f32> = entries.iter().map(|(_, v)| *v).collect();
    sorted_vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let median_idf = if sorted_vals.is_empty() {
        11.95
    } else {
        sorted_vals[sorted_vals.len() / 2]
    };

    let key_refs: Vec<(&[u8], u32)> = entries
        .iter()
        .enumerate()
        .map(|(idx, (w, _))| (w.as_bytes(), idx as u32))
        .collect();

    let dat = DatBuilder::build_id_dat(&key_refs);
    verify_id_dat(&dat, &key_refs);

    let f = File::create(out_path).expect("create idf_table.bin");
    let mut w = BufWriter::new(f);
    let mut written = 0usize;

    write_bytes(&mut w, &mut written, b"GSEI");
    write_u32(&mut w, &mut written, dat.len() as u32);
    write_u32(&mut w, &mut written, entries.len() as u32);
    write_f32(&mut w, &mut written, median_idf);

    for node in &dat {
        write_i32(&mut w, &mut written, node.base);
        write_i32(&mut w, &mut written, node.check);
    }
    for (_, val) in &entries {
        write_f32(&mut w, &mut written, *val);
    }
    w.flush().unwrap();
}

/* ========================================================================== *
 * 5. Built-in Stop Words -> stop_words.bin
 * ========================================================================== */

fn build_stop_words(in_path: &Path, out_path: &Path) {
    let mut content = String::new();
    File::open(in_path)
        .expect("open stop_words.txt")
        .read_to_string(&mut content)
        .expect("read stop_words.txt");

    let mut words: Vec<String> = content
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.to_lowercase())
        .collect();
    words.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    words.dedup();

    let key_refs: Vec<(&[u8], u32)> = words
        .iter()
        .enumerate()
        .map(|(idx, w)| (w.as_bytes(), idx as u32))
        .collect();

    let dat = DatBuilder::build_id_dat(&key_refs);
    verify_id_dat(&dat, &key_refs);

    let f = File::create(out_path).expect("create stop_words.bin");
    let mut w = BufWriter::new(f);
    let mut written = 0usize;

    write_bytes(&mut w, &mut written, b"GSES");
    write_u32(&mut w, &mut written, dat.len() as u32);
    write_u32(&mut w, &mut written, words.len() as u32);
    write_u32(&mut w, &mut written, 0);

    for node in &dat {
        write_i32(&mut w, &mut written, node.base);
        write_i32(&mut w, &mut written, node.check);
    }
    w.flush().unwrap();

    let _ = fs::metadata(out_path).unwrap();
}

/* ========================================================================== *
 * 6. Traditional -> Simplified BMP table -> t2s.bin (42 KB direct table)
 * ========================================================================== */

fn build_t2s_table(in_path: &Path, out_path: &Path) {
    let mut content = String::new();
    File::open(in_path)
        .expect("open t2s.txt")
        .read_to_string(&mut content)
        .expect("read t2s.txt");

    let mut table = vec![0u16; CJK_BMP_LEN];
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(trad_s), Some(simp_s)) = (parts.next(), parts.next()) else {
            continue;
        };
        if trad_s.chars().count() != 1 || simp_s.chars().count() != 1 {
            continue;
        }
        let tc = trad_s.chars().next().unwrap();
        let sc = simp_s.chars().next().unwrap();
        if tc != sc && is_cjk_bmp(tc) && is_cjk_bmp(sc) {
            table[(tc as u32 - CJK_BMP_START) as usize] = sc as u16;
        }
    }

    let f = File::create(out_path).expect("create t2s.bin");
    let mut w = BufWriter::new(f);
    let mut written = 0usize;
    write_bytes(&mut w, &mut written, b"GSET");
    write_u32(&mut w, &mut written, CJK_BMP_LEN as u32);
    // 2.6 KB L1-resident bitset (328 * u64 = 20,992 bits) for ultra-fast `has_traditional`!
    let mut bitset = vec![0u64; CJK_BMP_LEN.div_ceil(64)];
    for (i, &mapped) in table.iter().enumerate() {
        if mapped != 0 {
            bitset[i >> 6] |= 1u64 << (i & 63);
        }
    }
    for &word in &bitset {
        write_bytes(&mut w, &mut written, &word.to_le_bytes());
    }
    for &mapped in &table {
        write_u16(&mut w, &mut written, mapped);
    }
    w.flush().unwrap();
}

/* ========================================================================== *
 * 7. Linear Structured Perceptron / CRF Model -> crf_model.bin (512 KB .rodata)
 * ========================================================================== */

fn build_crf_model(
    train_path: &Path,
    word_lp: &FxHashMap<String, f32>,
    log_total: f32,
    out_path: &Path,
) {
    use crf_features::{
        char_affix_class, extract_char_features, feature_bucket, CRF_BUCKETS, INVALID_TRANS,
        STATE_B, STATE_E, STATE_M, STATE_S, VALID_TRANS,
    };

    let mut content = String::new();
    File::open(train_path)
        .expect("open crf_train.txt")
        .read_to_string(&mut content)
        .expect("read crf_train.txt");

    struct TrainSample {
        chars: Vec<u32>,
        dag_tags: Vec<u8>,
        dict_bmes: Vec<u8>,
        affix_cls: Vec<u8>,
        gold: Vec<u8>,
    }

    let fallback_lp = -log_total;
    let mut samples: Vec<TrainSample> = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        let mut raw = String::new();
        let mut gold: Vec<u8> = Vec::new();
        for tok in &tokens {
            let tc: Vec<char> = tok.chars().collect();
            raw.push_str(tok);
            if tc.len() == 1 {
                gold.push(STATE_S as u8);
            } else {
                gold.push(STATE_B as u8);
                for _ in 1..(tc.len() - 1) {
                    gold.push(STATE_M as u8);
                }
                gold.push(STATE_E as u8);
            }
        }

        let char_offsets: Vec<usize> = raw
            .char_indices()
            .map(|(o, _)| o)
            .chain(std::iter::once(raw.len()))
            .collect();
        let chars: Vec<u32> = raw.chars().map(|c| c as u32).collect();
        let n = chars.len();
        if n < 2 {
            continue;
        }
        let affix_cls: Vec<u8> = chars.iter().map(|&cp| char_affix_class(cp)).collect();

        // Exact reverse DP DAG using the same base_dict word log-probabilities.
        let mut route_prob = vec![0.0f32; n + 1];
        let mut route_next = vec![n; n + 1];
        let mut dict_bmes = vec![0u8; n];

        for i in 0..n {
            let max_j = (i + 8).min(n);
            for j in (i + 1)..=max_j {
                let slice = &raw[char_offsets[i]..char_offsets[j]];
                if word_lp.contains_key(slice) {
                    let clen = j - i;
                    if clen == 1 {
                        dict_bmes[i] |= 1 << STATE_S;
                    } else {
                        dict_bmes[i] |= 1 << STATE_B;
                        for bm in dict_bmes.iter_mut().take(j - 1).skip(i + 1) {
                            *bm |= 1 << STATE_M;
                        }
                        dict_bmes[j - 1] |= 1 << STATE_E;
                    }
                }
            }
        }

        for k in (0..n).rev() {
            let mut best_p = f32::NEG_INFINITY;
            let mut best_j = k + 1;
            let mut saw_single = false;
            let max_j = (k + 8).min(n);
            for j in (k + 1)..=max_j {
                let slice = &raw[char_offsets[k]..char_offsets[j]];
                if let Some(&lp) = word_lp.get(slice) {
                    if j == k + 1 {
                        saw_single = true;
                    }
                    let cand = lp + route_prob[j];
                    if cand > best_p || (cand == best_p && j > best_j) {
                        best_p = cand;
                        best_j = j;
                    }
                }
            }
            if !saw_single {
                let cand = fallback_lp + route_prob[k + 1];
                if cand > best_p || (cand == best_p && k + 1 > best_j) {
                    best_p = cand;
                    best_j = k + 1;
                }
            }
            route_prob[k] = best_p;
            route_next[k] = best_j;
        }

        let mut dag_tags = vec![STATE_S as u8; n];
        let mut x = 0usize;
        while x < n {
            let y = route_next[x];
            let clen = y - x;
            if clen == 1 {
                dag_tags[x] = STATE_S as u8;
            } else {
                dag_tags[x] = STATE_B as u8;
                for dt in dag_tags.iter_mut().take(y - 1).skip(x + 1) {
                    *dt = STATE_M as u8;
                }
                dag_tags[y - 1] = STATE_E as u8;
            }
            x = y;
        }

        samples.push(TrainSample {
            chars,
            dag_tags,
            dict_bmes,
            affix_cls,
            gold,
        });
    }

    // Averaged Structured Perceptron in the exact 65,536-bucket hashed weight space.
    let mut w = vec![[0.0f64; 4]; CRF_BUCKETS];
    let mut w_sum = vec![[0.0f64; 4]; CRF_BUCKETS];
    let trans = [[0.0f64; 4]; 4];
    let mut trans_sum = [[0.0f64; 4]; 4];

    // Modest positive prior on F0 (`dag_tags[t] == s`) so ordinary unseen text smoothly
    // inherits the 349,045-word 4-tier DAG unless context/morphology overrides it.
    for s in [STATE_B, STATE_M, STATE_E, STATE_S] {
        let bk = feature_bucket(0, s as u64, 0, 0);
        w[bk][s] = 4.0;
    }

    let epochs = 18usize;
    let mut step = 0u64;
    for _ in 0..epochs {
        for smp in &samples {
            step += 1;
            let n = smp.chars.len();

            // Precompute features for this sample.
            let feats_all: Vec<[usize; crf_features::NUM_FEATURES]> = (0..n)
                .map(|t| {
                    extract_char_features(
                        &smp.chars,
                        &smp.dag_tags,
                        &smp.dict_bmes,
                        &smp.affix_cls,
                        t,
                    )
                })
                .collect();

            // Viterbi decode with current weights.
            let mut prev_dp = [f64::NEG_INFINITY; 4];
            let mut backptr = vec![[0u8; 4]; n];
            {
                let mut emit = [0.0f64; 4];
                for &bk in &feats_all[0] {
                    for s in 0..4 {
                        emit[s] += w[bk][s];
                    }
                }
                prev_dp[STATE_B] = emit[STATE_B];
                prev_dp[STATE_S] = emit[STATE_S];
            }
            for t in 1..n {
                let mut emit = [0.0f64; 4];
                for &bk in &feats_all[t] {
                    for s in 0..4 {
                        emit[s] += w[bk][s];
                    }
                }
                let mut curr_dp = [f64::NEG_INFINITY; 4];
                for curr in 0..4 {
                    let mut best = f64::NEG_INFINITY;
                    let mut bp = 0u8;
                    for prev in 0..4 {
                        if !VALID_TRANS[prev][curr] || !prev_dp[prev].is_finite() {
                            continue;
                        }
                        let cand = prev_dp[prev] + trans[prev][curr] + emit[curr];
                        if cand > best {
                            best = cand;
                            bp = prev as u8;
                        }
                    }
                    curr_dp[curr] = best;
                    backptr[t][curr] = bp;
                }
                prev_dp = curr_dp;
            }

            let mut pred = vec![STATE_S as u8; n];
            let mut cur = if prev_dp[STATE_E] >= prev_dp[STATE_S] {
                STATE_E as u8
            } else {
                STATE_S as u8
            };
            pred[n - 1] = cur;
            for t in (1..n).rev() {
                cur = backptr[t][cur as usize];
                pred[t - 1] = cur;
            }

            if pred != smp.gold {
                for t in 0..n {
                    let g = smp.gold[t] as usize;
                    let p = pred[t] as usize;
                    if g != p {
                        for &bk in &feats_all[t] {
                            w[bk][g] += 1.0;
                            w[bk][p] -= 1.0;
                        }
                    }
                }
                // Residual anchor: keep F0 as a pure DAG-agreement prior so sparse
                // ambiguity updates learn lexical/affix residuals instead of drifting
                // the global M-state baseline for unseen 3/4-char dictionary words.
                for s in [STATE_B, STATE_M, STATE_E, STATE_S] {
                    let bk = feature_bucket(0, s as u64, 0, 0);
                    w[bk] = [0.0; 4];
                    w[bk][s] = 6.0;
                }
            }

            // Accumulate running average.
            for (ws, wt) in w_sum.iter_mut().zip(w.iter()) {
                for s in 0..4 {
                    ws[s] += wt[s];
                }
            }
            for r in 0..4 {
                for c in 0..4 {
                    trans_sum[r][c] += trans[r][c];
                }
            }
        }
    }

    let inv_steps = 1.0 / (step.max(1) as f64);
    let mut max_abs = 1e-6f64;
    for ws in &w_sum {
        for &v in ws {
            let a = (v * inv_steps).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    for row in &trans_sum {
        for &v in row {
            let a = (v * inv_steps).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    let scale = 12_000.0 / max_abs;

    let f = File::create(out_path).expect("create crf_model.bin");
    let mut bw = BufWriter::new(f);
    let mut written = 0usize;
    write_bytes(&mut bw, &mut written, b"GSEC");
    write_u32(&mut bw, &mut written, CRF_BUCKETS as u32);

    for r in 0..4 {
        for c in 0..4 {
            let q = if VALID_TRANS[r][c] {
                (trans_sum[r][c] * inv_steps * scale).round() as i32
            } else {
                INVALID_TRANS
            };
            write_i32(&mut bw, &mut written, q);
        }
    }
    assert_eq!(written, 72);

    for ws in &w_sum {
        for &v in ws {
            let q = (v * inv_steps * scale)
                .round()
                .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
            write_bytes(&mut bw, &mut written, &q.to_le_bytes());
        }
    }
    bw.flush().unwrap();
}
