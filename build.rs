//! Compile-time dictionary and statistical model builder for `pg_gse`.
//!
//! Reads the gzipped GSE/Jieba dictionaries in `data/` and compiles them into
//! zero-copy aligned binary tables in `OUT_DIR`:
//!   - `base_dict.bin`  : Static Double-Array Trie + word frequencies/log-probs/POS IDs
//!   - `hmm_model.bin`  : BMES Hidden Markov Model with direct-indexed CJK BMP table
//!   - `pos_model.bin`  : 64-tag × 4-state POS HMM in CSR format
//!   - `idf_table.bin`  : Static Double-Array Trie + IDF weights for TF-IDF extraction
//!   - `stop_words.bin` : Static Double-Array Trie of built-in Chinese & English stop words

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

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let data_dir = manifest_dir.join("data");

    println!("cargo:rerun-if-changed=build.rs");
    for f in [
        "dict.txt.gz",
        "hmm.model.gz",
        "posseg.txt.gz",
        "idf.txt.gz",
        "stop_words.txt",
    ] {
        println!("cargo:rerun-if-changed={}", data_dir.join(f).display());
    }

    build_base_dict(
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
}

/* ========================================================================== *
 * Static Double-Array Trie (Darts-style) builder & verifier
 * ========================================================================== */

#[derive(Clone, Copy)]
struct DatNode {
    base: i32,
    check: i32,
}

struct DatBuilder<'a> {
    keys: &'a [(&'a [u8], u32)],
    nodes: Vec<DatNode>,
    used: Vec<bool>,
    next_check_pos: usize,
}

impl<'a> DatBuilder<'a> {
    fn build(keys: &'a [(&'a [u8], u32)]) -> Vec<DatNode> {
        if keys.is_empty() {
            return vec![DatNode { base: 0, check: -2 }];
        }
        let init_cap = (keys.len() * 3).max(1024);
        let mut b = Self {
            keys,
            nodes: vec![DatNode { base: 0, check: -1 }; init_cap],
            used: vec![false; init_cap],
            next_check_pos: 1,
        };
        // Reserve root node 0.
        b.nodes[0] = DatNode { base: 1, check: -2 };
        b.used[0] = true;

        b.insert(0, keys.len(), 0, 0);

        // Trim trailing unused slots.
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
        // Collect distinct child transitions: (label, sub_left, sub_right, leaf_val).
        // label 0 = end-of-word marker; label (byte + 1) in 1..=256 = byte transition.
        let mut children: Vec<(usize, usize, usize, Option<u32>)> = Vec::new();
        let mut cur = left;

        if self.keys[cur].0.len() == depth {
            children.push((0, cur, cur + 1, Some(self.keys[cur].1)));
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

        // Pure-leaf fast packing: if this node has ONLY an end-of-word marker
        // and no byte children, encode `-(val + 1)` directly in `nodes[parent].base`!
        // Cuts DAT size nearly in half and eliminates leaf cache misses.
        if children.len() == 1 {
            if let Some(val) = children[0].3 {
                if parent != 0 {
                    self.nodes[parent].base = -(val as i32) - 1;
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

        // Reserve all sibling slots before recursing.
        self.nodes[parent].base = begin as i32;
        for &(label, _, _, leaf_val) in &children {
            let slot = begin + label;
            self.used[slot] = true;
            self.nodes[slot].check = parent as i32;
            if let Some(val) = leaf_val {
                self.nodes[slot].base = -(val as i32) - 1;
            }
        }

        // Recurse into non-leaf children.
        for (label, sub_l, sub_r, leaf_val) in children {
            if leaf_val.is_none() {
                self.insert(sub_l, sub_r, depth + 1, begin + label);
            }
        }
    }
}

fn verify_dat(nodes: &[DatNode], keys: &[(&[u8], u32)]) {
    for &(key, expected) in keys {
        let mut state: usize = 0;
        for &b in key {
            let base = nodes[state].base;
            assert!(base >= 0, "unexpected negative base during verify");
            let next = (base as usize) + (b as usize) + 1;
            assert!(
                next < nodes.len() && nodes[next].check == state as i32,
                "DAT verification failed for key {:?}",
                String::from_utf8_lossy(key)
            );
            state = next;
        }
        let base = nodes[state].base;
        let got = if base < 0 {
            (-base - 1) as u32
        } else {
            let leaf = base as usize;
            assert!(
                leaf < nodes.len() && nodes[leaf].check == state as i32,
                "DAT leaf missing for key {:?}",
                String::from_utf8_lossy(key)
            );
            (-nodes[leaf].base - 1) as u32
        };
        assert_eq!(got, expected, "DAT value mismatch");
    }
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

/* ========================================================================== *
 * 1. Base Dictionary -> base_dict.bin
 * ========================================================================== */

fn build_base_dict(in_path: &Path, out_path: &Path) {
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
    // Ensure "" (empty/unknown) is id 0, "x" is well-defined.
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
    // Sort lexicographically by UTF-8 bytes for Static DAT construction.
    entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let total_freq: f64 = entries.iter().map(|(_, f, _)| *f as f64).sum();
    let log_total: f64 = total_freq.ln();

    let key_refs: Vec<(&[u8], u32)> = entries
        .iter()
        .enumerate()
        .map(|(idx, (w, _, _))| (w.as_bytes(), idx as u32))
        .collect();

    let dat = DatBuilder::build(&key_refs);
    verify_dat(&dat, &key_refs);

    // Build POS blob + offsets.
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

    write_bytes(&mut w, &mut written, b"GSED");
    write_u32(&mut w, &mut written, 2);
    write_u32(&mut w, &mut written, dat.len() as u32);
    write_u32(&mut w, &mut written, entries.len() as u32);
    write_f64(&mut w, &mut written, total_freq);
    write_f64(&mut w, &mut written, log_total);
    write_u32(&mut w, &mut written, pos_list.len() as u32);
    write_u32(&mut w, &mut written, pos_blob.len() as u32);

    for off in &pos_offsets {
        write_u32(&mut w, &mut written, *off);
    }
    pad_to(&mut w, &mut written, 8);
    write_bytes(&mut w, &mut written, &pos_blob);
    pad_to(&mut w, &mut written, 8);

    for node in &dat {
        write_i32(&mut w, &mut written, node.base);
        write_i32(&mut w, &mut written, node.check);
    }

    // Hot dense array: log_probs (4 bytes per word -> ~1.4 MB, fits in L2/L3 cache!)
    for (_, freq, _) in &entries {
        let log_prob = if *freq == 0 {
            f32::NEG_INFINITY
        } else {
            ((*freq as f64).ln() - log_total) as f32
        };
        write_f32(&mut w, &mut written, log_prob);
    }
    pad_to(&mut w, &mut written, 8);

    // Cold metadata array: (freq: u32, pos_id: u16, _pad: u16) = 8 bytes per word.
    for (_, freq, pos_id) in &entries {
        write_u32(&mut w, &mut written, *freq);
        write_u16(&mut w, &mut written, *pos_id);
        write_u16(&mut w, &mut written, 0);
    }
    w.flush().unwrap();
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

    // Line 0: prob_start (4 floats: B, E, M, S)
    let mut prob_start = [MIN_FLOAT; 4];
    for (i, tok) in non_comment_lines[0].split_whitespace().enumerate().take(4) {
        prob_start[i] = tok.parse::<f64>().expect("parse prob_start");
    }

    // Lines 1..=4: prob_trans 4x4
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

    // Lines 5..=8: prob_emit for B, E, M, S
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
    // Per-char emission map: char_u32 -> map[state_u8 -> f64]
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

    // Flatten trans_lists to CSR (sorted by target state).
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

    // Flatten per-char (state, emit_prob) CSR: BMP direct + sorted extras.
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

    // Tag string blob.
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

    let dat = DatBuilder::build(&key_refs);
    verify_dat(&dat, &key_refs);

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

    let dat = DatBuilder::build(&key_refs);
    verify_dat(&dat, &key_refs);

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
