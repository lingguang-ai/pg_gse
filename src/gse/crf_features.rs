//! Shared pure-integer feature extractor (`c[-2..+2]`, bigrams, dictionary
//! boundaries, affix classes) and BMES transition constants used by BOTH the
//! build-time Averaged Structured Perceptron trainer (`build.rs`) and the
//! zero-copy runtime `Smart`/`CRF` segmenter (`src/gse/crf.rs`).
//!
//! Sharing this file guarantees 100% identical feature hashing and state transitions
//! between compile-time training and runtime inference with zero code duplication.

pub const CRF_BUCKETS: usize = 65_536;
pub const CRF_MASK: usize = CRF_BUCKETS - 1;
pub const NUM_FEATURES: usize = 16;
pub const INVALID_TRANS: i32 = -1_000_000_000;

/// BMES state indices.
pub const STATE_B: usize = 0;
pub const STATE_M: usize = 1;
pub const STATE_E: usize = 2;
pub const STATE_S: usize = 3;

/// Valid BMES transitions mask (`true` = allowed).
pub const VALID_TRANS: [[bool; 4]; 4] = [
    // From B -> M, E
    [false, true, true, false],
    // From M -> M, E
    [false, true, true, false],
    // From E -> B, S
    [true, false, false, true],
    // From S -> B, S
    [true, false, false, true],
];

/// Compact morphological / affix class for a Unicode code point.
#[inline(always)]
pub fn char_affix_class(cp: u32) -> u8 {
    match char::from_u32(cp) {
        // Common organization / agency suffixes & heads
        Some(
            '局' | '部' | '委' | '院' | '署' | '厅' | '所' | '会' | '办' | '司' | '行' | '校'
            | '厂' | '馆' | '站' | '网' | '总',
        ) => 1,
        // Productive compound-forming modifiers (`扼杀式收购`, `分布式`, `数字化`, `结构性`)
        Some('式' | '型' | '化' | '性' | '级' | '类' | '版' | '制' | '派' | '论' | '法') => {
            2
        }
        // High-frequency grammatical particles (almost always standalone `S`)
        Some(
            '的' | '地' | '得' | '了' | '着' | '过' | '和' | '与' | '及' | '或' | '在' | '是'
            | '对' | '把' | '被' | '从' | '将' | '由' | '以' | '之' | '也' | '都' | '就' | '而'
            | '但' | '并' | '于' | '等',
        ) => 3,
        // CJK numerals
        Some(
            '零' | '一' | '二' | '两' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十'
            | '百' | '千' | '万' | '亿',
        ) => 4,
        // Common city / geo suffixes (`南京市`, `长春市`, `北京市`, `浙江省`)
        Some('市' | '省' | '区' | '县' | '镇' | '村' | '州' | '港' | '江' | '河' | '山' | '湖') => {
            5
        }
        _ => 0,
    }
}

/// Fast 64-bit FxHash mixer mapping a `(template_id, a, b, c)` tuple to a bucket in `0..CRF_BUCKETS`.
#[inline(always)]
pub fn feature_bucket(template: u64, a: u64, b: u64, c: u64) -> usize {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = template.wrapping_mul(K);
    h = (h.rotate_left(7) ^ a).wrapping_mul(K);
    h = (h.rotate_left(11) ^ b).wrapping_mul(K);
    h = (h.rotate_left(17) ^ c).wrapping_mul(K);
    ((h ^ (h >> 32)) as usize) & CRF_MASK
}

/// Extract the 16 hashed feature bucket indices for character position `t` in a block of length `n`
/// (covering `c[-2..+2]` unigrams, char bigrams/skip-bigram, 4-tier DAG & dict boundary features,
/// and morphological affix context).
#[inline(always)]
pub fn extract_char_features(
    chars: &[u32],
    dag_tags: &[u8],
    dict_bmes: &[u8],
    affix_cls: &[u8],
    t: usize,
) -> [usize; NUM_FEATURES] {
    let n = chars.len();
    const BOS: u64 = 0x10_0001;
    const EOS: u64 = 0x10_0002;
    const TAG_PAD: u64 = 4;
    const BMES_PAD: u64 = 16;

    let c0 = chars[t] as u64;
    let cm1 = if t >= 1 { chars[t - 1] as u64 } else { BOS };
    let cm2 = if t >= 2 { chars[t - 2] as u64 } else { BOS };
    let cp1 = if t + 1 < n { chars[t + 1] as u64 } else { EOS };
    let cp2 = if t + 2 < n { chars[t + 2] as u64 } else { EOS };

    let d0 = dag_tags[t] as u64;
    let dm1 = if t >= 1 {
        dag_tags[t - 1] as u64
    } else {
        TAG_PAD
    };
    let dp1 = if t + 1 < n {
        dag_tags[t + 1] as u64
    } else {
        TAG_PAD
    };

    let m0 = dict_bmes[t] as u64;
    let mm1 = if t >= 1 {
        dict_bmes[t - 1] as u64
    } else {
        BMES_PAD
    };
    let mp1 = if t + 1 < n {
        dict_bmes[t + 1] as u64
    } else {
        BMES_PAD
    };

    let a0 = affix_cls[t] as u64;
    let am1 = if t >= 1 { affix_cls[t - 1] as u64 } else { 7 };
    let ap1 = if t + 1 < n {
        affix_cls[t + 1] as u64
    } else {
        7
    };

    let affix_bk = if am1 != 0 || a0 != 0 || ap1 != 0 {
        feature_bucket(14, am1, a0, (ap1 << 3) | d0)
    } else {
        feature_bucket(14, c0, d0, 0)
    };

    [
        feature_bucket(0, d0, 0, 0),
        feature_bucket(1, c0, d0, dm1),
        feature_bucket(2, c0, d0, dp1),
        feature_bucket(3, c0, m0, d0),
        feature_bucket(4, c0, 0, 0),
        feature_bucket(5, cm1, 0, 0),
        feature_bucket(6, cm2, 0, 0),
        feature_bucket(7, cp1, 0, 0),
        feature_bucket(8, cp2, 0, 0),
        feature_bucket(9, cm1, c0, 0),
        feature_bucket(10, c0, cp1, 0),
        feature_bucket(11, cm1, cp1, 0),
        feature_bucket(12, cm2, cm1, 0),
        feature_bucket(13, cp1, cp2, 0),
        affix_bk,
        feature_bucket(15, c0, mm1, (m0 << 4) | mp1),
    ]
}
