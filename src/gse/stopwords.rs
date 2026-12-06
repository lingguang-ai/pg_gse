//! Stop words engine: zero-copy built-in DAT + dynamic database overlay.
//!
//! Supports both adding custom stop words (`enabled = true`) and explicitly
//! overriding/disabling built-in stop words (`enabled = false`) from the
//! `pg_gse_stop_word` table.

use rustc_hash::FxHashSet;

use crate::gse::dat::StaticDat;

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// Zero-copy built-in stop words dictionary (`stop_words.bin`).
pub struct BaseStopWords {
    dat: StaticDat,
    word_count: usize,
}

impl BaseStopWords {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(&bytes[0..4], b"GSES", "invalid stop_words.bin magic");
        let dat_len = read_u32_le(bytes, 4) as usize;
        let word_count = read_u32_le(bytes, 8) as usize;
        let dat = StaticDat::from_aligned_bytes(&bytes[16..], dat_len);
        Self { dat, word_count }
    }

    #[inline]
    pub fn word_count(&self) -> usize {
        self.word_count
    }

    #[inline]
    pub fn contains(&self, word: &str) -> bool {
        if word.is_ascii() {
            let mut buf = [0u8; 64];
            if word.len() <= buf.len() {
                for (i, &b) in word.as_bytes().iter().enumerate() {
                    buf[i] = b.to_ascii_lowercase();
                }
                return self.dat.get(&buf[..word.len()]).is_some();
            }
            let lower = word.to_ascii_lowercase();
            return self.dat.get(lower.as_bytes()).is_some();
        }
        self.dat.get(word.as_bytes()).is_some()
    }
}

/// Dynamic stop words overlay loaded from `pg_gse_stop_word`.
#[derive(Default, Clone)]
pub struct CustomStopOverlay {
    added: FxHashSet<String>,
    disabled: FxHashSet<String>,
}

impl CustomStopOverlay {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_rows<'a, I>(rows: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, bool)>,
    {
        let mut ov = Self::new();
        for (word, enabled) in rows {
            let w = word.trim();
            if w.is_empty() {
                continue;
            }
            let norm = if w.is_ascii() {
                w.to_ascii_lowercase()
            } else {
                w.to_string()
            };
            if enabled {
                ov.disabled.remove(&norm);
                ov.added.insert(norm);
            } else {
                ov.added.remove(&norm);
                ov.disabled.insert(norm);
            }
        }
        ov
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.disabled.is_empty()
    }

    #[inline]
    pub fn added_count(&self) -> usize {
        self.added.len()
    }

    #[inline]
    pub fn disabled_count(&self) -> usize {
        self.disabled.len()
    }
}

/// Unified read-only view over built-in + custom stop words.
#[derive(Clone, Copy)]
pub struct StopWordsView<'a> {
    pub base: &'a BaseStopWords,
    pub overlay: &'a CustomStopOverlay,
}

impl<'a> StopWordsView<'a> {
    #[inline]
    pub fn new(base: &'a BaseStopWords, overlay: &'a CustomStopOverlay) -> Self {
        Self { base, overlay }
    }

    #[inline]
    pub fn is_stop(&self, word: &str) -> bool {
        if word.is_empty() {
            return true;
        }
        if !self.overlay.is_empty() {
            if word.is_ascii() {
                let lower = word.to_ascii_lowercase();
                if self.overlay.disabled.contains(&lower) {
                    return false;
                }
                if self.overlay.added.contains(&lower) {
                    return true;
                }
            } else {
                if self.overlay.disabled.contains(word) {
                    return false;
                }
                if self.overlay.added.contains(word) {
                    return true;
                }
            }
        }
        self.base.contains(word)
    }
}
