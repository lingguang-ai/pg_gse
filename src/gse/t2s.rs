//! Zero-copy Traditional-to-Simplified Chinese (`t2s`) converter.
//!
//! Direct-indexed `[u16; 20992]` table for the entire CJK BMP (`U+4E00..=U+9FFF`)
//! occupying only 42 KB in `.rodata` (L1/L2 cache resident).

const CJK_BMP_START: u32 = 0x4E00;
const CJK_BMP_END: u32 = 0x9FFF;
const CJK_BMP_LEN: usize = (CJK_BMP_END - CJK_BMP_START + 1) as usize;
const BITSET_WORDS: usize = CJK_BMP_LEN.div_ceil(64); // 328 * 8 = 2.6 KB (L1 cache!)

/// Zero-copy view over `t2s.bin`.
pub struct T2sTable {
    bitset: &'static [u64],
    map: &'static [u16],
}

impl T2sTable {
    pub fn from_aligned_bytes(bytes: &'static [u8]) -> Self {
        assert_eq!(&bytes[0..4], b"GSET", "invalid t2s.bin magic");
        let bitset_off = 8;
        let map_off = bitset_off + BITSET_WORDS * 8;
        assert!(bytes.len() >= map_off + CJK_BMP_LEN * 2);
        let bitset = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(bitset_off) as *const u64, BITSET_WORDS)
        };
        let map = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(map_off) as *const u16, CJK_BMP_LEN)
        };
        Self { bitset, map }
    }

    /// O(1) L1-cache bitset check whether a single CJK BMP code point has a
    /// distinct Simplified mapping.
    #[inline(always)]
    pub fn is_trad_cp(&self, cp: u32) -> bool {
        if (CJK_BMP_START..=CJK_BMP_END).contains(&cp) {
            let idx = (cp - CJK_BMP_START) as usize;
            (unsafe { *self.bitset.get_unchecked(idx >> 6) } & (1u64 << (idx & 63))) != 0
        } else {
            false
        }
    }

    /// Map a single CJK BMP code point to its Simplified equivalent (or itself).
    #[inline(always)]
    pub fn map_cp(&self, cp: u32) -> u32 {
        if (CJK_BMP_START..=CJK_BMP_END).contains(&cp) {
            let mapped = unsafe { *self.map.get_unchecked((cp - CJK_BMP_START) as usize) };
            if mapped != 0 {
                return mapped as u32;
            }
        }
        cp
    }

    #[inline(always)]
    pub fn map_char(&self, c: char) -> char {
        let cp = c as u32;
        let m = self.map_cp(cp);
        if m == cp {
            c
        } else {
            unsafe { char::from_u32_unchecked(m) }
        }
    }

    /// Fast check for a pure 3-byte CJK BMP (`U+4E00..=U+9FFF`) byte slice.
    #[inline]
    pub fn has_traditional_cjk3(&self, bytes: &[u8]) -> bool {
        let len = bytes.len();
        let bitset = self.bitset;
        let mut i = 0usize;
        while i + 2 < len {
            let b0 = unsafe { *bytes.get_unchecked(i) };
            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
            let b2 = unsafe { *bytes.get_unchecked(i + 2) };
            let cp =
                (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            let idx = (cp - CJK_BMP_START) as usize;
            if (unsafe { *bitset.get_unchecked(idx >> 6) } & (1u64 << (idx & 63))) != 0 {
                return true;
            }
            i += 3;
        }
        false
    }

    /// Fast check whether `text` contains any Traditional character with a
    /// distinct Simplified mapping (probes ONLY the 2.6 KB L1-resident bitset!).
    #[inline]
    pub fn has_traditional(&self, text: &str) -> bool {
        if text.is_ascii() {
            return false;
        }
        let bytes = text.as_bytes();
        let len = bytes.len();
        let bitset = self.bitset;
        let mut i = 0usize;
        while i < len {
            let b0 = unsafe { *bytes.get_unchecked(i) };
            if b0 < 0x80 {
                i += 1;
            } else if b0 < 0xE0 {
                i += 2;
            } else if b0 < 0xF0 {
                if (0xE4..=0xE9).contains(&b0) && i + 2 < len {
                    let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                    let b2 = unsafe { *bytes.get_unchecked(i + 2) };
                    let cp = (((b0 & 0x0F) as u32) << 12)
                        | (((b1 & 0x3F) as u32) << 6)
                        | ((b2 & 0x3F) as u32);
                    if (CJK_BMP_START..=CJK_BMP_END).contains(&cp) {
                        let idx = (cp - CJK_BMP_START) as usize;
                        if (unsafe { *bitset.get_unchecked(idx >> 6) } & (1u64 << (idx & 63))) != 0
                        {
                            return true;
                        }
                    }
                }
                i += 3;
            } else {
                i += 4;
            }
        }
        false
    }

    /// Convert Traditional Chinese characters in `text` to Simplified Chinese.
    /// Preserves exact UTF-8 byte lengths (every mapped BMP CJK char is 3 bytes -> 3 bytes!).
    pub fn convert(&self, text: &str) -> String {
        if !self.has_traditional(text) {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        for c in text.chars() {
            out.push(self.map_char(c));
        }
        out
    }

    /// Convert `text` into a reusable `String` scratch buffer.
    /// Every mapped Traditional BMP char (`U+4E00..=U+9FFF`, 3 UTF-8 bytes) maps
    /// to a Simplified BMP char (`U+4E00..=U+9FFF`, 3 UTF-8 bytes), so byte
    /// offsets in `out` match `text` 1-for-1!
    pub fn convert_into(&self, text: &str, out: &mut String) {
        out.clear();
        out.reserve(text.len());
        for c in text.chars() {
            out.push(self.map_char(c));
        }
    }
}
