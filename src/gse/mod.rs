//! Full native Rust GSE (Go Efficient Text Segmentation) Engine.
//!
//! All base models (`base_dict.bin`, `hmm_model.bin`, `pos_model.bin`,
//! `idf_table.bin`, `stop_words.bin`, `t2s.bin`) are compiled at build time
//! into 8-byte-aligned static `.rodata` blobs:
//! - 3-Tier hyper-speed lookup (`first_char` 168 KB -> `bigram_table` 4.19 MB -> `seg_dat`)
//! - Sub-millisecond cold start & 0 MB per-backend base dict heap
//! - Shared read-only OS memory pages across all PostgreSQL connections
//! - Multilingual CJK support: Simplified & Traditional Chinese, Japanese, Korean, English/Tech

pub mod crf;
pub mod crf_features;
pub mod dag;
pub mod dat;
pub mod discover;
pub mod hmm;
pub mod keywords;
pub mod pos;
pub mod stopwords;
pub mod t2s;
pub mod text;

use std::cell::RefCell;

use once_cell::sync::Lazy;

pub use crf::{CrfModel, CrfScratch};
pub use dag::{CutMode, PosSpan, SegmenterScratch, TokenKind, TokenSpan};
pub use dat::{BaseDict, CustomDictOverlay, DictView, FoundWord};
pub use discover::{discover_new_words, DiscoverConfig, DiscoveredWord};
pub use hmm::HmmModel;
pub use keywords::{extract_tags_textrank, extract_tags_tfidf, IdfTable};
pub use pos::PosModel;
pub use stopwords::{BaseStopWords, CustomStopOverlay, StopWordsView};
pub use t2s::T2sTable;

/// Compile-time 8-byte alignment wrapper for `include_bytes!`.
#[repr(C, align(8))]
pub struct AlignedBytes<const N: usize>(pub [u8; N]);

macro_rules! include_aligned {
    ($file:expr) => {{
        static BYTES: &AlignedBytes<{ include_bytes!(concat!(env!("OUT_DIR"), $file)).len() }> =
            &AlignedBytes(*include_bytes!(concat!(env!("OUT_DIR"), $file)));
        &BYTES.0
    }};
}

static BASE_DICT_RAW: &[u8] = include_aligned!("/base_dict.bin");
static HMM_MODEL_RAW: &[u8] = include_aligned!("/hmm_model.bin");
static POS_MODEL_RAW: &[u8] = include_aligned!("/pos_model.bin");
static IDF_TABLE_RAW: &[u8] = include_aligned!("/idf_table.bin");
static STOP_WORDS_RAW: &[u8] = include_aligned!("/stop_words.bin");
static T2S_TABLE_RAW: &[u8] = include_aligned!("/t2s.bin");
static CRF_MODEL_RAW: &[u8] = include_aligned!("/crf_model.bin");

pub static BASE_DICT: Lazy<BaseDict> = Lazy::new(|| BaseDict::from_aligned_bytes(BASE_DICT_RAW));
pub static HMM_MODEL: Lazy<HmmModel> = Lazy::new(|| HmmModel::from_aligned_bytes(HMM_MODEL_RAW));
pub static POS_MODEL: Lazy<PosModel> = Lazy::new(|| PosModel::from_aligned_bytes(POS_MODEL_RAW));
pub static IDF_TABLE: Lazy<IdfTable> = Lazy::new(|| IdfTable::from_aligned_bytes(IDF_TABLE_RAW));
pub static BASE_STOP_WORDS: Lazy<BaseStopWords> =
    Lazy::new(|| BaseStopWords::from_aligned_bytes(STOP_WORDS_RAW));
pub static T2S_TABLE: Lazy<T2sTable> = Lazy::new(|| T2sTable::from_aligned_bytes(T2S_TABLE_RAW));
pub static CRF_MODEL: Lazy<CrfModel> = Lazy::new(|| CrfModel::from_aligned_bytes(CRF_MODEL_RAW));

thread_local! {
    static SCRATCH: RefCell<SegmenterScratch> = RefCell::new(SegmenterScratch::default());
}

#[inline]
pub fn with_scratch<R, F: FnOnce(&mut SegmenterScratch) -> R>(f: F) -> R {
    SCRATCH.with(|cell| {
        struct ScratchShrinkGuard<'a>(&'a mut SegmenterScratch);
        impl Drop for ScratchShrinkGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.maybe_shrink();
            }
        }
        let mut sc = cell.borrow_mut();
        let guard = ScratchShrinkGuard(&mut sc);
        f(guard.0)
    })
}

#[cfg(test)]
pub fn scratch_allocated_bytes() -> usize {
    SCRATCH.with(|cell| cell.borrow().allocated_bytes())
}

/// High-level GSE engine combining shared `.rodata` base models with dynamic
/// per-database custom dictionary & stop-word overlays.
pub struct GseEngine {
    pub custom_dict: CustomDictOverlay,
    pub custom_stop: CustomStopOverlay,
    next_gen: u64,
}

impl Default for GseEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl GseEngine {
    pub fn new() -> Self {
        Self {
            custom_dict: CustomDictOverlay::new(),
            custom_stop: CustomStopOverlay::new(),
            next_gen: 1,
        }
    }

    #[inline]
    pub fn dict_view(&self) -> DictView<'_> {
        DictView::new(&BASE_DICT, &self.custom_dict)
    }

    #[inline]
    pub fn stop_view(&self) -> StopWordsView<'_> {
        StopWordsView::new(&BASE_STOP_WORDS, &self.custom_stop)
    }

    #[inline]
    pub fn replace_custom_dict(&mut self, mut overlay: CustomDictOverlay) {
        self.next_gen = self.next_gen.wrapping_add(1);
        overlay.generation = self.next_gen;
        self.custom_dict = overlay;
    }

    #[inline]
    pub fn replace_custom_stop(&mut self, overlay: CustomStopOverlay) {
        self.custom_stop = overlay;
    }

    /// Segment `text` into zero-copy byte spans written into a caller-owned buffer.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn cut_spans_into(
        &self,
        text: &str,
        mode: CutMode,
        use_hmm: bool,
        alpha_num: bool,
        include_non_words: bool,
        use_cache: bool,
        out: &mut Vec<TokenSpan>,
    ) {
        let dict = self.dict_view();
        with_scratch(|sc| {
            dag::segment_into(
                &dict,
                &HMM_MODEL,
                &CRF_MODEL,
                &T2S_TABLE,
                text,
                mode,
                use_hmm,
                alpha_num,
                include_non_words,
                use_cache,
                sc,
                out,
            );
        });
    }

    /// Segment `text` into zero-copy byte spans.
    #[inline]
    pub fn cut_spans(
        &self,
        text: &str,
        mode: CutMode,
        use_hmm: bool,
        alpha_num: bool,
        include_non_words: bool,
    ) -> Vec<TokenSpan> {
        self.cut_spans_ex(text, mode, use_hmm, alpha_num, include_non_words, true)
    }

    #[inline]
    pub fn cut_spans_ex(
        &self,
        text: &str,
        mode: CutMode,
        use_hmm: bool,
        alpha_num: bool,
        include_non_words: bool,
        use_cache: bool,
    ) -> Vec<TokenSpan> {
        let mut out = Vec::with_capacity((text.len() / 4).max(8));
        self.cut_spans_into(
            text,
            mode,
            use_hmm,
            alpha_num,
            include_non_words,
            use_cache,
            &mut out,
        );
        out
    }

    pub fn cut_words(
        &self,
        text: &str,
        mode: CutMode,
        use_hmm: bool,
        alpha_num: bool,
        trim_non_words: bool,
    ) -> Vec<String> {
        let spans = self.cut_spans(text, mode, use_hmm, alpha_num, !trim_non_words);
        spans
            .into_iter()
            .filter(|sp| !(mode == CutMode::Smart && sp.kind == TokenKind::Subword))
            .map(|sp| sp.as_str(text).to_string())
            .collect()
    }

    pub fn cut_stop(
        &self,
        text: &str,
        mode: CutMode,
        use_hmm: bool,
        alpha_num: bool,
    ) -> Vec<String> {
        let stop = self.stop_view();
        let spans = self.cut_spans(text, mode, use_hmm, alpha_num, false);
        spans
            .into_iter()
            .filter_map(|sp| {
                let w = sp.as_str(text);
                if stop.is_stop(w) {
                    None
                } else {
                    Some(w.to_string())
                }
            })
            .collect()
    }

    pub fn cut_trim_html(
        &self,
        html: &str,
        mode: CutMode,
        use_hmm: bool,
        alpha_num: bool,
    ) -> Vec<String> {
        let clean = text::filter_html(html);
        self.cut_words(&clean, mode, use_hmm, alpha_num, true)
    }

    pub fn pos(
        &self,
        text: &str,
        use_hmm: bool,
        alpha_num: bool,
        include_non_words: bool,
    ) -> Vec<PosSpan> {
        let dict = self.dict_view();
        with_scratch(|sc| {
            dag::pos_segment(
                &dict,
                &POS_MODEL,
                &T2S_TABLE,
                text,
                use_hmm,
                alpha_num,
                include_non_words,
                sc,
            )
        })
    }

    pub fn suggest_freq(&self, word: &str) -> f64 {
        let dict = self.dict_view();
        with_scratch(|sc| dag::suggest_freq(&dict, &HMM_MODEL, &T2S_TABLE, word, sc))
    }

    pub fn extract_tags(
        &self,
        text: &str,
        top_k: usize,
        allowed_pos: Option<&[&str]>,
    ) -> Vec<(String, f64)> {
        let dict = self.dict_view();
        let stop = self.stop_view();
        with_scratch(|sc| {
            extract_tags_tfidf(
                &dict,
                &HMM_MODEL,
                &POS_MODEL,
                &T2S_TABLE,
                &IDF_TABLE,
                &stop,
                text,
                top_k,
                allowed_pos,
                sc,
            )
        })
    }

    pub fn textrank(
        &self,
        text: &str,
        top_k: usize,
        window: usize,
        allowed_pos: Option<&[&str]>,
    ) -> Vec<(String, f64)> {
        let dict = self.dict_view();
        let stop = self.stop_view();
        with_scratch(|sc| {
            extract_tags_textrank(
                &dict,
                &POS_MODEL,
                &T2S_TABLE,
                &stop,
                text,
                top_k,
                window,
                allowed_pos,
                sc,
            )
        })
    }
}
