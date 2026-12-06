//! Full native Rust GSE (Go Efficient Text Segmentation) Engine.
//!
//! All base models (`base_dict.bin`, `hmm_model.bin`, `pos_model.bin`,
//! `idf_table.bin`, `stop_words.bin`) are compiled at build time into
//! 8-byte-aligned static `.rodata` blobs:
//! - Sub-millisecond cold start per PostgreSQL backend
//! - Shared read-only OS memory pages across all database connections
//! - Zero-copy prefix search via Static Double-Array Trie
//! - Lock-free / microsecond hot-reloadable dynamic overlays for user words
//!   and custom stop words

pub mod dag;
pub mod dat;
pub mod hmm;
pub mod keywords;
pub mod pos;
pub mod stopwords;
pub mod text;

use std::cell::RefCell;

use once_cell::sync::Lazy;

pub use dag::{CutMode, PosSpan, SegmenterScratch, TokenKind, TokenSpan};
pub use dat::{BaseDict, CustomDictOverlay, DictView, FoundWord};
pub use hmm::HmmModel;
pub use keywords::{extract_tags_textrank, extract_tags_tfidf, IdfTable};
pub use pos::PosModel;
pub use stopwords::{BaseStopWords, CustomStopOverlay, StopWordsView};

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

pub static BASE_DICT: Lazy<BaseDict> = Lazy::new(|| BaseDict::from_aligned_bytes(BASE_DICT_RAW));
pub static HMM_MODEL: Lazy<HmmModel> = Lazy::new(|| HmmModel::from_aligned_bytes(HMM_MODEL_RAW));
pub static POS_MODEL: Lazy<PosModel> = Lazy::new(|| PosModel::from_aligned_bytes(POS_MODEL_RAW));
pub static IDF_TABLE: Lazy<IdfTable> = Lazy::new(|| IdfTable::from_aligned_bytes(IDF_TABLE_RAW));
pub static BASE_STOP_WORDS: Lazy<BaseStopWords> =
    Lazy::new(|| BaseStopWords::from_aligned_bytes(STOP_WORDS_RAW));

thread_local! {
    static SCRATCH: RefCell<SegmenterScratch> = RefCell::new(SegmenterScratch::default());
}

/// Run a closure with the thread-local reusable [`SegmenterScratch`].
#[inline]
pub fn with_scratch<R, F: FnOnce(&mut SegmenterScratch) -> R>(f: F) -> R {
    SCRATCH.with(|cell| f(&mut cell.borrow_mut()))
}

/// High-level standalone GSE engine handle combining the shared static base
/// models with dynamic custom dictionary & stop-word overlays.
pub struct GseEngine {
    pub custom_dict: CustomDictOverlay,
    pub custom_stop: CustomStopOverlay,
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
    pub fn replace_custom_dict(&mut self, overlay: CustomDictOverlay) {
        self.custom_dict = overlay;
    }

    #[inline]
    pub fn replace_custom_stop(&mut self, overlay: CustomStopOverlay) {
        self.custom_stop = overlay;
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
        let dict = self.dict_view();
        let mut out = Vec::with_capacity((text.len() / 4).max(8));
        with_scratch(|sc| {
            dag::segment_into(
                &dict,
                &HMM_MODEL,
                text,
                mode,
                use_hmm,
                alpha_num,
                include_non_words,
                sc,
                &mut out,
            );
        });
        out
    }

    /// Segment `text` into owned word strings (filters out blank/punct when `trim_non_words = true`).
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
            .map(|sp| sp.as_str(text).to_string())
            .collect()
    }

    /// Cut and remove stop words (`go-ego/gse` `CutStop`).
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

    /// Strip HTML tags, normalize whitespace, and segment (`go-ego/gse` `CutTrimHtml`).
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

    /// POS-tagged segmentation (`go-ego/gse` `Pos`).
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
                text,
                use_hmm,
                alpha_num,
                include_non_words,
                sc,
            )
        })
    }

    /// Suggest frequency for `word` (`go-ego/gse` `SuggestFreq`).
    pub fn suggest_freq(&self, word: &str) -> f64 {
        let dict = self.dict_view();
        with_scratch(|sc| dag::suggest_freq(&dict, &HMM_MODEL, word, sc))
    }

    /// TF-IDF keyword extraction (`go-ego/gse/hmm/idf`).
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
                &IDF_TABLE,
                &stop,
                text,
                top_k,
                allowed_pos,
                sc,
            )
        })
    }

    /// TextRank keyword extraction.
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
