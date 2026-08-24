//! Segmentation engine abstraction.
//!
//! Two engines satisfy this trait:
//!  * [`JiebaSegmenter`]  — Option A (default): wraps `jieba-rs`, a
//!    battle-tested Rust implementation of the same DAG+Viterbi+HMM family
//!    that go-gse uses.
//!  * [`GseSegmenter`]    — Option B (feature `gse-engine`): a faithful port
//!    of `go-ego/gse`'s `dag.go` / `segmenter.go` / `hmm`. See
//!    `docs/RESEARCH.md` §1.3.

/// Segmentation mode, mirroring go-gse's cut family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutMode {
    /// DAG + Viterbi + HMM only — go-gse `Cut(text, true)`. Cleanest postings
    /// for BM25: one token per word, no duplicated subwords.
    Precise,
    /// Precise cut plus freq-filtered 2/3-gram subwords — go-gse `CutSearch`.
    /// Higher recall at index and query time, at the cost of bigger postings.
    Search,
    /// Every DAG substring — go-gse `CutAll`. Largest index, junk fragments.
    All,
}

impl CutMode {
    /// Parse a mode name (case-insensitive, common aliases accepted).
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "precise" | "cut" | "accurate" => Self::Precise,
            "search" | "searching" | "cutsearch" | "cut_search" => Self::Search,
            "all" | "full" | "cutall" | "cut_all" => Self::All,
            _ => return None,
        })
    }

    /// The canonical lowercase name of the mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Precise => "precise",
            Self::Search => "search",
            Self::All => "all",
        }
    }
}

/// A single token produced by the segmenter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// The lexeme surface form.
    pub word: String,
    /// Byte offset of the token start within the input text.
    pub start: usize,
    /// Optional part-of-speech tag (go-gse / jieba `attr`), e.g. "n", "v".
    pub pos: Option<String>,
}

/// A text segmenter. Implementations must be cheap to *call*; the expensive
/// model/dictionary load happens once at construction.
pub trait Segmenter: Send + Sync {
    /// Cut `text` into tokens in order, using the given mode.
    fn cut(&self, text: &str, mode: CutMode) -> Vec<Token>;
}

/* ------------------------------------------------------------------ *
 * Option A — jieba-rs (default engine)
 * ------------------------------------------------------------------ */

pub struct JiebaSegmenter {
    inner: jieba_rs::Jieba,
}

impl Default for JiebaSegmenter {
    fn default() -> Self {
        Self {
            // Loads the embedded jieba dict + HMM model once.
            inner: jieba_rs::Jieba::new(),
        }
    }
}

impl JiebaSegmenter {
    /// Add a user dictionary word (zhparser `custom_word` parity).
    #[allow(dead_code)] // M3 API surface: custom-word admin
    pub fn add_user_word(&mut self, word: &str, freq: Option<usize>, pos: Option<&str>) {
        self.inner.add_word(word, freq, pos);
    }
}

impl Segmenter for JiebaSegmenter {
    fn cut(&self, text: &str, mode: CutMode) -> Vec<Token> {
        // Map our modes onto jieba-rs, always with HMM on for OOV words
        // (go-gse `Cut(text, true)`). `tokenize` reports real byte offsets;
        // `CutAll` has no TokenizeMode variant, so use jieba's `cut_all`.
        // `CutAll` has no TokenizeMode variant, so call jieba's `cut_all`,
        // which likewise reports real byte offsets.
        let toks: Vec<jieba_rs::Token<'_>> = match mode {
            CutMode::Precise => self.inner.tokenize(text, jieba_rs::TokenizeMode::Default, true),
            CutMode::Search => self.inner.tokenize(text, jieba_rs::TokenizeMode::Search, true),
            CutMode::All => self.inner.cut_all(text),
        };
        toks.into_iter()
            .map(|t| Token {
                word: t.word.to_string(),
                start: t.start,
                pos: None,
            })
            .collect()
    }
}

/* ------------------------------------------------------------------ *
 * Option B — go-gse port (feature `gse-engine`)
 * ------------------------------------------------------------------ */

#[cfg(feature = "gse-engine")]
pub struct GseSegmenter {
    // TODO(M4): port go-gse DAG (prefix trie) + Viterbi + HMM(BMES).
    //   - dict: fst/trie of `word -> (freq, pos)`
    //   - DAG construction per rune window
    //   - Viterbi over log(freq)-log(total)
    //   - HMM for OOV, parameters from go-ego/gse `hmm` package
    _priv: (),
}

#[cfg(feature = "gse-engine")]
impl Segmenter for GseSegmenter {
    fn cut(&self, _text: &str, _mode: CutMode) -> Vec<Token> {
        unimplemented!("port go-gse segmenter; see docs/RESEARCH.md M4")
    }
}
