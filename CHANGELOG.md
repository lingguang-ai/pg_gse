# Changelog

All notable changes to `pg_gse` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-20

### Added
- **Unsupervised Corpus New-Word Discovery (`gse_discover_words`, `src/gse/discover.rs`)**:
  - Two-pass pure-Rust Pointwise Mutual Information (PMI) + Left/Right Branching
    Entropy miner with sub-fragment suppression and 128 MB SPI safety guard.
  - Optional `auto_add => true` batch-inserts newly discovered domain terms into
    `pg_gse_custom_word` (`ON CONFLICT DO NOTHING`, preserving user-disabled
    words) with a single trigger fire for real-time zero-reconnect pool sync.
- **Zero-Copy Linear Structured Perceptron / CRF Precision Mode (`src/gse/crf.rs`, `src/gse/crf_features.rs`)**:
  - Build-time trained 65,536-bucket (`512 KB`, L2-resident `.rodata`, 0 MB heap)
    Averaged Structured Perceptron over 16 pure-integer feature templates
    (`c[-2..+2]` unigrams, char bigrams/skip-bigram, 4-tier DAG & dictionary
    boundary features, and morphological affix classes) with overflow-safe `i64`
    Viterbi BMES decoding (~50 MB/s uncached on CPU).
  - Quoted short-term extraction (`“...”`, `‘...’`, `「...」`, `『...』`, `《...》`)
    preserving intact quoted phrases alongside T2S-aware constituent subwords for
    unquoted query recall and deduplicated `ts_headline`.
  - Exposed via `pg_gse.mode = 'smart'` / `'crf'`, `gse_cut_smart(text)`, and
    fixed text search configuration `gse_chinese_smart`.
- **Zero-Overhead CJK Date/Time Entity Recognition & TF-IDF Noise Filtering**:
  - Recognizes `12月2日`, `2026年12月2日`, `10时30分` cleanly with `CutSearch`
    sub-components and `t` POS tag; filters pure numeric/date noise out of
    default `gse_extract_tags()`.
- **Head-to-Head `zhparser` v2.4 Live PostgreSQL Benchmark (`sql/benchmark_vs_zhparser.sql`)**.
- **Apple Silicon (`darwin-arm64`) & Linux ARM64 (`linux-arm64`) Prebuilt Releases**:
  - Expanded `.github/workflows/release.yml` to build, live-verify, and publish
    native `darwin-arm64` (PostgreSQL 16–18, `.dylib`) and `linux-arm64`
    (PostgreSQL 16–19, `.so`) tarballs alongside `linux-x86_64`.

### Fixed
- **P0 Crash — Removed `panic = "abort"` from `[profile.release]` (`Cargo.toml`)**:
  - Restored default `panic = "unwind"` required by `pgrx`'s `error!()`,
    `#[pg_guard]`, and SPI error propagation so invalid inputs (e.g.,
    `gse_tokenize('测试', 'bad_mode')`, `gse_set_mode(...)`, `gse_add_word('')`)
    return clean SQL `ERROR`s instead of killing the backend with `SIGABRT` and
    triggering PostgreSQL crash recovery.
  - Added error-unwind regression tests in `sql/test_gse_full.sql` and
    `sql/test_realtime_pool.py`.
- **Bounded Thread-Local Memory High-Watermarks (`src/parser.rs`, `src/gse/`)**:
  - Added `Drop`-guarded shrink caps on `SPAN_POOL` (`> 65_536 → 1_024`,
    covering both the default fast path and the filtered path) and
    `SegmenterScratch` (`DAG`, `t2s_buf`, `HMM`, `POS`, `CRF` scratch buffers)
    so oversized outlier documents cannot pin tens/hundreds of MB permanently
    in pooled backend processes.
- **Early Release of `ParserInput::Owned` in `gse_end` (`src/parser.rs`)**:
  - Resets `st.input` to `ParserInput::Empty` in `gse_end` instead of waiting
    for PostgreSQL `MemoryContext` reset, reducing peak memory in multi-call
    expressions and before `make_tsvector` allocation.
- **Smart/CRF Mode Accuracy**:
  - Derived Smart/CRF base spans from DAG+HMM+ASCII coalescing, locked embedded
    ASCII tokens, lexicalized DAG-context features, and supported middle-dot
    quoted titles.

### Changed
- Updated repository URLs and metadata to `https://github.com/lingguang-ai/pg_gse`.

## [0.2.0] - 2026-12-06

### Added
- **4-Tier Zero-Copy Native Rust CJK & GSE Engine (`src/gse/`)**:
  - Build-time compiled (`build.rs`), 8-byte-aligned `.rodata` zero-copy tables:
    4-tier base dictionary (`first_char_table` 168 KB L2 table → 34% load
    Fibonacci `bigram_table` + `ext_table` → flat contiguous 3/4-char `suffix34`
    → compact `long_dat` for 5+/non-CJK words), 2.6 KB L1 T2S bitset + 42 KB
    BMP table, direct-indexed CJK BMP BMES HMM, 64-tag × 4-state CSR POS HMM,
    270,131-term IDF DAT, and built-in Chinese/English stop words DAT.
  - L2 direct-mapped `ClauseCache` (2,048 slots, auto-invalidated on dict
    updates) delivering **1.58 GB/s** cached Search throughput alongside
    **189 MB/s** raw uncached Precise throughput (**1.49× `jieba-rs`**).
  - **Multilingual CJK & Web Tokenization**: transparent Traditional Chinese
    segmentation + `gse_t2s()` / `pg_gse.t2s` cross-script matching, Japanese
    Kanji/Katakana/Hiragana particle-aware splitting, Korean Hangul + `CutSearch`
    josa stem recall, and URL/email preservation.
  - All 5 GSE segmentation modes (`search`, `precise`, `dag`, `all`, `hmm`)
    with single-pass reverse DP and thread-local scratch buffer pooling.
  - Full SQL NLP API (40 functions): `gse_tokenize_full`, `gse_cut`,
    `gse_cut_search`, `gse_cut_all`, `gse_cut_hmm`, `gse_cut_stop`,
    `gse_cut_trim`, `gse_cut_trim_html`, `gse_t2s`, `gse_pos`, `gse_pos_trim`,
    `gse_filter_html`, `gse_filter_symbol`, `gse_filter_emoji`,
    `gse_filter_lang`, `gse_normalize`, `gse_trim_punct`, `gse_extract_tags`
    (TF-IDF), `gse_textrank`, `gse_find`, `gse_suggest_freq`, `gse_is_stop`,
    `gse_add_word`, `gse_delete_word`, `gse_add_stop_word`,
    `gse_remove_stop_word`, `gse_dict_status`.
- **PostgreSQL 19 Support (`pgrx 0.20.1`)**:
  - Upgraded to `pgrx 0.20` with single-pass `cdylib` schema generation and
    official support for **PostgreSQL 15, 16, 17, 18, and 19** (`pg15`–`pg19`).
- **Real-Time Zero-Reconnect Pool Sync (`src/dict_sync.rs`)**:
  - Automatic cross-backend custom dictionary & stop-word hot-reload without
    reconnecting connection pools, via PostgreSQL Shared Memory `PgAtomic`
    per-database epochs (when preloaded) and PostgreSQL Shared Invalidation
    (`CacheInvalidateRelcacheByRelid` + `CacheRegisterRelcacheCallback`, works
    even without `shared_preload_libraries`).
  - Full transactional (`COMMIT`/`ROLLBACK`/`SAVEPOINT`), MVCC
    (`REPEATABLE READ`), and empty `search_path` safety.
  - `pg_gse_stop_word` table and built-in word suppression (`enabled = false`).
- **Connection-Pool-Safe PostgreSQL GUCs (`src/guc.rs`)**:
  - `pg_gse.mode`, `pg_gse.hmm`, `pg_gse.enable_stop_words`,
    `pg_gse.filter_punct`, `pg_gse.lowercase`, `pg_gse.normalize_width`,
    `pg_gse.alpha_num`, `pg_gse.t2s`, `pg_gse.clause_cache`,
    `pg_gse.pos_filter`, `pg_gse.auto_sync`.
- **Multi-Lextype Zero-Copy Parser & Custom `gse_headline` (`src/parser.rs`)**:
  - Zero-copy `ParserInput::Borrowed` fast path + pooled `SPAN_POOL`/`TOK_POOL`
    buffers for zero per-call heap allocations in `to_tsvector()`.
  - 8 lextypes (`word`, `subword`, `asciiword`, `numword`, `punct`, `blank`,
    `stopword`, `posfiltered`) and fixed-mode configs (`gse_chinese_search`,
    `gse_chinese_precise`, `gse_chinese_all`).
  - `gse_headline` deduplicates overlapping `CutSearch` subwords and preserves
    original spaces and Chinese punctuation in `ts_headline()`.
- **Verification, Benchmarks & Packaging**:
  - Multi-stage runnable PostgreSQL `Dockerfile` with M1/M2/Full-GSE and
    two-connection zero-reconnect pool harness (`sql/test_realtime_pool.py`).
  - Automated GitHub Release workflow building prebuilt PG16/17/18/19 Linux
    extension tarballs with SHA256 checksums.

### Fixed
- Fixed `gse_tokenize()` `byte_offset` emitting Unicode character offsets
  instead of exact UTF-8 byte offsets.
- Aligned default mode to `search` (`CutSearch`) to match `docs/RESEARCH.md`
  and `sql/test_bm25.sql` subword recall expectations.
- Fixed `Dockerfile` M2 sentinel checks (`=true` instead of `=t`) and tracked
  `Cargo.lock` in git so `cargo --locked` succeeds in CI.
- Removed runtime `jieba-rs` dependency from the extension shared library
  (retained as a `dev-dependency` for comparative benchmarks).

## [0.1.0] - 2026-08-24

### Added
- Initial `pgrx` 0.16 skeleton with `jieba-rs` backend, basic 4-function
  `TEXT SEARCH PARSER`, `gse_chinese` config, and initial `pg_textsearch` BM25
  integration verified on PostgreSQL 17 & 18.
