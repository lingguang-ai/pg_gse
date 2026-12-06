# Changelog

All notable changes to `pg_gse` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-06

### Added
- **100% Native Rust GSE Engine (`src/gse/`)**:
  - Build-time compiled (`build.rs`), 8-byte-aligned `.rodata` zero-copy tables:
    pure-leaf Static Double-Array Trie (349,045 words), direct-indexed CJK BMP
    BMES HMM, 64-tag × 4-state CSR POS HMM, 270,131-term IDF DAT, and built-in
    Chinese/English stop words DAT.
  - All 5 GSE segmentation modes (`search`, `precise`, `dag`, `all`, `hmm`)
    with single-pass reverse DP and thread-local scratch buffer pooling.
  - Full SQL NLP API: `gse_tokenize_full`, `gse_cut`, `gse_cut_search`,
    `gse_cut_all`, `gse_cut_hmm`, `gse_cut_stop`, `gse_cut_trim`,
    `gse_cut_trim_html`, `gse_pos`, `gse_pos_trim`, `gse_filter_html`,
    `gse_filter_symbol`, `gse_filter_emoji`, `gse_filter_lang`,
    `gse_normalize`, `gse_trim_punct`, `gse_extract_tags` (TF-IDF),
    `gse_textrank`, `gse_find`, `gse_suggest_freq`, `gse_is_stop`,
    `gse_add_word`, `gse_delete_word`, `gse_add_stop_word`,
    `gse_remove_stop_word`, `gse_dict_status`.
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
    `pg_gse.alpha_num`, `pg_gse.pos_filter`, `pg_gse.auto_sync`.
- **Multi-Lextype Zero-Copy Parser & Custom `gse_headline` (`src/parser.rs`)**:
  - 8 lextypes (`word`, `subword`, `asciiword`, `numword`, `punct`, `blank`,
    `stopword`, `posfiltered`) and fixed-mode configs (`gse_chinese_search`,
    `gse_chinese_precise`, `gse_chinese_all`).
  - `gse_headline` deduplicates overlapping `CutSearch` subwords and preserves
    original spaces and Chinese punctuation in `ts_headline()`.
- **Verification, Benchmarks & Packaging**:
  - Multi-stage runnable PostgreSQL `Dockerfile` with M1/M2/Full-GSE and
    two-connection zero-reconnect pool harness (`sql/test_realtime_pool.py`).
  - Automated GitHub Release workflow building prebuilt PG16/17/18 Linux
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
