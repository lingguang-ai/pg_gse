# Plans & Status

Tracker for `pg_gse`. Legend: `[x]` done · `[ ]` todo.

---

## Milestones

| Milestone | Status | Notes |
|---|---|---|
| M1 — tokenizer + text-search parser | ✅ | Zero-copy `gse_start/gettoken/end/lextypes/headline`; multi-lextype (`word`, `subword`, `asciiword`, `numword`, `punct`, `blank`, `stopword`, `posfiltered`); exact UTF-8 byte offsets; fixed-mode configs (`gse_chinese_precise`, `gse_chinese_search`, `gse_chinese_all`). |
| M2 — BM25 / pg_textsearch integration | ✅ | `public.gse_chinese` (default `CutSearch`) + `shared_preload_libraries='pg_textsearch'`; `sql/test_bm25.sql` verified live on PG18 (10k docs indexed in 61.7 ms, 0.29 ms top-5 `<@>` query). |
| M3 — real-time custom dictionary & stop words (zero reconnects!) | ✅ | Triple-layer pool-safe sync: `PgAtomic` shared-memory epoch table (when preloaded) + PostgreSQL `CacheInvalidateRelcacheByRelid` / `CacheRegisterRelcacheCallback` / `AcceptInvalidationMessages` (works even without preload) + `RegisterXactCallback` / `RegisterSubXactCallback` + `REPEATABLE READ` MVCC safety + empty `search_path` safety. Verified live with persistent two-connection pool harness (`sql/test_realtime_pool.py`). |
| M4 — 100% native Rust GSE engine | ✅ | Replaced `jieba-rs` runtime dependency with native Rust GSE (`src/gse/`): build-time compiled pure-leaf Static Double-Array Trie (`base_dict.bin`, 349k words, 0 MB per-backend heap), direct-indexed CJK BMP BMES HMM, 64-tag × 4-state POS HMM, 270k-term IDF + TextRank, built-in + custom stop words, HTML/symbol/emoji/lang/NFKC filters, `AlphaNum`, `SuggestFreq`. **239.6x faster cold init, +39.2% Precise / +34.5% Search throughput vs `jieba-rs`!** |
| M5 — polish, GUCs, headline & CI | ✅ | Pool-safe `pg_gse.*` GUCs (`SET`/`SET LOCAL`/`DISCARD ALL`), deduplicated `gse_headline` preserving spaces & Chinese punctuation, parallel-query safety, fixed Dockerfile M2 sentinel bug (`=true` vs `=t`), wired full GSE + two-connection pool harness into Docker/CI. |

---

## Fixes Applied Over Initial Prototype

- [x] Fixed `byte_offset` in `gse_tokenize()` to emit true UTF-8 byte offsets (and added `gse_tokenize_full()` with `byte_offset`, `byte_len`, `char_offset`, `pos`, `kind`, `is_stop`).
- [x] Aligned default `pg_gse.mode` to `'search'` (`CutSearch`) matching `docs/RESEARCH.md` §7 and `sql/test_bm25.sql` (`recall_subword=true`).
- [x] Replaced process-static `RwLock<CutMode>` with real PostgreSQL `USERSET` GUCs so connection pools (`SET LOCAL`, `RESET ALL`, `DISCARD ALL`) never leak session state.
- [x] Replaced `pg_catalog.prsd_headline` with `gse_headline` so `ts_headline()` deduplicates `CutSearch` subwords and translates lextype IDs cleanly (fixing punctuation preservation and subword highlight propagation).
- [x] Fixed `Dockerfile` M2 grep sentinels (`m2_match_positive=true`, etc. — PostgreSQL `bool::text` outputs `'true'`, not `'t'`) and added live sinval + shmem multi-connection pool verification.
- [x] Eliminated per-token `String` cloning in `gse_gettoken` and eliminated ~40 MB/backend runtime trie heap via shared `.rodata` Static DAT.

---

## Decisions Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-08 | pgrx **0.16.1** | PG18 support starts at pgrx 0.16; `cargo-pgrx` CLI pinned to match. |
| 2026-08 | macOS-only linker flag scoped in `.cargo/config.toml` | `-Wl,-undefined,dynamic_lookup` breaks GNU ld on Linux. |
| 2026-08 | `text_config = 'public.gse_chinese'` | `pg_textsearch` resolves bare config names against `pg_catalog`. |
| 2026-12 | Build-time pure-leaf Static DAT + `.rodata` tables | Sub-millisecond backend cold start (239x faster than runtime trie build), 0 MB per-backend base dict heap, +35–39% higher steady-state throughput vs `jieba-rs`. |
| 2026-12 | Dual sinval + `PgAtomic` shmem sync with `XACT_EVENT_COMMIT` bump | Real-time custom dict & stop-word hot-reload across all pooled connections without reconnecting — works both with and without `shared_preload_libraries`, with strict MVCC & rollback safety. |
| 2026-12 | Normalize fullwidth ASCII/digits only (preserve CJK punctuation) | Improves search recall (`Ｒｕｓｔ１２３` -> `rust123`) while preserving authentic Chinese punctuation (`，`, `！`) in `ts_headline`. |
