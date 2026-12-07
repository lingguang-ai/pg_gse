# `pg_gse` Architecture

This document explains the internal design decisions that give `pg_gse` its
throughput, near-zero per-connection memory footprint, and real-time
zero-reconnect custom dictionary synchronization.

---

## 1. Zero-Copy Build-Time Compiled Dictionaries (`build.rs` & `src/gse/`)

Traditional PostgreSQL Chinese tokenizers either build an in-memory trie on
every backend startup (~100–300 ms and ~30–50 MB heap per PostgreSQL connection)
or rely on external `.xdb` files managed outside SQL.

`pg_gse` compiles all six static NLP assets at build time into 8-byte-aligned
binary blobs embedded directly in `.rodata` via `include_bytes!`:

| Artifact | Source | Data Structure | Runtime Heap / Backend |
|---|---|---|---|
| `base_dict.bin` (v4) | `dict.txt.gz` (349,045 words) | 4-tier hot layout (`first_char` 168 KB → 34% Fibonacci `bigram_table` + `ext_table` → flat `suffix34` 3/4-char → compact `long_dat`) + cold `lookup_dat` / `WordMeta` at tail | **0 bytes** |
| `t2s.bin` | `t2s.txt` | 2.6 KB L1-resident Traditional bitset + 42 KB direct-indexed `[u16; 20992]` BMP table | **0 bytes** |
| `hmm_model.bin` | `hmm.model.gz` | Direct-indexed `[[f64; 4]; 20992]` CJK BMP (`U+4E00..=U+9FFF`) + sorted extra slice | **0 bytes** |
| `pos_model.bin` | `posseg.txt.gz` (64 tags × 4 BMES) | CSR sparse transitions + direct-indexed BMP per-char `(state, emit_prob)` slices | **0 bytes** |
| `idf_table.bin` | `idf.txt.gz` (270,131 terms) | Pure-leaf Static Double-Array Trie + `[f32]` weights | **0 bytes** |
| `stop_words.bin` | `stop_words.txt` | Pure-leaf Static Double-Array Trie | **0 bytes** |
| `crf_model.bin` | `crf_train.txt` + `base_dict` | 65,536-bucket (`512 KB`, L2 resident) `i16` Averaged Structured Perceptron + `4×4` BMES transition matrix (`Smart`/`CRF` mode) | **0 bytes** |

Because `.rodata` is mapped read-only by the OS dynamic loader, **100 or 1,000
PostgreSQL backends share the exact same physical RAM pages**.

### 4-Tier Hot Lookup, Single-Pass Reverse DP & L2 Clause Cache

- **Tier 1 (`first_char_table`, 168 KB, L2 resident)**: O(1) direct index on
  `U+4E00..=U+9FFF` returns both the single-char `log_prob` and continuation
  flags in one cache access.
- **Tier 2 (`bigram_table`, 524,288 × 8 B = 4.19 MB, 34% load)**: Open-addressed
  Fibonacci hash over packed `(c0, c1)` pairs (`~1.15` avg probes). Pure 2-char
  words inline their `f32` `log_prob` directly in the slot; words with 3+ char
  extensions point to `ext_table`.
- **Tier 3 (`suffix34`, 1.73 MB)**: Flat, contiguous sorted array of **all**
  3-char and 4-char CJK words grouped by `(c0, c1)` prefix (avg 2.1 entries = 1
  cache line) — completely eliminating DAT pointer chasing for 98% of Chinese
  vocabulary.
- **Tier 4 (`long_dat`, ~200 KB)**: Compact pure-leaf Static DAT holding only
  ~7,100 5+ char and non-CJK words (gated by a 128-bit `ascii_start_mask` for
  1-cycle ASCII rejection). Cold `lookup_dat` and `WordMeta` sit at the tail of
  `base_dict.bin` and are never paged in during segmentation.
- **L2 Direct-Mapped `ClauseCache`**: 2,048-slot per-backend cache keyed by
  `(fxhash64, len, flags, dict_gen)` checked immediately after a 2-instruction
  byte-range scan, delivering **1.58 GB/s** on repeated clauses while
  auto-invalidating instantaneously whenever `dict_gen` advances.
- **Single-Pass Reverse DP**: `build_dag_and_route_inner` computes the shortest
  path in a single backwards pass directly into reusable thread-local buffers.

---

## 2. Dynamic Custom Dictionary Overlay

Rather than rebuilding the 349k-word base dictionary when a user edits
`pg_gse_custom_word`, `pg_gse` keeps the base DAT immutable and overlays a
compact, microsecond-rebuildable `CustomDictOverlay`:

- **Additions & frequency/POS overrides**: stored in a compact sorted-child
  byte-trie + `FxHashMap` for O(1) exact lookups.
- **Deletions / built-in word suppression**: base `word_id`s overridden or
  disabled (`enabled = false` or `tf <= 0`) are recorded in `masked_base_ids`
  (`FxHashSet<u32>`), so base DAT prefix walks skip them in O(1) without
  allocating strings.
- **Exact `log_total` adjustment without runtime `ln()`**: `DictView` computes
  `base_log_shift = base.log_total - effective_log_total` once per call and adds
  it to precomputed `log_prob`s inside the DP loop.
- **Zero-overhead fast path**: when `overlay.is_empty()` is true, a single
  predicted branch bypasses the overlay completely.

---

## 3. Real-Time Zero-Reconnect Pool Synchronization (`src/dict_sync.rs`)

PostgreSQL connection pools (PgBouncer, pgpool-II, SQLx, pgxpool, HikariCP)
reuse long-lived backend processes across many clients and transactions.
`pg_gse` keeps every backend synchronized in real time using three coordinated
layers:

```text
Backend A (writer)                          Backend B (long-lived pooled reader)
──────────────────                          ────────────────────────────────────
INSERT INTO pg_gse_custom_word ...
  └─ AFTER STATEMENT trigger fires:
     • LOCAL_DICT_DIRTY = true (writer sees own uncommitted row immediately)
     • TXN_DICT_MODIFIED = true
     • CacheInvalidateRelcacheByRelid(oid)  ──(queued by PG until COMMIT)──┐
                                                                           │
COMMIT                                                                     │
  ├─ PG broadcasts sinval message ─────────────────────────────────────────┼─► gse_relcache_callback()
  └─ gse_xact_callback(XACT_EVENT_COMMIT):                                 │     sets LOCAL_DICT_DIRTY = true
       bumps SHMEM_SYNC.dict_epochs[db] ───────────────────────────────────┼─► next query:
                                                                           │     • Shmem: 1 ns AtomicU64 load
                                                                           │     • Non-preload: 5 ns AcceptInvalidationMessages()
                                                                           │     • Reloads overlay via SPI (<1 ms)
                                                                           │     • Same backend PID, ZERO reconnect!
```

### Key Edge Cases Handled

1. **No Commit-Visibility Race**: Shared-memory epochs are bumped inside
   `XACT_EVENT_COMMIT` (not inside the trigger), guaranteeing that any backend
   observing the new epoch reads a snapshot where the commit is already visible.
2. **Transaction & Savepoint Rollback**: `XACT_EVENT_ABORT` and
   `SUBXACT_EVENT_ABORT_SUB` re-arm `LOCAL_DICT_DIRTY` on the writer backend so
   rolled-back words are evicted on the next call, while other backends never
   receive an invalidation.
3. **MVCC `REPEATABLE READ` / `SERIALIZABLE` Isolation**: When
   `XactIsoLevel >= XACT_REPEATABLE_READ`, a backend reloads for its current
   snapshot without advancing `LOCAL_DICT_EPOCH` past commits invisible to that
   snapshot, ensuring the next transaction picks up concurrent commits.
4. **Empty `search_path` Safety**: Table resolution queries `pg_catalog.pg_class`
   and `pg_catalog.pg_extension` directly, so `SET search_path = ''` (common in
   hardened functions and connection poolers) never breaks dictionary sync.
5. **Parallel Worker Safety**: `ensure_fresh()` checks `IsTransactionState()`,
   guards against re-entrancy, and executes read-only SPI queries.

---

## 4. Zero-Copy Parser & Deduplicated `gse_headline` (`src/parser.rs`)

- `gse_start` uses `ParserInput::Borrowed` to borrow PostgreSQL's input buffer
  directly with **zero copy** whenever the input is valid UTF-8 and needs no
  width/T2S rewriting, and reuses thread-local `SPAN_POOL` and `TOK_POOL`
  vectors across calls (`gse_end` returns capacity up to 64k entries) for
  **zero heap allocations per `to_tsvector()` call**.
- `gse_gettoken` hands PostgreSQL a direct pointer into the input slice with
  zero per-token allocations or copies.
- Unmapped lextypes (`punct`, `blank`, `stopword`, `posfiltered`) are omitted
  from `tsvector` and BM25 postings, keeping indexes lean, while still being
  delivered to `hlparsetext` so `ts_headline()` preserves original formatting.
- `gse_headline` compacts out overlapping `SUBWORD_TOKID` entries from
  `CutSearch`, propagates any subword `QueryOperand` match onto its enclosing
  parent `WORD_TOKID`, maps `BLANK_TOKID`/`PUNCT_TOKID` to PostgreSQL's
  `wparser_def.c` `BLANK` ID (`12`), and delegates snippet selection to
  PostgreSQL's native `prsd_headline`.
