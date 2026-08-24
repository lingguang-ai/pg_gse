# Plans & TODO

Working plan for `pg_gse`. Legend: `[x]` done · `[ ]` todo · `(partial)` done, verification/polish remaining.

---

## Now / next

- [ ] **GitHub CI green** — first full run on this repo (matrix: PostgreSQL 17 + 18, Docker on Ubuntu 24.04).
  - Possible first-hit issues: PGDG package names for PG18 on Ubuntu (e.g. `postgresql-server-dev-18`), pg_textsearch build fixes from source drift, Docker memory limits while cargo-pgrx builds the full dependency set (~5 GB in-flight artifacts).
  - CI: `.github/workflows/ci.yml`
- [ ] **`byte_offset` semantics in `gse_tokenize()`** — jieba-rs `Token.start` is a **Unicode character position**, not a byte offset. Decide:
  - (a) rename/re-document the returned column as `char_offset`, or
  - (b) emit real byte offsets (`word.len()` on the already-split surface forms). Align with PostgreSQL's expectation in headline/offset consumers if we go (b).
- [ ] **offset docs** — README says "byte offsets"; the demo output earlier shows per-character offsets. Make it consistent.

---

## Milestones

| Milestone | Status | Notes |
|---|---|---|
| M1 — tokenizer + text-search parser skeleton | ✅ | `gse_start/gettoken/end/lextypes` via pgrx 0.16; `gse_chinese` tsconfig. Verified live on **PG 17 and 18**. |
| **M2 — BM25 / pg_textsearch integration** | ✅ | `public.gse_chinese` + `shared_preload_libraries='pg_textsearch'`; `sql/test_bm25.sql` sentinel suite; Docker + CI builds both extensions and runs M1 + M2 tests. |
| **M3 — custom dictionary (zhparser parity)** | Todo | `pg_gse_custom_word` table exists; `gse_sync_custom_word()` is currently a stub returning `true`. Target: real hot-reload of user words without restart. |
| **M4 — true go-gse port** | Todo | behind `gse-engine` Cargo feature (`dag.go`, `segmenter.go`, `hmm/`). See `docs/RESEARCH.md` §1.3. |
| **M5 — polish** | Todo | custom stop words, POS filtering, headline-offset handling, Docker/publisher images, benchmarks. |

---

## Backlog

- [ ] `cargo pgrx test` wired into CI (pgrx-test harness vs the current SQL-sentinel approach).
- [ ] Benchmarks on a realistic corpus: index-build time, index size (CutSearch vs Cut), query latency, BM25 score distribution.
- [ ] Docs: short guide page on the mode API:

  ```sql
  SELECT gse_set_mode('search');      -- global, for the text-search parser
  SELECT * FROM gse_tokenize('我爱自然语言处理', 'all');   -- per-call
  ```

  Modes: `precise` (default), `search`, `all`.
- [ ] Add example for BM25 with negative-score convention:

  ```sql
  SELECT id, content, content <@> '自然语言' AS rank
  FROM docs ORDER BY rank ASC LIMIT 10;   -- match = negative rank in pg_textsearch v1.4.x
  ```

- [ ] Cut/CutSearch/CutAll comparison table in docs (from `docs/RESEARCH.md` already) — link or move into a doc file users can see.
- [ ] Move the longer integration description from `README.md#status` into a dedicated doc (e.g. `docs/INTEGRATION.md`).

---

## Decisions log (why the repo looks like this)

| Date | Decision | Rationale |
|---|---|---|
| 2026-08 | pgrx **0.16.1** (not 0.12.9) | pg18 support starts at pgrx 0.16 (pgrx ≤ 0.15 tops out at pg17). `cargo-pgrx` CLI matched accordingly. |
| 2026-08 | macOS-only linker flag, scoped | `-Wl,-undefined,dynamic_lookup` breaks the GNU ld in Linux CI — moved to `[target.'cfg(target_os = "macos")']` in `.cargo/config.toml`. |
| 2026-08 | `text_config = 'public.gse_chinese'` | pg_textsearch resolves config names against `pg_catalog`; unqualified `gse_chinese` fails "configuration does not exist" at index-build time. |
| 2026-08 | BM25 `<@>` returns **negative** scores | pg_textsearch v1.4.x semantics: matching documents get negative scores, non-matching 0 — `ORDER BY rank ASC` puts matches first. Demos/filters use `< 0`. |
| 2026-08 | `Cargo.lock` committed | reproducible builds + consistent CI layers; PG-version-specific artifacts still don't ship. |
| 2026-08 | pgrx 0.16.1 pinned in Dockerfile | matched `cargo-pgrx` CLI to the crate version inside the image. |

---

## Later / parking lot

- **pg-text-research (M6)** — soundness parity/benchmark against zhparser: tokenizer throughput, index time/size, BM25 quality on labeled queries.
- Convenience test path (`detached`): keep `sql/test_tokenizer.sql` loading without pg_textsearch preloaded (it works), M2 suite keeps preload requirement explicit.
- Consider window: `柏全般の知見` — see `docs/RESEARCH.md` for the broader Chinese-search context.
