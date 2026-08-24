# pg_gse

Chinese full‑text tokenization for PostgreSQL, written in **Rust** with
[pgrx], exposing a GSE‑style segmenter as a `TEXT SEARCH PARSER` that plugs
directly into [pg_textsearch] for **BM25 relevance‑ranked Chinese search**.

It is the Rust successor to [zhparser] (C + cppjieba). See
[`docs/RESEARCH.md`](docs/RESEARCH.md) for the full investigation and design.

## How it works

pg_textsearch tokenizes by calling Postgres's `to_tsvector` with whatever
text‑search configuration you name in the index. So pg_gse just has to
provide a parser + configuration:

```
bm25 index (text_config='gse_chinese')
      │  to_tsvector('gse_chinese', doc)
      ▼
pg_gse TEXT SEARCH PARSER  ──►  Segmenter (jieba-rs DAG+Viterbi+HMM)
```

## Quick start

```sh
# one-time: install Rust + pgrx, then init against your PG
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
cargo install cargo-pgrx --locked
cargo pgrx init

# build & load into a scratch Postgres
cargo pgrx run
```

```sql
CREATE EXTENSION pg_gse;
CREATE EXTENSION pg_textsearch;   -- the BM25 engine

-- sanity check the tokenizer
SELECT * FROM gse_tokenize('我爱自然语言处理');

-- Chinese BM25 search
CREATE TABLE docs(id serial, content text);
INSERT INTO docs(content) VALUES
  ('自然语言处理是人工智能的重要方向'),
  ('我喜欢用 Rust 写数据库扩展'),
  ('BM25 是一种经典的相关性排序算法');

CREATE INDEX docs_bm25 ON docs USING bm25(content)
    WITH (text_config = 'gse_chinese');

SELECT id, content
FROM docs
ORDER BY content <@> '自然语言'
LIMIT 10;
```

## Custom dictionary (zhparser parity)

```sql
INSERT INTO pg_gse_custom_word(word, tf, pos) VALUES ('向量数据库', 100, 'n');
SELECT gse_sync_custom_word();   -- M3: hot-reload user words
```

## Roadmap

- [x] M1 pgrx skeleton: `Segmenter` trait + jieba-rs engine + parser FFI + SQL **— built & verified in PostgreSQL 17 and PostgreSQL 18**
- [x] M2 **pg_textsearch BM25 integration — built & verified live** (Chinese BM25 index over `gse_chinese`, `<@>` ranked queries; CI runs `sql/test_bm25.sql` on PG17/18)
- [ ] M3 `custom_word` table + hot reload
- [ ] M4 Option B: true go‑gse port behind `gse-engine` feature
- [ ] M5 stop words, POS filtering, headline offsets, Docker image, benches

## Status / honesty

M1 **and M2 are built and verified** (macOS arm64). Verified live on PostgreSQL 17 and 18:

- `CREATE EXTENSION pg_gse` installs the parser + `gse_chinese` config.
- `gse_tokenize('我爱自然语言处理')` returns segmented tokens with byte offsets.
- `to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向')` yields proper CJK lexemes.
- `to_tsvector(...) @@ to_tsquery(...)` matches correctly; `ts_headline` highlights matches.
- **M2 (BM25)**: `CREATE INDEX ... USING bm25(content) WITH (text_config='public.gse_chinese')` builds a BM25 index over Chinese docs, and `ORDER BY content <@> '自然语言' ASC` returns the NLP doc as top hit (verified live on PG17/18 with per-doc scores: matches are negative, e.g. doc1 −0.907, non-matches 0). Caveats verified live: (1) `text_config` must be **schema-qualified** — bare `gse_chinese` errors with `text search configuration "gse_chinese" does not exist` because pg_textsearch resolves bare names against `pg_catalog` (reproduces with the stock name resolution, not a pg_gse issue); (2) requires `shared_preload_libraries='pg_textsearch'` at server start.

**Postgres version support.** The extension builds (and loads, and tokenizes
correctly) on **PostgreSQL 17 and PostgreSQL 18**; the `pg14`–`pg18` Cargo
features select the target version (exactly one must be enabled). PG18 needs
pgrx 0.16.x (pgrx ≤ 0.15 only reaches PG17); PG≤17 also works with older pgrx
(verified with pgrx 0.12.9).

Two late fixes the live server forced: `GETTOKEN` must be declared
`RETURNS internal` (Postgres's catalog validation rejects `int4`), and on
macOS the cdylib must link with `-Wl,-undefined,dynamic_lookup` — captured
permanently in `.cargo/config.toml`. `src/bin/pgrx_embed_pg_gse.rs` is the
standard pgrx SQL-embed bin (this repo wasn't scaffolded by `cargo pgrx new`).

### Build notes (validated on this machine)

```sh
brew install postgresql@17 postgresql@18
cargo install cargo-pgrx --version 0.16.1 --locked
cargo pgrx init --pg17 /opt/homebrew/opt/postgresql@17/bin/pg_config \
               --pg18 /opt/homebrew/opt/postgresql@18/bin/pg_config
cargo check                                  # compile sanity (default = pg17)
cargo check --no-default-features --features pg18   # pg18 compile
cargo pgrx run pg17                          # scratch Postgres 17 + psql
cargo pgrx run pg18                          # scratch Postgres 18 + psql
RUSTFLAGS="-C link-args=-Wl,-undefined,dynamic_lookup" \
  cargo pgrx package --pg-config /opt/homebrew/opt/postgresql@17/bin/pg_config \
    --no-default-features --features pg17    # release artifact
```

For pg_textsearch (M2) also build & install it once per PG major; the server
needs `shared_preload_libraries = 'pg_textsearch'` at start.

Cross-platform: `.cargo/config.toml` scopes the macOS-only link flag
(`-Wl,-undefined,dynamic_lookup`) to macOS targets, so the build works
unmodified on Linux and Windows.

## CI / cross-platform verification

- GitHub Actions (`.github/workflows/ci.yml`) builds a Docker image for
  PostgreSQL 17 and 18 on every push. The image compiles the extension on
  Linux, packages the release artifact, and runs a **live-database** test
  (`sql/test_tokenizer.sql`, expected output grep-checked). A green check
  means the extension builds and tokenizes correctly on Linux for that
  PostgreSQL version.
- To run the same verification locally (no Rust or Postgres needed, just
  Docker):

```sh
docker build --build-arg PG_MAJOR=17 -t pg_gse-ci:pg17 .
docker build --build-arg PG_MAJOR=18 -t pg_gse-ci:pg18 .
```

## License

PostgreSQL License — see [LICENSE](LICENSE).

[pgrx]: https://github.com/pgcentralfoundation/pgrx
[pg_textsearch]: https://github.com/timescale/pg_textsearch
[zhparser]: https://github.com/amutu/zhparser
