<div align="center">

# pg_gse

**High-performance, 100% native Rust GSE Chinese & multilingual full-text tokenizer for PostgreSQL**

[![CI](https://github.com/smoothdvd/pg_gse/actions/workflows/ci.yml/badge.svg)](https://github.com/smoothdvd/pg_gse/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/smoothdvd/pg_gse?include_prereleases)](https://github.com/smoothdvd/pg_gse/releases)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14%20%7C%2015%20%7C%2016%20%7C%2017%20%7C%2018-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Rust](https://img.shields.io/badge/Rust-pgrx%200.16-DEA584?logo=rust&logoColor=white)](https://github.com/pgcentralfoundation/pgrx)
[![License](https://img.shields.io/badge/License-PostgreSQL-blue.svg)](LICENSE)

English | [简体中文](README_CN.md)

</div>

---

`pg_gse` brings a complete, zero-copy Rust port of **GSE** (`go-ego/gse`) directly into PostgreSQL as a native `TEXT SEARCH PARSER` and full NLP SQL suite. It plugs seamlessly into [pg_textsearch] for **BM25 relevance-ranked Chinese search**, starts in **< 1 ms with 0 MB per-connection base dictionary heap**, runs **34–39% faster than `jieba-rs`**, and **hot-reloads custom dictionaries & stop words across all pooled database connections in real time — without reconnecting**.

## Why `pg_gse`?

| Feature | `pg_gse` (Rust) | `zhparser` (C / SCWS) | `pg_jieba` (C++ / cppjieba) |
|---|---|---|---|
| **Memory safety** | Safe Rust ([pgrx]) | C (SCWS, largely unmaintained) | C++ (dormant since 2023) |
| **PostgreSQL 17 & 18 support** | ✅ PG 14–18 | Partial / manual patches | Often broken on modern PG |
| **Base dict RAM per connection** | **0 MB heap** (shared `.rodata` Static DAT) | mmap `.xdb` or per-conn RAM | ~30–50 MB × N connections |
| **Cold start per backend** | **~0.5 ms** | Fast (`.xdb`) | ~100–300 ms |
| **Native BM25 (`pg_textsearch`)** | ✅ First-class (`CutSearch` default) | Manual setup | Manual setup |
| **Real-time custom dict across connection pools (zero reconnects)** | ✅ **Automatic** (Shmem + PG Sinval + Triggers) | ❌ Manual reload / reconnect | ❌ Text file + per-conn reload |
| **Delete/suppress built-in words** | ✅ SQL table / `gse_delete_word()` | ❌ | ❌ |
| **Clean `ts_headline` in `CutSearch`** | ✅ Custom `gse_headline` (zero duplicate subwords) | N/A | Duplicated subwords |
| **Full NLP SQL API** | ✅ Cut modes, POS, Stop words, HTML/Text filters, TF-IDF, TextRank | Basic segmentation | Basic segmentation |

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  PostgreSQL Query / pg_textsearch BM25 Index / GIN tsvector Index          │
│    CREATE INDEX docs_bm25 ON docs USING bm25(content)                      │
│        WITH (text_config = 'public.gse_chinese');                          │
└──────────────────────────────────┬─────────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  pg_gse TEXT SEARCH PARSER (zero-copy spans, 8 lextypes, gse_headline)     │
│    word · subword · asciiword · numword  ──► simple (indexed)              │
│    punct · blank · stopword · posfiltered ──► unmapped (preserved in HL)   │
└──────────────────────────────────┬─────────────────────────────────────────┘
                                   │ ~1 ns Shmem / ~5 ns Sinval freshness check
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Native Rust GSE Engine (src/gse/)                                         │
│  ┌────────────────────────────────────┐ ┌────────────────────────────────┐ │
│  │ Shared .rodata (0 MB heap/backend) │ │ Dynamic Per-DB Overlay (<1 ms) │ │
│  │ • Pure-leaf Static DAT (349k words)│ │ • pg_gse_custom_word (add/del) │ │
│  │ • Direct-indexed CJK BMP BMES HMM  │ │ • pg_gse_stop_word (add/unstop)│ │
│  │ • 64-tag × 4-state CSR POS HMM     │ │ • Auto-synced on ALL backends  │ │
│  │ • 270k-term IDF + Stop Words DAT   │ │   without reconnecting pools!  │ │
│  └────────────────────────────────────┘ └────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────┘
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for deep technical details and [docs/RESEARCH.md](docs/RESEARCH.md) for the original design study.

## Benchmarks

Measured on Apple Silicon (release build, 1.25 MB mixed Chinese/English corpus) vs `jieba-rs` v0.10.3:

| Benchmark | `pg_gse` (native Rust GSE) | `jieba-rs` v0.10.3 | Result |
|---|---:|---:|---:|
| **Backend cold init** | **0.45 ms** (0 MB heap) | 106.6 ms (~40 MB heap) | **~240x faster** |
| **`Cut` (Precise) throughput** | **231.3 MB/s** | 166.2 MB/s | **+39.2% faster** |
| **`CutSearch` throughput** | **185.9 MB/s** | 138.2 MB/s | **+34.5% faster** |
| **Live PG18 BM25 index build (10,000 Chinese docs)** | **61.7 ms** (1,296 kB) | — | **~162k docs/s** |
| **Live PG18 BM25 `<@>` top-5 query** | **0.29 ms** | — | Sub-millisecond |

Reproduce locally:
```sh
cargo test --locked --lib --release --no-default-features --features pg18 -- --nocapture unit_tests
```

## Quick Start

### Option 1: Docker (Includes `pg_gse` + `pg_textsearch` Ready to Run)

```sh
docker build --build-arg PG_MAJOR=18 -t pg_gse:pg18 .
docker run -d --name pg_gse_demo -e POSTGRES_PASSWORD=postgres -p 5432:5432 \
  pg_gse:pg18 -c shared_preload_libraries='pg_textsearch,pg_gse'
```

### Option 2: Prebuilt Linux Release Tarball

Download the release tarball matching your PostgreSQL major version (`pg16`, `pg17`, or `pg18`) from [GitHub Releases](https://github.com/smoothdvd/pg_gse/releases) and extract into `$(pg_config --pkglibdir)` / `$(pg_config --sharedir)/extension`.

### Option 3: Build From Source (`cargo-pgrx`)

```sh
cargo install cargo-pgrx --version 0.16.1 --locked
cargo pgrx init --pg18 "$(which pg_config)"
cargo pgrx install --release --no-default-features --features pg18 --pg-config "$(which pg_config)"
```

*(Supports `pg14`, `pg15`, `pg16`, `pg17`, and `pg18` Cargo features.)*

---

## Usage

### 1. Chinese BM25 Search with `pg_textsearch`

Add `shared_preload_libraries = 'pg_textsearch,pg_gse'` to `postgresql.conf` (`pg_textsearch` requires preloading; `pg_gse` preloading is optional and upgrades real-time sync from ~5 ns Sinval to ~1 ns Shared Memory).

```sql
CREATE EXTENSION pg_gse;
CREATE EXTENSION pg_textsearch;

CREATE TABLE docs (id serial PRIMARY KEY, content text);
INSERT INTO docs (content) VALUES
  ('自然语言处理是人工智能的重要方向'),
  ('我喜欢用 Rust 写数据库扩展'),
  ('BM25 是一种经典的相关性排序算法'),
  ('处理大规模文本数据需要好的分词器');

-- pg_textsearch resolves bare config names against pg_catalog, so schema-qualify it:
CREATE INDEX docs_bm25 ON docs USING bm25(content)
    WITH (text_config = 'public.gse_chinese');

-- pg_textsearch v1.4.x returns negative scores for matches (0 for non-matches):
-- ORDER BY ... ASC puts the highest-relevance matches first.
SELECT id, content, content <@> '自然语言' AS score
FROM docs
ORDER BY content <@> '自然语言' ASC
LIMIT 10;

-- Subword recall works out of the box (default mode = CutSearch):
SELECT id, content FROM docs WHERE (content <@> '语言') < 0;

-- Clean deduplicated headline highlighting (zero duplicate subwords):
SELECT ts_headline('gse_chinese', content, to_tsquery('gse_chinese', '人工智能'))
FROM docs WHERE id = 1;
-- => 自然语言处理是<b>人工智能</b>的重要方向
```

### 2. Real-Time Custom Dictionary Without Reconnecting Connection Pools

When using **PgBouncer, pgpool-II, SQLx, pgxpool, or HikariCP**, pooled backends stay connected indefinitely. With `pg_gse`, any write to `pg_gse_custom_word` or `pg_gse_stop_word` propagates to **every backend in the cluster automatically on commit** — zero pool restarts, zero reconnects, and zero manual `gse_sync_custom_word()` calls:

```sql
-- On Connection A (writer):
INSERT INTO pg_gse_custom_word (word, tf, pos)
VALUES ('向量数据库', 5000, 'nz')
ON CONFLICT (word) DO UPDATE
SET tf = EXCLUDED.tf, pos = EXCLUDED.pos, enabled = true;

-- Or use convenience functions:
SELECT gse_add_word('量子计算器', 5000, 'nz');
SELECT gse_delete_word('自然语言');      -- suppresses even built-in dictionary words!
SELECT gse_add_stop_word('内部代号');    -- add custom stop word
SELECT gse_remove_stop_word('的');       -- un-stop a built-in stop word

-- Immediately visible on Connection B (same backend PID, zero reconnect!):
SELECT gse_cut('新一代向量数据库与量子计算器');
SELECT * FROM gse_dict_status();
```

**Transactional & MVCC guarantees:**
- The modifying session sees its own uncommitted changes immediately.
- Other pooled connections do **not** see uncommitted writes until `COMMIT`.
- `ROLLBACK` and `ROLLBACK TO SAVEPOINT` automatically evict rolled-back words.
- `REPEATABLE READ` / `SERIALIZABLE` snapshots remain isolated and automatically refresh on the next transaction.
- Works even when `search_path = ''`.

### 3. Full NLP & Text Processing API

```sql
-- Exact UTF-8 byte offsets (plus char_offset, pos, kind, is_stop in gse_tokenize_full)
SELECT * FROM gse_tokenize('我爱自然语言处理', 'precise');
SELECT * FROM gse_tokenize_full('我爱自然语言处理', 'search');

-- All 5 GSE cut modes
SELECT gse_cut('我用Rust和C++开发4S店系统3.14.');
SELECT gse_cut_search('自然语言处理是人工智能的重要方向');
SELECT gse_cut_all('我爱自然语言处理');
SELECT gse_cut_hmm('小明硕士毕业于中国科学院计算所');
SELECT gse_cut_stop('自然语言处理是人工智能的重要方向');

-- POS tagging & POS trimming
SELECT * FROM gse_pos('自然语言处理是人工智能的重要方向');
SELECT * FROM gse_pos_trim('我爱自然语言处理', true, ARRAY['r', 'v']);

-- HTML, symbol, emoji, script filters & NFKC normalization
SELECT gse_cut_trim_html('<p>欢迎使用 <b>PostgreSQL 18</b> &amp; pg_gse!</p>');
SELECT gse_filter_emoji('你好🚀世界🔥');
SELECT gse_filter_lang('Hello中国123', 'han');
SELECT gse_normalize('ＡＢＣ１２３', true, true);

-- Keyword extraction (TF-IDF & TextRank)
SELECT * FROM gse_extract_tags('自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用BM25算法对海量中文文档进行高效检索。', 5);
SELECT * FROM gse_textrank('自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用BM25算法对海量中文文档进行高效检索。', 5);

-- Dictionary inspection & frequency tuning
SELECT * FROM gse_find('自然语言');
SELECT gse_suggest_freq('台中');
```

## Text Search Configurations & GUCs

| Configuration | Mode | Recommended Use |
|---|---|---|
| `gse_chinese` | Follows `pg_gse.mode` (default `search`) | General full-text search & BM25 |
| `gse_chinese_search` | Fixed `CutSearch` | High-recall BM25 / GIN indexing |
| `gse_chinese_precise` | Fixed `CutPrecise` | Exact-match indexing or queries |
| `gse_chinese_all` | Fixed `CutAll` | Exhaustive substring recall |

All GUCs are `USERSET` and obey `SET`, `SET LOCAL`, `RESET ALL`, and `DISCARD ALL`:

| GUC | Default | Description |
|---|---|---|
| `pg_gse.mode` | `search` | Default cut mode (`precise`, `dag`, `search`, `all`, `hmm`) |
| `pg_gse.hmm` | `on` | Enable BMES HMM Viterbi for OOV CJK words |
| `pg_gse.enable_stop_words` | `off` | Mark stop words as unmapped `stopword` lexemes |
| `pg_gse.filter_punct` | `on` | Mark punctuation as unmapped `punct` lexemes |
| `pg_gse.lowercase` | `on` | Case-fold ASCII tokens |
| `pg_gse.normalize_width` | `on` | Normalize fullwidth ASCII letters/digits/spaces (NFKC) while preserving Chinese punctuation |
| `pg_gse.alpha_num` | `on` | Keep mixed CJK+ASCII compounds intact (`4S店`, `A股`, `C++`) |
| `pg_gse.pos_filter` | `''` | Comma-separated POS tags to exclude in parser (e.g. `'x,uj,y'`) |
| `pg_gse.auto_sync` | `on` | Real-time cross-backend custom dict & stop-word hot-reload |

## Contributing, Security & License

- Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- For security issues, see [SECURITY.md](SECURITY.md).
- Release history: [CHANGELOG.md](CHANGELOG.md).
- Licensed under the **PostgreSQL License** — see [LICENSE](LICENSE) and [data/NOTICE.md](data/NOTICE.md).

[pgrx]: https://github.com/pgcentralfoundation/pgrx
[pg_textsearch]: https://github.com/timescale/pg_textsearch
[zhparser]: https://github.com/amutu/zhparser
