<div align="center">

# pg_gse

**High-performance, 100% native Rust GSE Chinese & multilingual full-text tokenizer for PostgreSQL**

[![CI](https://github.com/lingguang-ai/pg_gse/actions/workflows/ci.yml/badge.svg)](https://github.com/lingguang-ai/pg_gse/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/lingguang-ai/pg_gse?include_prereleases)](https://github.com/lingguang-ai/pg_gse/releases)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%20%7C%2016%20%7C%2017%20%7C%2018%20%7C%2019-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Rust](https://img.shields.io/badge/Rust-pgrx%200.20-DEA584?logo=rust&logoColor=white)](https://github.com/pgcentralfoundation/pgrx)
[![License](https://img.shields.io/badge/License-PostgreSQL-blue.svg)](LICENSE)

English | [简体中文](README_CN.md)

</div>

---

`pg_gse` brings a **4-tier zero-copy native Rust CJK & multilingual NLP engine** (100% GSE / `go-ego/gse` compatible) directly into PostgreSQL 15–19 as a native `TEXT SEARCH PARSER` and full SQL NLP suite. It plugs seamlessly into [pg_textsearch] for **BM25 relevance-ranked CJK search**, starts in **< 0.3 ms with 0 MB per-connection base dictionary heap**, reaches **189 MB/s raw uncached (1.4–1.5× `jieba-rs`) and 1.58 GB/s cached (11.5× `jieba-rs`, ~75× `go-ego/gse`)**, handles **Simplified & Traditional Chinese, Japanese, Korean, URLs, and emails**, and **hot-reloads custom dictionaries & stop words across all pooled database connections in real time — without reconnecting**.

## Why `pg_gse`?

| Feature | `pg_gse` (Rust) | `zhparser` (C / SCWS) | `pg_jieba` (C++ / cppjieba) |
|---|---|---|---|
| **Memory safety** | Safe Rust ([pgrx]) | C (SCWS, largely unmaintained) | C++ (dormant since 2023) |
| **PostgreSQL 15–19 support** | ✅ **PG 15, 16, 17, 18, 19** | Partial / manual patches | Often broken on modern PG |
| **Base dict RAM per connection** | **0 MB heap** (4-tier shared `.rodata`) | mmap `.xdb` or per-conn RAM | ~30–50 MB × N connections |
| **Cold start per backend** | **~0.01–0.3 ms** | Fast (`.xdb`) | ~100–300 ms |
| **Throughput** | **189 MB/s raw · 1.58 GB/s cached** | ~10–25 MB/s | ~15–40 MB/s |
| **Multilingual CJK** | ✅ **Simplified + Traditional (T2S) + Japanese + Korean + URLs/Emails** | Chinese only | Simplified Chinese only |
| **Native BM25 (`pg_textsearch`)** | ✅ First-class (`CutSearch` default) | Manual setup | Manual setup |
| **Real-time custom dict across connection pools (zero reconnects)** | ✅ **Automatic** (Shmem + PG Sinval + Triggers) | ❌ Manual reload / reconnect | ❌ Text file + per-conn reload |
| **Delete/suppress built-in words** | ✅ SQL table / `gse_delete_word()` | ❌ | ❌ |
| **Clean `ts_headline` in `CutSearch`** | ✅ Custom `gse_headline` (zero duplicate subwords) | N/A | Duplicated subwords |
| **Full NLP SQL API** | ✅ Cut modes, T2S, POS, Stop words, HTML/Text filters, TF-IDF, TextRank | Basic segmentation | Basic segmentation |

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  PostgreSQL 15–19 / pg_textsearch BM25 Index / GIN tsvector Index          │
│    CREATE INDEX docs_bm25 ON docs USING bm25(content)                      │
│        WITH (text_config = 'public.gse_chinese');                          │
└──────────────────────────────────┬─────────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Zero-Copy TEXT SEARCH PARSER (ParserInput::Borrowed, 8 lextypes, HL)      │
│    word · subword · asciiword · numword  ──► simple (indexed)              │
│    punct · blank · stopword · posfiltered ──► unmapped (preserved in HL)   │
└──────────────────────────────────┬─────────────────────────────────────────┘
                                   │ ~1 ns Shmem / ~5 ns Sinval freshness check
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  4-Tier Hyper-Speed Native Rust CJK Engine (src/gse/)                      │
│  ┌────────────────────────────────────┐ ┌────────────────────────────────┐ │
│  │ Shared .rodata (0 MB heap/backend) │ │ Dynamic Per-DB Overlay (<1 ms) │ │
│  │ • Tier 1: L2 1-char BMP (168 KB)   │ │ • pg_gse_custom_word (add/del) │ │
│  │ • Tier 2: Fibonacci Bigram (4.2MB) │ │ • pg_gse_stop_word (add/unstop)│ │
│  │ • Tier 3: Flat 3/4-char (1.73 MB)  │ │ • L2 Direct-Mapped ClauseCache │ │
│  │ • Tier 4: 5+/non-CJK DAT (200 KB)  │ │ • Auto-synced on ALL backends  │ │
│  │ • T2S 2.6 KB L1 bitset + BMES/POS  │ │   without reconnecting pools!  │ │
│  └────────────────────────────────────┘ └────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────┘
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for deep technical details and [docs/RESEARCH.md](docs/RESEARCH.md) for the original design study.

## Benchmarks

### 1. Live PostgreSQL 18 Head-to-Head: `pg_gse` vs `zhparser` v2.4 (`libscws -O3`)

Measured end-to-end inside the same PostgreSQL 18.7 instance on Apple Silicon using [sql/benchmark_vs_zhparser.sql](sql/benchmark_vs_zhparser.sql) (includes full PostgreSQL heap scan, detoasting, `tsvector` sorting/deduplication, and index build overhead):

| Live PostgreSQL 18 Workload | `pg_gse` v0.2.0 | `zhparser` v2.4 (`-O3`) | Speedup |
|---|---:|---:|---:|
| **20k unique docs `to_tsvector()` (3.40 MB, cache OFF)** | **107.3 ms** (31.7 MB/s) | 315.6 ms (10.8 MB/s) | **2.94× faster** |
| **20k unique docs `to_tsvector()` Search vs `multi_short`** | **113.1 ms** (30.1 MB/s) | 300.6 ms (11.3 MB/s) | **2.66× faster** |
| **50k real-world docs `to_tsvector()` (5.83 MB, Search vs `multi_short`)** | **137.2 ms** (42.5 MB/s) | 517.9 ms (11.3 MB/s) | **3.77× faster** |
| **20k unique docs BM25 `CREATE INDEX` (`pg_textsearch`)** | **159.4 ms** (3,376 kB) | 358.2 ms (3,120 kB) | **2.25× faster** |
| **20k unique docs GIN `CREATE INDEX`** | **271.0 ms** (2,568 kB) | 413.6 ms (2,360 kB) | **1.53× faster** |
| **Cold backend first `to_tsvector()` call** | **1.01 ms** | 1.12 ms | **1.11× faster** |
| **Traditional CN / Japanese / Korean / URLs & Emails** | **Full word & stem recall** | Shattered into single chars & punct | **Qualitative leap** |

Reproduce on any PostgreSQL instance with both extensions installed:
```sh
psql -X -v ON_ERROR_STOP=1 -f sql/benchmark_vs_zhparser.sql
```

### 2. Core Rust Engine: `pg_gse` vs `jieba-rs` v0.10.3

Measured on Apple Silicon (release build) comparing the native Rust engine against `jieba-rs` v0.10.3 on both a **1.01 MB unique corpus (cache OFF)** and a **3.12 MB real-world repeated corpus (cache ON)**:

| Engine Benchmark | `pg_gse` (4-Tier Rust Engine) | `jieba-rs` v0.10.3 | Result |
|---|---:|---:|---:|
| **Backend cold init** | **0.014–0.31 ms** (0 MB heap) | 81–105 ms (~40 MB heap) | **330×–5,700× faster** |
| **Uncached `Cut` (Precise, cache OFF)** | **185–189 MB/s** | 133–135 MB/s | **1.37×–1.49× faster** |
| **Uncached `CutSearch` (cache OFF)** | **168–171 MB/s** | 112–114 MB/s | **1.47×–1.53× faster** |
| **Cached `CutSearch` (cache ON)** | **1,519–1,579 MB/s** | 133–137 MB/s | **11.5× faster** (~75× `go-ego/gse`) |

Reproduce locally:
```sh
cargo test --locked --lib --release --no-default-features --features pg18 -- --nocapture unit_tests
```

## Quick Start

### Option 1: Docker (Includes `pg_gse` + `pg_textsearch` Ready to Run)

```sh
# Supports PG_MAJOR=16, 17, 18, or 19
docker build --build-arg PG_MAJOR=19 -t pg_gse:pg19 .
docker run -d --name pg_gse_demo -e POSTGRES_PASSWORD=postgres -p 5432:5432 \
  pg_gse:pg19 -c shared_preload_libraries='pg_textsearch,pg_gse'
```

### Option 2: Prebuilt Release Tarball (Linux `x86_64` / `arm64` & macOS Apple Silicon `darwin-arm64`)

Download the release tarball matching your platform and PostgreSQL major version (`pg16`–`pg19` on Linux `x86_64`/`arm64`, `pg16`–`pg18` on macOS Apple Silicon `darwin-arm64`) from [GitHub Releases](https://github.com/lingguang-ai/pg_gse/releases) and extract `lib/` into `$(pg_config --pkglibdir)` and `extension/` into `$(pg_config --sharedir)/extension`.

### Option 3: Build From Source (`cargo-pgrx`)

```sh
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg19 "$(which pg_config)"
cargo pgrx install --release --no-default-features --features pg19 --pg-config "$(which pg_config)"
```

*(Supports `pg15`, `pg16`, `pg17`, `pg18`, and `pg19` Cargo features.)*

### Upgrading an Existing Installation

After replacing the installed `pg_gse` binary/container image or extracting a newer release tarball (including the `pg_gse--<old>--<new>.sql` upgrade scripts in `extension/`), upgrade each database in place without dropping the extension:

```sql
ALTER EXTENSION pg_gse UPDATE;
```

In-place upgrades preserve all rows in `pg_gse_custom_word` and `pg_gse_stop_word`, real-time invalidation triggers, and existing GIN / `pg_textsearch` BM25 indexes without reindexing.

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

-- All GSE cut modes (including Smart/CRF Linear Structured Perceptron + Quoted-Term Extraction)
SELECT gse_cut('我用Rust和C++开发4S店系统3.14.');
SELECT gse_cut_search('自然语言处理是人工智能的重要方向');
SELECT gse_cut_smart('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。');
-- => {12月2日,市场监管总局,发布会,点名,平台经济,三类,新型,垄断,风险,算法,共谋,全网最低价,扼杀式收购}
SELECT gse_cut_smart('南京市长江大桥');                       -- => {南京市,长江大桥}
SELECT gse_cut_all('我爱自然语言处理');
SELECT gse_cut_hmm('小明硕士毕业于中国科学院计算所');
SELECT gse_cut_stop('自然语言处理是人工智能的重要方向');

-- Unsupervised corpus new-word discovery (PMI + Left/Right Branching Entropy)
-- Pass auto_add => true to insert discovered domain terms into pg_gse_custom_word
-- (instantly synced across all pooled connections with zero reconnects!)
SELECT * FROM gse_discover_words('SELECT content FROM articles', 3, 2.0, 0.8, 6, 50, false);
SELECT * FROM gse_discover_words('SELECT content FROM articles', 3, 2.0, 0.8, 6, 50, true);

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

-- Multilingual CJK (Simplified, Traditional + T2S, Japanese, Korean) & Web tokens
SELECT gse_cut('自然語言處理與資料庫引擎');                    -- => {自然語言,處理,與,資料庫,引擎}
SELECT gse_t2s('自然語言處理與資料庫引擎');                    -- => 自然语言处理与资料库引擎
SET pg_gse.t2s = on;                                         -- cross-script Traditional <-> Simplified matching!
SELECT to_tsvector('gse_chinese', '自然語言處理') @@ to_tsquery('gse_chinese', '自然语言'); -- => true
RESET pg_gse.t2s;
SELECT gse_cut('東京タワーでラーメンを食べる');                -- => {東京,タワー,で,ラーメン,を,食,べる}
SELECT gse_cut_search('한국어를 처리하는 자연어 엔진');        -- emits stem `한국어` + `한국어를`!
SELECT gse_cut('访问 https://github.com/lingguang-ai/pg_gse 或 dev@example.com');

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
| `gse_chinese_smart` | Fixed `Smart` / `CRF` (Linear Structured Perceptron + quotes) | Contextual disambiguation (`南京市长江大桥`), OOV compounds & quoted phrases (~50 MB/s CPU) |
| `gse_chinese_all` | Fixed `CutAll` | Exhaustive substring recall |

All GUCs are `USERSET` and obey `SET`, `SET LOCAL`, `RESET ALL`, and `DISCARD ALL`:

| GUC | Default | Description |
|---|---|---|
| `pg_gse.mode` | `search` | Default cut mode (`precise`, `dag`, `search`, `all`, `hmm`, `smart`, `crf`) |
| `pg_gse.hmm` | `on` | Enable BMES HMM Viterbi for OOV CJK words |
| `pg_gse.enable_stop_words` | `off` | Mark stop words as unmapped `stopword` lexemes |
| `pg_gse.filter_punct` | `on` | Mark punctuation as unmapped `punct` lexemes |
| `pg_gse.lowercase` | `on` | Case-fold ASCII tokens |
| `pg_gse.normalize_width` | `on` | Normalize fullwidth ASCII letters/digits/spaces (NFKC) while preserving Chinese punctuation |
| `pg_gse.alpha_num` | `on` | Keep mixed CJK+ASCII compounds intact (`4S店`, `A股`, `C++`) |
| `pg_gse.t2s` | `off` | Convert Traditional Chinese to Simplified in parser for cross-script matching (Traditional Chinese is segmented accurately even when `off`) |
| `pg_gse.clause_cache` | `on` | Enable L2 direct-mapped clause cache (up to 1.58 GB/s throughput, automatically invalidated on dict updates) |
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
