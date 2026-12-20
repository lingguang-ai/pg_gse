<div align="center">

# pg_gse

**高性能、100% 纯 Rust 原生实现的 PostgreSQL GSE 中文/多语言全文检索分词扩展**

[![CI](https://github.com/lingguang-ai/pg_gse/actions/workflows/ci.yml/badge.svg)](https://github.com/lingguang-ai/pg_gse/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/lingguang-ai/pg_gse?include_prereleases)](https://github.com/lingguang-ai/pg_gse/releases)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%20%7C%2016%20%7C%2017%20%7C%2018%20%7C%2019-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Rust](https://img.shields.io/badge/Rust-pgrx%200.20-DEA584?logo=rust&logoColor=white)](https://github.com/pgcentralfoundation/pgrx)
[![License](https://img.shields.io/badge/License-PostgreSQL-blue.svg)](LICENSE)

[English](README.md) | 简体中文

</div>

---

`pg_gse` 是基于 Rust ([pgrx] 0.20) 为 **PostgreSQL 15–19** 打造的 **4 层零拷贝原生 CJK 多语言分词与中文 NLP 扩展**（100% 兼容 `go-ego/gse`），原生对接 [pg_textsearch] 实现 **BM25 相关性排序**，并支持**数据库连接池无需重连的实时自定义词典与停用词热加载**。

## 核心特性

- **4 层零拷贝极速原生 Rust CJK 引擎**：
  - 编译期将 349,045 词条基础词典预编译为 **4 层缓存友好只读结构**（L2 常驻 168 KB 单字直查表 → 34% 负载 Fibonacci 哈希双字表 → 1.73 MB 连续紧凑 3/4 字后缀表 → 5+ 字/非 CJK 静态双数组 Trie），连同 2.6 KB L1 繁简位图、CJK BMP BMES HMM、64 标签词性 HMM、27 万词条 IDF 与停用词表，以 8 字节对齐直接嵌入 `.rodata`。
  - **单连接基础词典 0 MB 堆内存**：所有 PostgreSQL 后端进程共享同一份只读 OS 内存页，冷启动仅 **0.014–0.31 ms**（相比运行时加载词典快 **330×–5,700×**，节省 ~40 MB/连接内存）。
  - **无缓存已全面超越 `jieba-rs`，开启 L2 子句缓存飙至 1.58 GB/s**：无缓存精确模式 **189 MB/s**（`1.49× jieba-rs`）、搜索模式 **171 MB/s**（`1.53× jieba-rs`）；开启 L2 子句缓存后高达 **1,579 MB/s**（**`11.5× jieba-rs`**、约 `75× go-ego/gse`）。
- **多语言 CJK + Web 文本原生高质量切分**：
  - **繁体中文自动精准切分 & 跨繁简检索**：内置 2.6 KB L1 位图实时识别繁体字并保留原字节切分；开启 `SET pg_gse.t2s = on` 或调用 `gse_t2s()` 即可实现繁简互通检索。
  - **日语 & 韩语原生支持**：日语片假名整词聚合 + 汉字 DAG/HMM + 平假名助词切分；韩语谚文整词 + `CutSearch` 助词词干召回（如 `한국어를` 自动召回 `한국어`）。
  - **URL、邮箱与中英混合词保真**：完整保留 `https://...`、`dev@example.com`、`C++`、`4S店`、`3.14`。
- **连接池无需重连的实时词典热加载**：
  - 完美适配 **PgBouncer、pgpool-II、SQLx、pgxpool、HikariCP** 等长连接池，修改 `pg_gse_custom_word` 或 `pg_gse_stop_word` 后，**所有已有连接无需重连、无需手动调用同步函数，提交即生效**。
  - **三层同步保障**：
    1. 预加载模式（`shared_preload_libraries = 'pg_gse'`）：基于 PostgreSQL 共享内存 `PgAtomic` 原子版本号（检查开销约 ~1 ns）。
    2. 非预加载模式（仅 `CREATE EXTENSION pg_gse`）：基于表级触发器 + PostgreSQL 共享失效队列（`CacheInvalidateRelcacheByRelid` + `CacheRegisterRelcacheCallback`），检查开销约 ~5 ns，**无需修改 `postgresql.conf` 同样实时跨连接生效**。
    3. 完整的事务与 MVCC 隔离保证：支持 `COMMIT` 后广播、`ROLLBACK` / `SAVEPOINT` 自动回滚、`REPEATABLE READ` 隔离安全、`SET search_path = ''` 安全。
  - 支持新增词条、修改词频/词性，以及**删除/屏蔽内置词典中的词条**（`gse_delete_word`），同时支持新增或取消内置停用词。
- **开箱即用的 BM25 与高质量高亮**：
  - 默认采用 `CutSearch` 搜索引擎模式（兼顾整词精准度与 2/3-gram 子词召回），并提供固定模式配置（`gse_chinese_search`、`gse_chinese_precise`、`gse_chinese_all`）。
  - 内置自定义 `gse_headline`，在 `CutSearch` 模式下自动去重重叠子词并保留空格与中文标点，彻底解决 `ts_headline` 重复词问题。
  - 全量暴露 GSE NLP SQL 函数：5 种分词模式、繁简转换 (`gse_t2s`)、词性标注与过滤、HTML/符号/Emoji/语种过滤、NFKC 全半角规范化、TF-IDF 与 TextRank 关键词提取、词频建议（`gse_suggest_freq`）。
  - 所有配置项均为标准 PostgreSQL `USERSET` GUC 参数，原生支持 `SET`、`SET LOCAL`、`RESET ALL` 与 `DISCARD ALL`。

## 性能基准

### 1. PostgreSQL 18 实测正面对比：`pg_gse` vs `zhparser` v2.4 (`libscws -O3`)

在同一 PostgreSQL 18.7 实例（Apple Silicon）上使用 [sql/benchmark_vs_zhparser.sql](sql/benchmark_vs_zhparser.sql) 端到端实测（含表扫描、`tsvector` 排序去重及索引构建开销）：

| PostgreSQL 18 实测场景 | `pg_gse` v0.2.0 | `zhparser` v2.4 (`-O3`) | 提升 |
|---|---:|---:|---:|
| **2 万条唯一文档 `to_tsvector()`（3.40 MB，关闭缓存）** | **107.3 ms** (31.7 MB/s) | 315.6 ms (10.8 MB/s) | **快 2.94×** |
| **2 万条唯一文档 `to_tsvector()`（搜索模式 vs `multi_short`）** | **113.1 ms** (30.1 MB/s) | 300.6 ms (11.3 MB/s) | **快 2.66×** |
| **5 万条真实语料 `to_tsvector()`（5.83 MB，搜索模式 vs `multi_short`）** | **137.2 ms** (42.5 MB/s) | 517.9 ms (11.3 MB/s) | **快 3.77×** |
| **2 万条唯一文档 BM25 建索引（`pg_textsearch`）** | **159.4 ms** (3,376 kB) | 358.2 ms (3,120 kB) | **快 2.25×** |
| **2 万条唯一文档 GIN 建索引** | **271.0 ms** (2,568 kB) | 413.6 ms (2,360 kB) | **快 1.53×** |
| **新连接首次 `to_tsvector()` 冷启动** | **1.01 ms** | 1.12 ms | **快 1.11×** |
| **繁体中文 / 日语 / 韩语 / URL 与邮箱切分** | **完整切词与词干召回** | 被拆碎为单字与标点 | **代差级提升** |

### 2. 核心 Rust 引擎对比：`pg_gse` vs `jieba-rs` v0.10.3

Apple Silicon 环境（Release 编译）对比 `jieba-rs` v0.10.3：

| 指标 | `pg_gse`（4 层原生 Rust 引擎） | `jieba-rs` v0.10.3 | 提升 |
|---|---:|---:|---:|
| **后端冷启动时间** | **0.014–0.31 ms**（0 MB 堆内存） | 81–105 ms（~40 MB 堆内存） | **快 330×–5,700×** |
| **无缓存精确模式 (`Cut`, cache OFF)** | **185–189 MB/s** | 133–135 MB/s | **1.37×–1.49×** |
| **无缓存搜索模式 (`CutSearch`, cache OFF)** | **168–171 MB/s** | 112–114 MB/s | **1.47×–1.53×** |
| **开启子句缓存 (`CutSearch`, cache ON)** | **1,519–1,579 MB/s** | 133–137 MB/s | **11.5×**（~75× `go-ego/gse`） |

## 快速开始

### Docker 一键运行（支持 PG 16 / 17 / 18 / 19，预装 `pg_gse` + `pg_textsearch`）

```sh
docker build --build-arg PG_MAJOR=19 -t pg_gse:pg19 .
docker run -d --name pg_gse_demo -e POSTGRES_PASSWORD=postgres -p 5432:5432 \
  pg_gse:pg19 -c shared_preload_libraries='pg_textsearch,pg_gse'
```

### 预编译 Release 包（Linux `x86_64` / `arm64` 及 macOS Apple Silicon `darwin-arm64`）

从 [GitHub Releases](https://github.com/lingguang-ai/pg_gse/releases) 下载对应平台与 PostgreSQL 主版本的压缩包（Linux `x86_64`/`arm64` 支持 PG 16–19，macOS Apple Silicon `darwin-arm64` 支持 PG 16–18），将 `lib/` 与 `extension/` 分别解压至 `$(pg_config --pkglibdir)` 与 `$(pg_config --sharedir)/extension`。

### 升级已有版本

替换新版二进制、容器镜像或解压新版 Release 包后，在每个已安装 `pg_gse` 的数据库中直接原地升级（无需 `DROP EXTENSION`）：

```sql
ALTER EXTENSION pg_gse UPDATE;
```

原地升级会完整保留 `pg_gse_custom_word`、`pg_gse_stop_word` 自定义词库数据、实时同步触发器以及已有的 GIN / `pg_textsearch` BM25 索引。

### 中文 BM25 检索示例

```sql
CREATE EXTENSION pg_gse;
CREATE EXTENSION pg_textsearch;

CREATE TABLE docs (id serial PRIMARY KEY, content text);
INSERT INTO docs (content) VALUES
  ('自然语言处理是人工智能的重要方向'),
  ('我喜欢用 Rust 写数据库扩展'),
  ('BM25 是一种经典的相关性排序算法');

-- pg_textsearch 需要带 schema 前缀的 text_config
CREATE INDEX docs_bm25 ON docs USING bm25(content)
    WITH (text_config = 'public.gse_chinese');

-- pg_textsearch v1.4.x 中匹配文档返回负分，ORDER BY ... ASC 将最相关结果排在最前
SELECT id, content, content <@> '自然语言' AS score
FROM docs
ORDER BY content <@> '自然语言' ASC
LIMIT 10;

-- 自动去重子词的高亮输出
SELECT ts_headline('gse_chinese', content, to_tsquery('gse_chinese', '人工智能'))
FROM docs WHERE id = 1;
-- => 自然语言处理是<b>人工智能</b>的重要方向
```

### 连接池实时自定义词典（无需重连）

```sql
-- 连接 A 写入新词（无需调用 gse_sync_custom_word()）
INSERT INTO pg_gse_custom_word (word, tf, pos)
VALUES ('向量数据库', 5000, 'nz')
ON CONFLICT (word) DO UPDATE SET tf = EXCLUDED.tf, pos = EXCLUDED.pos, enabled = true;

-- 或使用便捷函数
SELECT gse_add_word('量子计算器', 5000, 'nz');
SELECT gse_delete_word('自然语言');   -- 支持屏蔽内置基础词典词条
SELECT gse_add_stop_word('内部代号'); -- 实时新增停用词

-- 连接池中的任意长连接 B 立即生效（后端 PID 不变，无需重连！）
SELECT gse_cut('新一代向量数据库与量子计算器');
SELECT * FROM gse_dict_status();
```

### 无监督新词发现与 Smart/CRF 高精度模式

```sql
-- 1) 无监督新词发现（PMI + 左右信息熵）：直接扫描库内语料挖掘行业新词，
--    auto_add => true 自动写入 pg_gse_custom_word 并实时同步到所有连接池！
SELECT * FROM gse_discover_words('SELECT content FROM articles', 3, 2.0, 0.8, 6, 50, true);

-- 2) Smart / CRF 高精度模式（512 KB 零拷贝 .rodata 结构化感知器 + 引号短语提取，~50 MB/s）
SELECT gse_cut_smart('南京市长江大桥');
-- => {南京市,长江大桥}
SELECT gse_cut_smart('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。');
-- => {12月2日,市场监管总局,发布会,点名,平台经济,三类,新型,垄断,风险,算法,共谋,全网最低价,扼杀式收购}
SET pg_gse.mode = 'crf';  -- 或使用固定配置 gse_chinese_smart
SELECT to_tsvector('gse_chinese_smart', '依据《反垄断法》整治“全网最低价”与扼杀式收购');
```

完整 SQL API 文档、GUC 参数说明与架构详解请参阅 [README.md](README.md) 与 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 开源协议

基于 **PostgreSQL License** 开源，详见 [LICENSE](LICENSE) 与 [data/NOTICE.md](data/NOTICE.md)。

[pgrx]: https://github.com/pgcentralfoundation/pgrx
[pg_textsearch]: https://github.com/timescale/pg_textsearch
