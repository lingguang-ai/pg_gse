<div align="center">

# pg_gse

**高性能、100% 纯 Rust 原生实现的 PostgreSQL GSE 中文/多语言全文检索分词扩展**

[![CI](https://github.com/smoothdvd/pg_gse/actions/workflows/ci.yml/badge.svg)](https://github.com/smoothdvd/pg_gse/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/smoothdvd/pg_gse?include_prereleases)](https://github.com/smoothdvd/pg_gse/releases)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14%20%7C%2015%20%7C%2016%20%7C%2017%20%7C%2018-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Rust](https://img.shields.io/badge/Rust-pgrx%200.16-DEA584?logo=rust&logoColor=white)](https://github.com/pgcentralfoundation/pgrx)
[![License](https://img.shields.io/badge/License-PostgreSQL-blue.svg)](LICENSE)

[English](README.md) | 简体中文

</div>

---

`pg_gse` 是基于 Rust ([pgrx]) 为 PostgreSQL 打造的完整原生 **GSE** (`go-ego/gse`) 分词与中文 NLP 扩展，原生对接 [pg_textsearch] 实现 **BM25 中文相关性排序**，并支持**数据库连接池无需重连的实时自定义词典与停用词热加载**。

## 核心特性

- **100% 原生 Rust GSE 引擎**：
  - 编译期将 349,045 词条基础词典预编译为 **纯叶压缩静态双数组 Trie (Static DAT)**，连同直接索引的 CJK BMP **BMES HMM**、**64 标签 × 4 状态词性标注 HMM**、**27 万词条 IDF** 与内置中英文停用词表，以 8 字节对齐方式直接嵌入 `.rodata` 只读段。
  - **单连接基础词典 0 MB 堆内存**：所有 PostgreSQL 后端进程共享同一份只读 OS 内存页，冷启动仅 **~0.45 ms**（相比运行时解析词典快 ~240 倍，节省 ~40 MB/连接内存）。
  - **比 `jieba-rs` 快 34%–39%**：精确模式 **231 MB/s**，搜索引擎模式 **186 MB/s**。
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
  - 全量暴露 GSE NLP SQL 函数：5 种分词模式、词性标注与过滤、HTML/符号/Emoji/语种过滤、NFKC 全半角规范化、TF-IDF 与 TextRank 关键词提取、词频建议（`gse_suggest_freq`）。
  - 所有配置项均为标准 PostgreSQL `USERSET` GUC 参数，原生支持 `SET`、`SET LOCAL`、`RESET ALL` 与 `DISCARD ALL`。

## 性能基准

Apple Silicon 环境（Release 编译，1.25 MB 中英混合语料）对比 `jieba-rs` v0.10.3：

| 指标 | `pg_gse`（原生 Rust GSE） | `jieba-rs` v0.10.3 | 提升 |
|---|---:|---:|---:|
| **后端冷启动时间** | **0.45 ms**（0 MB 堆内存） | 106.6 ms（~40 MB 堆内存） | **快 ~240 倍** |
| **精确模式 (`Cut`) 吞吐** | **231.3 MB/s** | 166.2 MB/s | **+39.2%** |
| **搜索模式 (`CutSearch`) 吞吐** | **185.9 MB/s** | 138.2 MB/s | **+34.5%** |
| **PG18 实测 10,000 篇中文文档 BM25 建索引** | **61.7 ms**（索引仅 1,296 kB） | — | **~16.2 万篇/秒** |
| **PG18 实测 BM25 `<@>` Top-5 查询延迟** | **0.29 ms** | — | 亚毫秒级 |

## 快速开始

### Docker 一键运行（预装 `pg_gse` + `pg_textsearch`）

```sh
docker build --build-arg PG_MAJOR=18 -t pg_gse:pg18 .
docker run -d --name pg_gse_demo -e POSTGRES_PASSWORD=postgres -p 5432:5432 \
  pg_gse:pg18 -c shared_preload_libraries='pg_textsearch,pg_gse'
```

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

完整 SQL API 文档、GUC 参数说明与架构详解请参阅 [README.md](README.md) 与 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 开源协议

基于 **PostgreSQL License** 开源，详见 [LICENSE](LICENSE) 与 [data/NOTICE.md](data/NOTICE.md)。

[pgrx]: https://github.com/pgcentralfoundation/pgrx
[pg_textsearch]: https://github.com/timescale/pg_textsearch
