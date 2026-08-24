-- M2 end-to-end test: pg_gse tokenizer feeding pg_textsearch's BM25 index.
-- Runner contract:
--   * the server must be started with shared_preload_libraries = 'pg_textsearch'
--   * run this file with:  psql -X -v ON_ERROR_STOP=1 -f sql/test_bm25.sql
-- Expected outputs are sentinel lines (m2_*) that the Dockerfile / CI greps for.

\set ON_ERROR_STOP on
\pset tuples_only on
\pset format unaligned

-- pg_textsearch must already be in shared_preload_libraries (server start config).
CREATE EXTENSION IF NOT EXISTS pg_gse;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

DROP TABLE IF EXISTS docs;
CREATE TABLE docs (id int PRIMARY KEY, content text);
INSERT INTO docs (id, content) VALUES
  (1, '自然语言处理是人工智能的重要方向'),
  (2, '我喜欢用 Rust 写数据库扩展'),
  (3, 'BM25 是一种经典的相关性排序算法'),
  (4, '处理大规模文本数据需要好的分词器');

-- pg_textsearch resolves bare config names as pg_catalog.*, so qualify the schema.
CREATE INDEX docs_bm25 ON docs USING bm25(content)
    WITH (text_config = 'public.gse_chinese');

-- <@> returns a BM25 score; in pg_textsearch v1.4.x the sign is INVERTED:
-- matching docs score negative, non-matching docs score 0.
-- => best match first = ORDER BY ... ASC (this host, pg_textsearch v1.4.0).

-- Q1: the doc actually about NLP must be the best hit for '自然语言'.
SELECT 'm2_match_positive=' || (((SELECT content <@> '自然语言' FROM docs WHERE id = 1) < 0)::text);

-- Query for a term absent from the corpus: every doc must score 0 (no match).
SELECT 'q_zero_absent=' || (count(*) = 0)::text FROM docs WHERE (content <@> '量子速读') < 0;

-- The NLP doc must be the best (lowest) hit for its own distinctive phrase.
SELECT 'rank1_ok=' || (((SELECT id FROM docs ORDER BY content <@> '自然语言' ASC LIMIT 1) = 1)::text);

-- Only doc 1 contains 自然语言 => exactly one doc has a negative score.
SELECT 'hits_1=' || (SELECT count(*) FROM docs WHERE (content <@> '自然语言') < 0);

-- A term absent from the corpus must match nothing.
SELECT 'zero_hits=' || ((SELECT count(*) FROM docs WHERE (content <@> '量子速读') < 0) = 0);

-- ASCII terms pass through the same config; doc 2 must win for 'Rust'.
SELECT 'rust_hit=' || (((SELECT id FROM docs ORDER BY content <@> 'Rust' ASC LIMIT 1) = 2)::text);

-- Subword recall: '语言' を単独でクエリしても doc 1 がヒットするはず
-- (CutSearch は 2/3-gram 部分語も索引に載せる)。
SELECT 'recall_subword=' || ((SELECT count(*) FROM docs WHERE (content <@> '语言') < 0) = 1);
