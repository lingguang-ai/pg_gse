-- End-to-end validation: pg_gse tokenizer feeding pg_textsearch BM25.
-- Run inside `cargo pgrx run` (or a DB with both extensions installed).

CREATE EXTENSION IF NOT EXISTS pg_gse;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

-- 1) Tokenizer sanity -------------------------------------------------------
SELECT * FROM gse_tokenize('我爱自然语言处理');

-- 2) to_tsvector uses our config (this is what pg_textsearch calls) ---------
SELECT to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向');

-- 3) BM25 ranked Chinese search --------------------------------------------
DROP TABLE IF EXISTS docs;
CREATE TABLE docs(id serial PRIMARY KEY, content text);
INSERT INTO docs(content) VALUES
  ('自然语言处理是人工智能的重要方向'),
  ('我喜欢用 Rust 写数据库扩展'),
  ('BM25 是一种经典的相关性排序算法'),
  ('中文分词是中文搜索的基础');

CREATE INDEX docs_bm25 ON docs USING bm25(content)
    WITH (text_config = 'public.gse_chinese');  -- スキーマ修飾が必要(素の名前は解決されない)

-- `<@>` は pg_textsearch の BM25 演算子。負のスコアを返し、
-- 小さいほど一致度が高い (Postgres は ASC インデックススキャンのみ対応のため)
SELECT id, content, content <@> '自然语言' AS score
FROM docs
ORDER BY content <@> '自然语言'  -- ASC = 最良一致が先頭
LIMIT 5;

-- 4) Custom dictionary ------------------------------------------------------
INSERT INTO pg_gse_custom_word(word, tf, pos)
VALUES ('向量数据库', 100, 'n')
ON CONFLICT (word) DO NOTHING;
SELECT gse_sync_custom_word();
