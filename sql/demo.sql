-- End-to-end showcase of pg_gse full native Rust GSE + pg_textsearch BM25
-- + real-time custom dictionary reload (no connection pool reconnect needed).

CREATE EXTENSION IF NOT EXISTS pg_gse;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

-- 1) Tokenization with exact UTF-8 byte offsets -----------------------------
SELECT * FROM gse_tokenize('我爱自然语言处理');
SELECT * FROM gse_tokenize('我爱自然语言处理', 'precise');
SELECT * FROM gse_tokenize_full('我爱自然语言处理', 'search');

-- 2) Full GSE cut modes & POS tagging ---------------------------------------
SELECT gse_cut('我喜欢用 Rust 和 C++ 开发向量数据库系统');
SELECT gse_cut_search('自然语言处理是人工智能的重要方向');
SELECT gse_cut_stop('自然语言处理是人工智能的重要方向');
SELECT * FROM gse_pos('自然语言处理是人工智能的重要方向');

-- 3) HTML / text cleaning & keyword extraction (TF-IDF + TextRank) ----------
SELECT gse_cut_trim_html('<article><h1>PostgreSQL 18</h1><p>支持<b>中文全文检索</b>和BM25排序！</p></article>');
SELECT * FROM gse_extract_tags('自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用自然语言处理技术和BM25算法对海量中文文档进行高效检索。', 5);
SELECT * FROM gse_textrank('自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用自然语言处理技术和BM25算法对海量中文文档进行高效检索。', 5);

-- 4) tsvector & deduplicated ts_headline ------------------------------------
SELECT to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向');
SELECT ts_headline('gse_chinese', '自然语言处理是人工智能的重要方向',
                   to_tsquery('gse_chinese', '人工智能'));

-- 5) BM25 ranked Chinese search (pg_textsearch) -----------------------------
DROP TABLE IF EXISTS docs;
CREATE TABLE docs(id serial PRIMARY KEY, content text);
INSERT INTO docs(content) VALUES
  ('自然语言处理是人工智能的重要方向'),
  ('我喜欢用 Rust 写数据库扩展'),
  ('BM25 是一种经典的相关性排序算法'),
  ('中文分词是中文搜索的基础');

CREATE INDEX docs_bm25 ON docs USING bm25(content)
    WITH (text_config = 'public.gse_chinese');

-- In pg_textsearch v1.4.x, matching docs return negative BM25 scores:
-- ORDER BY ... ASC puts the best matches first.
SELECT id, content, content <@> '自然语言' AS score
FROM docs
ORDER BY content <@> '自然语言' ASC
LIMIT 5;

-- 6) Real-time custom dictionary (auto-synced across ALL pooled backends!) --
INSERT INTO pg_gse_custom_word(word, tf, pos)
VALUES ('向量数据库', 5000, 'nz')
ON CONFLICT (word) DO UPDATE SET tf = EXCLUDED.tf, pos = EXCLUDED.pos, enabled = true;

-- Immediately effective on this connection AND every other connection in the
-- pool (no reconnect, no gse_sync_custom_word() call required!):
SELECT gse_cut('新一代向量数据库架构');
SELECT * FROM gse_dict_status();
