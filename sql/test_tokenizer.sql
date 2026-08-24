-- Self-contained sanity test for pg_gse (no pg_textsearch needed).
-- Usage: cargo pgrx run pg17 < sql/test_tokenizer.sql
-- Expected key outputs are marked with ==> for CI grep checks.

CREATE EXTENSION IF NOT EXISTS pg_gse;

-- 1) Tokenizer: expect rows 我 | 爱 | 自然语言 | 处理  ==> 自然语言
SELECT * FROM gse_tokenize('我爱自然语言处理');

-- 2) tsvector under our config  ==> '自然语言':1
SELECT to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向');

-- 3) Search matching: expect true / false resp.  ==> t | f
SELECT to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向')
       @@ to_tsquery('gse_chinese', '自然语言') AS match_1;
SELECT to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向')
       @@ to_tsquery('gse_chinese', '机器学习') AS match_2;

-- 4) Headline highlighting  ==> <b>人工智能</b>
SELECT ts_headline('gse_chinese', '自然语言处理是人工智能的重要方向',
       to_tsquery('gse_chinese', '人工智能'));
