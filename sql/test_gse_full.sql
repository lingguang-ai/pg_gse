-- Comprehensive full-GSE functional & text-quality test suite.
-- Usage: psql -X -v ON_ERROR_STOP=1 -f sql/test_gse_full.sql

\set ON_ERROR_STOP on
\pset tuples_only on
\pset format unaligned

CREATE EXTENSION IF NOT EXISTS pg_gse;

-- 1) Exact UTF-8 byte offsets (fixes prior char-offset bug!)
-- '我'(0..3) '爱'(3..6) '自然语言'(6..18) '处理'(18..24)
SELECT 'exact_byte_offsets=' || (
    (SELECT array_agg(token || ':' || byte_offset ORDER BY byte_offset)
     FROM gse_tokenize('我爱自然语言处理', 'precise'))
    = ARRAY['我:0', '爱:3', '自然语言:6', '处理:18']
)::text;

-- 2) Detailed tokenize_full (byte_offset, byte_len, char_offset, pos, kind, is_stop)
SELECT 'tokenize_full_ok=' || (
    (SELECT count(*) FROM gse_tokenize_full('我爱自然语言处理', 'precise')
     WHERE token = '自然语言' AND byte_offset = 6 AND byte_len = 12 AND char_offset = 2) = 1
)::text;

-- 3) Default mode is 'search' (matches docs/RESEARCH.md §7 & BM25 recall)
SELECT 'default_mode_search=' || (gse_get_mode() = 'search')::text;

-- 4) All 5 GSE cut modes
SELECT 'cut_precise_ok=' || (gse_cut('我爱自然语言处理') = ARRAY['我', '爱', '自然语言', '处理'])::text;
SELECT 'cut_dag_ok=' || (gse_cut('我爱自然语言处理', false) = ARRAY['我', '爱', '自然语言', '处理'])::text;
SELECT 'cut_search_ok=' || (
    '自然语言' = ANY(gse_cut_search('我爱自然语言处理'))
    AND '自然' = ANY(gse_cut_search('我爱自然语言处理'))
    AND '语言' = ANY(gse_cut_search('我爱自然语言处理'))
)::text;
SELECT 'cut_all_ok=' || (
    '自然' = ANY(gse_cut_all('我爱自然语言处理'))
    AND '自然语言' = ANY(gse_cut_all('我爱自然语言处理'))
    AND '语言' = ANY(gse_cut_all('我爱自然语言处理'))
)::text;
SELECT 'cut_hmm_ok=' || (array_length(gse_cut_hmm('小明硕士毕业于中国科学院计算所'), 1) > 3)::text;

-- 5) AlphaNum & text quality (C++, 4S店, 3.14 without swallowing trailing sentence period!)
SELECT 'alphanum_quality_ok=' || (
    'Rust' = ANY(gse_cut('我用Rust和C++开发4S店系统3.14.'))
    AND 'C++' = ANY(gse_cut('我用Rust和C++开发4S店系统3.14.'))
    AND '4S店' = ANY(gse_cut('我用Rust和C++开发4S店系统3.14.'))
    AND '3.14' = ANY(gse_cut('我用Rust和C++开发4S店系统3.14.'))
    AND NOT ('3.14.' = ANY(gse_cut('我用Rust和C++开发4S店系统3.14.')))
)::text;

-- 6) Fullwidth NFKC width normalization in text search parser
SELECT 'nfkc_width_ok=' || (
    to_tsvector('gse_chinese', '我喜欢用　Ｒｕｓｔ１２３　开发') @@ to_tsquery('gse_chinese', 'rust123')
)::text;

-- 7) ts_headline deduplicates CutSearch subwords AND preserves spaces/punctuation!
SELECT 'headline_dedup_exact=' || (
    ts_headline('gse_chinese', '自然语言处理是人工智能的重要方向', to_tsquery('gse_chinese', '人工智能'))
    = '自然语言处理是<b>人工智能</b>的重要方向'
)::text;

SELECT 'headline_subword_match=' || (
    ts_headline('gse_chinese', '自然语言处理是人工智能的重要方向', to_tsquery('gse_chinese', '语言'))
    = '<b>自然语言</b>处理是人工智能的重要方向'
)::text;

SELECT 'headline_preserves_space_punct=' || (
    ts_headline('gse_chinese', '我喜欢用 Rust，写数据库扩展', to_tsquery('gse_chinese', 'rust'))
    = '我喜欢用 <b>Rust</b>，写数据库扩展'
)::text;

-- 8) Punctuation & spaces are NOT indexed into tsvector (clean BM25 postings!)
SELECT 'punct_stripped_from_tsvector=' || (
    NOT (to_tsvector('gse_chinese', '自然语言，人工智能！') @@ to_tsquery('simple', '''，'''))
)::text;

-- 9) Fixed-mode text search configurations (no GUC toggling needed)
SELECT 'fixed_configs_ok=' || (
    (to_tsvector('gse_chinese_search', '自然语言处理') @@ to_tsquery('gse_chinese_precise', '语言'))
    AND NOT (to_tsvector('gse_chinese_precise', '自然语言处理') @@ to_tsquery('gse_chinese_precise', '语言'))
    AND (to_tsvector('gse_chinese_all', '自然语言处理') @@ to_tsquery('gse_chinese_precise', '自然'))
)::text;

-- 10) POS tagging & POS filtering (both SQL API and GUC in parser)
SELECT 'pos_tag_ok=' || (
    (SELECT count(*) FROM gse_pos('我爱自然语言处理') WHERE token = '自然语言' AND pos <> '') = 1
)::text;

SELECT 'pos_trim_ok=' || (
    NOT EXISTS (SELECT 1 FROM gse_pos_trim('我爱自然语言处理', true, ARRAY['r', 'v']) WHERE pos IN ('r', 'v'))
)::text;

SET pg_gse.pos_filter = 'r,uj';
SELECT 'guc_pos_filter_ok=' || (
    NOT (to_tsvector('gse_chinese', '我们的自然语言') @@ to_tsquery('simple', '的'))
    AND (to_tsvector('gse_chinese', '我们的自然语言') @@ to_tsquery('simple', '自然语言'))
)::text;
RESET pg_gse.pos_filter;

-- 11) Stop words (built-in + gse_cut_stop + GUC toggle)
SELECT 'stop_words_ok=' || (
    gse_is_stop('的') AND gse_is_stop('the') AND NOT gse_is_stop('自然语言')
    AND NOT ('的' = ANY(gse_cut_stop('自然语言处理是人工智能的重要方向')))
    AND ('自然语言' = ANY(gse_cut_stop('自然语言处理是人工智能的重要方向')))
)::text;

SET pg_gse.enable_stop_words = on;
SELECT 'guc_stop_words_tsvector_and_headline=' || (
    NOT (to_tsvector('gse_chinese', '自然语言是人工智能的方向') @@ to_tsquery('simple', '的'))
    AND (ts_headline('gse_chinese', '自然语言是人工智能的方向', to_tsquery('gse_chinese', '人工智能'))
         = '自然语言是<b>人工智能</b>的方向')
)::text;
RESET pg_gse.enable_stop_words;

-- 12) HTML, Symbol, Emoji, Language filters & TrimPunct
SELECT 'html_filter_ok=' || (
    gse_filter_html('<div><script>bad()</script><p>你好 <b>PostgreSQL</b> &amp; GSE!</p></div>')
    = '你好 PostgreSQL & GSE!'
    AND 'PostgreSQL' = ANY(gse_cut_trim_html('<p>欢迎使用<b>PostgreSQL</b>数据库</p>'))
)::text;

SELECT 'other_filters_ok=' || (
    gse_filter_emoji('你好🚀世界🔥') = '你好世界'
    AND gse_filter_lang('Hello中国123', 'han') = '中国'
    AND gse_normalize('ＡＢＣ１２３', true, true) = 'abc123'
    AND gse_trim_punct(ARRAY['自然', '，', ' ', '语言', '！']) = ARRAY['自然', '语言']
)::text;

-- 13) TF-IDF & TextRank keyword extraction
SELECT 'tfidf_ok=' || (
    EXISTS (
        SELECT 1 FROM gse_extract_tags(
            '自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用自然语言处理技术和BM25算法对海量中文文档进行高效检索和相关性排序。',
            5
        ) WHERE word IN ('自然语言', '人工智能', '搜索引擎') AND weight > 0
    )
)::text;

SELECT 'textrank_ok=' || (
    EXISTS (
        SELECT 1 FROM gse_textrank(
            '自然语言处理是人工智能领域的重要研究方向。现代搜索引擎利用自然语言处理技术和BM25算法对海量中文文档进行高效检索和相关性排序。',
            5
        ) WHERE weight > 0
    )
)::text;

-- 14) Dictionary lookup, suggest_freq, and status diagnostics
SELECT 'find_and_suggest_ok=' || (
    (SELECT found AND source = 'base' AND freq > 0 FROM gse_find('自然语言'))
    AND gse_suggest_freq('台中') >= 1.0
    AND (SELECT base_word_count > 300000 AND dict_loaded AND stop_loaded FROM gse_dict_status())
)::text;

-- 15) GUC pool hygiene: SET LOCAL, gse_set_mode, DISCARD ALL
BEGIN;
SET LOCAL pg_gse.mode = 'precise';
SELECT 'set_local_mode_ok=' || (gse_get_mode() = 'precise')::text;
COMMIT;
SELECT 'after_txn_mode_restored=' || (gse_get_mode() = 'search')::text;

SELECT gse_set_mode('all') AS ignored_res \gset
DISCARD ALL;
SELECT 'discard_all_resets_mode=' || (gse_get_mode() = 'search')::text;

-- 16) Parallel query execution safety with to_tsvector('gse_chinese', ...)
DROP TABLE IF EXISTS pg_gse_par_test;
CREATE TABLE pg_gse_par_test AS
SELECT g AS id, '自然语言处理是人工智能和向量数据库的重要方向 ' || g::text AS content
FROM generate_series(1, 2000) g;

SET max_parallel_workers_per_gather = 2;
SET parallel_tuple_cost = 0;
SET parallel_setup_cost = 0;
SET min_parallel_table_scan_size = 0;
SELECT 'parallel_query_ok=' || (
    (SELECT count(*) FROM pg_gse_par_test WHERE to_tsvector('public.gse_chinese', content) @@ to_tsquery('public.gse_chinese', '人工智能')) = 2000
)::text;
DROP TABLE pg_gse_par_test;
RESET ALL;

-- 17) Multilingual CJK (Traditional Chinese, Japanese, Korean), T2S & Web Tokens
SELECT 't2s_func_ok=' || (gse_t2s('自然語言處理與資料庫引擎') = '自然语言处理与资料库引擎')::text;

SELECT 'trad_auto_segment_ok=' || (
    '自然語言' = ANY(gse_cut('自然語言處理與資料庫引擎'))
    AND '處理' = ANY(gse_cut('自然語言處理與資料庫引擎'))
    AND '自然' = ANY(gse_cut_search('自然語言處理與資料庫引擎'))
)::text;

SET pg_gse.t2s = on;
SELECT 'guc_t2s_cross_script_ok=' || (
    to_tsvector('gse_chinese', '自然語言處理是人工智慧的重要方向')
    @@ to_tsquery('gse_chinese', '自然语言')
)::text;
RESET pg_gse.t2s;

SELECT 'japanese_tokens_ok=' || (
    'タワー' = ANY(gse_cut('東京タワーでラーメンを食べる'))
    AND 'ラーメン' = ANY(gse_cut('東京タワーでラーメンを食べる'))
    AND 'エンジン' = ANY(gse_cut('高速な検索エンジン'))
)::text;

SELECT 'korean_josa_stem_ok=' || (
    '한국어를' = ANY(gse_cut('한국어를 처리하는 자연어 엔진'))
    AND '한국어' = ANY(gse_cut_search('한국어를 처리하는 자연어 엔진'))
    AND '자연어' = ANY(gse_cut('한국어를 처리하는 자연어 엔진'))
)::text;

SELECT 'url_and_email_ok=' || (
    'https://github.com/lingguang-ai/pg_gse' = ANY(gse_cut('访问 https://github.com/lingguang-ai/pg_gse 或 dev@example.com 获取帮助。'))
    AND 'dev@example.com' = ANY(gse_cut('访问 https://github.com/lingguang-ai/pg_gse 或 dev@example.com 获取帮助。'))
)::text;

SET pg_gse.clause_cache = off;
SELECT 'clause_cache_toggle_ok=' || (
    to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向')
    = (SELECT v FROM (
        SELECT set_config('pg_gse.clause_cache', 'on', true),
               to_tsvector('gse_chinese', '自然语言处理是人工智能的重要方向') AS v
    ) sub)
)::text;

SELECT 'cjk_date_and_tfidf_ok=' || (
    ((gse_cut('12月2日，市场监管总局发布会召开'))[1] = '12月2日')
    AND ('12月' = ANY(gse_cut_search('12月2日，市场监管总局发布会召开')))
    AND ('2026年12月2日' = ANY(gse_cut('会议于2026年12月2日10时30分召开')))
    AND ('10时30分' = ANY(gse_cut('会议于2026年12月2日10时30分召开')))
    AND (SELECT pos = 't' FROM gse_pos('12月2日，市场监管总局发布会召开') WHERE token = '12月2日' LIMIT 1)
    AND NOT EXISTS (
        SELECT 1 FROM gse_extract_tags('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。', 8)
        WHERE word IN ('12', '12月2日')
    )
)::text;

-- 18) Linear Structured Perceptron / CRF Smart Mode + Quoted-Term Extraction
SELECT 'smart_ambiguity_ok=' || (
    gse_cut_smart('南京市长江大桥') = ARRAY['南京市', '长江大桥']
    AND gse_cut_smart('研究生命的起源') = ARRAY['研究', '生命', '的', '起源']
    AND gse_cut_smart('结婚的和尚未结婚的') = ARRAY['结婚', '的', '和', '尚未', '结婚', '的']
    AND '乒乓球' = ANY(gse_cut_smart('乒乓球拍卖会现场'))
    AND '拍卖' = ANY(gse_cut_smart('乒乓球拍卖会现场'))
    AND '乒乓球拍' = ANY(gse_cut_smart('这副乒乓球拍卖完了'))
)::text;

SELECT 'smart_oov_and_quotes_ok=' || (
    '市场监管总局' = ANY(gse_cut_smart('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。'))
    AND '全网最低价' = ANY(gse_cut_smart('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。'))
    AND '扼杀式收购' = ANY(gse_cut_smart('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。'))
    AND '反垄断法' = ANY(gse_cut_smart('依据《反垄断法》和「向量检索」规范'))
    AND '向量检索' = ANY(gse_cut_smart('依据《反垄断法》和「向量检索」规范'))
)::text;

SELECT 'smart_config_and_crf_alias_ok=' || (
    (to_tsvector('gse_chinese_smart', '12月2日，市场监管总局点名“全网最低价”与扼杀式收购')
     @@ to_tsquery('gse_chinese_smart', '市场监管总局 & 全网最低价 & 扼杀式收购'))
    AND (ts_headline('gse_chinese_smart', '点名“全网最低价”条款', to_tsquery('gse_chinese_smart', '全网最低价'))
         = '点名“<b>全网最低价</b>”条款')
    AND ((SELECT array_agg(token ORDER BY byte_offset) FROM gse_tokenize('南京市长江大桥', 'crf'))
         = ARRAY['南京市', '长江大桥'])
)::text;

SET pg_gse.mode = 'smart';
SELECT 'guc_mode_smart_ok=' || (
    gse_get_mode() = 'smart'
    AND to_tsvector('gse_chinese', '南京市长江大桥') @@ to_tsquery('simple', '长江大桥')
)::text;
SET pg_gse.mode = 'crf';
SELECT 'guc_mode_crf_ok=' || (
    gse_get_mode() = 'smart'
    AND to_tsvector('gse_chinese', '南京市长江大桥') @@ to_tsquery('simple', '长江大桥')
)::text;
RESET pg_gse.mode;

-- 19) Unsupervised New-Word Discovery (PMI + Left/Right Branching Entropy)
DROP TABLE IF EXISTS pg_gse_discover_test;
CREATE TABLE pg_gse_discover_test (content text);
INSERT INTO pg_gse_discover_test (content) VALUES
  ('12月2日，市场监管总局发布会点名平台经济三类新型垄断风险：算法共谋、“全网最低价”、扼杀式收购。'),
  ('专家指出，平台经济领域的算法共谋行为隐蔽性强，监管部门正在研究应对方案。'),
  ('本次通报中，市场监管总局强调严厉打击全网最低价条款和滥用市场支配地位。'),
  ('针对大型科技企业的扼杀式收购，多国反垄断机构已建立联合审查机制。'),
  ('业内认为，治理算法共谋需要技术审查与合规指引双管齐下。'),
  ('最新报告显示，平台经济合规建设已成为互联网企业核心议题。'),
  ('多位学者在论坛讨论市场监管总局近期发布的反垄断指南。'),
  ('电商平台强制要求商家签署全网最低价协议可能构成纵向垄断。'),
  ('近年来，关于扼杀式收购的法律界定和执法案例持续增加。'),
  ('新闻速递：市场监管总局就平台经济健康发展召开专题座谈会。'),
  ('调研发现，利用动态定价模型实施算法共谋的风险正在上升。'),
  ('消费者权益组织呼吁全面清理不合理的全网最低价限制。'),
  ('风险投资界高度关注反垄断执法对扼杀式收购的审查标准。');

SELECT 'discover_words_ok=' || (
    (SELECT count(*) FROM gse_discover_words('SELECT content FROM pg_gse_discover_test', 3, 1.5, 0.7, 6, 20, false)
     WHERE word IN ('市场监管总局', '平台经济', '算法共谋', '全网最低价', '扼杀式收购')
       AND NOT added) = 5
)::text;
DROP TABLE pg_gse_discover_test;

-- 20) Error-path unwind safety (regression for P0 panic="abort" crash!)
-- Every error!() call MUST unwind cleanly into PostgreSQL ereport(ERROR)
-- rather than aborting the backend with SIGABRT.
DO $$
DECLARE
    caught int := 0;
BEGIN
    BEGIN
        PERFORM * FROM gse_tokenize('测试', 'bad_mode');
    EXCEPTION WHEN OTHERS THEN
        IF SQLERRM LIKE '%unknown mode%' THEN
            caught := caught + 1;
        END IF;
    END;

    BEGIN
        PERFORM gse_set_mode('invalid_mode');
    EXCEPTION WHEN OTHERS THEN
        IF SQLERRM LIKE '%unknown mode%' THEN
            caught := caught + 1;
        END IF;
    END;

    BEGIN
        PERFORM gse_add_word('');
    EXCEPTION WHEN OTHERS THEN
        IF SQLERRM LIKE '%must not be empty%' THEN
            caught := caught + 1;
        END IF;
    END;

    BEGIN
        PERFORM gse_add_stop_word('');
    EXCEPTION WHEN OTHERS THEN
        IF SQLERRM LIKE '%must not be empty%' THEN
            caught := caught + 1;
        END IF;
    END;

    IF caught <> 4 THEN
        RAISE EXCEPTION 'error_unwind_regression_failed: expected 4 caught errors, got %', caught;
    END IF;
END $$;
SELECT 'error_unwind_ok=true';
RESET ALL;
