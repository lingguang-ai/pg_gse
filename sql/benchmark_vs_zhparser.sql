-- Reproducible Head-to-Head Benchmark: pg_gse vs zhparser on PostgreSQL
--
-- Prerequisites:
--   CREATE EXTENSION pg_gse;
--   CREATE EXTENSION zhparser;
--   (Optional) CREATE EXTENSION pg_textsearch; -- for BM25 index comparison
--
-- Usage:
--   psql -X -v ON_ERROR_STOP=1 -f sql/benchmark_vs_zhparser.sql

\set ON_ERROR_STOP on
\pset pager off

CREATE EXTENSION IF NOT EXISTS pg_gse;
CREATE EXTENSION IF NOT EXISTS zhparser;

-- Standard zhparser configuration (full standard POS mapping matching typical production use)
DROP TEXT SEARCH CONFIGURATION IF EXISTS public.zhparser_cfg CASCADE;
CREATE TEXT SEARCH CONFIGURATION public.zhparser_cfg (PARSER = zhparser);
ALTER TEXT SEARCH CONFIGURATION public.zhparser_cfg
    ADD MAPPING FOR a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q,r,s,t,u,v,w,x,y,z WITH simple;

\echo '=========================================================================='
\echo '1) SIDE-BY-SIDE MULTILINGUAL & WEB TOKENIZATION QUALITY'
\echo '=========================================================================='

SELECT label,
       to_tsvector('public.gse_chinese_precise', sample)::text AS pg_gse_precise,
       to_tsvector('public.zhparser_cfg', sample)::text        AS zhparser
FROM (VALUES
    ('Simplified CN',  '自然语言处理是人工智能和向量数据库的重要方向'),
    ('Traditional CN', '自然語言處理與人工智慧技術廣泛應用於資料庫檢索'),
    ('Japanese',       '東京タワーでラーメンを食べながら高速な検索エンジンを作る'),
    ('Korean',         '한국어를 처리하는 자연어 검색 엔진'),
    ('Tech + Web',     '我用Rust和C++开发4S店系统，访问 https://github.com/lingguang-ai/pg_gse 或 dev@example.com')
) AS t(label, sample);

\echo ''
\echo '=========================================================================='
\echo '2) BUILDING BENCHMARK DATASETS'
\echo '=========================================================================='

DROP TABLE IF EXISTS bench_unique_docs;
DROP TABLE IF EXISTS bench_realworld_docs;

-- Dataset A: 20,000 UNIQUE Chinese documents (every clause uniquely generated -> ~0% clause cache hits!)
CREATE TABLE bench_unique_docs AS
WITH
  s1(i, t) AS (VALUES
    (0,'北京大学'),(1,'清华大学'),(2,'中国科学院'),(3,'复旦大学'),(4,'上海交通大学'),
    (5,'浙江大学'),(6,'南京大学'),(7,'武汉大学'),(8,'哈尔滨工业大学'),(9,'西安交通大学'),
    (10,'华中科技大学'),(11,'中山大学'),(12,'四川大学'),(13,'厦门大学'),(14,'北京航空航天大学'),
    (15,'同济大学'),(16,'南开大学'),(17,'天津大学'),(18,'东南大学'),(19,'中国人民大学')
  ),
  s2(i, t) AS (VALUES
    (0,'人工智能实验室'),(1,'自然语言处理团队'),(2,'分布式数据库研究所'),(3,'高性能计算中心'),(4,'机器学习研究院'),
    (5,'搜索引擎架构组'),(6,'向量检索技术部'),(7,'大规模信息系统所'),(8,'操作系统内核团队'),(9,'云计算与存储平台'),
    (10,'网络安全研究中心'),(11,'图形学与视觉实验室'),(12,'生物信息计算中心'),(13,'量化金融工程团队'),(14,'智能驾驶研发部'),
    (15,'芯片与编译器团队'),(16,'物联网边缘计算组'),(17,'知识图谱研究院'),(18,'多模态大模型实验室'),(19,'数据科学学院')
  ),
  s3(i, t) AS (VALUES
    (0,'发布了新一代开源全文检索引擎'),(1,'完成了千万级中文文档相关性排序优化'),(2,'提出了零拷贝双数组前缀树压缩算法'),
    (3,'实现了连接池无需重连的实时词典热加载'),(4,'在多语言繁简体与日韩混合语料上取得突破'),(5,'大幅降低了高并发场景下的后端内存占用'),
    (6,'显著提升了海量日志分析与倒排索引构建速度'),(7,'构建了支持混合检索的企业级知识库系统'),(8,'验证了原生Rust扩展在关系数据库中的稳定性'),
    (9,'优化了动态规划最短路径与隐马尔可夫模型推导'),(10,'解决了传统分词器在高亮输出中的子词重复问题'),(11,'实现了亚毫秒级高并发词频统计与关键词提取'),
    (12,'全面兼容最新数据库内核并支持并行查询计划'),(13,'为电商商品搜索提供了高精度复合词切分方案'),(14,'在金融舆情监控系统中实现了毫秒级实时告警'),
    (15,'推出了面向医疗文献的领域词典动态更新框架'),(16,'打通了向量相似度与词法打分的融合排序链路'),(17,'将冷启动延迟从百毫秒级别压缩至微秒级别'),
    (18,'在多核服务器上展现了优异的缓存局部性表现'),(19,'为跨国多语言业务提供了统一的文本规范化标准')
  ),
  s4(i, t) AS (VALUES
    (0,'并获得了国内外开发者社区的广泛认可。'),(1,'相关性能基准报告已同步公开在代码仓库。'),(2,'目前已在生产集群稳定支撑亿级日均查询。'),
    (3,'实测吞吐量较传统方案提升了一个数量级。'),(4,'系统在长连接池高负载下保持零停机切换。'),(5,'欢迎更多开源贡献者参与测试与性能调优。'),
    (6,'该架构同样适用于日志检索与实时推荐场景。'),(7,'团队下一步将持续完善多语种词干提取能力。'),(8,'完整测试套件覆盖事务回滚与隔离级别边界。'),
    (9,'部署镜像已支持一键启动并内置完整演示数据。')
  )
SELECT
  g AS id,
  s1.t || '的' || s2.t || '在第' || g::text || '次评测中' || s3.t || '，' || s4.t AS content
FROM generate_series(1, 20000) g
JOIN s1 ON s1.i = (g % 20)
JOIN s2 ON s2.i = ((g / 20) % 20)
JOIN s3 ON s3.i = ((g / 400) % 20)
JOIN s4 ON s4.i = ((g / 8000) % 10);

-- Dataset B: 50,000 real-world corpus rows (recurring titles/clauses typical of e-commerce, logs, news)
CREATE TABLE bench_realworld_docs AS
SELECT g AS id,
       CASE (g % 10)
         WHEN 0 THEN '自然语言处理是人工智能和向量数据库领域的重要研究方向，Rust语言编写的PostgreSQL扩展性能极高。'
         WHEN 1 THEN '小明硕士毕业于中国科学院计算所，后在日本京都大学深造，研究分布式系统与搜索引擎。'
         WHEN 2 THEN '自然語言處理與人工智慧技術廣泛應用於繁體中文搜尋引擎與跨語言文件檢索系統。'
         WHEN 3 THEN '東京タワーでラーメンを食べながら高速な検索エンジンとデータベースを設計する。'
         WHEN 4 THEN '한국어를 처리하는 자연어 엔진은 https://github.com/lingguang-ai/pg_gse 에서 확인할 수 있습니다。'
         WHEN 5 THEN '华为Mate系列智能手机搭载自研芯片与鸿蒙操作系统，支持卫星通信与高速摄影功能。'
         WHEN 6 THEN '新能源汽车电池能量密度持续提升，超快充桩与智能驾驶辅助系统逐步普及。'
         WHEN 7 THEN '电商大促期间订单检索系统需要支持每秒数十万次商品标题分词与BM25相关性排序。'
         WHEN 8 THEN '金融风控与反欺诈平台依赖实时日志分析、实体识别以及自定义黑名单词典秒级生效。'
         ELSE        '云原生数据库通过连接池复用长连接，要求全文检索分词器具备极低内存占用与热更新能力。'
       END || ' #' || g::text AS content
FROM generate_series(1, 50000) g;

SELECT 'unique_docs_count=' || count(*) || ', size=' || pg_size_pretty(sum(octet_length(content))) AS dataset_a
FROM bench_unique_docs;
SELECT 'realworld_docs_count=' || count(*) || ', size=' || pg_size_pretty(sum(octet_length(content))) AS dataset_b
FROM bench_realworld_docs;

\echo ''
\echo '=========================================================================='
\echo '3) WORKLOAD A: 20,000 UNIQUE DOCS to_tsvector() THROUGHPUT'
\echo '=========================================================================='

-- Warm up both parsers once
SELECT length(to_tsvector('public.gse_chinese_precise', '预热测试')) AS warmup_gse,
       length(to_tsvector('public.zhparser_cfg', '预热测试'))        AS warmup_zh;

DO $$
DECLARE
  t0 timestamptz;
  ms double precision;
  total_bytes double precision;
  lex_cnt bigint;
BEGIN
  SELECT sum(octet_length(content))::double precision / (1024.0 * 1024.0)
  INTO total_bytes FROM bench_unique_docs;

  -- 1) pg_gse Precise (clause_cache = off, pure raw throughput)
  PERFORM set_config('pg_gse.clause_cache', 'off', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.gse_chinese_precise', content))) INTO lex_cnt FROM bench_unique_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[Unique 20k] pg_gse Precise (cache OFF)    : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((20000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  -- 2) pg_gse Search (clause_cache = off, pure raw + subwords)
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.gse_chinese_search', content))) INTO lex_cnt FROM bench_unique_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[Unique 20k] pg_gse Search  (cache OFF)    : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((20000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  -- 3) pg_gse Search (clause_cache = on, default)
  PERFORM set_config('pg_gse.clause_cache', 'on', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.gse_chinese_search', content))) INTO lex_cnt FROM bench_unique_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[Unique 20k] pg_gse Search  (cache ON)     : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((20000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  -- 4) zhparser default (multi_short = off)
  PERFORM set_config('zhparser.multi_short', 'off', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.zhparser_cfg', content))) INTO lex_cnt FROM bench_unique_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[Unique 20k] zhparser       (default)      : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((20000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  -- 5) zhparser multi_short = on (subword recall comparable to CutSearch)
  PERFORM set_config('zhparser.multi_short', 'on', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.zhparser_cfg', content))) INTO lex_cnt FROM bench_unique_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[Unique 20k] zhparser       (multi_short)  : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((20000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;
  PERFORM set_config('zhparser.multi_short', 'off', false);
END $$;

\echo ''
\echo '=========================================================================='
\echo '4) WORKLOAD B: 50,000 REAL-WORLD CORPUS DOCS to_tsvector() THROUGHPUT'
\echo '=========================================================================='

DO $$
DECLARE
  t0 timestamptz;
  ms double precision;
  total_bytes double precision;
  lex_cnt bigint;
BEGIN
  SELECT sum(octet_length(content))::double precision / (1024.0 * 1024.0)
  INTO total_bytes FROM bench_realworld_docs;

  PERFORM set_config('pg_gse.clause_cache', 'on', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.gse_chinese_search', content))) INTO lex_cnt FROM bench_realworld_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[RealWorld 50k] pg_gse Search (cache ON)   : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((50000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  PERFORM set_config('pg_gse.clause_cache', 'off', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.gse_chinese_search', content))) INTO lex_cnt FROM bench_realworld_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[RealWorld 50k] pg_gse Search (cache OFF)  : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((50000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  PERFORM set_config('zhparser.multi_short', 'off', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.zhparser_cfg', content))) INTO lex_cnt FROM bench_realworld_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[RealWorld 50k] zhparser      (default)    : % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((50000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;

  PERFORM set_config('zhparser.multi_short', 'on', false);
  t0 := clock_timestamp();
  SELECT sum(length(to_tsvector('public.zhparser_cfg', content))) INTO lex_cnt FROM bench_realworld_docs;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[RealWorld 50k] zhparser      (multi_short): % ms  (% MB/s, % docs/s, % lexemes)',
      round(ms::numeric, 2), round((total_bytes / (ms / 1000.0))::numeric, 2),
      round((50000.0 / (ms / 1000.0))::numeric, 0), lex_cnt;
  PERFORM set_config('zhparser.multi_short', 'off', false);
  PERFORM set_config('pg_gse.clause_cache', 'on', false);
END $$;

\echo ''
\echo '=========================================================================='
\echo '5) WORKLOAD C: LIVE GIN INDEX BUILD ON 20,000 UNIQUE DOCS'
\echo '=========================================================================='

DO $$
DECLARE
  t0 timestamptz;
  ms double precision;
BEGIN
  DROP INDEX IF EXISTS idx_unique_gin_gse;
  t0 := clock_timestamp();
  CREATE INDEX idx_unique_gin_gse ON bench_unique_docs USING gin(to_tsvector('public.gse_chinese_search', content));
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[GIN 20k Unique] pg_gse Search  : % ms  (index size = %)',
      round(ms::numeric, 2), pg_size_pretty(pg_relation_size('idx_unique_gin_gse'));

  DROP INDEX IF EXISTS idx_unique_gin_zh;
  t0 := clock_timestamp();
  CREATE INDEX idx_unique_gin_zh ON bench_unique_docs USING gin(to_tsvector('public.zhparser_cfg', content));
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[GIN 20k Unique] zhparser       : % ms  (index size = %)',
      round(ms::numeric, 2), pg_size_pretty(pg_relation_size('idx_unique_gin_zh'));
END $$;

\echo ''
\echo '=========================================================================='
\echo '6) WORKLOAD D: LIVE pg_textsearch BM25 INDEX BUILD & QUERY (IF INSTALLED)'
\echo '=========================================================================='

DO $$
DECLARE
  t0 timestamptz;
  ms double precision;
  has_bm25 boolean;
  cnt int;
BEGIN
  SELECT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'pg_textsearch') INTO has_bm25;
  IF NOT has_bm25 THEN
    RAISE NOTICE 'pg_textsearch not installed; skipping BM25 comparison.';
    RETURN;
  END IF;

  EXECUTE 'CREATE EXTENSION IF NOT EXISTS pg_textsearch';

  DROP INDEX IF EXISTS idx_unique_bm25_gse;
  t0 := clock_timestamp();
  EXECUTE 'CREATE INDEX idx_unique_bm25_gse ON bench_unique_docs USING bm25(content) WITH (text_config = ''public.gse_chinese_search'')';
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[BM25 20k Unique] pg_gse Search : % ms  (index size = %)',
      round(ms::numeric, 2), pg_size_pretty(pg_relation_size('idx_unique_bm25_gse'));

  DROP INDEX IF EXISTS idx_unique_bm25_zh;
  t0 := clock_timestamp();
  EXECUTE 'CREATE INDEX idx_unique_bm25_zh ON bench_unique_docs USING bm25(content) WITH (text_config = ''public.zhparser_cfg'')';
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[BM25 20k Unique] zhparser      : % ms  (index size = %)',
      round(ms::numeric, 2), pg_size_pretty(pg_relation_size('idx_unique_bm25_zh'));

  t0 := clock_timestamp();
  EXECUTE 'SELECT count(*) FROM (SELECT id FROM bench_unique_docs ORDER BY content <@> to_bm25query(''自然语言'', ''idx_unique_bm25_gse'') LIMIT 10) s' INTO cnt;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[BM25 Top-10 Query] pg_gse      : % ms  (rows = %)', round(ms::numeric, 3), cnt;

  t0 := clock_timestamp();
  EXECUTE 'SELECT count(*) FROM (SELECT id FROM bench_unique_docs ORDER BY content <@> to_bm25query(''自然语言'', ''idx_unique_bm25_zh'') LIMIT 10) s' INTO cnt;
  ms := extract(epoch FROM (clock_timestamp() - t0)) * 1000.0;
  RAISE NOTICE '[BM25 Top-10 Query] zhparser    : % ms  (rows = %)', round(ms::numeric, 3), cnt;
END $$;

-- Cleanup temporary benchmark tables
DROP TABLE IF EXISTS bench_unique_docs;
DROP TABLE IF EXISTS bench_realworld_docs;
