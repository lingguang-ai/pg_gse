-- End-to-end live PostgreSQL extension upgrade verification for pg_gse (0.2.0 -> default_version).
--
-- Precondition:
--   The test runner (sql/run_upgrade_test.sh) temporarily stages
--   `sql/fixtures/pg_gse_0.2.0.sql` as `pg_gse--0.2.0.sql` in PostgreSQL's
--   extension directory for this test run, and removes it afterward before
--   packaging runtime images or release tarballs.
--
-- Usage:
--   psql -X -v ON_ERROR_STOP=1 -f sql/test_upgrade.sql
--
-- Expected outputs are sentinel lines (`*=true`); runner fails on any `=false$`.

\set ON_ERROR_STOP on
\pset tuples_only on
\pset format unaligned

-- Reusable deterministic catalog snapshot query for all pg_gse extension-owned
-- objects (shared ext_deps CTE; run identically on fresh and upgraded DBs).
\set catalog_snapshot_sql 'WITH ext_deps AS (SELECT d.classid, d.objid FROM pg_depend d JOIN pg_extension e ON e.oid = d.refobjid WHERE e.extname = ''pg_gse'' AND d.refclassid = ''pg_extension''::regclass AND d.deptype = ''e'') SELECT jsonb_build_object(''depend_counts'', COALESCE((SELECT jsonb_object_agg(cls, cnt ORDER BY cls) FROM (SELECT classid::regclass::text AS cls, count(*) AS cnt FROM ext_deps GROUP BY 1) s), ''{}''::jsonb), ''functions'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''name'', p.proname, ''identity_args'', pg_get_function_identity_arguments(p.oid), ''args'', pg_get_function_arguments(p.oid), ''result'', pg_get_function_result(p.oid), ''volatile'', p.provolatile::text, ''strict'', p.proisstrict, ''parallel'', p.proparallel::text, ''src'', p.prosrc, ''bin'', p.probin, ''comment'', obj_description(p.oid, ''pg_proc'')) ORDER BY p.proname, pg_get_function_identity_arguments(p.oid)) FROM ext_deps d JOIN pg_proc p ON p.oid = d.objid WHERE d.classid = ''pg_proc''::regclass), ''[]''::jsonb), ''parsers'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''name'', tp.prsname, ''start'', tp.prsstart::regproc::text, ''gettoken'', tp.prstoken::regproc::text, ''end'', tp.prsend::regproc::text, ''lextypes'', tp.prslextype::regproc::text, ''headline'', tp.prsheadline::regproc::text, ''comment'', obj_description(tp.oid, ''pg_ts_parser'')) ORDER BY tp.prsname) FROM ext_deps d JOIN pg_ts_parser tp ON tp.oid = d.objid WHERE d.classid = ''pg_ts_parser''::regclass), ''[]''::jsonb), ''configs'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''name'', tc.cfgname, ''parser'', tp.prsname, ''comment'', obj_description(tc.oid, ''pg_ts_config''), ''mappings'', COALESCE((SELECT jsonb_agg(m.maptokentype::text || '':'' || m.mapseqno::text || '':'' || td.dictname ORDER BY m.maptokentype, m.mapseqno) FROM pg_ts_config_map m JOIN pg_ts_dict td ON td.oid = m.mapdict WHERE m.mapcfg = tc.oid), ''[]''::jsonb)) ORDER BY tc.cfgname) FROM ext_deps d JOIN pg_ts_config tc ON tc.oid = d.objid JOIN pg_ts_parser tp ON tp.oid = tc.cfgparser WHERE d.classid = ''pg_ts_config''::regclass), ''[]''::jsonb), ''tables'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''name'', c.relname, ''columns'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''name'', a.attname, ''type'', format_type(a.atttypid, a.atttypmod), ''notnull'', a.attnotnull, ''default'', pg_get_expr(ad.adbin, ad.adrelid)) ORDER BY a.attnum) FROM pg_attribute a LEFT JOIN pg_attrdef ad ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum WHERE a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped), ''[]''::jsonb), ''constraints'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''name'', con.conname, ''def'', pg_get_constraintdef(con.oid)) ORDER BY con.conname) FROM pg_constraint con WHERE con.conrelid = c.oid), ''[]''::jsonb)) ORDER BY c.relname) FROM ext_deps d JOIN pg_class c ON c.oid = d.objid WHERE d.classid = ''pg_class''::regclass AND c.relkind = ''r''), ''[]''::jsonb), ''triggers'', COALESCE((SELECT jsonb_agg(jsonb_build_object(''table'', c.relname, ''name'', t.tgname, ''def'', pg_get_triggerdef(t.oid)) ORDER BY c.relname, t.tgname) FROM ext_deps d JOIN pg_class c ON c.oid = d.objid JOIN pg_trigger t ON t.tgrelid = c.oid AND NOT t.tgisinternal WHERE d.classid = ''pg_class''::regclass AND c.relkind = ''r''), ''[]''::jsonb))::text'

-- Reusable predicate verifying custom words, built-in suppressions, stop words,
-- and pre-existing GIN index queries (asserted both before and after upgrade).
\set user_state_ok_expr '''星际量子跃迁'' = ANY(gse_cut(''新一代星际量子跃迁引擎上线'')) AND (SELECT NOT found AND source = ''deleted'' FROM gse_find(''自然语言'')) AND gse_is_stop(''内部暗语'') AND NOT gse_is_stop(''的'') AND (SELECT count(*) FROM upgrade_docs WHERE to_tsvector(''gse_chinese'', content) @@ to_tsquery(''gse_chinese'', ''星际量子跃迁'')) = 1'

-- 1) Version-continuity guard & pre-flight update-path discovery
SELECT 'upgrade_path_020_to_030_exists=' || (
    EXISTS (
        SELECT 1
        FROM pg_extension_update_paths('pg_gse')
        WHERE source = '0.2.0'
          AND target = '0.3.0'
          AND path IS NOT NULL
    )
)::text;

SELECT 'upgrade_path_to_default_exists=' || (
    EXISTS (
        SELECT 1
        FROM pg_extension_update_paths('pg_gse') p
        JOIN pg_available_extensions e ON e.name = 'pg_gse'
        WHERE p.target = e.default_version
          AND p.source <> p.target
          AND p.path IS NOT NULL
    )
)::text;

SELECT default_version AS expected_default_version
FROM pg_available_extensions
WHERE name = 'pg_gse'
\gset

-- Prepare isolated test databases
DROP DATABASE IF EXISTS pg_gse_fresh_test;
DROP DATABASE IF EXISTS pg_gse_upgrade_test;
DROP DATABASE IF EXISTS pg_gse_schema_test;
CREATE DATABASE pg_gse_fresh_test;
CREATE DATABASE pg_gse_upgrade_test;
CREATE DATABASE pg_gse_schema_test;

-- 2) Fresh install baseline (default_version)
\connect pg_gse_fresh_test
CREATE EXTENSION pg_gse;
SELECT (:catalog_snapshot_sql) AS fresh_catalog \gset

-- 3) In-place upgrade from 0.2.0 -> default_version with pre-existing data & index
\connect pg_gse_upgrade_test
CREATE EXTENSION pg_gse VERSION '0.2.0';

SELECT 'pre_upgrade_version_020=' || (
    (SELECT extversion FROM pg_extension WHERE extname = 'pg_gse') = '0.2.0'
    AND NOT EXISTS (SELECT 1 FROM pg_proc WHERE proname = 'gse_cut_smart')
    AND NOT EXISTS (SELECT 1 FROM pg_ts_config WHERE cfgname = 'gse_chinese_smart')
)::text;

-- Seed pre-upgrade custom dictionary words, built-in suppression, stop words, and GIN index
SELECT gse_add_word('星际量子跃迁', 8000, 'nz') AS ignored_1 \gset
SELECT gse_delete_word('自然语言') AS ignored_2 \gset
SELECT gse_add_stop_word('内部暗语') AS ignored_3 \gset
SELECT gse_remove_stop_word('的') AS ignored_4 \gset

CREATE TABLE upgrade_docs (id int PRIMARY KEY, content text NOT NULL);
INSERT INTO upgrade_docs (id, content) VALUES
    (1, '新一代星际量子跃迁引擎上线'),
    (2, '向量检索与中文分词引擎');
CREATE INDEX upgrade_docs_gin ON upgrade_docs USING gin (to_tsvector('gse_chinese', content));

SELECT 'pre_upgrade_state_ok=' || (:user_state_ok_expr)::text;

-- Perform the in-place upgrade via default target (`ALTER EXTENSION pg_gse UPDATE`)
ALTER EXTENSION pg_gse UPDATE;

SELECT 'post_upgrade_version_matches_default=' || (
    (SELECT extversion FROM pg_extension WHERE extname = 'pg_gse') = :'expected_default_version'
)::text;

-- Catalog parity: upgraded DB must match a fresh default_version install identically
SELECT (:catalog_snapshot_sql) AS upgraded_catalog \gset
SELECT set_config('pg_gse_test.fresh_catalog', :'fresh_catalog', false) AS ignored_fc \gset
SELECT set_config('pg_gse_test.upgraded_catalog', :'upgraded_catalog', false) AS ignored_uc \gset

DO $$
DECLARE
    fresh_j    jsonb := current_setting('pg_gse_test.fresh_catalog')::jsonb;
    upgraded_j jsonb := current_setting('pg_gse_test.upgraded_catalog')::jsonb;
    k          text;
BEGIN
    IF fresh_j IS DISTINCT FROM upgraded_j THEN
        FOR k IN SELECT jsonb_object_keys(fresh_j) LOOP
            IF fresh_j -> k IS DISTINCT FROM upgraded_j -> k THEN
                RAISE NOTICE 'Catalog mismatch in section %:\n  fresh   = %\n  upgraded= %',
                    k, fresh_j -> k, upgraded_j -> k;
            END IF;
        END LOOP;
        RAISE EXCEPTION 'catalog_parity_failed: upgraded catalog differs from fresh install';
    END IF;
END $$;

SELECT 'catalog_parity_ok=' || (:'fresh_catalog'::jsonb = :'upgraded_catalog'::jsonb)::text;

-- Verify pre-upgrade user data, built-in suppressions, stop words, and GIN index survived intact
BEGIN;
SET LOCAL enable_seqscan = off;
SELECT 'post_upgrade_data_and_index_preserved=' || (:user_state_ok_expr)::text;
COMMIT;

-- Verify both real-time invalidation triggers (custom_word AND stop_word) work post-upgrade
INSERT INTO pg_gse_custom_word (word, tf, pos) VALUES ('超导聚变堆', 8000, 'nz');
INSERT INTO pg_gse_stop_word (word) VALUES ('升级停用词');
SELECT 'post_upgrade_trigger_sync_ok=' || (
    '超导聚变堆' = ANY(gse_cut('新一代超导聚变堆点火成功'))
    AND gse_is_stop('升级停用词')
)::text;

-- Verify gse_discover_words works with default parameters (1-arg call) post-upgrade
CREATE TABLE upgrade_discover_corpus (content text);
INSERT INTO upgrade_discover_corpus (content) VALUES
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
SELECT 'post_upgrade_discover_defaults_ok=' || (
    EXISTS (
        SELECT 1
        FROM gse_discover_words('SELECT content FROM upgrade_discover_corpus')
        WHERE word = '扼杀式收购' AND NOT added
    )
)::text;
DROP TABLE upgrade_discover_corpus;

-- Clean test mutations so the full functional test suite runs with clean base dict state
DROP TABLE upgrade_docs;
TRUNCATE pg_gse_custom_word, pg_gse_stop_word;

-- Run the entire existing 0.3.0 functional suite against the upgraded database
\ir test_gse_full.sql

-- 4) Non-public schema upgrade (`UPDATE TO '0.3.0'`) and clean DROP EXTENSION
\connect pg_gse_schema_test
CREATE SCHEMA custom_gse;
CREATE EXTENSION pg_gse VERSION '0.2.0' SCHEMA custom_gse;
ALTER EXTENSION pg_gse UPDATE TO '0.3.0';

SELECT 'custom_schema_upgrade_ok=' || (
    (SELECT extversion = '0.3.0' AND extnamespace = 'custom_gse'::regnamespace
     FROM pg_extension WHERE extname = 'pg_gse')
    AND (SELECT count(*) FROM pg_proc
         WHERE pronamespace = 'custom_gse'::regnamespace
           AND proname IN ('gse_start_smart', 'gse_cut_smart', 'gse_discover_words')) = 3
    AND (SELECT count(*) FROM pg_proc
         WHERE pronamespace = 'public'::regnamespace
           AND proname IN ('gse_start_smart', 'gse_cut_smart', 'gse_discover_words')) = 0
    AND EXISTS (SELECT 1 FROM pg_ts_parser
                WHERE prsnamespace = 'custom_gse'::regnamespace AND prsname = 'gse_smart')
    AND EXISTS (SELECT 1 FROM pg_ts_config
                WHERE cfgnamespace = 'custom_gse'::regnamespace AND cfgname = 'gse_chinese_smart')
    AND custom_gse.gse_cut_smart('南京市长江大桥') = ARRAY['南京市', '长江大桥']
    AND (to_tsvector('custom_gse.gse_chinese_smart', '点名“全网最低价”与扼杀式收购')
         @@ to_tsquery('custom_gse.gse_chinese_smart', '全网最低价 & 扼杀式收购'))
)::text;

-- Verify gse_discover_words named `auto_add => true` works cleanly in non-public schema
CREATE TABLE custom_schema_corpus (content text);
INSERT INTO custom_schema_corpus (content) VALUES
    ('发布会点名三类新型垄断风险：算法共谋、全网最低价、扼杀式收购。'),
    ('针对大型科技企业的扼杀式收购，多国反垄断机构已建立联合审查机制。'),
    ('近年来，关于扼杀式收购的法律界定和执法案例持续增加。'),
    ('风险投资界高度关注反垄断执法对扼杀式收购的审查标准。'),
    ('专家指出监管部门正密切评估平台企业实施扼杀式收购的影响。'),
    ('行业白皮书系统梳理了数字经济领域扼杀式收购的典型特征。');
SELECT 'custom_schema_discover_return_ok=' || (
    EXISTS (
        SELECT 1
        FROM custom_gse.gse_discover_words(
            'SELECT content FROM custom_schema_corpus',
            min_pmi => 1.5,
            min_entropy => 0.7,
            auto_add => true
        )
        WHERE word = '扼杀式收购' AND added
    )
)::text;
SELECT 'custom_schema_discover_persisted_ok=' || (
    EXISTS (
        SELECT 1 FROM custom_gse.pg_gse_custom_word WHERE word = '扼杀式收购'
    )
    AND '扼杀式收购' = ANY(custom_gse.gse_cut('反垄断机构重点审查扼杀式收购行为'))
)::text;
DROP TABLE custom_schema_corpus;

-- DROP EXTENSION must leave zero orphaned objects in custom_gse
DROP EXTENSION pg_gse;
SELECT 'custom_schema_clean_drop_ok=' || (
    (SELECT count(*) FROM pg_proc WHERE pronamespace = 'custom_gse'::regnamespace) = 0
    AND (SELECT count(*) FROM pg_ts_parser WHERE prsnamespace = 'custom_gse'::regnamespace) = 0
    AND (SELECT count(*) FROM pg_ts_config WHERE cfgnamespace = 'custom_gse'::regnamespace) = 0
    AND (SELECT count(*) FROM pg_class WHERE relnamespace = 'custom_gse'::regnamespace) = 0
)::text;

-- 5) Tear down isolated test databases
\connect postgres
DROP DATABASE pg_gse_fresh_test;
DROP DATABASE pg_gse_upgrade_test;
DROP DATABASE pg_gse_schema_test;
