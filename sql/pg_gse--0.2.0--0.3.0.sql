-- Upgrade script for pg_gse: 0.2.0 -> 0.3.0
-- Purely additive: introduces Smart/CRF mode (`gse_start_smart`, `gse_cut_smart`,
-- `gse_smart` parser, `gse_chinese_smart` configuration) and unsupervised
-- corpus new-word discovery (`gse_discover_words`). No existing function
-- signatures, tables, or triggers are modified.

CREATE OR REPLACE FUNCTION "gse_start_smart"(
    "buf" internal,
    "len" INT
) RETURNS internal
IMMUTABLE PARALLEL SAFE
LANGUAGE c
AS 'MODULE_PATHNAME', 'gse_start_smart_wrapper';

CREATE OR REPLACE FUNCTION "gse_cut_smart"(
    "text" TEXT
) RETURNS TEXT[]
STRICT STABLE
LANGUAGE c
AS 'MODULE_PATHNAME', 'gse_cut_smart_wrapper';

CREATE OR REPLACE FUNCTION "gse_discover_words"(
    "query_sql" TEXT,
    "min_freq" INT DEFAULT 3,
    "min_pmi" double precision DEFAULT 2.0,
    "min_entropy" double precision DEFAULT 0.8,
    "max_word_len" INT DEFAULT 6,
    "top_k" INT DEFAULT 100,
    "auto_add" bool DEFAULT false
) RETURNS TABLE (
    "word" TEXT,
    "freq" bigint,
    "pmi" double precision,
    "left_entropy" double precision,
    "right_entropy" double precision,
    "score" double precision,
    "added" bool
)
STRICT
LANGUAGE c
AS 'MODULE_PATHNAME', 'gse_discover_words_wrapper';

CREATE TEXT SEARCH PARSER gse_smart (
    START    = gse_start_smart,
    GETTOKEN = gse_gettoken,
    END      = gse_end,
    LEXTYPES = gse_lextypes,
    HEADLINE = gse_headline
);

CREATE TEXT SEARCH CONFIGURATION gse_chinese_smart (PARSER = gse_smart);
ALTER TEXT SEARCH CONFIGURATION gse_chinese_smart
    ADD MAPPING FOR word, subword, asciiword, numword WITH simple;

COMMENT ON TEXT SEARCH CONFIGURATION gse_chinese_smart IS
    'Fixed Smart/CRF mode (Linear Structured Perceptron + quoted-term extraction) for ambiguity & OOV precision';
