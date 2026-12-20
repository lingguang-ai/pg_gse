#!/bin/sh
# Shared live-database upgrade verification and extension-directory check harness.
#
# Modes:
#   sh sql/run_upgrade_test.sh --check-extdir <dir>
#       Assert that <dir> contains pg_gse--0.2.0--0.3.0.sql and does NOT contain
#       any leaked test-only pg_gse--0.2.0.sql baseline fixture.
#
#   EXTDIR=<dir> [PGHOST=/tmp] [PGPORT=55432] [PGDATABASE=postgres] \
#     [PSQL_BIN=psql] [EXPECT_SHMEM=t|f] sh sql/run_upgrade_test.sh
#       Temporarily stage the frozen 0.2.0 baseline fixture, run sql/test_upgrade.sql
#       with strict POSIX-safe sentinel checks, verify cross-backend real-time pool
#       sync on an upgraded 0.2.0 -> default_version database, and guarantee cleanup
#       of the temporary 0.2.0 fixture via trap.

set -eu

check_extdir() {
    dir="$1"
    test -f "${dir}/pg_gse--0.2.0--0.3.0.sql"
    test ! -f "${dir}/pg_gse--0.2.0.sql"
}

if [ "${1:-}" = "--check-extdir" ]; then
    if [ "$#" -ne 2 ]; then
        echo "usage: $0 --check-extdir <extension-dir>" >&2
        exit 2
    fi
    check_extdir "$2"
    exit 0
fi

: "${EXTDIR:?EXTDIR must be set to the PostgreSQL extension directory}"
PGHOST="${PGHOST:-/tmp}"
PGPORT="${PGPORT:-55432}"
PGDATABASE="${PGDATABASE:-postgres}"
PSQL_BIN="${PSQL_BIN:-psql}"
VERIFY_POOL="${VERIFY_POOL:-1}"
UPG_OUT="/tmp/pg_gse_upg_$$.out"

check_extdir "${EXTDIR}"

cleanup() {
    rm -f "${EXTDIR}/pg_gse--0.2.0.sql" "${UPG_OUT}"
}
trap cleanup EXIT

cp sql/fixtures/pg_gse_0.2.0.sql "${EXTDIR}/pg_gse--0.2.0.sql"

if ! "${PSQL_BIN}" -X -h "${PGHOST}" -p "${PGPORT}" -d "${PGDATABASE}" \
    -v ON_ERROR_STOP=1 -f sql/test_upgrade.sql > "${UPG_OUT}"; then
    cat "${UPG_OUT}"
    exit 1
fi
cat "${UPG_OUT}"

# POSIX `set -e` ignores non-zero exit codes on `!` pipelines, so branch explicitly.
if grep -q '=false$' "${UPG_OUT}"; then
    echo "ERROR: sql/test_upgrade.sql emitted a '=false' sentinel" >&2
    exit 1
fi
grep -qx 'catalog_parity_ok=true' "${UPG_OUT}"
grep -qx 'custom_schema_clean_drop_ok=true' "${UPG_OUT}"

# Verify cross-backend zero-reconnect real-time pool sync directly on an upgraded DB
# (after removing the temporary 0.2.0 fixture).
if [ "${VERIFY_POOL}" = "1" ]; then
    "${PSQL_BIN}" -X -h "${PGHOST}" -p "${PGPORT}" -d "${PGDATABASE}" -v ON_ERROR_STOP=1 \
        -c "DROP DATABASE IF EXISTS pg_gse_upg_pool_test;" \
        -c "CREATE DATABASE pg_gse_upg_pool_test;"
    "${PSQL_BIN}" -X -h "${PGHOST}" -p "${PGPORT}" -d pg_gse_upg_pool_test -v ON_ERROR_STOP=1 \
        -c "CREATE EXTENSION pg_gse VERSION '0.2.0';" \
        -c "ALTER EXTENSION pg_gse UPDATE;"
    rm -f "${EXTDIR}/pg_gse--0.2.0.sql"
    PSQL_BIN="${PSQL_BIN}" PGHOST="${PGHOST}" PGPORT="${PGPORT}" \
        PGDATABASE="pg_gse_upg_pool_test" EXPECT_SHMEM="${EXPECT_SHMEM:-}" \
        python3 sql/test_realtime_pool.py
    "${PSQL_BIN}" -X -h "${PGHOST}" -p "${PGPORT}" -d "${PGDATABASE}" -v ON_ERROR_STOP=1 \
        -c "DROP DATABASE pg_gse_upg_pool_test;"
else
    rm -f "${EXTDIR}/pg_gse--0.2.0.sql"
fi

check_extdir "${EXTDIR}"
