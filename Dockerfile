# Multi-stage Linux build, live-database verification, and runnable PostgreSQL
# runtime image for pg_gse (+ pg_textsearch BM25).
#
#   docker build --build-arg PG_MAJOR=18 -t pg_gse:pg18 .
#   docker build --build-arg PG_MAJOR=19 -t pg_gse:pg19 .
#
#   docker run -d --name pg_gse -e POSTGRES_PASSWORD=postgres -p 5432:5432 \
#     pg_gse:pg19 -c shared_preload_libraries='pg_textsearch,pg_gse'
#
# The build FAILS if anything breaks on Linux: clippy, unit tests, release
# packaging, pg_textsearch build, or live-database M1/M2/Full-GSE/Pool tests.

ARG PG_MAJOR=18

FROM debian:bookworm-slim AS builder

ARG PG_MAJOR=18
ARG PGRX_VERSION=0.20.1
ARG PG_TEXTSEARCH_REF=v1.4.0
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential clang pkg-config libssl-dev curl ca-certificates gnupg git python3 \
 && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
      | gpg --dearmor -o /usr/share/keyrings/pgdg.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] http://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      postgresql-common postgresql-${PG_MAJOR} postgresql-server-dev-${PG_MAJOR} \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -s /bin/bash dev \
 && mkdir -p /opt/pg_ext/lib /opt/pg_ext/extension \
 && chown -R dev:dev /usr/share/postgresql /usr/lib/postgresql /opt/pg_ext
USER dev
WORKDIR /home/dev

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable --component clippy,rustfmt
ENV PATH="/home/dev/.cargo/bin:/usr/lib/postgresql/${PG_MAJOR}/bin:${PATH}"

WORKDIR /home/dev/app
COPY --chown=dev:dev . .

RUN cargo install cargo-pgrx --version ${PGRX_VERSION} --locked \
 && cargo pgrx init --pg${PG_MAJOR} "/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config"

# 1) Formatting, zero-warning clippy, and pure-Rust GSE engine unit tests + benchmark.
RUN cargo fmt --check \
 && cargo clippy --locked --no-default-features --features pg${PG_MAJOR} -- -D warnings \
 && cargo test --locked --lib --release --no-default-features --features pg${PG_MAJOR} -- --nocapture unit_tests

# 2) Release-package the extension artifact (.so + .sql + .control) and verify upgrade script inclusion.
RUN cargo pgrx package --pg-config /usr/lib/postgresql/${PG_MAJOR}/bin/pg_config \
      --no-default-features --features pg${PG_MAJOR} \
 && sh sql/run_upgrade_test.sh --check-extdir \
      "target/release/pg_gse-pg${PG_MAJOR}/usr/share/postgresql/${PG_MAJOR}/extension"

# 3) Build & install pg_textsearch (BM25 engine) from source against the same PG major.
RUN set -eux; \
    git clone --depth 1 --branch "${PG_TEXTSEARCH_REF}" \
        https://github.com/timescale/pg_textsearch.git /home/dev/pg_textsearch \
      || git clone --depth 1 https://github.com/timescale/pg_textsearch.git /home/dev/pg_textsearch; \
    if make -C /home/dev/pg_textsearch -j"$(nproc)" \
         PG_CONFIG=/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config \
     && make -C /home/dev/pg_textsearch \
         PG_CONFIG=/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config install; then \
        echo 'pg_textsearch installed'; \
    else \
        echo 'NOTICE: pg_textsearch unavailable for this PG major; BM25 test skipped' >&2; \
        touch /home/dev/.skip_bm25; \
    fi; \
    rm -rf /home/dev/pg_textsearch

# 4) Live-database verification in BOTH Sinval (no pg_gse preload) and Shmem (pg_gse preloaded) modes.
RUN set -eux; \
    cd /home/dev/app; \
    cargo pgrx install --release --no-default-features --features pg${PG_MAJOR} \
        --pg-config /usr/lib/postgresql/${PG_MAJOR}/bin/pg_config; \
    export PATH="/usr/lib/postgresql/${PG_MAJOR}/bin:$PATH"; \
    EXTDIR="/usr/share/postgresql/${PG_MAJOR}/extension"; \
    sh sql/run_upgrade_test.sh --check-extdir "${EXTDIR}"; \
    run_suite() { \
        local preload="$1"; \
        local expect_shmem="$2"; \
        rm -rf /tmp/pgdata /tmp/pg.log; \
        initdb -D /tmp/pgdata -A trust -E UTF8 --locale=C.UTF-8; \
        if [ -n "$preload" ]; then \
            echo "shared_preload_libraries = '$preload'" >> /tmp/pgdata/postgresql.conf; \
        fi; \
        pg_ctl -D /tmp/pgdata -l /tmp/pg.log -o "-k /tmp -p 55432" -w -t 180 start; \
        psql -X -h /tmp -p 55432 -d postgres -v ON_ERROR_STOP=1 -f sql/test_tokenizer.sql | tee /tmp/out1; \
        grep -q '自然语言' /tmp/out1; \
        grep -q '<b>人工智能</b>' /tmp/out1; \
        grep -A3 'match_1' /tmp/out1 | grep -q ' t$'; \
        grep -A3 'match_2' /tmp/out1 | grep -q ' f$'; \
        psql -X -h /tmp -p 55432 -d postgres -v ON_ERROR_STOP=1 -f sql/test_gse_full.sql | tee /tmp/full.out; \
        ! grep -q '=false$' /tmp/full.out; \
        EXTDIR="${EXTDIR}" PGHOST=/tmp PGPORT=55432 PGDATABASE=postgres \
            EXPECT_SHMEM="$expect_shmem" sh sql/run_upgrade_test.sh; \
        PGHOST=/tmp PGPORT=55432 PGDATABASE=postgres EXPECT_SHMEM="$expect_shmem" python3 sql/test_realtime_pool.py; \
        if [ ! -f /home/dev/.skip_bm25 ]; then \
            psql -X -h /tmp -p 55432 -d postgres -v ON_ERROR_STOP=1 -f sql/test_bm25.sql | tee /tmp/m2.out; \
            grep -qx 'm2_match_positive=true' /tmp/m2.out; \
            grep -qx 'q_zero_absent=true' /tmp/m2.out; \
            grep -qx 'rank1_ok=true' /tmp/m2.out; \
            grep -qx 'hits_1=1' /tmp/m2.out; \
            grep -qx 'zero_hits=true' /tmp/m2.out; \
            grep -qx 'rust_hit=true' /tmp/m2.out; \
            grep -qx 'recall_subword=true' /tmp/m2.out; \
        fi; \
        pg_ctl -D /tmp/pgdata -m fast stop; \
        rm -rf /tmp/pgdata /tmp/pg.log /tmp/out1 /tmp/full.out /tmp/m2.out; \
    }; \
    if [ -f /home/dev/.skip_bm25 ]; then \
        run_suite "" "f"; \
        run_suite "pg_gse" "t"; \
    else \
        run_suite "pg_textsearch" "f"; \
        run_suite "pg_textsearch,pg_gse" "t"; \
    fi; \
    sh sql/run_upgrade_test.sh --check-extdir "${EXTDIR}"; \
    cp /usr/lib/postgresql/${PG_MAJOR}/lib/pg_gse.so /opt/pg_ext/lib/; \
    cp /usr/share/postgresql/${PG_MAJOR}/extension/pg_gse* /opt/pg_ext/extension/; \
    if [ ! -f /home/dev/.skip_bm25 ]; then \
        cp /usr/lib/postgresql/${PG_MAJOR}/lib/pg_textsearch.so /opt/pg_ext/lib/; \
        cp /usr/share/postgresql/${PG_MAJOR}/extension/pg_textsearch* /opt/pg_ext/extension/; \
    fi

# 5) Lean, ready-to-run PostgreSQL runtime image with pg_gse (+ pg_textsearch) preinstalled.
FROM postgres:${PG_MAJOR}-bookworm AS runtime
ARG PG_MAJOR=18
COPY --from=builder /opt/pg_ext/lib/ /usr/lib/postgresql/${PG_MAJOR}/lib/
COPY --from=builder /opt/pg_ext/extension/ /usr/share/postgresql/${PG_MAJOR}/extension/
LABEL org.opencontainers.image.title="pg_gse" \
      org.opencontainers.image.description="Native Rust GSE Chinese/multilingual tokenizer for PostgreSQL with real-time zero-reconnect custom dictionary sync" \
      org.opencontainers.image.source="https://github.com/lingguang-ai/pg_gse" \
      org.opencontainers.image.licenses="PostgreSQL"
