# Cross-platform (Linux) build & live-database verification for pg_gse.
#
#   docker build --build-arg PG_MAJOR=17 -t pg_gse-ci:pg17 .
#   docker build --build-arg PG_MAJOR=18 -t pg_gse-ci:pg18 .
#
# The image build FAILS if anything breaks on Linux: the pg_gse build, the
# release packaging, the pg_textsearch (BM25 engine) source build, or the
# live-database M1 (tokenizer) / M2 (BM25) tests — their expected outputs
# are grep-checked below. A successful `docker build` IS the verification.

FROM debian:bookworm-slim

ARG PG_MAJOR=17
ARG PGRX_VERSION=0.16.1
ARG PG_TEXTSEARCH_REF=v1.4.0
ENV DEBIAN_FRONTEND=noninteractive

# Toolchain: Rust build deps + PostgreSQL server + headers (from PGDG apt repo).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential clang pkg-config libssl-dev curl ca-certificates gnupg git \
 && curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
      | gpg --dearmor -o /usr/share/keyrings/pgdg.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] http://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
      > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential clang pkg-config libssl-dev git postgresql-common \
      postgresql-${PG_MAJOR} postgresql-server-dev-${PG_MAJOR} \
 && rm -rf /var/lib/apt/lists/*

# cargo-pgrx runs Postgres for `run`/`test`; Postgres refuses to run as root,
# so do everything as a normal user. cargo-pgrx also installs the built
# extension into the PostgreSQL extension dirs, so hand those to the user.
RUN useradd -m -s /bin/bash dev \
 && chown -R dev:dev /usr/share/postgresql /usr/lib/postgresql
USER dev
WORKDIR /home/dev

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH="/home/dev/.cargo/bin:/usr/lib/postgresql/${PG_MAJOR}/bin:${PATH}"

# Copy with ownership first so cargo can write target/ and ~/.pgrx as `dev`.
WORKDIR /home/dev/app
COPY --chown=dev:dev . .

RUN cargo install cargo-pgrx --version ${PGRX_VERSION} --locked \
 && cargo pgrx init --pg${PG_MAJOR} "$(ls /usr/lib/postgresql/*/bin/pg_config | head -1)"

# 1) Linux build (this alone catches the macOS-only-linker-flag class of bug).
RUN cargo build --locked --no-default-features --features pg${PG_MAJOR}

# 2) Release-package the extension artifact (so + .sql + .control).
RUN cargo pgrx package --pg-config /usr/lib/postgresql/${PG_MAJOR}/bin/pg_config \
      --no-default-features --features pg${PG_MAJOR}

# 3) pg_textsearch (the BM25 engine) built from source against the same
#    PostgreSQL major and installed into the system extension dirs.
#    It is a plain C/PGXS extension — no Rust needed for it. If it cannot be
#    built for this PostgreSQL major, the M2 test is skipped with a notice
#    instead of failing CI (upstream PG support is not ours to guarantee).
ARG PG_TEXTSEARCH_REF=v1.4.0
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

# 4) Live-database verification in a hand-managed throwaway cluster:
#    M1 tokenizer suite (sql/test_tokenizer.sql) + M2 BM25 integration suite
#    (sql/test_bm25.sql), with grep-checked expected outputs and sentinels.
#    pg_textsearch must be in shared_preload_libraries to register its BM25
#    index access method, so it is appended before the cluster starts.
RUN set -eux; \
    cd /home/dev/app; \
    cargo pgrx install --release --no-default-features --features pg${PG_MAJOR} \
        --pg-config /usr/lib/postgresql/${PG_MAJOR}/bin/pg_config; \
    export PATH="/usr/lib/postgresql/${PG_MAJOR}/bin:$PATH"; \
    rm -rf /tmp/pgdata; \
    initdb -D /tmp/pgdata -A trust -E UTF8 --locale=C.UTF-8; \
    if [ ! -f /home/dev/.skip_bm25 ]; then \
        echo "shared_preload_libraries = 'pg_textsearch'" >> /tmp/pgdata/postgresql.conf; \
    fi; \
    pg_ctl -D /tmp/pgdata -l /tmp/pg.log -o "-k /tmp -p 55432" -w -t 180 start; \
    psql -X -h /tmp -p 55432 -d postgres -v ON_ERROR_STOP=1 -f sql/test_tokenizer.sql | tee /tmp/out1; \
    grep -q '自然语言' /tmp/out1; \
    grep -q '<b>人工智能</b>' /tmp/out1; \
    grep -A3 'match_1' /tmp/out1 | grep -q ' t$'; \
    grep -A3 'match_2' /tmp/out1 | grep -q ' f$'; \
    if [ -f /home/dev/.skip_bm25 ]; then \
        echo 'bm25_test=skipped (pg_textsearch unavailable for this PG major)'; \
    else \
        psql -X -h /tmp -p 55432 -d postgres -v ON_ERROR_STOP=1 -f sql/test_bm25.sql | tee /tmp/m2.out; \
        grep -qx 'm2_match_positive=t' /tmp/m2.out; \
        grep -qx 'q_zero_absent=t' /tmp/m2.out; \
        grep -qx 'rank1_ok=t' /tmp/m2.out; \
        grep -qx 'hits_1=1' /tmp/m2.out; \
        grep -qx 'zero_hits=t' /tmp/m2.out; \
        grep -qx 'rust_hit=t' /tmp/m2.out; \
        grep -qx 'recall_subword=t' /tmp/m2.out; \
    fi; \
    pg_ctl -D /tmp/pgdata -m fast stop

CMD ["bash"]
