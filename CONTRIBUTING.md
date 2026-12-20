# Contributing to `pg_gse`

Thank you for your interest in contributing to `pg_gse`!

## Prerequisites

- Rust stable toolchain (`rustup`)
- `cargo-pgrx` matching `Cargo.toml` (`cargo install cargo-pgrx --version 0.20.1 --locked`)
- PostgreSQL 14–18 headers (`postgresql-server-dev-<major>` on Debian/Ubuntu, `brew install postgresql@18` on macOS)
- Python 3 (for the multi-connection real-time pool test harness)

## Local Development Workflow

```sh
# 1. Initialize pgrx against your local PostgreSQL installation
cargo pgrx init --pg18 "$(which pg_config)"

# 2. Format & lint (CI enforces zero warnings)
cargo fmt --check
cargo clippy --no-default-features --features pg18 -- -D warnings

# 3. Run pure-Rust unit tests and benchmark vs jieba-rs
cargo test --locked --lib --release --no-default-features --features pg18 -- --nocapture unit_tests

# 4. Install into local PostgreSQL & run live SQL + multi-connection pool suites
cargo pgrx install --release --no-default-features --features pg18 --pg-config "$(which pg_config)"
```

You can also run the full Linux CI verification locally with Docker:

```sh
docker build --build-arg PG_MAJOR=17 -t pg_gse-ci:pg17 .
docker build --build-arg PG_MAJOR=18 -t pg_gse-ci:pg18 .
```

## Pull Request Checklist

- [ ] Code is formatted with `cargo fmt` and passes `cargo clippy -- -D warnings`.
- [ ] Unit tests (`cargo test --lib`) and live SQL / pool tests pass.
- [ ] Any version bump in `pg_gse.control` / `Cargo.toml` includes a matching `sql/pg_gse--<prev>--<next>.sql` upgrade script (even a comment-only no-op file for Rust-only patch releases with no SQL changes) and passes `sql/test_upgrade.sql`.
- [ ] New SQL functions or GUCs are documented in `README.md` (and `README_CN.md` where applicable) and covered in `sql/test_gse_full.sql`.
- [ ] `Cargo.lock` is updated if dependencies changed.
- [ ] No unrelated files or temporary artifacts are committed.
