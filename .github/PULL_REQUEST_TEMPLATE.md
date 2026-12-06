## Summary

<!-- Describe what this PR changes and why. -->

## Testing

- [ ] `cargo fmt --check`
- [ ] `cargo clippy -- -D warnings`
- [ ] `cargo test --locked --lib --release -- --nocapture unit_tests`
- [ ] Live PostgreSQL tests (`sql/test_tokenizer.sql`, `sql/test_bm25.sql`, `sql/test_gse_full.sql`, `sql/test_realtime_pool.py`)
