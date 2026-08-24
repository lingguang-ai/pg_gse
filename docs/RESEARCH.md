# pg_gse — Research & Design

A PostgreSQL extension, written in Rust with [pgrx], that provides Chinese
full‑text tokenization via a GSE‑style segmenter, and plugs into
[timescale/pg_textsearch] for BM25 relevance‑ranked search.

It is the Rust spiritual successor to [zhparser] (which is C + C++
[cppjieba]).

## TL;DR

| Question | Answer |
|---|---|
| Is it possible? | **Yes.** The architecture is clean and proven. |
| Is there an existing solution? | **Partially.** No *packaged* `pg_textsearch + Chinese` combo and no Rust/GSE crate exists. **But** the composition works out of the box: `pg_jieba`/`zhparser` (C/C++) ship Chinese TSParser configs, and pg_textsearch accepts any `text_config`. So pg_gse is a Rust/GSE **reimplementation** (build/UX/safety benefits), not new capability. |
| Integration point with pg_textsearch | A **custom TSParser** referenced by the index's `text_config` option. pg_textsearch calls Postgres's `to_tsvector` to tokenize, so any parser works. |
| Tokenizer to port | GSE's algorithm (DAG + Viterbi + HMM), validated against **`jieba-rs`** (the mature Rust implementation of the same model family). |
| Framework | **pgrx** (safe Rust ↔ Postgres FFI). |
| Hardness | Medium. The only unsafe part is the 4‑function TSParser C contract; pgrx keeps it small. |

---

## 1. The components

### 1.1 zhparser (the model to replicate)
- C extension binding **cppjieba** into a Postgres `TEXT SEARCH PARSER`.
- Exposes exactly **4 C functions** — `zhprs_start`, `zhprs_getlexeme`,
  `zhprs_end`, `zhprs_lextype` — wired up via:
  ```sql
  CREATE TEXT SEARCH PARSER zhparser (
      START    = zhprs_start,
      GETTOKEN = zhprs_getlexeme,
      END      = zhprs_end,
      HEADLINE = pg_catalog.prsd_headline,
      LEXTYPES = zhprs_lextype
  );
  ```
- Plus a `zhparser.zhprs_custom_word` table for user dictionaries.
- **Pain points we fix:** C/C++ memory safety, a fragile C++ build, no Rust
  ecosystem access.

### 1.1b pg_jieba (sibling reference)
- C/C++ extension wrapping **cppjieba** directly; dormant since 2023.
- Ships **four** TSParsers mirroring cppjieba's cut modes (`jieba` = mix,
  `jiebaqry`, `jiebamp`, `jiebahmm`) and emits **dynamic** POS attrs
  (`eng, n, nz, v, ...`) as lextypes, all mapped to one `jieba_stem`
  dictionary (`simple` template + a Chinese/punctuation stop-word list).
- Custom dictionary = **text file** + `jieba_reload_dict()`; zhparser's
  SQL-table approach (`zhprs_custom_word`) is nicer and the one we copy.
- **Lesson for pg_gse:** (a) the four-function parser contract below is
  exactly the one both projects implement; (b) a single default cut mode
  suffices for BM25 (pg_textsearch stores no positions, and query-time
  modes only matter for `tsquery`); (c) POS lextypes add config complexity
  with no BM25 payoff, so we emit one `word` type.

### 1.2 GSE (`go-ego/gse`)
- Go NLP segmenter (Chinese/Japanese/multilingual), Apache‑2.0, ~2.8k★.
- Core algorithm = the **jieba‑style** family:
  1. Build a **DAG** of candidate words from a prefix dictionary (trie).
  2. **Dynamic programming / Viterbi** over word frequencies (`log(freq) −
     log(total)`) to pick the maximum‑probability path.
  3. **HMM (BMES)** to segment out‑of‑vocabulary words.
  4. Optional **POS tagging** and stop‑word filtering.
- Dictionary: `jieba.dict`‑format text (`word freq pos`), ~500k entries,
  embeddable.

### 1.3 The tokenizer in Rust — `jieba-rs` as the reference
**There is no `gse` crate.** The only `gse`‑named crates are unrelated
(DVB‑GSE, GNOME Do‑Not‑Disturb). So "GSE in Rust" means **porting the
algorithm**.

The production‑grade Rust implementation of the *same algorithmic family*
is **[`jieba-rs`]** (v0.10.3, **3.4M downloads**):
- DAG + Viterbi + HMM, POS tagging, keyword extraction.
- Fast, `no_std`‑friendly core, actively maintained, embeds dictionaries.

**Strategic decision — two ways to build it:**

| | Option A — wrap `jieba-rs` (recommended MVP) | Option B — true GSE port |
|---|---|---|
| Effort | Low | High |
| Correctness | Battle‑tested | Must re‑derive |
| Time to working BM25 search | Days | Weeks |
| "GSE purity" | It's jieba's model | Faithful to go‑gse |
| Extensibility | Good | Full control |

> **Recommendation:** Start with **Option A** (wrap `jieba-rs`) to get an
> end‑to‑end working system fast, behind a `Segmenter` trait. Then, if GSE
> parity matters (e.g. its Japanese/multilingual handling, specific HMM
> params), port go‑gse's `dag.go`/`segmenter.go`/`hmm` into the same trait
> behind a feature flag. The trait keeps the door open without blocking the
> MVP. This document scaffolds **both**, with A wired up first.

### 1.4 pg_textsearch (the BM25 engine)
- Timescale extension, **PostgreSQL‑licensed**, actively developed (~3.9k★).
- Provides a `bm25(...)` index access method + `<@>` match operator.
- **Crucially (README §"Chunked Tokenization"):**
  > *"pg_textsearch calls Postgres's `to_tsvector` to tokenize document text."*

  → It does **not** tokenize itself. It delegates to whatever **text search
  configuration** you name in the index:
  ```sql
  CREATE INDEX docs_idx ON documents USING bm25(content)
      WITH (text_config='english');   -- ← swap in our Chinese config
  ```
- Also: *"The BM25 index stores term frequencies but **not term positions**"*
  → we only need correct **lexemes + frequencies**, not exact positions.
  This relaxes the parser contract (no need for perfect offset tracking).

**→ Integration = create a Chinese TSParser + configuration, then point
`text_config` at it.** No fork, no patch to pg_textsearch.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ SQL                                                         │
│   CREATE INDEX ... USING bm25(content)                      │
│        WITH (text_config='gse_chinese');                    │
└──────────────┬──────────────────────────────────────────────┘
               │ to_tsvector('gse_chinese', content)
               ▼
┌─────────────────────────────────────────────────────────────┐
│ pg_gse  TEXT SEARCH PARSER  (4 C-ABI fns via pgrx)          │
│   gse_start / gse_getlexeme / gse_end / gse_lextype         │
└──────────────┬──────────────────────────────────────────────┘
               │ &str
               ▼
┌─────────────────────────────────────────────────────────────┐
│ trait Segmenter { fn cut(&self, text) -> Vec<Token> }       │
│   ├─ JiebaSegmenter   (jieba-rs)      ← Option A, default   │
│   └─ GseSegmenter     (ported DAG+HMM)← Option B, feature   │
│  + custom dictionary (zhparser-style user words)            │
└─────────────────────────────────────────────────────────────┘
```

### 2.1 The TSParser contract (the only unsafe surface)
Postgres calls:
1. `start(internal, int4)` → allocate/init per-parse state, return it.
2. `getlexeme(internal, internal, internal)` → called repeatedly; return the
   next `(token, token_type, offset)` until input exhausted.
3. `end(internal)` → free state.
4. `lextype(internal)` → describe the token types we emit (we emit a single
   `word` type; optionally `pos`-tagged types).

With **pgrx**, these are `#[pg_extern]`/`#[pg_guard]` functions using
`PgMemoryContexts` for the state, so the unsafe FFI is contained and
leak‑free. pgrx already has all the `TSParser`/`LexDescr` struct bindings.

### 2.2 State & memory
- The segmenter (`Jieba`) is expensive to build (loads a ~5–10 MB dict into a
  trie + HMM model). Build it **once per backend** in a `static
  OnceLock<Segmenter>` (or pgrx `PgSharedMemoryContext`), never per‑call.
- Per‑parse state (the input `&str` copy + token iterator) lives in the
  parser's memory context, freed in `end`.

### 2.3 Custom dictionary (zhparser parity)
Mirror `zhparser.zhprs_custom_word`:
- A table `pg_gse.custom_word(word text primary key, tf float8, attr text)`.
- A function `pg_gse.sync_custom_word()` that reloads the segmenter's user
  dict. In Rust: rebuild/extend the in‑memory segmenter (jieba-rs supports
  runtime `load_dict` / `add_word`).

---

## 3. What pg_textsearch needs from us (contract checklist)

| Requirement | How we satisfy it |
|---|---|
| A named text search configuration | `CREATE TEXT SEARCH CONFIGURATION gse_chinese (PARSER = pg_gse)` + `ADD MAPPING` |
| Tokens (lexemes) for CJK | Our parser cuts text into words |
| Term **frequencies** correct | We emit one token per occurrence; Postgres counts them |
| Term **positions** | *Not needed* (pg_textsearch stores none) — but we still return sane offsets |
| `to_tsvector` must run under the config | Handled automatically once the parser is registered |
| Word length ≤ 2047 chars | Inherited Postgres limit; segmenter naturally splits |
| Optional: stop words, POS filter | Standard `simple`/`chinese` dict mapping + our POS types |

---

## 4. Build & toolchain (this machine)

Current state: **empty dir, no Rust toolchain, no pgrx.**

```sh
# 1. Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 2. pgrx (matches the pg_textsearch-compatible PG version you target)
cargo install cargo-pgrx --locked
cargo pgrx init            # needs pg_config for PG 14–18

# 3. develop
cargo pgrx run             # spins up a scratch Postgres with the ext loaded
```

`Cargo.toml` deps (Option A path): `pgrx`, `jieba-rs`, `once_cell`, `anyhow`.

---

## 5. Risks & open questions

1. **Positions for `ts_headline` / phrase queries.** pg_textsearch itself
   ignores positions, but if a user also runs `ts_headline` or `phraseto_tsquery`
   over the same config, approximate offsets could misalign highlights.
   → *Mitigation:* track real byte offsets (jieba-rs gives token start
   indices); low effort, do it.
2. **Chunked tokenization of >256 KB docs.** pg_textsearch splits oversize
   docs at ASCII whitespace; CJK words may be split mid‑word at chunk edges.
   pg_textsearch deems this acceptable. Acceptable for v1.
3. **Thread/backend safety.** `jieba-rs::Jieba` is `Send + Sync`; a shared
   immutable instance is safe. User‑dict reloads need a swap (RwLock /
   arc‑swap) — acceptable since reload is rare.
4. **GSE parity (Option B).** go‑gse's HMM params and multilingual handling
   differ subtly from jieba. Only matters if you need exact GSE behavior or
   its Japanese support. If so, also consider **`lindera`** (1.9M downloads)
   for Japanese rather than porting.
5. **Packaging/distribution.** pgrx produces a `.so`/`.dylib` + SQL; install
   alongside pg_textsearch. Provide a Docker image for reproducibility.

---

## 6. Roadmap

- **M1 — Skeleton (this repo):** pgrx extension, `Segmenter` trait, jieba-rs
  segmenter, 4 parser functions, `gse_chinese` config. `SELECT
  to_tsvector('gse_chinese', '我爱自然语言处理')` returns Chinese tokens.
- **M2 — pg_textsearch wiring:** `CREATE INDEX ... WITH
  (text_config='gse_chinese')`, BM25 `<@>` queries return ranked Chinese
  results. Integration tests.
- **M3 — Custom dictionary:** `custom_word` table + `sync_custom_word()`.
- **M4 — Option B (GSE port):** port go‑gse `dag.go`/`hmm`/`segmenter.go`
  behind `feature = "gse-engine"`, benchmark vs jieba-rs.
- **M5 — Polish:** stop words, POS filtering, headline offset accuracy,
  Docker image, benchmarks.
- **M6 — Benchmark vs zhparser (see §8).** Measure (a) tokenizer throughput:
  jieba‑rs vs SCWS on a fixed corpus; (b) BM25 index build time + index size
  under `CutSearch` vs zhparser default/`multi_*`; (c) per‑backend memory
  (jieba‑rs trie vs SCWS mmap `.xdb`); (d) ranking quality on a labeled query
  set. Publish results before claiming a perf win.

---

## 7. Design decision — `CutSearch` as the default mode

The motivating requirement is go‑gse's **`CutSearch`** (search‑engine mode),
chosen over `CutAll`. Analysis of `go-ego/gse/dag.go`:

| | `CutAll` (full) | `CutSearch` (search) |
|---|---|---|
| What it emits | every DAG substring at every position | precise `Cut()` words + freq‑filtered 2/3‑gram subwords |
| Token count | largest | moderate |
| Junk tokens | high (non‑words) | low (`Find` freq filter) |
| Index size / build | **biggest / slowest** | smaller / faster |
| BM25 precision | diluted | cleaner |
| Tokenizer CPU | cheapest | slightly higher (Cut + `Find` per gram) |

**Verdict:** for a BM25 inverted index, `CutAll`'s extra tokens are mostly
non‑words that bloat the index and hurt ranking. `CutSearch` trades a little
tokenizer CPU for a much smaller, cleaner index and better ranking — the
right default. Raw CPU favors `CutAll`, but total indexing cost is dominated
by postings written, not cutting, so `CutSearch` wins end‑to‑end.

**Design consequences:**
- Default parser mode = **search** (mirrors `CutSearch`).
- Expose `precise` / `search` / `all` as a mode knob (query‑time may want
  `precise`; index‑time wants `search`).
- jieba‑rs `tag(text, /* hmm = */ true)` implements search mode natively
  (precise + subword grams), so Option A already satisfies the requirement.

---

## 8. Will pg_gse beat zhparser? (perf / quality)

**Correction:** zhparser is built on **SCWS** (`hightman/scws`), *not*
cppjieba. So the comparison is **jieba‑rs vs SCWS** (engine) plus
**Rust/pgrx vs C glue** (integration) plus **CutSearch vs SCWS multi‑mode**
(index quality).

### Performance — likely a small win, **not** a slam dunk
- jieba‑rs is heavily optimized; the author documents *“33% faster than
  cppjieba”* (blog series). But **cppjieba ≠ SCWS**. SCWS is a lean C lib
  with an **mmap‑able `.xdb` dictionary** and is genuinely fast. No
  public jieba‑rs‑vs‑SCWS benchmark exists → **must measure** (M6).
- **zhparser advantage:** `dict_in_memory=off` mmaps the xdb → near‑zero
  per‑backend RSS. jieba‑rs builds an in‑memory trie per backend (~tens of
  MB × N connections). zhparser's `scws_fork` per‑call clone is cheap.
- **pg_gse advantage:** Rust zero‑cost paths, no C++ exceptions, shared
  immutable segmenter, and **CutSearch emits fewer/cleaner tokens → smaller
  BM25 index → faster build + query**. Index size often dominates
  end‑to‑end search cost more than raw tokenizer speed.

**Verdict (perf):** tokenizer throughput is a coin flip vs SCWS; pg_gse wins
on *index‑size* and *memory‑safety*. Not a decisive speed win — benchmark it.

### Quality — a real win, but **mode**, not engine
- zhparser quality = SCWS quality + its `multi_short/duality/zmain/zall`
  compounding (off by default). SCWS's dictionary and rules differ from
  jieba; **neither is universally “better”** — it depends on the corpus.
- pg_gse's **CutSearch** (precise + freq‑filtered subwords) is a more
  principled recall mechanism than SCWS's `multi_*` for search. The
  **BM25 + subword‑recall** combo is where pg_gse can genuinely out‑rank
  zhparser+stock‑tsvector, because pg_textsearch does relevance ranking
  zhparser alone never had.

**Verdict (quality):** the win comes from **CutSearch + BM25 ranking**, not
from jieba being a better segmenter than SCWS.

### Where pg_gse clearly wins
- **Memory safety** (no C/C++, no SCWS CVEs) and a **maintained** engine
  (jieba‑rs active; SCWS is ~stale).
- **Build/packaging**: pgrx vs. autotools+`.xdb`+`SCWS_HOME`.
- **Custom dict as a SQL table** vs. zhparser's `extra_dicts` files.

### Bottom line
pg_gse is a **quality‑of‑engineering and recall‑mode** upgrade, plus the
only clean path to **BM25** Chinese search. It is **not guaranteed to be a
faster tokenizer than SCWS** — treat raw‑speed parity as the target and
**measure** before claiming a win.

[pgrx]: https://github.com/pgcentralfoundation/pgrx
[timescale/pg_textsearch]: https://github.com/timescale/pg_textsearch
[zhparser]: https://github.com/amutu/zhparser
[cppjieba]: https://github.com/yanyiwu/cppjieba
[`jieba-rs`]: https://crates.io/crates/jieba-rs
[`lindera`]: https://crates.io/crates/lindera
