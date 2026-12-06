# Embedded Dictionary & Model Data Notice

The files in this directory are derived from the open-source Jieba / GSE Chinese
NLP dictionaries and statistical models:

- `dict.txt.gz`: 349,045-entry Chinese word frequency and POS dictionary (MIT License, Jieba / jieba-rs).
- `hmm.model.gz`: BMES Hidden Markov Model parameters for out-of-vocabulary CJK word segmentation (MIT License, Jieba / Finalseg).
- `posseg.txt.gz`: 64-tag × 4-state POS tagging Hidden Markov Model (MIT License, Jieba / jieba-rs).
- `idf.txt.gz`: 270,131-entry Inverse Document Frequency table for TF-IDF keyword extraction (MIT License, Jieba / jieba-rs).
- `stop_words.txt`: Curated Chinese & English stop-word list for search indexing and keyword extraction.

At build time (`build.rs`), these files are compiled into compact, zero-copy
binary structures (Double-Array Trie + direct-indexed HMM/POS/IDF tables)
embedded directly into the extension shared library so PostgreSQL backends
start in sub-millisecond time and share read-only memory pages across all
database connections.
