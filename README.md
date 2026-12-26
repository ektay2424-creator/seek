# seek — Local-First Hybrid File & Code Search Engine

A single-binary **C++17** search engine that indexes local codebases and text **100% offline**. It combines **Okapi BM25** lexical search with **BGE-small ONNX neural embeddings**, fused with **Reciprocal Rank Fusion (RRF)** to answer both exact-symbol and natural-language queries in milliseconds.

[![CI](https://github.com/ektay2424-creator/seek/actions/workflows/ci.yml/badge.svg)](https://github.com/ektay2424-creator/seek/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/17)
[![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)]()
[![Offline](https://img.shields.io/badge/network-0%20requests-blue)]()

---

## Overview

Most local search tools rely on Python wrappers and external vector databases. **seek** implements the entire retrieval pipeline natively in C++17:

- **Crawl & Filter** — recursive filesystem walker with extension filtering and vendored-header exclusion
- **Chunk** — line-aware document chunking with overlap and 1-based line tracking
- **Tokenize** — custom camelCase, underscore, and punctuation-aware tokenizer + WordPiece tokenizer for BGE
- **Lexical Retrieval** — custom inverted index with Okapi BM25 (`k1 = 1.5`, `b = 0.75`)
- **Semantic Retrieval** — contiguous `float32` vector matrix with cosine similarity top-K extraction
- **Rank Fusion** — Reciprocal Rank Fusion (`1 / (k + rank)`) merging lexical and semantic rankings without score normalization
- **Persistence & Live Watch** — flat binary `.seekidx` format (`SEEKIDX1` magic) and polling filesystem watcher for incremental updates

---

## Live Demo

Natural-language query using the ONNX neural embedder (`bge-small-en-v1.5`, 384 dimensions):

```powershell
> C:\seek-build\seek.exe query "concurrent workers consuming jobs" --index demo-onnx.seekidx --embedder onnx

[0.0327869] .\include\seek\thread_pool.hpp:1
    #pragma once  #include <atomic>  #include <condition_variable>  #include <functional> ...

[0.016129] .\include\seek\chunker.hpp:32
    return chunks;  }  } // namespace seek ...

[0.015873] .\include\seek\types.hpp:21
    struct ScoredChunk { ChunkId id; float score; };  } // namespace seek ...

[0.015625] .\include\seek\onnx_loader.hpp:1
    #pragma once  #ifdef _WIN32  #define WIN32_LEAN_AND_MEAN  #include <windows.h> ...

[0.0153846] .\include\seek\indexer.hpp:1
    #pragma once  #include "chunker.hpp"  #include "crawler.hpp"  #include "embedder.hpp" ...
```

The hybrid pipeline surfaces `thread_pool.hpp` as the top hit by fusing lexical rank and semantic similarity, followed immediately by downstream consumers (`chunker.hpp`, `types.hpp`, `onnx_loader.hpp`, `indexer.hpp`).

<img width="702" height="194" alt="image" src="https://github.com/user-attachments/assets/37d511dc-5ae1-464a-ad6c-3ed49cc889e2" />


---

## Benchmarks

Measured in **Release** mode on Windows (MinGW-w64 GCC 16.2.0, x86_64):

| Metric | Measured Result |
|---|---|
| Real corpus indexed | **1,698 files · 53,929 chunks · 158,077 vocab** |
| Query latency (50 queries) | **p50: 19.59 ms · p95: 21.58 ms · p99: 22.15 ms** |
| Large-corpus indexing speed | **53,929 chunks in 37.47 s (~1,440 chunks/sec, ~10.4 MB/sec)** |
| Synthetic small-file ingest (1,000 files) | **8,301 files/sec (120.46 ms, 9.7 MB)** |
| Automated test suite | **62 passed, 0 failed** |
| ONNX Runtime integration | API v27 · `bge-small-en-v1.5` · dim=384 |
| Network requests | **0** (fully offline) |

### Reproducing the benchmarks

```text
> seek_bench.exe query .seekidx.bench 50
queries: 50 over 1698 docs, 53929 chunks
p50 = 19.593 ms   p95 = 21.581 ms   p99 = 22.152 ms
```

```text
> seek_bench.exe synth 1000
synth          1000     120.463 ms       9.7 MB   (8301.3 files/sec)
```

<img width="704" height="38" alt="image" src="https://github.com/user-attachments/assets/d90a4882-6f0b-4c75-ab88-7eb99badf828" />


---

## Architecture

```text
                     ┌──────────────────────────────┐
                     │            seek CLI          │
                     └──────────────┬───────────────┘
                                    │
          ┌──────────────┬──────────┴──────────┬──────────────┐
          ▼              ▼                     ▼              ▼
   ┌────────────┐ ┌────────────┐       ┌────────────┐ ┌────────────┐
   │  crawler   │ │  chunker   │       │  indexer   │ │ fs_watcher │
   │ recursive  │ │ line-aware │       │ ThreadPool │ │ polling    │
   │ + filters  │ │ + overlap  │       │ producer/  │ │ mtime+size │
   └─────┬──────┘ └─────┬──────┘       │ consumer   │ └─────┬──────┘
         │              │              └─────┬──────┘       │
         └──────┬───────┴────────────────────┤              │
                ▼                            ▼              ▼
        ┌───────────────┐            ┌───────────────┐ ┌───────────┐
        │ inverted_idx  │            │ vector_index  │ │   trie    │
        │ Okapi BM25    │            │ flat float32  │ │ prefix    │
        │ postings list │            │ cosine top-K  │ │ O(L)      │
        └───────┬───────┘            └───────┬───────┘ └───────────┘
                │                            │
                │      ┌──────────────┐      │
                └─────▶│ Embedder     │◀─────┘
                       │ hash │ onnx  │
                       └──────┬───────┘
                              ▼
                       ┌──────────────┐
                       │  RRF Fusion  │
                       │ 1 / (k+rank) │
                       └──────┬───────┘
                              ▼
                       ┌──────────────┐
                       │ .seekidx     │
                       │ binary store │
                       └──────────────┘
```

### Component map

| Component | File | Implementation Details |
|---|---|---|
| CLI Entrypoint | `src/main.cpp` | Commands: `index`, `query`, `autocomplete`, `watch` |
| Crawler | `include/seek/crawler.hpp` | Recursive walk; indexes `.txt .md .cpp .hpp .h .c .py .js .json`; skips `.git`, `build`, `node_modules`, and vendored `onnxruntime_*` headers |
| Chunker | `include/seek/chunker.hpp` | Token-budgeted chunks (`256` tokens) with `3`-line overlap and 1-based `start_line` |
| Tokenizer | `include/seek/tokenizer.hpp` | Splits camelCase, snake_case, punctuation; lowercases tokens |
| WordPiece | `include/seek/wordpiece.hpp` | Custom WordPiece tokenizer for BGE-small |
| Inverted Index | `include/seek/inverted_index.hpp` | `term -> postings{chunk_id, tf}` with Okapi BM25 scoring (`k1=1.5, b=0.75`) |
| Vector Index | `include/seek/vector_index.hpp` | Contiguous `float32` matrix; cosine similarity top-K via min-heap |
| Embedders | `include/seek/embedder.hpp`, `onnx_embedder.hpp` | `HashEmbedder` (FNV-1a signed hashing, unit norm) and `OnnxEmbedder` (ONNX Runtime C/C++ API, 384-d) |
| Trie | `include/seek/trie.hpp` | O(L) prefix insertion and top-K completion |
| Thread Pool | `include/seek/thread_pool.hpp` | Lock-safe producer/consumer queue using `std::condition_variable` |
| Index Store | `include/seek/index_store.hpp` | Binary serialization (`SEEKIDX1` magic): docs, chunks, postings, chunk lengths, vectors |
| FS Watcher | `include/seek/fs_watcher.hpp` | Polling watcher diffing `(mtime, size)` for added/modified/deleted paths |
| Rank Fusion | `include/seek/types.hpp` | `rrf_fuse()` combining multiple ranked lists via `1 / (60 + rank)` |

---

## Engineering Highlights

- **Hybrid Retrieval without Score Normalization**: BM25 scores and cosine similarities live on incompatible scales. Reciprocal Rank Fusion combines them using rank position alone (`1 / (60 + rank)`), avoiding fragile min-max normalization.
- **Cache-Friendly Vector Search**: Vectors are stored in a contiguous flat `float32` buffer rather than `std::vector<std::vector<float>>`, improving cache locality during linear cosine scans and heap-based top-K selection.
- **Deterministic Zero-Dependency Fallback**: `HashEmbedder` provides FNV-1a signed feature hashing into 384 dimensions with L2 normalization, allowing full hybrid indexing and testing with zero external model files.
- **Native ML Inference in C++**: Integrates ONNX Runtime C/C++ API directly with a custom WordPiece tokenizer—no Python runtime or subprocess overhead.
- **Concurrency & Memory Safety**: Uses a bounded producer/consumer `ThreadPool` with mutex-guarded index commits during parallel file ingestion.
- **Reliable Binary Persistence**: Custom little-endian binary format with an 8-byte magic header (`SEEKIDX1`) and full round-trip reconstruction of postings, chunk lengths, trie, and vector matrix.

---

## Build Instructions

### Prerequisites

- **CMake** ≥ 3.16
- **C++17 compiler** (GCC 9+, Clang 10+, or MSVC 2019+)
- **MinGW-w64** (required for the Windows MinGW build)
- **ONNX Runtime 1.27.0** (optional; only required for `--embedder onnx`)

### Windows (MinGW)

```powershell
cmake -B C:\seek-build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -S .
cmake --build C:\seek-build -j
```

### Linux / macOS

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Outputs:
- `seek` (`seek.exe`) — CLI search engine
- `seek_bench` (`seek_bench.exe`) — benchmark harness
- `seek_tests` (`seek_tests.exe`) — automated test runner

### Enabling ONNX Neural Embeddings (Optional)

Place the model and vocabulary in `models/`:

```text
models/
├── bge-small-en-v1.5.onnx
└── vocab.txt
```

Or set environment variables:

```powershell
$env:SEEK_ONNX_MODEL = "C:\path\to\bge-small-en-v1.5.onnx"
$env:SEEK_ONNX_VOCAB = "C:\path\to\vocab.txt"
```

If ONNX model files are absent, `--embedder hash` works immediately with zero model dependencies.

---

## CLI Usage

```powershell
# Index a codebase
seek index .\src .\include --out demo.seekidx --embedder hash

# Hybrid query
seek query "thread pool workers" --index demo.seekidx --top 5 --embedder hash

# Neural hybrid query
seek query "concurrent workers consuming jobs" --index demo-onnx.seekidx --embedder onnx

# Prefix autocomplete
seek autocomplete "thre" --index demo-onnx.seekidx

# Incremental watch mode (re-indexes only modified files)
seek watch .\src .\include --index demo.seekidx --interval 2 --embedder hash
```

| Flag | Default | Description |
|---|---|---|
| `--out` / `--index` | `.seekidx` | Path to index file |
| `--top` | `5` | Number of hits to return |
| `--interval` | `2` | Watch poll interval in seconds |
| `--embedder` | `hash` | `hash` (zero dependencies) or `onnx` (BGE-small, 384-d) |

---

## Testing

```powershell
C:\seek-build\seek_tests.exe
```

Verified output:

```text
  ORT loaded, API version 27
  ONNX embedder OK, dim=384

62 passed, 0 failed
```

The self-contained test harness (no external test framework dependency) covers:

- Tokenizer splitting (camelCase, underscores, punctuation, empty input)
- Chunker boundaries, overlap behavior, and 1-based line numbering
- BM25 ranking order and non-match behavior
- Trie prefix completion and empty-prefix misses
- Reciprocal Rank Fusion agreement and convexity
- Thread pool job completion under concurrency
- Binary index save/load round-trip and trie reconstruction
- Hash embedder determinism and unit L2 norm
- Hybrid lexical + vector retrieval over real chunks
- Polling watcher add/modify/delete detection
- ONNX Runtime loading and 384-d normalized embedding generation

---

## Design Tradeoffs

| Decision | Benefit | Tradeoff |
|---|---|---|
| **RRF over score normalization** | Robust across BM25 and cosine scales; no calibration needed | Discards raw score magnitude differences |
| **Flat `float32` vector matrix** | Simple, cache-friendly, zero ANN dependency | O(N) scan per query; HNSW would be needed above ~10⁵ chunks |
| **`HashEmbedder` default** | Deterministic, zero-dep, works offline without models | Lexical hashing only; not true semantic embeddings |
| **Polling watcher** | Portable across Windows/Linux/macOS; easy to unit test | Latency bounded by poll interval; misses sub-interval edits |
| **Header-only core + binary `.seekidx`** | Fast iteration, no external libs, single executable | No index schema migration yet (v1 format) |

---

## Roadmap

- [ ] Native OS filesystem notifications (`ReadDirectoryChangesW` / `inotify` / `FSEvents`)
- [ ] HNSW approximate nearest neighbor index for large corpora
- [ ] Field-weighted BM25F (filename, path, body)
- [ ] Query filters (`path:`, `ext:`, `lang:`)
- [ ] PDF text extraction
- [ ] SIMD-accelerated cosine similarity (AVX2 / NEON)

---

## License

MIT License — see [LICENSE](LICENSE).
