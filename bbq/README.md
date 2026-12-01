# BBQ core

Sign-only 1-bit codes and an FP32-built HNSW graph in DRAM, asymmetric distance computation (ADC) against the
full-precision query, and a calibrated, query-adaptive FP32 rerank read from SSD in one `io_uring` batch after traversal.

```
bbq/
├── build.sh                      build: search | dynamic | test
├── src/
│   ├── bbq_hnsw.cpp              everything on the query path (Sec. 5): build, ADC search, calibrated SSD rerank,
│   │                             overlap, memory-constrained paged graph + colocation
│   ├── adcbq_sign_packing.hpp    sign-bit packing (scalar + AVX-512)
│   └── bbq_dynamic_insert.cpp    online insertion (Sec. 6.5, Fig 18); includes bbq_hnsw.cpp
├── calibration/calibrate.py      Theorem 1: fit the shared threshold tau from a calibration pool
├── tests/test_adcbq_sign_packing.cpp
└── docs/IMPLEMENTATION.md        the SSD refinement schedules (Fig 15) in detail
```

## Build

```bash
make faiss                # upstream FAISS 46def469 (AVX2) -> third_party/faiss; or point FAISS_ROOT at an existing build
source exp/env.sh         # FAISS_ROOT / FAISS_BUILD / BLAS_LIB (BLAS_LIB only if OpenBLAS is not a system package)
./bbq/build.sh            # -> build/bbq_hnsw
./bbq/build.sh test       # -> build/test_adcbq_sign_packing
./bbq/build.sh dynamic    # -> build/bbq_dynamic_insert (BBQ insertion only; no Rust/Qdrant needed)
BBQ_WITH_TQ=1 ./bbq/build.sh dynamic   # + the TurboQuant-1bit comparison arm of Fig 18 (cargo + patched Qdrant)
```

Needs g++ ≥ 11, OpenMP, liburing, OpenBLAS, and an AVX-512 CPU (`-march=native`). No FAISS fork is required: `make faiss`
(`exp/tools/build_faiss.sh`) builds the exact upstream commit with the cmake line of
`exp/baselines/patches/faiss/README.md`, and all three targets build against it. `PAGE_BYTES=8192|16384` changes the
graph page size of the memory-constrained mode (Fig. 19). `make smoke` at the repo root runs the whole path on
synthetic data in about a minute.

## Where each design element lives (`src/bbq_hnsw.cpp`)

| Paper | Code |
|---|---|
| Sign codes, PGVector bit order (dim *i* → byte *i/8*, bit 7−*i*%8) | `pack_pgvector_sign_bits`, `adcbq_sign_packing.hpp` |
| §5.1 query LUT: 16 × int16 per 4 dims, per-query scale = 32767 / max block L1 | `PackedAsymBQDistanceComputer::set_query_fp32_*` |
| §5.1 SIMD ADC, 16 neighbours per AVX-512 batch | `distance_to_code_*`, `search_one_packed_inline` |
| §5.2 FP32-built graph, 1-bit storage | `build_fp_graph_bq_storage_index` (`--graph-build fp`); `--graph-build binary` for Fig. 8 |
| §5.3 calibrated selection C_τ(q) | `select_calibrated_threshold_rerank_candidates` (`--calibrated-threshold-rerank-tau`) |
| §5.3 calibration pool for fitting τ | `--candidate-only --no-rerank --candidates-out pool.csv` |
| §5.4 post-traversal batched O_DIRECT reads | `--fp-rerank-source odirect-uring --fp-rerank-qd N` |
| §5.4 overlap with the next query's traversal | `--fp-rerank-overlap-queries` |
| §6.5 paged graph under a DRAM budget, colocation (Fig 19) | `--paged-index-path --index-page-cache-mib`, `build_colocation_physical_rows` (`--colocation-*`) |

The paper configuration is `--graph-build fp --adc-mode int16 --lut-mode nibble --search-impl inline --m 24
--ef-construction 200`. `--adc-mode int16` and `--lut-mode nibble` are the defaults; `--adc-mode fp32-direct` is the
scalar FP32 control of the LUT ablation (Fig 7(b)). FP32 vectors for the SSD path are expected 4 KiB-aligned (`*.fp32.header4096.fbin`).

## Calibration (Theorem 1)

```bash
# 1. dump the candidate pool L(q) of m calibration queries with the frozen search configuration
build/bbq_hnsw ... --query cal.fbin --efs 256 --rerank-n 256 --candidate-only --no-rerank --candidates-out pool.csv
# 2. tau_hat = T_(l),  l = ceil((m+1)(1-rho))
python3 bbq/calibration/calibrate.py --pool pool.csv --queries cal.fbin --base base.fbin --ef 256 --target 0.99
# 3. serve
build/bbq_hnsw ... --efs 256 --rerank-n 256 --calibrated-threshold-rerank-tau <tau> \
    --fp-rerank-source odirect-uring --fp-rerank-path base.fp32.header4096.fbin
```

`calibrate.py` is a standalone port of `fit_pool_top10_conformal` (`exp/scripts/run_adcbq_vs_fp_hnsw_fullvec_ram.py`),
which produced the paper's thresholds. On the MS MARCO Qwen-1024 calibration pool (ef = 256, m = 1000, seed 11) it
returns τ = 1.63409 and mean R = 53.248, against τ = 1.63412 and mean R = 53.248 in the paper run. The pool CSV
stores ADC distances to 6 significant digits, which accounts for the gap in τ.
Calibration needs m ≥ 1/ρ − 1 queries (99 at target 0.99); otherwise it reports failure.
