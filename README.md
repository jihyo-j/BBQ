# BBQ: Blessing ANN Search with Binary Quantization on Transformer Embeddings

Artifact for the PVLDB Experiment, Analysis & Benchmark paper.

**Paper:** [paper/paper.pdf](paper/paper.pdf), the version with Appendix A (calibration procedure and proof of
Theorem 1) and Appendix B (Figs 21-22).

BBQ keeps two things in DRAM: sign-only 1-bit codes and an HNSW graph built with FP32 distances. It traverses the
graph with asymmetric distance computation, scoring the FP32 query against the 1-bit codes through a compact SIMD
lookup table. After traversal it reranks a calibrated, per-query set of candidates, reading their FP32 vectors from
SSD in a single `io_uring` batch.

```
bbq/   the system: ADC-BQ HNSW search, calibration, SSD rerank, online insertion, colocation  -> bbq/README.md
exp/   every experiment of Secs 1-6 and Appendix B: results, runners, figures, a claim checker -> exp/README.md
paper/ the paper with its appendices (calibration proof, Figs 21-22)                       -> paper/README.md
```

## Quick start

```bash
git clone https://github.com/jihyo-j/BBQ.git && cd BBQ

make verify    # check the paper's numbers against the stored results (seconds; needs only g++)
make plots     # re-draw Figs 5 and 7-22 from the stored results (gnuplot >= 5.4, python3 + numpy)

make faiss     # fetch and build upstream FAISS 46def469 (AVX2) into third_party/faiss (a few minutes)
               # needs OpenBLAS: `apt install libopenblas-dev`, or first `export BLAS_LIB=<dir holding libopenblas.so>`
make test      # AVX-512 sign-packing unit test
make smoke     # ~1 min, no dataset needed: build BBQ, search, calibrate tau, serve with R(q), then read FP32 from SSD

make workspace # build the runners' binaries and the compared systems' dependencies into exp/experiment/
make data      # download the cited corpora (BEIR, ANN-Benchmarks, MS MARCO v2.1), encode them, write $BBQ_DATA (exp/DATA.md)
make reproduce # re-run every experiment: exp/<figure>/run.sh, one per figure
```

`make smoke` runs the whole BBQ path on a 20k-vector synthetic corpus and prints, for example:

```
== 1. ADC-BQ traversal, no rerank vs fixed R=40
ef=128 round=1/1 recall@10=0.557
ef=128 round=1/1 recall@10=0.939
== 2. calibration pool (1000 queries) -> tau
tau = 1.0663265221384595
== 3. calibrated query-adaptive rerank
recall@10=0.9965 ... adaptive_rerank_mean=80.475 min=36 p95=120 p99=127.01 max=128
== 4. same calibrated rerank, FP32 vectors read from disk with O_DIRECT (Fig. 15 modes)
sequential           Recall@10=0.9965  QPS=   111.6  4KiB pages/query=80.5
async-batch          Recall@10=0.9965  QPS=  1352.5  4KiB pages/query=80.5
async-batch+overlap  Recall@10=0.9965  QPS=  1440.1  4KiB pages/query=80.5
calibrated: Recall@10 = 0.9965, mean R(q) = 80.5 (min 36, max 128)
SMOKE OK
```

The graph is built with 8 threads, so recall and mean R(q) can differ slightly between runs; QPS depends on the machine. Step 4 needs a filesystem that supports `O_DIRECT`
(not tmpfs); set `SMOKE_DIR` to move its files.

## Paper -> experiment

[`exp/MATRIX.md`](exp/MATRIX.md) maps each figure, table and text result to a directory under `exp/`. Each
directory has a `run.sh` that re-runs it, and a README naming the runner scripts, the stored result files and the claims
checked against them.
[`exp/README.md`](exp/README.md) describes the three levels of reproduction (check numbers, re-draw figures, re-run),
and [`exp/DATA.md`](exp/DATA.md) the datasets, which are not part of the repository, with the
[references](exp/DATA.md#references) for every corpus and encoder.

## Requirements

| Step | Needs |
|---|---|
| `make verify` | a C++17 compiler |
| `make plots` | gnuplot >= 5.4 with the Liberation Sans font, python3 with numpy |
| `make faiss` | git, cmake >= 3.24, OpenMP, OpenBLAS (Ubuntu: `apt install libopenblas-dev`; or set `BLAS_LIB` to a directory holding `libopenblas`) |
| `make test`, `make smoke` | Linux, g++ >= 11, liburing (`liburing-dev`), an AVX-512 CPU, python3 with numpy |
| `make data` | the conda env of `exp/envs/encode.yml`, a GPU for the Hugging Face encoders, `OPENAI_API_KEY` for the text-embedding-3 rows |
| Re-running the paper's experiments | the testbed and datasets described in `exp/README.md` and `exp/DATA.md` |

If `make faiss` stops at the CMake step with `Could NOT find BLAS (missing: BLAS_LIBRARIES)`, OpenBLAS is not on the
default library path. Install it (`apt install libopenblas-dev`), or point `BLAS_LIB` at a directory holding
`libopenblas.so`, e.g. a conda environment's `lib/`, and build again from a clean CMake cache:

```bash
export BLAS_LIB=$CONDA_PREFIX/lib     # any directory holding libopenblas.so
rm -rf third_party/faiss/build        # drop the cache of the failed configure
make faiss
```

Keep `BLAS_LIB` exported for `make bbq`, `make test`, `make smoke` and `make workspace`: the BBQ build links against it
and records it in the binaries' rpath.

All locations (FAISS, compared systems, datasets) are set in [`exp/env.sh`](exp/env.sh) and default to `third_party/`
and `data/` inside the repository; export a variable (e.g. `BBQ_DATA`) before `source exp/env.sh` to override it.
