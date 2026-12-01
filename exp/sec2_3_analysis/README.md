# Secs 2-3: memory/score geometry (Fig 2), candidate preservation and score geometry (Fig 3, Tables 2-3), long-tailed demand (Fig 4)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only S3.`  (47 claims here) |
| Re-plot | see `plot/` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/sec2_3_analysis/run.sh

It runs, in order:

- `exp/sec2_3_analysis/harness/src/measure.py`
- `exp/sec2_3_analysis/harness/src/add_arms.py`
- `exp/sec2_3_analysis/harness/src/kcurve.py`
- `exp/sec2_3_analysis/harness/src/dimsweep.py`
- `exp/sec2_3_analysis/harness/src/dimperq.py`
- `exp/sec2_3_analysis/harness/src/bitsvsdims.py`
- `exp/sec2_3_analysis/harness/src/levels.py`
- `exp/sec2_3_analysis/harness/src/export_fig4.py`
- `exp/sec2_3_analysis/harness/src/export_perq.py`
- `exp/sec2_3_analysis/harness/src/export_dimperq.py`
- `exp/sec2_3_analysis/harness/src/export_cq.py`
- `exp/sec2_3_analysis/harness/src/tables.py`
- `exp/sec2_3_analysis/tools/flatten_outputs.py`
- `exp/sec2_3_analysis/tools/sec3_derived.py`

## Stored results

Result files behind the figure:

- `results/sec3_derived.csv`
- `results/sec3_values.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| S3.1 | sym-BQ CandidateRecall@30, MS MARCO BGE-M3 | 0.848 |
| S3.2 | ADC-BQ CandidateRecall@30, MS MARCO BGE-M3 | 0.947 |
| S3.3 | sym-BQ p95 R*, MS MARCO BGE-M3 | 416 |
| S3.4 | ADC-BQ p95 R*, MS MARCO BGE-M3 | 99 |
| S3.5 | kappa at d=32 (Qwen3-8B MRL) | 0.782 |
| S3.6 | kappa at d=4096 | 0.958 |
| S3.7 | beta at d=32 | 0.17 |
| S3.8 | beta at d=4096 | 1.07 |
| S3.9 | sign-code alignment f, low end | 0.775 |
| S3.10 | sign-code alignment f, high end | 0.802 |
| T2.1 | p95 R* at 512 B/vector, BQ | 21 |
| T2.2 | p95 R* at 512 B/vector, PQ | 23 |
| T2.3 | p95 R* at 512 B/vector, SQ-4bit | 37 |
| T2.4 | p95 R* at 512 B/vector, SQ-8bit | 87 |
| T2.5 | p95 R* at 128 B/vector, BQ | 73 |
| T2.6 | p95 R* at 128 B/vector, PQ | 822 |
| T2.7 | p95 R* at 128 B/vector, SQ-4bit | 352 |
| T2.8 | p95 R* at 128 B/vector, SQ-8bit | 1596 |
| S3.11 | median R*, MS MARCO BGE-M3 | 23 |
| T3.1 | p95 R*, MS MARCO Qwen, sym_bq | 140 |
| T3.2 | p95 R*, MS MARCO Qwen, adc_bq | 47 |
| T3.3 | p95 R*, MS MARCO Qwen, adc_bq_c | 61 |
| T3.4 | p95 R*, MS MARCO Qwen, tq1 | 43 |
| T3.5 | p95 R*, MS MARCO Qwen, rabitq1 | 43 |
| T3.6 | p95 R*, MS MARCO Qwen, pq | 48 |
| T3.7 | p95 R*, MS MARCO Qwen, opq | 33 |
| T3.8 | p95 R*, MS MARCO Qwen, sq4 | 14 |
| T3.9 | p95 R*, MS MARCO BGE-M3, sym_bq | 416 |
| T3.10 | p95 R*, MS MARCO BGE-M3, adc_bq | 99 |
| T3.11 | p95 R*, MS MARCO BGE-M3, adc_bq_c | 148 |
| T3.12 | p95 R*, MS MARCO BGE-M3, tq1 | 112 |
| T3.13 | p95 R*, MS MARCO BGE-M3, rabitq1 | 89 |
| T3.14 | p95 R*, MS MARCO BGE-M3, pq | 81 |
| T3.15 | p95 R*, MS MARCO BGE-M3, opq | 44 |
| T3.16 | p95 R*, MS MARCO BGE-M3, sq4 | 15 |
| S3.18 | Spearman(eta, p95 R*), pooled (configuration, quantizer) | 0.957 |
| S3.19 | number of (configuration, quantizer) pairs | 133 |
| S3.20 | Spearman(eta, p95 R*), ADC-BQ only | 0.912 |
| S3.40 | p95 R*, MS MARCO BGE-M3 (per-query array) | 99 |
| S3.41 | p99 R*, MS MARCO BGE-M3 | 195 |
| S3.43 | query-level Spearman(eta, R*), ADC-BQ, ten Transformer configurations, low end | 0.48 |
| S3.44 | query-level Spearman(eta, R*), high end | 0.63 |
| S3.45 | query-level Spearman(kappa, R*), low end | -0.13 |
| S3.46 | query-level Spearman(kappa, R*), high end | 0.10 |
| S4.10 | candidates OPQ saves vs ADC-BQ (p95 R*), MS MARCO BGE-M3 (= `T3.10-T3.15`) | 55 |
| S3.47 | sym-BQ CandidateRecall@30, Quora BGE-M3 | 0.978 |
| S3.48 | ADC-BQ CandidateRecall@30, Quora BGE-M3 | 0.995 |

## Notes

- `harness/src` produces `harness/out/*.json` by exhaustive scoring of 20 configurations x up to 10 quantizers (plus the four text-embedding-3-large sets of Sec 3.2). Those JSON files are not stored: `results/sec3_values.csv` holds every value they contain (`tools/flatten_outputs.py`), and re-running `harness/src` writes them again. `harness/work/*_perq.npz` (6.6 MB) holds the per-query R* arrays behind Figs 3-4 and the Sec 3.3 quantiles. `plot/` holds the gnuplot sources of Figs 1-4 and of the capacity / exact_re / profile panels. The export scripts write their tables into it (`export_fig4.py`, `export_dimperq.py`, `export_cq.py` -> `plot/fig3/`; `export_perq.py` -> `plot/fig4/`) and reproduce the stored `.dat` files byte for byte from a re-run `harness/out` and `harness/work`. Inputs come from the dataset registry (`exp/scripts/bbq_data.py`); outputs default to `harness/out` / `harness/work` (override with `BBQETA_OUT`, `BBQETA_WORK`, `BBQETA_PLOT`, `BBQETA_GP`; see the docstring of `harness/src/common.py`).
- Sources: CandidateRecall / R* / kappa / nu / eta per configuration and quantizer = `harness/out/<corpus>_<enc>.json` (`src/measure.py`, `src/add_arms.py`); Fig 3(a) z(r) and 3(b) p95 R*(k) = `src/export_fig4.py`; Fig 3(c) MRL ladder = `out/dimsweep_msmarco_qw8.json` (`src/dimsweep.py`); Fig 3(d) = `out/dimperq_msmarco_qw8.json` (`src/dimperq.py`, `src/export_dimperq.py`); R*(k) up to k = 100 (`plot/fig3b_smooth`) = `out/kcurve_*.dat` (`src/kcurve.py`); Table 2 = `out/bitsvsdims.txt` (`src/bitsvsdims.py`); Fig 4 = `src/export_perq.py`.
- Two tables feed verify: `tools/flatten_outputs.py` copies every harness value into `results/sec3_values.csv`; `tools/sec3_derived.py` (needs scipy) recomputes, with the harness's own functions, what the harness prints but does not store: the eta Spearman of `src/tables.py` `diagnostics()`, per-query median / p95 / p99 R*, and the `src/levels.py` decomposition, into `results/sec3_derived.csv`.
- The sweep has 20 configurations, two of them OpenAI ada-002 (`msmarco_ada2`, `dbpedia_ada2`). The Sec 3 statistics are over the other 18: `tools/sec3_derived.py` writes both scopes (`eta.*` / `levels.7settings.*` over all 20, `eta.paper.*` / `levels.paper.*` without ada-002), and the claims use the latter.
