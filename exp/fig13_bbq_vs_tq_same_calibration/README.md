# Fig 13 / Sec 6.3: BBQ vs TurboQuant-1bit under the same calibration (NQ, MS MARCO; Qwen-1024; T=1)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F13.`  (21 claims here) |
| Re-plot | `./exp/fig13_bbq_vs_tq_same_calibration/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig13_bbq_vs_tq_same_calibration/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_turboquant_calibrated_target099_nq_optimized_t1.py`
- `exp/scripts/(wraps`
- `exp/scripts/run_turboquant_calibrated_target099_main4_t1.py)`
- `exp/scripts/run_msmarco_qwen1024_calibrated_adcbq_turboquant_optimized_t1.py`
- `exp/scripts/(wraps`
- `exp/scripts/run_turboquant_calibrated_target099_main4_t1.py)`
- `exp/scripts/combine_nq_msmarco_calibrated_adcbq_turboquant.py`
- `exp/scripts/run_turboquant_calibrated_target099_main4_t1.py`
- `exp/scripts/--method`
- `exp/scripts/pq8m128`
- `exp/scripts/plot_nq_qwen1024_calibrated_adcbq_vs_tq_t1.py`
- `exp/scripts/--optimized-inline`
- `exp/fig13_bbq_vs_tq_same_calibration/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/faiss_pq/summary_t1.csv`
- `results/faiss_pq/summary_t1_nq_rebuilt_graph.csv`
- `results/summary_t1.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F13.1 | TurboQuant QPS, MS MARCO @0.9876 (ef=144) | 2060 |
| F13.2 | BBQ QPS, MS MARCO @0.9876 (ef=144) | 1809 |
| F13.3 | BBQ Recall@10, NQ | 0.9976 |
| F13.4 | TurboQuant Recall@10, NQ | 0.9973 |
| F13.5 | TurboQuant / BBQ QPS, MS MARCO (= `F13.1/F13.2`) | 1.14 |
| F13.6 | BBQ / TurboQuant QPS, NQ (= `R13.1/R13.2`) | 2.01 |
| F13.7 | TurboQuant / BBQ distance evals, NQ (= `R13.4/R13.3`) | 1.77 |
| F13.8 | BBQ Recall@10, MS MARCO ef=144 ('around 0.9876') | 0.9876 |
| F13.9 | TurboQuant Recall@10, MS MARCO ef=144 | 0.9875 |
| F13.10 | BBQ / Faiss PQ QPS, MS MARCO (Recall@10 around 0.99) (= `R13.5/R13.6`) | 1.73 |
| F13.11 | BBQ / Faiss PQ QPS, NQ (Recall@10 around 0.99) (= `R13.7/R13.8`) | 1.76 |
| F13.12 | BBQ / Faiss PQ QPS, NQ at higher recall (= `R13.1/R13.9`) | 3.4 |
| F13.13 | Faiss PQ Recall@10, NQ ef=1024 | 0.9971 |
| F13.14 | TurboQuant FP32 reads, NQ ef=1024 | 42.1 |
| F13.15 | Faiss PQ FP32 reads, NQ ef=1024 | 53.3 |
| F13.16 | BBQ FP32 reads, NQ ef=512 | 61.3 |
| F13.17 | Faiss PQ / BBQ distance evals, NQ (= `R13.10/R13.3`) | 1.79 |
| F13.18 | Faiss PQ distance evals, MS MARCO ef=320 | 6377 |
| F13.19 | BBQ distance evals, MS MARCO ef=320 | 6334 |
| F13.20 | Faiss PQ FP32 reads, MS MARCO ef=320 | 50.9 |
| F13.21 | BBQ FP32 reads, MS MARCO ef=320 | 54.4 |

## Notes

- The Faiss PQ8-M128 curves (`results/faiss_pq/`) come from `run_turboquant_calibrated_target099_main4_t1.py --method pq8m128`; NQ in its own file (`--graph-override`, `--result-tag nq_rebuilt_graph`). The PQ ratios compare equal efSearch (MS MARCO ef=320, 972.4 vs 561.1 QPS) or the quoted recall (NQ: BBQ ef=128 vs PQ ef=144, 1.76x; BBQ ef=512 vs PQ ef=1024, 3.40x).
- NQ '2.01x' compares BBQ at ef=512 (651 QPS, Recall@10 0.9976) with TurboQuant at ef=1024 (324 QPS, 0.9973). The reads and the 1.77x distance evaluations compare the same two points.
