# Fig 11 / Sec 6.3: ablation sym-BQ -> ADC-BQ -> fixed R=75 -> calibrated R(q), per-query reads (MS MARCO Qwen-1024)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F11.`  (22 claims here) |
| Re-plot | `./exp/fig11_ablation/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig11_ablation/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_faiss_exact_matched_budget_compare.py`
- `exp/scripts/--methods`
- `exp/scripts/symbq1`
- `exp/scripts/run_msmarco_qwen1024_recall_ablation_t1.py`
- `exp/scripts/run_msmarco_qwen1024_equal_pool_qd_ablation_t1.py`
- `exp/scripts/run_msmarco_qwen1024_calibration_analysis.py`
- `exp/fig11_ablation/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/equal_pool_qd_ablation/equal_pool_qd_fixed75_vs_calibrated.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool100.qd100.ef100.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool1024.qd1024.ef1024.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool120.qd120.ef120.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool140.qd140.ef140.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool160.qd160.ef160.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool180.qd180.ef180.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool200.qd200.ef200.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool220.qd220.ef220.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool240.qd240.ef240.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool256.qd256.ef256.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool320.qd320.ef320.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool512.qd512.ef512.csv`
- `results/equal_pool_qd_ablation/raw/calibrated.pool80.qd80.ef80.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool100.qd100.ef100.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool1024.qd1024.ef1024.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool120.qd120.ef120.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool140.qd140.ef140.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool160.qd160.ef160.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool180.qd180.ef180.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool200.qd200.ef200.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool220.qd220.ef220.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool240.qd240.ef240.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool256.qd256.ef256.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool320.qd320.ef320.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool512.qd512.ef512.csv`
- `results/equal_pool_qd_ablation/raw/fixed_r75.pool80.qd80.ef80.csv`
- `results/msmarco_qwen1024_recall_ablation_t1.csv`
- `results/per_query_recall_groups_target099.csv`
- `results/per_query_target099.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| I.8 | calibration reads fewer than fixed R=75, low end (%) | 26 |
| I.9 | calibration reads fewer than fixed R=75, high end (%) | 40.5 |
| F11.1 | sym-BQ Recall@10, ef=256 | 0.7231 |
| F11.2 | ADC-BQ Recall@10, ef=256 | 0.8031 |
| F11.3 | fixed R=75 Recall@10, ef=256 | 0.9917 |
| F11.4 | calibrated Recall@10, ef=256 | 0.9922 |
| F11.5 | calibrated FP32 reads, ef=256 | 54 |
| F11.6 | fixed R=75 QPS, ef=256 | 1109 |
| F11.7 | calibrated QPS, ef=256 | 1191 |
| F11.8 | calibrated reads fewer than R=75 (%) (= `(75-F11.5)/75*100`) | 28 |
| F11.9 | calibrated QPS gain (%) (= `(F11.7/F11.6-1)*100`) | 7.4 |
| F11.10 | QPS gain over the sweep, low end (%) | 2.7 |
| F11.11 | QPS gain over the sweep, high end (%) | 19.9 |
| F11.12 | share of queries with Recall@10=1.0 (%) | 94.25 |
| F11.13 | FP32 reads, Recall@10=1.0 group | 51.7 |
| F11.14 | FP32 reads, Recall@10=0.9 group | 84.8 |
| F11.15 | FP32 reads, Recall@10<=0.8 group | 120.2 |
| F11.16 | latency, Recall@10=1.0 group (ms) | 0.92 |
| F11.17 | latency, Recall@10<=0.8 group (ms) | 1.195 |
| F11.18 | latency, Recall@10=0.9 group (ms) | 1.1 |
| F11.19 | share of queries with Recall@10=0.9 (%) | 4.5 |
| F11.20 | share of queries with Recall@10<=0.8 (%) | 1.3 |

## Notes

- Panel (b) is built by `plot/make_recall_groups.py` from the per-query output of `run_msmarco_qwen1024_calibration_analysis.py` (`results/per_query_target099.csv`): 5,636 queries (94.25 %) with their full top-10, 51.7 / 84.8 / 120.2 FP32 reads and 0.920 / 1.100 / 1.195 ms.
- Fixed R=75 vs calibrated (1,109 vs 1,191 QPS; 26.0-40.5 % fewer reads and 2.7-19.9 % more QPS over the sweep) is the equal-pool / equal-queue-depth run in `results/equal_pool_qd_ablation/`.
