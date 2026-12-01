# Fig 12 / Sec 6.3: calibration target sweep and L_visit / L_select loss split (MS MARCO Qwen-1024, ef=256)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F12.`  (11 claims here) |
| Re-plot | `./exp/fig12_calibration/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig12_calibration/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_msmarco_qwen1024_calibration_analysis.py`
- `exp/scripts/run_msmarco_same_pool_calibration_ssd.py`
- `exp/scripts/(only`
- `exp/scripts/with`
- `exp/scripts/WITH_SAME_POOL=1)`
- `exp/fig12_calibration/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/calibration_size_sensitivity.csv`
- `results/error_decomposition_target099.csv`
- `results/fixed_r_sweep.csv`
- `results/loss_split_target099.csv`
- `results/per_query_recall_groups_target099.csv`
- `results/per_query_target099.csv`
- `results/target_sweep.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F12.1 | mean FP32 reads at target 0.90 | 28.3 |
| F12.2 | mean FP32 reads at target 0.995 | 58.6 |
| F12.3 | pool top-10 preserved at target 0.99 | 0.9928 |
| F12.4 | extra reads 0.99 -> 0.995 (= `F12.2-R12.1`) | 4.6 |
| F12.5 | Recall@10 gain 0.99 -> 0.995 (= `R12.3-R12.2`) | 0.0002 |
| F12.6 | L_visit at target 0.99 | 0.0071 |
| F12.7 | L_select at target 0.99 | 0.0007 |
| F12.8 | total 1 - Recall@10 | 0.0078 |
| F12.9 | queries with traversal loss | 307 |
| F12.10 | queries with selection loss | 40 |
| F12.11 | traversal share of the loss (%) | 0.91 |

## Notes

- (a) the target sweep (reads 28.3 -> 58.6, pool preservation 0.9928 at target 0.99); (b) L_visit = 0.0071 (307 queries), L_select = 0.0007 (40 queries), 1 - Recall@10 = 0.0078, traversal share 91 % (`loss_split_target099.csv`, by `plot/make_loss_split.py`).
