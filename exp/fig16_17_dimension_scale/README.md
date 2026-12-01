# Fig 16 (MRL dimension, NQ Qwen3-8B) + Fig 17 (scale 10M/50M/100M, MS MARCO Qwen-1024), Sec 6.5

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F16.`  (26 claims here) |
| Re-plot | `./exp/fig16_17_dimension_scale/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig16_17_dimension_scale/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_four_methods_series_t1.py`
- `exp/fig16_17_dimension_scale/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/msmarco100m/msmarco_qwen1024_v2_100m/summary_t1.csv`
- `results/msmarco100m/msmarco_qwen1024_v2_10m/summary_t1.csv`
- `results/msmarco100m/msmarco_qwen1024_v2_50m/summary_t1.csv`
- `results/nq_mrl/nq_qwen8_mrl1024/summary_t1.csv`
- `results/nq_mrl/nq_qwen8_mrl256/summary_t1.csv`
- `results/nq_mrl/nq_qwen8_mrl2560/summary_t1.csv`
- `results/nq_mrl/nq_qwen8_mrl4096/summary_t1.csv`
- `results/nq_mrl/nq_qwen8_mrl512/summary_t1.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F16.1 | BBQ QPS @>=0.995, 512D | 1178 |
| F16.2 | BBQ QPS @>=0.995, 4096D | 972 |
| F16.3 | BBQ FP32 reads, 512D | 97.5 |
| F16.4 | BBQ FP32 reads, 4096D | 23.4 |
| F16.5 | BBQ Recall@10 at ef=128, 512D | 0.9868 |
| F16.6 | BBQ Recall@10 at ef=128, 4096D | 0.9952 |
| F16.7 | BBQ max Recall@10, 4096D | 0.9988 |
| F16.8 | TurboQuant max Recall@10, 4096D | 0.999 |
| F16.9 | TurboQuant-1bit Recall@10 gain 512D->4096D at ef=128 (pp) (= `(R16.2-R16.1)*100`) | 0.27 |
| F16.10 | RaBitQ-1bit Recall@10 gain 512D->4096D at ef=128 (pp) (= `(R16.4-R16.3)*100`) | 0.42 |
| F16.11 | RaBitQ-7bit Recall@10 gain 512D->4096D at ef=128 (pp) (= `(R16.6-R16.5)*100`) | 0.52 |
| F16.12 | BBQ / TurboQuant @>=0.995, high end (512D) (= `F16.1/R16.7`) | 1.43 |
| F16.13 | BBQ / TurboQuant @>=0.995, low end (4096D) (= `F16.2/R16.8`) | 1.18 |
| F17.1 | BBQ QPS @>=0.99, 10M | 563 |
| F17.2 | BBQ QPS @>=0.99, 50M | 541 |
| F17.3 | BBQ QPS @>=0.99, 100M | 539 |
| F17.4 | QPS decline 10M -> 100M (%) (= `(1-F17.3/F17.1)*100`) | 4.3 |
| F17.5 | BBQ / TurboQuant @0.99, 100M (= `F17.3/R17.1`) | 1.98 |
| F17.6 | BBQ / RaBitQ-1bit @0.99, 100M (= `F17.3/R17.2`) | 9.59 |
| F17.7 | BBQ max Recall@10, 100M | 0.9944 |
| F17.8 | TurboQuant max Recall@10, 100M | 0.9931 |
| F17.9 | RaBitQ-1bit max Recall@10, 100M | 0.9923 |
| F17.10 | RaBitQ-7bit max Recall@10, 100M | 0.9849 |
| F17.11 | BBQ FP32 reads @0.99, 10M | 51.7 |
| F17.12 | BBQ FP32 reads @0.99, 100M | 71.5 |
| F17.13 | RaBitQ-7bit index size, 100M (GiB) (= `R17.3/1073741824`) | 105.1 |

## Notes

- Fig. 16 uses the DiskVecLab TurboQuant arm (`turboquant_tq1`).
- Fig. 17: TurboQuant's best QPS at Recall@10 >= 0.99 is 237 / 457 / 273 at 10M / 50M / 100M. The 105.1 GiB RaBitQ-7bit footprint is `index_bytes` in the 100M summary.
