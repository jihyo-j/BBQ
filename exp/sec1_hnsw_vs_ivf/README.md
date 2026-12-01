# Sec 1: HNSW vs IVF candidate generation at Recall@10 >= 0.99 (MS MARCO Qwen-1024, 1-bit ADC, T=1)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only I.`  (6 claims here) |
| Re-plot | `./exp/sec1_hnsw_vs_ivf/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/sec1_hnsw_vs_ivf/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/bbq_data.py`

## Stored results

Result files behind the figure:

- `results/README.md`
- `results/candidate_generation.csv`
- `results/first_measured_point_at_recall099.csv`
- `results/plain_full_rerank.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| I.1 | HNSW 1-bit distance evaluations at first point >= 0.99 (MS MARCO-1M, full-pool FP32 rerank; ef_search=192, printed 4,080) | 4080 |
| I.2 | HNSW Recall@10 at that point | 0.9907 |
| I.3 | IVF codes scanned per query at first point >= 0.99 (top-4,096 FP32 rerank) | 392078 |
| I.4 | IVF nprobe (of 977 lists) | 384 |
| I.5 | IVF Recall@10 at that point | 0.9914 |
| I.12 | IVF / HNSW distance evaluations at comparable recall ('approximately 96x') (= `I.3/I.1`) | 96 |

## Notes

- Plain candidate generation with 1-bit ADC and an FP32 rerank of the whole candidate list (HNSW: the ef-sized pool; IVF: the top 4,096 ADC candidates), no calibration. The first measured points at >= 0.99 are HNSW efSearch 192 (0.9907, 4,080 1-bit evaluations) and IVF nprobe 384 of 977 (0.9914, 392,078 codes) (`results/first_measured_point_at_recall099.csv`, the first rows >= 0.99 of `results/plain_full_rerank.csv`).
- IVF index: nlist 977, FP inner-product k-means, 25 iterations, 24 build threads. `run.sh` re-runs the HNSW side only; the IVF rows of `results/` are kept as stored.
