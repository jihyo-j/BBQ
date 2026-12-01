# Fig 22: Recall@10-QPS, 16 dataset-embedding configurations x 11 methods, 24 search threads

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F22.`  (16 claims here) |
| Re-plot | `./exp/fig22_overall_t24/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig22_overall_t24/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_full16_12methods_t24.py`
- `exp/scripts/run_four_methods_series_t1.py`
- `exp/scripts/run_openai_pq_opq_calibrated_selected_r_t1.py`
- `exp/scripts/run_diskveclab_full_matrix_diskann.py`
- `exp/scripts/run_nq_quora_spann_pipeann.py`
- `exp/scripts/run_diskveclab_full_matrix_mrq_rabitq_ssd.py`
- `exp/scripts/run_fp_hnsw_ram_main16_t1_t24.py`
- `exp/scripts/run_msmarco_bgem3_campaign.py`
- `exp/scripts/run_dbpedia_bgem3_campaign.py`
- `exp/scripts/build_latest_full16_11methods_t24_csv.py`
- `exp/scripts/build_bgem3_swap_rows.py`
- `exp/scripts/apply_bgem3_swap.py`
- `exp/fig22_overall_t24/plot/regen.sh`
- `exp/scripts/summarize_full16.py`

## Stored results

Result files behind the figure:

- `results/coverage_latest_t24.csv`
- `results/full16_summary_t24.csv`
- `results/recall_qps_all_latest_t24.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F22.1 | BBQ beats TurboQuant @0.99, 24 threads | 14 |
| F22.2 | configurations where both reach 0.99, 24 threads | 15 |
| F22.3 | BBQ thread speedup, median | 13.2 |
| F22.4 | FP32 HNSW thread speedup, median | 9.2 |
| F22.5 | BBQ QPS, NQ Qwen | 23062 |
| F22.6 | TurboQuant, NQ Qwen | 18193 |
| F22.7 | FP32 HNSW, NQ Qwen | 10126 |
| F22.8 | BBQ, Quora Qwen | 52083 |
| F22.9 | TurboQuant, Quora Qwen | 39510 |
| F22.10 | FP32 HNSW, Quora Qwen | 22032 |
| F22.11 | BBQ, MS MARCO Qwen | 21938 |
| F22.12 | DiskANN-PQ, MS MARCO Qwen | 899 |
| F22.13 | DiskANN-RaBitQ, MS MARCO Qwen | 857 |
| F22.14 | PipeANN, MS MARCO Qwen | 1124 |
| F22.15 | TurboQuant, DBpedia BGE | 4834 |
| F22.16 | BBQ, DBpedia BGE | 2772 |

## Notes

- `regen.sh` rebuilds the figure from `results/recall_qps_all_latest_t24.csv`. `results/full16_summary_t24.csv` carries the Appendix B numbers, including the median thread speedups against the single-thread table.
- MS MARCO BGE and DBpedia BGE are BGE-M3 (`msmarco_bgem3_1024`, `dbpedia_bgem3_1024`, exp/DATA.md). Every method was measured on them at T=1 and T=24 by `run_msmarco_bgem3_campaign.py` / `run_dbpedia_bgem3_campaign.py`; `build_bgem3_swap_rows.py` turns those outputs into table rows and `apply_bgem3_swap.py` puts them in place of the BGE rows (`msmarco_bge1024`, `dbpedia_bgel1024_beir400`) of every table here.
