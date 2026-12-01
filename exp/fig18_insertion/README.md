# Fig 18 / Sec 6.5: incremental insertion 1M + 10M..100M (MS MARCO Qwen-1024; 32 threads)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F18.`  (12 claims here) |
| Re-plot | `./exp/fig18_insertion/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig18_insertion/run.sh

It runs, in order:

- `exp/scripts/prepare_msmarco_qwen1024_101m_dynamic_inputs.py`
- `exp/scripts/run_msmarco_qwen1024_101m_frozen_adc_and_rabitq.py`
- `exp/scripts/rabitq_qwen3m_online_add_rebuild.py`
- `exp/scripts/run_msmarco_qwen1024_101m_rabitq_b1_adaptive_c16.py`
- `exp/scripts/run_msmarco_qwen1024_101m_tq1_r60_dynamic.py`
- `exp/scripts/make_dynamic_insert_101m_adcbq_frozen_vs_rabitq_c16.py`

## Stored results

Result files behind the figure:

- `results/frozen_adcbq_vs_rabitq_c16_comparison.csv`
- `results/rabitq_b1_adaptive_c16_random_independent_t32.csv`
- `results/tq1plus_r60_random_independent_t32.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F18.1 | BBQ insertion time, 10M (s) | 521.7 |
| F18.2 | BBQ insertion time, 100M (s) | 5762.2 |
| F18.3 | RaBitQ-1bit insertion time, 10M (s) | 1073.5 |
| F18.4 | RaBitQ-1bit insertion time, 100M (s) | 8568.5 |
| F18.5 | insertion speedup vs RaBitQ-1bit, 10M (= `F18.3/F18.1`) | 2.06 |
| F18.6 | insertion speedup vs RaBitQ-1bit, 100M (= `F18.4/F18.2`) | 1.49 |
| F18.7 | BBQ Recall@10 after 100M | 0.9853 |
| F18.8 | RaBitQ-1bit Recall@10 after 100M | 0.9842 |
| F18.9 | TurboQuant Recall@10 after 100M | 0.9766 |
| F18.10 | TurboQuant Recall@10 at 10M | 0.9883 |
| F18.11 | BBQ min Recall@10 over checkpoints | 0.9849 |
| F18.12 | RaBitQ-1bit Recall@10 at 50M | 0.9878 |

## Notes

- Inserts of 10M, 30M, 50M and 100M vectors, each starting from the same 1M-vector index. `plot/make_insertion_scale_dat.py` builds `insertion_scale.dat`; the RaBitQ series is the 1-bit run (`rabitq_b1_adaptive_c16_random_independent_t32.csv`).
