# Fig 20 / Sec 6.5: BBQ vs DiskANN, SPANN and RaBitQ-SSD under equal index-memory budgets (25% / 50% of BBQ's 320.6 MiB index; MS MARCO Qwen-1024; T=1)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F20.`  (29 claims here) |
| Re-plot | `./exp/fig20_equal_memory/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig20_equal_memory/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_qwen1024_equal_dram_t1.py`
- `exp/scripts/build_equal_memory_index_sizes.py`
- `exp/scripts/summarize_equal_memory_bbq.py`
- `exp/fig20_equal_memory/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/bbq_eqmem/msmarco_qwen1024/p025/ef1024.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef1024.log`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef128.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef128.log`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef256.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef256.log`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef512.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef512.log`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef80.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p025/ef80.log`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef1024.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef1024.log`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef128.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef128.log`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef256.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef256.log`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef512.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef512.log`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef80.csv`
- `results/bbq_eqmem/msmarco_qwen1024/p050/ef80.log`
- `results/bbq_eqmem_summary.csv`
- `results/budget_plan.msmarco_qwen1024.csv`
- `results/index_sizes.csv`
- `results/summary.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F20.1 | BBQ compressed index (1-bit codes + HNSW graph), MiB | 320.6 |
| F20.2 | 25% budget, MiB | 80.1 |
| F20.3 | 50% budget, MiB | 160.3 |
| F20.4 | BBQ Recall@10 at ef_search=256 | 0.9897 |
| F20.5 | BBQ QPS at 50% memory, ef_search=256 | 224.7 |
| F20.6 | BBQ QPS at 25% memory, ef_search=256 | 76.5 |
| F20.7 | BBQ 50% / 25% QPS at ef_search=256 (= `F20.5/F20.6`) | 2.9 |
| F20.8 | DRAM code-access hit rate at 25% (ef_search=256) | 0.74 |
| F20.9 | share of 1-bit codes kept in DRAM at 25% | 0.572 |
| F20.10 | DiskANN PQ128 codes in DRAM, MiB | 123.1 |
| F20.11 | DiskANN cached graph nodes at 50% | 9300 |
| F20.12 | DiskANN node-cache hit ratio at 50%, L=80 | 0.076 |
| F20.13 | BBQ QPS at 50% memory, high recall (ef_search=1024) | 66.3 |
| F20.14 | BBQ Recall@10 at ef_search=1024 | 0.9945 |
| F20.15 | DiskANN QPS at 50% memory, L=1024 | 16.7 |
| F20.16 | DiskANN Recall@10 at 50% memory, L=1024 | 0.9934 |
| F20.17 | BBQ / DiskANN QPS at high recall, 50% memory (= `F20.13/F20.15`) | 4.0 |
| F20.18 | SPANN head index in DRAM (head ratio 0.4), MiB | 62.5 |
| F20.19 | SPANN maximum Recall@10 | 0.9848 |
| F20.24 | BBQ maximum Recall@10 at 25% memory (above 0.985, SPANN's maximum) | 0.9945 |
| F20.25 | RaBitQ-SSD in-DRAM index at 25% (memdim 448), MiB | 77.3 |
| F20.26 | RaBitQ-SSD in-DRAM index at 50% (memdim 512), MiB | 85.0 |
| F20.27 | RaBitQ-SSD QPS at 25% memory (memdim 448, nprobe=512) | 211.7 |
| F20.28 | RaBitQ-SSD Recall@10 at 25% memory (memdim 448, nprobe=512) | 0.9886 |
| F20.29 | RaBitQ-SSD / BBQ QPS at Recall@10 ~0.99, 25% memory (= `F20.27/F20.6`) | 2.8 |
| F20.30 | RaBitQ-SSD QPS at 50% memory (memdim 512, nprobe=512) | 199.4 |
| F20.31 | RaBitQ-SSD Recall@10 at 50% memory (memdim 512, nprobe=512) | 0.9896 |
| F20.32 | BBQ / RaBitQ-SSD QPS at Recall@10 0.990, 50% memory (= `F20.5/F20.30`) | 1.13 |
| F20.33 | RaBitQ-SSD maximum Recall@10 at 25% memory (below 0.994; only BBQ exceeds it) | 0.9931 |

## Notes

- Budgets are fractions of BBQ's in-RAM index (1-bit codes + HNSW graph, 336,166,998 B = 320.6 MiB; `results/budget_plan.msmarco_qwen1024.csv`): 25 % = 80.1 MiB, 50 % = 160.3 MiB. `results/index_sizes.csv` lists what each method keeps in DRAM (DiskANN PQ128 codes 123.1 MiB, SPANN head index 62.5 MiB at head ratio 0.4).
- BBQ (`run_qwen1024_equal_dram_t1.py --methods adcbq_eqmem`, binary built from `scripts/faiss_fpgraph_packed_asym_bq_hnsw_equal_memory.cpp`): LDG-colocated adjacency pages on SSD with the adjacency pages of the next 8 candidates prefetched. At 50 % all 1-bit codes are in DRAM with a 30 MiB adjacency cache. At 25 % the codes of 572,131 nodes (highest HNSW level, then level-0 in-degree) are pinned next to a 2 MiB adjacency cache and 128 code-page slots; the other codes are read from a flat code file with code-page lookahead. Raw outputs are in `results/bbq_eqmem/msmarco_qwen1024/{p025,p050}/ef<N>.{csv,log}`; `scripts/summarize_equal_memory_bbq.py` writes `results/bbq_eqmem_summary.csv` (the code-access hit rate comes from the `pinned_hit_ratio` lines of the logs).
- DiskANN (classic, PQ128 in DRAM, FP32 graph nodes on SSD, the rest of the budget as node cache; microsoft/DiskANN with `baselines/patches/diskann/DiskANN.patch`) and SPANN (PQ128 head index in DRAM, postings on SSD, FP32 rerank of 80) come from `results/summary.csv`, which also holds the other budgets (25-200 %), layouts and NQ rows of the same runner. DiskANN does not run at 25 %: its PQ codes alone exceed the budget. SPANN's head index fits both budgets, so its curve is the same in both panels.
- RaBitQ-SSD (B9: 1-bit code + 8 extra bits, IVF with C = 977, flat coarse quantizer; VectorDB-NTU/RaBitQ-SSD with `baselines/patches/rabitq-ssd/RaBitQ-SSD.patch`, `run_qwen1024_equal_dram_t1.py --methods rabitq_ssd`) keeps the first `memdim` dimensions of each 1-bit code in DRAM and reads the rest of the code and the extra bits from SSD (query depth 8). `memdim` is its memory knob: 1024, 512, 448 and 256 are measured (RaBitQ-SSD's k-means is randomly seeded; in the stored results 448 was built on a second clustering, the other three share one; `run.sh` builds all four on one), and `results/index_sizes.csv` lists each in-DRAM index (code prefix + IVF lists + centroids). Each panel uses one `memdim`, the fastest whose in-DRAM index fits the budget (448 = 77.3 MiB at 25 %, 512 = 85.0 MiB at 50 %; 1024 = 146.9 MiB also fits 50 % but is slower below Recall@10 0.99), at nprobe 128/256/384/512/977.
- Every search is single-threaded with 3 rounds over the 5,980 test queries (calibration split of Sec 6.1); QPS is the mean over rounds.
