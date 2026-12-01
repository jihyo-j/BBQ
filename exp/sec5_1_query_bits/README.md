# Sec 5.1: query-side bit-width sweep with 1-bit database codes (NQ / Quora Qwen-1024, ef=256, T=1)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F7.`  (2 claims here) |
| Re-plot | `./exp/sec5_1_query_bits/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/sec5_1_query_bits/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_nq_quora_query_bitwidth_sweep_t1.py`
- `exp/scripts/run_nq_quora_query_bitwidth_int_path_t1.py`
- `exp/scripts/faiss_fpgraph_packed_asym_bq_hnsw_intquery.cpp`
- `exp/scripts/(built`
- `exp/scripts/by`
- `exp/scripts/`make`
- `exp/scripts/workspace``
- `exp/scripts/as`
- `exp/sec5_1_query_bits/adcbq_optimized/faiss_adcbq_hnsw_intquery)`
- `exp/sec5_1_query_bits/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/fp32_saturation_t1.csv`
- `results/query_improvement_transitions_t1.csv`
- `results/summary_t1.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F7.1 | 8-bit query Recall@10, NQ ef=256 | 0.993 |
| F7.2 | 8-bit vs FP32 query gap (pp) (= `(R7.1-F7.1)*100`) | 0.2 |

## Notes

- Query bit-width sweep at efSearch 256: 8-bit queries reach Recall@10 0.9934 on NQ against 0.9956 with FP32 queries.
