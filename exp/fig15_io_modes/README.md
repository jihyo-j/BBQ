# Fig 15 / Sec 6.4: sequential vs async batch vs async batch + overlap SSD refinement (MS MARCO; T=1)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F15.`  (14 claims here) |
| Re-plot | `./exp/fig15_io_modes/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig15_io_modes/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_bbq_calibrated_io_modes_t1.py`
- `exp/fig15_io_modes/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/openai1536_summary_t1.csv`
- `results/qwen1024_summary_t1.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F15.1 | Sequential QPS, Qwen-1024 | 245.9 |
| F15.2 | Async Batch QPS, Qwen-1024 | 1362.6 |
| F15.3 | Async Batch + Overlap QPS, Qwen-1024 | 1502.6 |
| F15.4 | Sequential QPS, OpenAI-1536 | 376.9 |
| F15.5 | Async Batch QPS, OpenAI-1536 | 1898.3 |
| F15.6 | Async Batch + Overlap QPS, OpenAI-1536 | 2322.8 |
| F15.7 | batching speedup, Qwen (= `F15.2/F15.1`) | 5.54 |
| F15.8 | batching speedup, OpenAI (= `F15.5/F15.4`) | 5.04 |
| F15.9 | overlap gain, Qwen (%) (= `(F15.3/F15.2-1)*100`) | 10.3 |
| F15.10 | overlap gain, OpenAI (%) (= `(F15.6/F15.5-1)*100`) | 22.4 |
| F15.11 | Recall@10 of all three modes, Qwen-1024 ef=192 | 0.9901 |
| F15.12 | Recall@10 of all three modes, OpenAI-1536 ef=88 | 0.9902 |
| F15.13 | page reads per query, Qwen-1024 ef=192 | 53.4 |
| F15.14 | page reads per query, OpenAI-1536 ef=88 | 67.6 |

## Notes

- Claims use ef=192 (Qwen) / ef=88 (OpenAI), the first points at Recall@10 >= 0.99 (0.9901 / 0.9902 for all three modes).
