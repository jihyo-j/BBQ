#!/usr/bin/env bash
# Fig 15 / Sec 6.4: calibrated BBQ with three exact-FP32 fetch paths -- sequential O_DIRECT, one io_uring batch per
# query, and that batch overlapped with the next query's traversal -- on MS MARCO Qwen-1024 and MS MARCO OpenAI
# text-embedding-3-small (held-out test queries, T=1 on CPU 39, 3 rounds, efSearch 64..1024).
# Prerequisites: `make faiss workspace`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
R=$X/bbq_calibrated_io_modes_t1
OUT=exp/fig15_io_modes/results

# 1. inputs
python3 exp/data_prep/prepare.py msmarco_qwen1024 msmarco_te3small1536

# 2. per-ef calibration on the 1,000 calibration queries, then the three I/O modes at every efSearch
"$PY" $X/run_bbq_calibrated_io_modes_t1.py --rounds 3 --cpu 39 --result-root $R

# 3. stored results and the figure
cp $R/summary_t1.csv $OUT/qwen1024_summary_t1.csv          # both datasets (the table the claims read)
cp $R/msmarco_te3small1536/summary_t1.csv $OUT/openai1536_summary_t1.csv
exp/fig15_io_modes/plot/regen.sh
echo "Fig 15 done: $OUT, exp/fig15_io_modes/plot/"
