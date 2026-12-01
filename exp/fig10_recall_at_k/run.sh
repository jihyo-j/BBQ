#!/usr/bin/env bash
# Fig 10: Recall@k for k = 30 / 50 / 100 on NQ Qwen-1024 (held-out 2,452 test queries, T=1, 3 rounds):
# calibrated BBQ (per-ef pool-top-k conformal threshold, SSD refinement), TurboQuant TQ1+ (Pareto-selected fixed R),
# RaBitQ-1bit c16 (native adaptive FP), and in-memory FP32 HNSW on the same FP-built graph.
# Prerequisites: `make faiss workspace`, the RaBitQ-Library binding of the runners (exp/baselines/README.md).
# Searches are pinned to CPU 39 (SSD methods) and CPU 13 (in-memory HNSW), as in the paper runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"     # RaBitQ binding and faiss (python 3.11)
X=exp/experiment
OUT=exp/fig10_recall_at_k/results

# 1. inputs
python3 exp/data_prep/prepare.py nq_qwen06_1024

# 2. BBQ, TurboQuant and RaBitQ Recall@30/50/100 curves (calibration on the 1,000 calibration queries)
"$PY" $X/run_msmarco_quora_qwen1024_recall_k30_50_100_t1.py --rounds 3 --cpu 39 --build-threads 24

# 3. in-memory FP32 HNSW on the same graph; merges its curves into the CSV of step 2
"$PY" $X/run_nq_inmemory_fp_hnsw_recall_k30_50_100_t1.py

# 4. stored results and the figure
cp $X/nq_msmarco_qwen1024_recall_k30_50_100_t1/nq_msmarco_qwen1024_recall_k30_50_100_t1.csv \
  $OUT/nq_qwen1024_recall_k30_50_100_t1.csv
cp $X/nq_inmemory_fp_hnsw_recall_k30_50_100_t1/summary_t1.csv $OUT/inmemory_fp_hnsw_summary_t1.csv
cp $X/nq_inmemory_fp_hnsw_recall_k30_50_100_t1/nq_recall_k30_50_100_with_inmemory_fp.csv $OUT/
exp/fig10_recall_at_k/plot/regen.sh
echo "Fig 10 done: $OUT, exp/fig10_recall_at_k/plot/"
