#!/usr/bin/env bash
# Fig 11 / Sec 6.3: Sym-BQ -> ADC-BQ -> fixed R=75 -> calibrated R(q) on one FP-built graph (MS MARCO Qwen-1024,
# 5,980 held-out test queries, T=1, 3 rounds), the equal-pool / equal-queue-depth fixed-vs-calibrated comparison,
# and (b) the per-query recall groups of the calibration analysis (target 0.99, ef=256).
# Prerequisites: `make faiss workspace` (BBQ binaries; the Faiss drivers need cargo for the Qdrant FFI).
# Searches are pinned to CPU 46 (ablation, calibration analysis) and CPU 39 (equal pool/QD), as in the paper runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
OUT=exp/fig11_ablation/results
EFS="80 100 120 140 160 180 200 220 240 256 320 512 1024"

# 1. inputs
python3 exp/data_prep/prepare.py msmarco_qwen1024

# 2. the Sym-BQ codec of the common graph
"$PY" $X/run_faiss_exact_matched_budget_compare.py --datasets msmarco_qwen1024 --methods symbq1

# 3. (a) the four ablation stages (fits the per-ef pool-top-10 calibration on the 1,000 calibration queries)
"$PY" $X/run_msmarco_qwen1024_recall_ablation_t1.py --efs $EFS --fixed-r 75 --rounds 3

# 4. fixed R=75 vs calibrated with candidate pool = queue depth = efSearch for both
"$PY" $X/run_msmarco_qwen1024_equal_pool_qd_ablation_t1.py --efs $EFS --fixed-r 75 --rounds 3

# 5. (b) per-query recall groups (the Fig 12 calibration analysis; reused when exp/fig12_calibration/run.sh ran)
"$PY" $X/run_msmarco_qwen1024_calibration_analysis.py --ef 256

# 6. stored results and the figure
mkdir -p $OUT/equal_pool_qd_ablation/raw
cp $X/msmarco_qwen1024_recall_ablation_t1/msmarco_qwen1024_recall_ablation_t1.csv $OUT/
cp $X/msmarco_qwen1024_equal_pool_qd_ablation_t1/equal_pool_qd_fixed75_vs_calibrated.csv $OUT/equal_pool_qd_ablation/
cp $X/msmarco_qwen1024_equal_pool_qd_ablation_t1/raw/*.csv $OUT/equal_pool_qd_ablation/raw/
cp $X/msmarco_qwen1024_calibration_analysis/per_query_target099.csv \
   $X/msmarco_qwen1024_calibration_analysis/per_query_recall_groups_target099.csv $OUT/
exp/fig11_ablation/plot/regen.sh
echo "Fig 11 done: $OUT, exp/fig11_ablation/plot/"
