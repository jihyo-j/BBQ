#!/usr/bin/env bash
# Fig 12 / Sec 6.3: calibration target sweep (0.90-0.995), fixed-R sweep, L_visit / L_select loss split and
# calibration-size sensitivity, MS MARCO Qwen-1024, ef=256, 1,000 calibration + 5,980 test queries, T=1 (CPU 46),
# exact FP32 refinement over O_DIRECT io_uring.
# Prerequisites: `make faiss workspace`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
R=$X/msmarco_qwen1024_calibration_analysis
OUT=exp/fig12_calibration/results

# 1. inputs
python3 exp/data_prep/prepare.py msmarco_qwen1024

# 2. candidate traces on both splits, threshold fits per target, physical SSD runs, per-query outcomes
"$PY" $X/run_msmarco_qwen1024_calibration_analysis.py --ef 256 --cpu 46 --result-root $R

# 3. optional (no stored result depends on it): repeated random calibration/test splits of the same-pool
#    calibration at ef=1024 with physical SSD runs; set WITH_SAME_POOL=1 to include it
if [[ "${WITH_SAME_POOL:-0}" == 1 ]]; then
  "$PY" $X/run_msmarco_same_pool_calibration_ssd.py
fi

# 4. stored results and the figure (plot/regen.sh also writes results/loss_split_target099.csv)
for f in target_sweep fixed_r_sweep per_query_target099 per_query_recall_groups_target099 \
         error_decomposition_target099 calibration_size_sensitivity; do
  cp $R/$f.csv $OUT/
done
exp/fig12_calibration/plot/regen.sh
echo "Fig 12 done: $OUT, exp/fig12_calibration/plot/"
