#!/usr/bin/env bash
# Fig 19 / Sec 6.5: ADC-BQ graph-page colocation under constrained DRAM.
# MS MARCO text-embedding-3-small (msmarco_te3small1536), efSearch=256, 24 threads, 4/8/16 KiB graph pages,
# page cache = 10/25/50/75% of the 4 KiB baseline footprint, baseline vs. LDG-colocated layout,
# tau fitted at ef=256 on the 1,000 calibration queries, measured on the 5,980 test queries;
# one discarded warm-up process + 3 measured fresh processes per configuration.
# Prerequisites: `make faiss workspace` (builds experiment/adcbq_optimized/faiss_adcbq_hnsw_{4k,8k,16k}_graph_batchcache_calibrated)
# and the encoded corpus (`make data KEYS="msmarco_te3small1536"`).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
OUT=exp/fig19_colocation/results/msmarco_te3small1536_adcbq_colocation_ef256_t24

# 1. inputs: base/query/GT and the seed-11 calibration/test split
"$PY" exp/data_prep/prepare.py msmarco_te3small1536

# 2. FP graph (M=24, efC=200), tau_256, the 4/8/16 KiB baseline and colocated layouts, and the 96 search processes
#    -> $BBQ_WORK/msmarco_te3small1536_adcbq_colocation_ef256_t24/
"$PY" exp/scripts/run_msmarco_te3small1536_adcbq_colocation.py

# 3. paired comparison + the Fig 19 table (mean QPS of the 3 measured processes per configuration)
"$PY" exp/scripts/plot_msmarco_te3small1536_adcbq_colocation.py \
  --fig19-csv "${OUT}/msmarco_openai1536_adcbq_calibrated_4k8k16k_ef256.csv"

# 4. the figure
PATH="$(dirname "$PY"):${PATH}" exp/fig19_colocation/plot/regen.sh
echo "Fig 19 done: ${OUT}/, exp/fig19_colocation/plot/"
