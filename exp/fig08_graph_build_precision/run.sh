#!/usr/bin/env bash
# Fig 8 + Table 4: FP32-built vs 1-bit (Hamming)-built HNSW graph under the same ADC-BQ search (no rerank),
# MS MARCO and Quora Qwen-1024, all queries, T=1, 3 rounds; graph build times with 24 build threads.
# Prerequisites: `make faiss workspace`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
R=$X/msmarco_quora_qwen1024_graph_construction_precision
OUT=exp/fig08_graph_build_precision/results/graph_construction_precision

# 1. inputs
python3 exp/data_prep/prepare.py msmarco_qwen1024 quora_qwen1024

# 2. Table 4 build times: build each graph once from scratch (24 threads)
"$PY" $X/run_msmarco_quora_qwen1024_graph_construction_precision.py --measure-build-times --build-threads 24

# 3. Fig 8 / Table 4: Recall@10, QPS and distance evaluations over efSearch 32..1024 on both graphs
"$PY" $X/run_msmarco_quora_qwen1024_graph_construction_precision.py --rounds 3 --build-threads 24

# 4. stored results and the figure
mkdir -p $OUT/fresh_build_timing
cp $R/*.csv $R/summary.md $OUT/
cp $R/fresh_build_timing/*.build.csv $R/fresh_build_timing/*.wall_seconds.txt $OUT/fresh_build_timing/
exp/fig08_graph_build_precision/plot/regen.sh
echo "Fig 8 done: $OUT, exp/fig08_graph_build_precision/plot/"
