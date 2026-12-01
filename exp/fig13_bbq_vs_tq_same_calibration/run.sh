#!/usr/bin/env bash
# Fig 13 / Sec 6.3: BBQ vs TurboQuant-1bit under the same per-ef target-0.99 calibration (NQ, MS MARCO Qwen-1024;
# 1,000 calibration + held-out test queries, T=1 on CPU 39, 3 rounds), plus Faiss PQ8-M128 under that calibration.
# Prerequisites: `make faiss workspace` (BBQ binaries, patched Qdrant for the TurboQuant FFI; cargo).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
OUT=exp/fig13_bbq_vs_tq_same_calibration/results

# 1. inputs
python3 exp/data_prep/prepare.py nq_qwen06_1024 msmarco_qwen1024 dbpedia_qwen1024

# 2. NQ: TurboQuant (optimized inline search) and BBQ, calibrated and measured in alternation at every efSearch
"$PY" $X/run_turboquant_calibrated_target099_nq_optimized_t1.py --datasets nq_qwen06_1024 --paired-adcbq

# 3. MS MARCO: the same pairing
"$PY" $X/run_msmarco_qwen1024_calibrated_adcbq_turboquant_optimized_t1.py --paired-adcbq

# 4. the 80-row NQ + MS MARCO table of the figure
"$PY" $X/combine_nq_msmarco_calibrated_adcbq_turboquant.py

# 5. Faiss PQ8-M128 under the same calibration: MS MARCO (+ DBpedia), then NQ in its own result file
"$PY" $X/run_turboquant_calibrated_target099_main4_t1.py --method pq8m128 --datasets msmarco_qwen1024 dbpedia_qwen1024
NQ_GRAPH=$("$PY" -c "import sys; sys.path.insert(0, 'exp/scripts'); import run_v051_ssd_odirect_multidataset as r; print(r.DATASETS['nq_qwen06_1024'].adcbq_index)")
"$PY" $X/run_turboquant_calibrated_target099_main4_t1.py --method pq8m128 --datasets nq_qwen06_1024 \
  --graph-override "nq_qwen06_1024=${NQ_GRAPH}" --result-tag nq_rebuilt_graph

# 6. preview plot of the NQ pair (exp/experiment/figures/)
"$PY" $X/plot_nq_qwen1024_calibrated_adcbq_vs_tq_t1.py --optimized-inline

# 7. stored results and the figure
mkdir -p $OUT/faiss_pq
cp $X/nq_msmarco_calibrated_adcbq_turboquant_optimized_pair_t1/summary_t1.csv $OUT/summary_t1.csv
cp $X/faiss_pq_calibrated_target099_main4_t1/summary_t1.csv $OUT/faiss_pq/summary_t1.csv
cp $X/faiss_pq_calibrated_target099_main4_t1_nq_rebuilt_graph/summary_t1.csv $OUT/faiss_pq/summary_t1_nq_rebuilt_graph.csv
exp/fig13_bbq_vs_tq_same_calibration/plot/regen.sh
echo "Fig 13 done: $OUT, exp/fig13_bbq_vs_tq_same_calibration/plot/"
