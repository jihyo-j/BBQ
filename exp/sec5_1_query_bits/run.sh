#!/usr/bin/env bash
# Sec 5.1: query-side bit-width sweep (2/4/8/16 bits, FP32 reference) with 1-bit database codes, calibrated ADC-BQ
# and RaBitQ-1bit c16 adaptive FP, NQ / Quora Qwen-1024, ef=256, held-out test queries, T=1 (CPU 44); then the same
# sweep with the LUT built from the integer query codes (faiss_fpgraph_packed_asym_bq_hnsw_intquery.cpp).
# Prerequisites: `make faiss workspace` (also builds adcbq_optimized/faiss_adcbq_hnsw_intquery), the RaBitQ-Library
# binding of the runners (exp/baselines/README.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"     # RaBitQ binding and faiss (python 3.11)
X=exp/experiment
R=$X/nq_quora_qwen1024_query_bitwidth_sweep_t1
OUT=exp/sec5_1_query_bits/results

# 1. inputs
python3 exp/data_prep/prepare.py nq_qwen06_1024 quora_qwen1024

# 2. quantized queries (dequantized to FP32), per-bit-width calibration, ADC-BQ and RaBitQ on the test queries
"$PY" $X/run_nq_quora_query_bitwidth_sweep_t1.py --cpu 44 --build-threads 24

# 3. ADC-BQ with the integer query-code LUT on the same query files
"$PY" $X/run_nq_quora_query_bitwidth_int_path_t1.py --cpu 44

# 4. stored results and the figure
cp $R/summary_t1.csv $R/fp32_saturation_t1.csv $R/query_improvement_transitions_t1.csv $OUT/
exp/sec5_1_query_bits/plot/regen.sh
echo "Sec 5.1 done: $OUT, exp/sec5_1_query_bits/plot/"
