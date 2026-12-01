#!/usr/bin/env bash
# Fig 7(b): scalar FP32 ADC vs int16 nibble-LUT ADC on the same graph and efSearch, Quora BGE-M3, all 10,000 queries,
# no calibration, no rerank, T=1 (pinned to CPU 44).
# Fig 7(a) is drawn from the Sec 2-3 harness output (exp/sec2_3_analysis/harness/work/msmarco_bgem3_perq.npz):
# run exp/sec2_3_analysis/run.sh first (or ./exp/fig07_adc_lut/remeasure_preserve.sh for that panel alone).
# Prerequisites: `make faiss workspace` (builds the LUT and the ADCBQ_FORCE_FP32_DIRECT_SCALAR binaries).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
R=$X/quora_bge1024_adcbq_scalar_vs_lut_no_calibration_t1
OUT=exp/fig07_adc_lut/results/quora_bge_m3

# 0. panel (a) input from the Sec 2-3 harness
NPZ=exp/sec2_3_analysis/harness/work/msmarco_bgem3_perq.npz
[[ -f $NPZ ]] || { echo "missing $NPZ: run exp/sec2_3_analysis/run.sh first" >&2; exit 1; }

# 1. inputs
python3 exp/data_prep/prepare.py quora_bge_m3_vanilla

# 2. Fig 7(b): both scorers on the common FP-built M=24/efC=200 graph, efSearch 80..1024, one round
"$PY" $X/run_nq_quora_qwen1024_adcbq_lut_no_calibration_t1.py --datasets quora_bge_m3_vanilla \
  --efs 80,128,256,512,1024 --rounds 1 --result-root $R

# 3. stored results and the figure (panel (a) needs the Sec 2-3 harness output, see above)
mkdir -p $OUT
cp $R/summary_t1.csv $R/paired_ef_comparison_t1.csv $OUT/
exp/fig07_adc_lut/plot/regen.sh
echo "Fig 7 done: $OUT, exp/fig07_adc_lut/plot/"
