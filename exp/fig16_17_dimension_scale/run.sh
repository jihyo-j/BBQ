#!/usr/bin/env bash
# Fig 16 / Fig 17 / Sec 6.5: four methods at T=1 (ADC-BQ per-ef pool-top10@0.99, TurboQuant TQ1+ with a calibration-
# selected fixed R, RaBitQ-1bit c16 + adaptive FP reads, RaBitQ-7bit c16 in RAM), M=24, efC=200, the 20-point
# efSearch sweep 64..1024, 3 rounds, 1,000 calibration queries (seed 11), the rest are the test queries.
#   Fig 16: NQ, Qwen3-Embedding-8B MRL widths 512/1,024/2,560/4,096 (256 is stored too)  -> nq_qwen8_mrl<d>
#   Fig 17: MS MARCO v2.1, Qwen3-Embedding-0.6B, 10M/50M/100M seeded-permutation prefixes -> msmarco_qwen1024_v2_<n>m
# Prerequisites: `make faiss workspace`, the conda envs of exp/envs/*.yml, the encoded corpora
# (`make data KEYS="..."`, see step 1), and about 2 TB free under $BBQ_DATA for the 100M arm.
# BBQ_CPU picks the CPU the searches are pinned to (default 39); PYTHON overrides the runner interpreter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PREP="${PREP_PYTHON:-${CONDA_ROOT}/bin/python}"                 # numpy only
PY="${PYTHON:-${CONDA_ROOT}/envs/rabitq-cfr/bin/python}"        # FAISS + the RaBitQ-Library binding
X=exp/experiment                                                # runners and binaries laid out by `make workspace`
W="${BBQ_WORK:-${BBQ_ROOT}/exp/experiment}"
R=exp/fig16_17_dimension_scale/results
CPU="${BBQ_CPU:-39}"
DIMS=(256 512 1024 2560 4096)
SCALES=(10m 50m 100m)

# 1. inputs: base/query/GT and the seed-11 split of every MRL width and every MS MARCO v2.1 prefix
"$PREP" exp/data_prep/prepare.py "${DIMS[@]/#/nq_qwen8_mrl}" "${SCALES[@]/#/msmarco_qwen1024_v2_}"

# 2. Fig 16: the four methods on every MRL width -> $BBQ_WORK/four_methods_scalability_mrl_t1/nq_mrl/<key>/summary_t1.csv
"$PY" "${X}/run_four_methods_series_t1.py" --campaign nq_mrl --dims "${DIMS[@]}" --cpu "${CPU}"

# 3. Fig 17: the four methods at 10M, 50M, 100M -> .../msmarco100m/<key>/summary_t1.csv
"$PY" "${X}/run_four_methods_series_t1.py" --campaign msmarco100m \
  --scales 10000000 50000000 100000000 --cpu "${CPU}"

# 4. the stored result files
for d in "${DIMS[@]}"; do
  mkdir -p "${R}/nq_mrl/nq_qwen8_mrl${d}"
  cp "${W}/four_methods_scalability_mrl_t1/nq_mrl/nq_qwen8_mrl${d}/summary_t1.csv" "${R}/nq_mrl/nq_qwen8_mrl${d}/"
done
for s in "${SCALES[@]}"; do
  mkdir -p "${R}/msmarco100m/msmarco_qwen1024_v2_${s}"
  cp "${W}/four_methods_scalability_mrl_t1/msmarco100m/msmarco_qwen1024_v2_${s}/summary_t1.csv" \
    "${R}/msmarco100m/msmarco_qwen1024_v2_${s}/"
done

# 5. the figures
PATH="${CONDA_ROOT}/bin:${PATH}" exp/fig16_17_dimension_scale/plot/regen.sh
echo "Fig 16/17 done: ${R}/, exp/fig16_17_dimension_scale/plot/"
