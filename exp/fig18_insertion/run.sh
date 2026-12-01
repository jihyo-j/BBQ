#!/usr/bin/env bash
# Fig 18 / Sec 6.5: insertion of 10M/30M/50M/100M MS MARCO v2.1 rows into a 1M MS MARCO Qwen-1024 index, 32 threads.
# Prerequisites: `make faiss workspace` (BBQ dynamic binary with the TurboQuant baseline, Rust toolchain for
# exp/baselines/qdrant_tq_ffi), the conda envs of exp/envs/*.yml, and ~1 TB free under $BBQ_DATA.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/bin/python}"
X=exp/experiment                                   # runners and binaries laid out by `make workspace`
W="${BBQ_WORK:-${BBQ_ROOT}/exp/experiment}/dynamic_insert_101m"
mkdir -p "${W}"

# 1. inputs: the 1M base and the 100M MS MARCO v2.1 permutation (with the v2 doc dev queries)
"$PY" exp/data_prep/prepare.py msmarco_qwen1024 msmarco_qwen1024_v2_100m

# 2. registry key msmarco_qwen1024_dynamic_101m: combined 4 KiB-aligned 101M file, GT at 1M/11M/31M/51M/101M,
#    seed-11 split (1,000 calibration queries). Set BBQ_GT_DEVICE=cuda to compute the top-k on a GPU.
"$PY" "${X}/prepare_msmarco_qwen1024_101m_dynamic_inputs.py" --threads 32

# 3. BBQ online insertion with the 1M-base tau (+ the recalibrated full-rebuild run), RaBitQ-7bit centroid schedule
"$PY" "${X}/run_msmarco_qwen1024_101m_frozen_adc_and_rabitq.py"

# 4. RaBitQ-7bit C=16 online insertion / rebuild: the rabitq_* columns of frozen_adcbq_vs_rabitq_c16_comparison.csv
D="$("$PY" exp/scripts/bbq_data.py msmarco_qwen1024_dynamic_101m dir)"
B7="${W}/rabitq_b7_c16_random_independent_t32.csv"
if [[ ! -s "${B7}" ]]; then
  OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  "$PY" "${X}/rabitq_qwen3m_online_add_rebuild.py" \
    --base-train "${D}/base.fbin" \
    --larger-train "${D}/combined101m.fp32.header4096.fbin" \
    --query "$("$PY" exp/scripts/bbq_data.py msmarco_qwen1024_dynamic_101m split.test_query)" \
    --base-gt "$("$PY" exp/scripts/bbq_data.py msmarco_qwen1024_dynamic_101m split.test_gt)" \
    --selected-ids "${D}/new_100m_selected_ids.i64bin" \
    --stage-gt-dir "${D}/stage_gt" \
    --out "${B7}" \
    --dataset msmarco-qwen1024-v1-1m-plus-v2-100m-rabitq-b7-c16 \
    --insert-sizes 10000000 30000000 50000000 100000000 \
    --policy random --num-clusters 16 --rebuild-clusters 16 16 16 16 \
    --m 24 --ef-construction 200 --total-bits 7 --efs 64 128 256 512 1024 \
    --max-queries 1000 --rounds 1 --build-threads 32 --add-threads 32 --search-threads 32 \
    --independent-online-checkpoints --reuse-larger-as-raw-data
fi

# 5. RaBitQ-1bit C=16 with adaptive FP reads (the RaBitQ series of the figure)
"$PY" "${X}/run_msmarco_qwen1024_101m_rabitq_b1_adaptive_c16.py"

# 6. TurboQuant TQ1+ with fixed rerank R=60 (the TurboQuant series)
"$PY" "${X}/run_msmarco_qwen1024_101m_tq1_r60_dynamic.py"

# 7. join BBQ and RaBitQ-7bit C=16, copy the three result files, redraw the figure
"$PY" "${X}/make_dynamic_insert_101m_adcbq_frozen_vs_rabitq_c16.py"
R=exp/fig18_insertion/results
cp "${W}/frozen_adcbq_vs_rabitq_c16_comparison.csv" "${R}/"
cp "${W}/rabitq_b1_adaptive_c16_random_independent_t32.csv" "${R}/"
cp "${W}/tq1plus_r60_random_independent_t32.csv" "${R}/"
./exp/fig18_insertion/plot/regen.sh
echo "Fig 18 done: ${R}/, exp/fig18_insertion/plot/"
