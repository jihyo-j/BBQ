#!/usr/bin/env bash
# Fig 20 / Sec 6.5: BBQ vs DiskANN, SPANN and RaBitQ-SSD under equal index-memory budgets, MS MARCO Qwen-1024, T=1, 3 rounds over
# the 5,980 test queries (1,000 calibration queries, seed 11). Budgets are fractions of BBQ's in-RAM index (1-bit codes
# + HNSW graph); tau is fitted per efSearch (pool-top10 split-conformal, target 0.99); efSearch 80/128/256/512/1024.
# Prerequisites: `make faiss workspace` (builds experiment/adcbq_optimized/faiss_adcbq_hnsw_4k_{graph_slab_calibrated,
# graphonly_calibrated,equal_memory}), DiskANN with exp/baselines/patches/diskann/DiskANN.patch at
# $DISKANN_ROOT/build-rerank80, SPTAG at $SPTAG_ROOT, RaBitQ-SSD with exp/baselines/patches/rabitq-ssd/RaBitQ-SSD.patch
# at $RABITQ_SSD_ROOT (exp/baselines/README.md), and the
# encoded corpora (`make data KEYS="msmarco_qwen1024 nq_qwen06_1024"`).
# BBQ_CPUS / BBQ_BUILD_CPUS set the search / build CPU sets (default 36-39 / 0-23).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/bin/python}"
X=exp/experiment                                   # runners and binaries laid out by `make workspace`
W="${BBQ_WORK:-${BBQ_ROOT}/exp/experiment}/qwen1024_equal_dram_t1"
R=exp/fig20_equal_memory/results
CPUS=(--cpus "${BBQ_CPUS:-36-39}" --build-cpus "${BBQ_BUILD_CPUS:-0-23}")

# 1. inputs: base/query/GT and the seed-11 calibration/test split
"$PY" exp/data_prep/prepare.py msmarco_qwen1024 nq_qwen06_1024

# 2. budgets 25-200 % for ADC-BQ (graph+codes paged / codes in DRAM, with and without colocation), DiskANN-Classic
#    PQ128 and SPANN PQ128 + FP@80 (head ratios 0.05-0.4) on both datasets -> results/summary.csv
"$PY" "${X}/run_qwen1024_equal_dram_t1.py" --datasets msmarco_qwen1024 nq_qwen06_1024 \
  --methods adcbq adcbq_go diskann spann "${CPUS[@]}"
cp "${W}/summary.csv" "${R}/summary.csv"

# 3. the BBQ equal-memory layouts of Fig 20 at 25 % and 50 % (colocated adjacency paged with prefetch 8;
#    at 25 % the highest-level / highest-in-degree codes are pinned) -> results/bbq_eqmem/
"$PY" "${X}/run_qwen1024_equal_dram_t1.py" --datasets msmarco_qwen1024 --methods adcbq_eqmem "${CPUS[@]}"
for p in p025 p050; do
  mkdir -p "${R}/bbq_eqmem/msmarco_qwen1024/${p}"
  cp "${W}/msmarco_qwen1024/adcbq_eqmem/${p}/"ef*.{csv,log} "${R}/bbq_eqmem/msmarco_qwen1024/${p}/"
done

# 3b. RaBitQ-SSD B9 on MS MARCO: memdim 1024/512/448/256 on one IVF clustering (C=977), nprobe 1..977
#     -> its rows of results/summary.csv
"$PY" "${X}/run_qwen1024_equal_dram_t1.py" --datasets msmarco_qwen1024 --methods rabitq_ssd "${CPUS[@]}"
cp "${W}/summary.csv" "${R}/summary.csv"

# 4. the budget table of the figure (25 % and 50 % of the anchor)
"$PY" - "${W}/msmarco_qwen1024/budget_plan.json" "${R}/budget_plan.msmarco_qwen1024.csv" <<'PY'
import csv, json, sys
plan = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["budget_label", "ratio", "bytes", "mib", "anchor_bytes"])
    for label in ("p025", "p050"):
        b = plan["budgets"][label]
        w.writerow([label, b["ratio"], b["bytes"], b["mib"], plan["anchor_bytes"]])
PY

# 5. results/index_sizes.csv: BBQ / DiskANN / SPANN / RaBitQ-SSD index components from steps 2-3b
"$PY" "${X}/build_equal_memory_index_sizes.py" --out "${R}/index_sizes.csv"

# 6. results/bbq_eqmem_summary.csv and the figure
PATH="${CONDA_ROOT}/bin:${PATH}" exp/fig20_equal_memory/plot/regen.sh
echo "Fig 20 done: ${R}/, exp/fig20_equal_memory/plot/"
