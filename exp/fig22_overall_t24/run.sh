#!/usr/bin/env bash
# Fig 22: Recall@10-QPS of 11 methods on the 16 configurations of Table 5 with 24 search threads.
# Every runner is restartable; measurements shared with Figs 9/21 (FP32 HNSW, BGE-M3 campaigns, the d/8 Faiss backfill)
# are reused when exp/fig09_21_overall_t1/run.sh has already produced them.
# Prerequisites: `make faiss workspace`, the compared systems of exp/baselines/README.md, the conda envs of
# exp/envs/, and the testbed of exp/README.md (NVMe SSD under $BBQ_DATA, CPUs 39.. free for pinned search threads).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
S=exp/scripts
W=exp/experiment                                 # runner outputs (results, logs; `make workspace`)
PY="$CONDA_ROOT/envs/rabitq-cfr/bin/python"
R=exp/fig22_overall_t24/results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. inputs of the 16 configurations
python3 exp/data_prep/prepare.py \
  msmarco_te3small1536 msmarco_bgem3_1024 msmarco_qwen1024 msmarco_e5mistral4096 \
  dbpedia_te3small1536 dbpedia_bgem3_1024 dbpedia_qwen1024 dbpedia_e5mistral4096 \
  quora_te3small1536 quora_bge_m3_vanilla quora_qwen1024 quora_e5mistral4096 \
  nq_te3small1536 nq_bge_m3_vanilla nq_qwen06_1024 nq_e5mistral4096

# 2. T=24 on the 14 configurations other than MS MARCO / DBpedia BGE-M3: BBQ, TurboQuant, RaBitQ 1/7-bit, Faiss PQ/OPQ
#    (d/8), DiskANN-PQ, DiskANN-RaBitQ, PipeANN, RaBitQ-SSD
"$PY" $S/run_full16_12methods_t24.py --rounds 3 --pilot-rounds 1 --cpu 39

# 3. FP32 HNSW in RAM (T=1 and T=24, same graphs)
"$PY" -u $S/run_fp_hnsw_ram_main16_t1_t24.py --rounds 3 --start-cpu 39 --poll-seconds 60

# 4. MS MARCO and DBpedia BGE-M3: every method at T=1 and T=24
"$PY" $S/run_msmarco_bgem3_campaign.py --rounds 3 --pilot-rounds 1 --cpu 39
"$PY" $S/run_dbpedia_bgem3_campaign.py --rounds 3 --pilot-rounds 1 --cpu 39

# 5. table: 14 configurations x 11 methods, then the BGE-M3 rows
"$PY" $S/build_latest_full16_11methods_t24_csv.py
"$PY" $S/build_bgem3_swap_rows.py
cp "$W/latest_full16_11methods_t24/recall_qps_all_latest_t24.csv" $R/recall_qps_all_latest_t24.csv
cp "$W/latest_full16_11methods_t24/coverage_latest_t24.csv" $R/coverage_latest_t24.csv
"$PY" $S/apply_bgem3_swap.py exp fig22_overall_t24/results/recall_qps_all_latest_t24.csv

# 6. figure and summary (thread speedups use exp/fig09_21_overall_t1/results/recall_qps_as_printed_t1.csv)
exp/fig22_overall_t24/plot/regen.sh
echo "Fig 22 done: exp/fig22_overall_t24/results/, plot/"
