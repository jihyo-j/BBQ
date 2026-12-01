#!/usr/bin/env bash
# Fig 14 / Sec 6.4: 4-KiB SSD pages per query vs Recall@10 for BBQ, TurboQuant-1bit, DiskANN (PQ, d/8 bytes) and
# DiskANN-RaBitQ on MS MARCO OpenAI-1536 and Qwen-1024, single thread, held-out test queries.
# The curves come from the Fig 9 measurements (exp/fig09_21_overall_t1/run.sh, run here when its outputs are missing)
# and from the BBQ I/O-mode run of Fig 15 (async batch + overlap).
# Prerequisites: `make faiss workspace`, the compared systems of exp/baselines/README.md, the conda envs of exp/envs/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
S=exp/scripts
W=exp/experiment                                 # runner outputs (results, logs; `make workspace`)
PY="$CONDA_ROOT/envs/rabitq-cfr/bin/python"
PLOT="$CONDA_ROOT/bin/python"                    # matplotlib (base env)
R=exp/fig14_page_io/results/page_io

# 1. inputs
python3 exp/data_prep/prepare.py msmarco_te3small1536 msmarco_qwen1024

# 2. Fig 9 measurements read here: DiskANN / DiskANN-RaBitQ at d/8 bytes (run_onebit_disk_baselines_t1.py),
#    TurboQuant on OpenAI-1536 (run_openai_beir_11methods_t1.py), and on MS MARCO Qwen-1024 the BBQ, TurboQuant R
#    sweep and DiskANN curves of the main matrix
need=(
  "$W/onebit_disk_baselines_t1/diskann/msmarco_qwen1024/diskann_classic/search_t1.csv"
  "$W/onebit_disk_baselines_t1/diskann/msmarco_qwen1024/diskann_rabitq_1bit_adaptive_fp/search_t1.csv"
  "$W/onebit_disk_baselines_t1/diskann/msmarco_te3small1536/diskann_classic/search_t1.csv"
  "$W/onebit_disk_baselines_t1/diskann/msmarco_te3small1536/diskann_rabitq_1bit_adaptive_fp/search_t1.csv"
  "$W/openai_beir_11methods_t1/four_methods/msmarco_te3small1536/tq_selected_r_heldout_t1.csv"
  "$W/diskveclab_full_matrix/calibrated_adcbq_pool_top10_target99_per_ef/summary_t1.csv"
  "$W/diskveclab_full_matrix/tq_rerank_pareto_uring/target99_max_qps_t1.csv"
  "$W/diskveclab_full_matrix/diskann/msmarco_qwen1024/diskann_classic/search_t1.csv"
  "$W/diskveclab_full_matrix/diskann/msmarco_qwen1024/diskann_rabitq_1bit_adaptive_fp/search_t1.csv"
)
for f in "${need[@]}"; do
  [[ -f $f ]] || { echo "missing $f: running exp/fig09_21_overall_t1/run.sh"; exp/fig09_21_overall_t1/run.sh; break; }
done

# 3. BBQ on OpenAI-1536 with the async-batch-overlap I/O mode (the same run as Fig 15)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" $S/run_bbq_calibrated_io_modes_t1.py --rounds 3 --cpu 39

# 4. page counts: MS MARCO Qwen-1024 four-method table (page_io_msmarco_4methods), then both panels
"$PLOT" $S/plot_msmarco_four_method_page_io.py
"$PLOT" $S/plot_page_io_text_embedding_3_small.py --campaign "$W/page_io_text_embedding_3_small_rerun" --reuse-existing
for f in normalized_page_io.csv operating_points.csv page_io.pdf page_io.png; do
  cp "$W/page_io_text_embedding_3_small_rerun/figure/$f" $R/$f
done

# 5. figure
exp/fig14_page_io/plot/regen.sh
echo "Fig 14 done: $R, exp/fig14_page_io/plot/"
