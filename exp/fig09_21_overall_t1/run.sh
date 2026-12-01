#!/usr/bin/env bash
# Figs 9 and 21: single-thread Recall@10-QPS of 11 methods on the 16 configurations of Table 5, plus the BBQ fixed-R
# curve of plot_fixedR/.  Every runner is restartable: completed measurements are reused, so the script can be
# re-run after an interruption.  The measurements also feed Fig 14 (exp/fig14_page_io/run.sh) and, through the
# FP32-HNSW and BGE-M3 runs (T=1 and T=24), Fig 22 (exp/fig22_overall_t24/run.sh).
# Prerequisites: `make faiss workspace`, the compared systems of exp/baselines/README.md, the conda envs of
# exp/envs/, and the testbed of exp/README.md (NVMe SSD under $BBQ_DATA, CPUs 39.. free for pinned search threads).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
S=exp/scripts
W=exp/experiment                               # runner outputs (results, logs; `make workspace`)
PY="$CONDA_ROOT/envs/rabitq-cfr/bin/python"     # runners and campaigns
SYS=/usr/bin/python3                            # DiskANN / SPANN / Elasticsearch launchers (system CPython 3.12)
PLOT="$CONDA_ROOT/bin/python"                   # matplotlib (base env)
R=exp/fig09_21_overall_t1/results

MAIN16="msmarco_te3small1536 msmarco_bgem3_1024 msmarco_qwen1024 msmarco_e5mistral4096
  dbpedia_te3small1536 dbpedia_bgem3_1024 dbpedia_qwen1024 dbpedia_e5mistral4096
  quora_te3small1536 quora_bge_m3_vanilla quora_qwen1024 quora_e5mistral4096
  nq_te3small1536 nq_bge_m3_vanilla nq_qwen06_1024 nq_e5mistral4096"
# The main matrix: every configuration except the four OpenAI ones (run_openai_beir_11methods_t1.py) and the
# MS MARCO / DBpedia BGE-M3 ones (run_{msmarco,dbpedia}_bgem3_campaign.py).
MATRIX10="nq_bge_m3_vanilla nq_qwen06_1024 nq_e5mistral4096 quora_bge_m3_vanilla quora_qwen1024 quora_e5mistral4096
  msmarco_qwen1024 msmarco_e5mistral4096 dbpedia_qwen1024 dbpedia_e5mistral4096"
csv() { echo $* | tr ' ' ','; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. inputs: base/query vectors, exact GT and the seed-11 calibration/test splits of the 16 configurations
python3 exp/data_prep/prepare.py $MAIN16
"$PY" $S/diskveclab_full_matrix.py                       # experiment/diskveclab_full_matrix/split_manifest.csv

# 2. main matrix (MATRIX10, T=1): BBQ, TurboQuant-1bit R sweep, Faiss PQ/OPQ (M=128 = d/8 at 1024-D) R sweep,
#    RaBitQ-7bit RAM, HNSW-RaBitQ-1bit adaptive, RaBitQ-SSD (+ MRQ on NQ BGE), DiskANN, SPANN, PipeANN,
#    SPANN-RaBitQ, Elasticsearch BBQ
"$PY" $S/run_diskveclab_full_matrix_adcbq_pool_top10_per_ef.py --datasets $MATRIX10
DISKVECLAB_DATASETS=$(csv $MATRIX10) "$PY" $S/run_diskveclab_tq_rerank_pareto_uring.py
DISKVECLAB_DATASETS=$(csv $MATRIX10) "$PY" $S/run_diskveclab_pq_opq_rerank_pareto_uring.py
"$PY" $S/run_diskveclab_full_matrix_rabitq7.py --datasets $MATRIX10 --rounds 1
"$PY" $S/run_diskveclab_full_matrix_rabitq1_adaptive.py --datasets $MATRIX10
"$PY" $S/run_diskveclab_full_matrix_mrq_rabitq_ssd.py --datasets $MATRIX10 --methods rabitq --rounds 1 --build-threads 20
"$PY" $S/run_diskveclab_full_matrix_mrq_rabitq_ssd.py --datasets nq_bge_m3_vanilla --methods mrq --rounds 1
"$SYS" $S/run_diskveclab_full_matrix_all.py --datasets $MATRIX10 \
  --methods diskann spann_pipeann spann_rabitq elasticsearch --rounds 1
# -> experiment/diskveclab_full_matrix/recall_qps_selected_dataset_r_tq_pq_opq_no_pipeann_12methods_16datasets_t1.csv
"$PLOT" $S/plot_diskveclab_full_matrix_all_methods_recall_qps.py --profile tuned-r-no-pipeann

# 3. DiskANN-PQ, DiskANN-RaBitQ, SPANN-PQ and PipeANN at d/8 bytes per vector (14 configurations, 3 rounds)
"$PY" $S/run_onebit_disk_baselines_t1.py --rounds 3 --build-threads 24

# 4. OpenAI text-embedding-3-small: BBQ, TurboQuant, RaBitQ 1/7-bit, Faiss PQ/OPQ, RaBitQ-SSD, Elasticsearch
#    (DiskANN / SPANN / PipeANN are reused from step 3)
"$PY" $S/run_openai_beir_11methods_t1.py --rounds 3 --pilot-rounds 1 --build-threads 24 --cpu 39 \
  --datasets msmarco_te3small1536 dbpedia_te3small1536
"$PY" $S/run_openai_beir_11methods_t1.py --rounds 3 --pilot-rounds 1 --build-threads 24 --cpu 39 \
  --datasets quora_te3small1536 nq_te3small1536 --result-root "$W/openai_nq_quora_12methods_t1"

# 5. Faiss PQ/OPQ with exactly d/8-byte codes where d != 1024 (R chosen on the calibration queries)
DISKVECLAB_DATASETS=msmarco_te3small1536,dbpedia_te3small1536,msmarco_e5mistral4096,dbpedia_e5mistral4096,quora_e5mistral4096,nq_e5mistral4096 \
  "$PY" $S/run_openai_pq_opq_calibrated_selected_r_t1.py --rounds 3 --pilot-rounds 1 --build-threads 24 \
  --search-threads 1 --cpu 39 --result-root "$W/faiss_pq_opq_d8_main_non1024_t1"

# 6. FP32 HNSW in RAM on the same FP-built graphs (14 configurations, T=1 and T=24)
"$PY" -u $S/run_fp_hnsw_ram_main16_t1_t24.py --rounds 3 --start-cpu 39 --poll-seconds 60

# 7. MS MARCO and DBpedia BGE-M3: every method at T=1 and T=24
"$PY" $S/run_msmarco_bgem3_campaign.py --rounds 3 --pilot-rounds 1 --cpu 39
"$PY" $S/run_dbpedia_bgem3_campaign.py --rounds 3 --pilot-rounds 1 --cpu 39

# 8. tables: d/8 baselines -> 10 methods -> + FP32 HNSW -> BGE-M3 rows; and the 12-method table with SPANN-PQ and
#    Elasticsearch BBQ, which the figures omit (results/with_spann_es/)
"$PY" $S/build_onebit_t1_combined_csv.py --strict
"$PY" $S/build_latest_full16_10methods_t1_csv.py
"$PY" $S/build_latest_full16_10methods_t1_csv.py --with-spann-es
"$PY" $S/build_latest_full16_11methods_t1_csv.py
"$PY" $S/build_bgem3_swap_rows.py
cp "$W/latest_full16_11methods_t1/recall_qps_all_latest_t1.csv" $R/recall_qps_as_printed_t1.csv
cp "$W/latest_full16_11methods_t1/coverage_latest_t1.csv" $R/coverage_latest_t1.csv
mkdir -p $R/with_spann_es
cp "$W/latest_full16_12methods_t1/recall_qps_t1.csv" $R/with_spann_es/recall_qps_t1.csv
cp "$W/latest_full16_12methods_t1/coverage_t1.csv" $R/with_spann_es/coverage_t1.csv
"$PY" $S/apply_bgem3_swap.py exp fig09_21_overall_t1/results/recall_qps_as_printed_t1.csv \
  fig09_21_overall_t1/results/with_spann_es/recall_qps_t1.csv
cp "$W/diskveclab_full_matrix/mrq_rabitq_ssd/summary_t1.csv" $R/mrq_rabitq_ssd_summary_t1.csv

# 9. BBQ fixed-R sweep of Fig 9 (reads the per-ef calibrations of steps 2, 4, 7 and the ef grid of step 8)
"$PY" -u $S/run_adcbq_fixed_r_pareto_t1.py --rounds 3 --cpu 39

# 10. figures and the summary tables (summarize_full16.py runs inside regen.sh)
exp/fig09_21_overall_t1/plot/regen.sh
exp/fig09_21_overall_t1/plot_fixedR/regen.sh
echo "Figs 9/21 done: exp/fig09_21_overall_t1/results/, plot/, plot_fixedR/"
