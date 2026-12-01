#!/usr/bin/env bash
# Fig 5 + Sec 4: query preprocessing time and exact-FP I/O wait at Recall@10 >= 0.99 (T=1), fixed-R ADC-BQ and
# TurboQuant vs adaptive RaBitQ-1bit (c16) and DiskANN PQ128 / OPQ128, MS MARCO and NQ Qwen-1024.
# Every measurement uses the first 1,000 held-out test queries of the registry split (seed 11).
# Prerequisites: `make faiss workspace`, the conda envs of exp/envs/, DiskANN at $DISKANN_ROOT (default
# third_party/DiskANN-rerank80, exp/baselines/README.md), RESQ at $RESQ_ROOT (MRQ rows of the preprocessing benchmark).
# Runs pin CPUs 20 (preprocessing) and 46 (DiskANN search), as in the paper runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"     # FAISS-side runners and the RaBitQ binding (python 3.11)
X=exp/experiment          # runner layout of `make workspace`; the runners also write their outputs here
W=$X
OUT=exp/fig05_preprocessing_io/results

# 1. inputs (dbpedia_qwen1024 is the second workload of the preprocessing benchmark)
python3 exp/data_prep/prepare.py msmarco_qwen1024 nq_qwen06_1024 dbpedia_qwen1024

# 2. compressed codecs of the common M=24/efC=200 graph (PQ8-M128, OPQ8-M128, SQ4/8, Sym-BQ, ADC-BQ, TurboQuant TQ1+)
"$PY" $X/run_faiss_exact_matched_budget_compare.py --datasets msmarco_qwen1024 nq_qwen1024 \
  --methods adcbq1 symbq1 pq8m128 opq8m128 sq4 sq8 qdranttq1

# 3. resident-code efSearch x fixed-R sweep (one io_uring batch per query) + adaptive RaBitQ c16, T=1, 3 rounds
"$PY" $X/run_qwen1024_all_quantizers_resident_rerank_pareto.py --threads 1 --rounds 3 --fp-io-mode uring-batch \
  --result-root $W/qwen1024_all_quantizers_resident_uring_batch_rerank_t1_results
"$PY" $X/plot_qwen1024_native_resident_uring_batch_pareto_t1.py

# 4. I/O timing at the Recall@10 >= 0.99 operating points (Sec 4)
"$PY" $X/run_qwen1024_fixed_rerank_io_timing_t1.py --rounds 3
"$PY" $X/run_qwen1024_rabitq_adaptive_io_timing_t1.py --rounds 3

# 5. DiskANN classic PQ128 / OPQ128 with adaptive FP32 graph-node reads
"$PY" $X/run_qwen1024_diskann_pq128_opq128_adaptive_t1.py --rounds 3

# 6. query preprocessing: per-method setup (MS MARCO, DBpedia; then NQ), TurboQuant re-measured alone, ADC-BQ set_query
"$PY" $X/run_query_preprocess_overhead_qwen1024.py --tag clean_20261110_cpu20_sq_opq_tq
"$PY" $X/run_nq_qwen1024_query_preprocess_t1.py
"$PY" $X/run_turboquant_query_preprocess_qwen1024_t1.py
P=$W/query_preprocess_overhead_qwen1024_t1
for spec in msmarco_qwen1024:msmarco_qwen1024:clean_20261110_cpu20_sq_opq_tq nq_qwen1024:nq_qwen06_1024:nq_cpu20; do
  IFS=: read -r label key dir <<< "$spec"
  OMP_NUM_THREADS=1 taskset -c 20 $X/adcbq_optimized/faiss_adcbq_hnsw --query-preprocess-only --dataset "$label" \
    --query "$(python3 exp/scripts/bbq_data.py "$key" split.test_query)" --rounds 9 --query-preprocess-iterations 6000 \
    --out "$P/$dir/$label.adcbq_main_uncalibrated_optimized.csv"
done

# 7. merge: Recall@10 >= 0.99 operating point of each method, its preprocessing time and exact-FP I/O wait
"$PY" $X/plot_qwen1024_diskann_adaptive_compare_t1.py

# 8. stored results and the figure
cp $W/figures/qwen1024_diskann_adaptive_compare_t1/qwen1024_five_method_recall099_timing_t1.csv $OUT/
cp $W/figures/qwen1024_native_resident_uring_batch_t1/qwen1024_native_resident_target_summary_t1.csv $OUT/
cp $W/qwen1024_fixed_rerank_io_timing_t1/summary.csv $OUT/qwen1024_fixed_rerank_io_timing_t1.summary.csv
cp $W/qwen1024_rabitq_adaptive_io_timing_t1/summary.csv $OUT/qwen1024_rabitq_adaptive_io_timing_t1.summary.csv
exp/fig05_preprocessing_io/plot/regen.sh
echo "Fig 5 done: $OUT, exp/fig05_preprocessing_io/plot/"
