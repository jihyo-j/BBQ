#!/usr/bin/env bash
# Secs 6.2-6.3: calibrated BBQ (SSD refinement) vs in-memory FP32 HNSW on the same FP-built graph, MS MARCO and
# DBpedia Qwen-1024 (held-out test queries; DBpedia 100 calibration + 300 test), T=1 pinned to CPU 20; then the
# matched-recall traversal profile (distance evaluations, traversal-only time) of Sec 6.3.
# Prerequisites: `make faiss workspace`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/envs/hnsw/bin/python}"
X=exp/experiment
F=$X/adcbq_vs_fp_hnsw_fullvec_ram/clean_t1_cpu20_20261109
C=$X/calibrated_adcbq_hnsw_ssd_vs_fp_hnsw_ram_t1/clean_rerun_20261110_cpu20
P=$X/calibrated_adcbq_hnsw_ssd_vs_fp_hnsw_ram_t1/profile
OUT=exp/sec6_3_traversal_efficiency/results

# 1. inputs
python3 exp/data_prep/prepare.py msmarco_qwen1024 dbpedia_qwen1024

# 2. the common FP-built M=24/efC=200 graphs and 4 KiB-aligned FP32 copies (multi-threaded, before the pinned runs)
"$PY" -c "import sys; sys.path.insert(0, 'exp/scripts'); import run_faiss_hnsw_bq_budget_paged_codes as p; \
[p.ensure_bbq_inputs(k) for k in ('msmarco_qwen1024', 'dbpedia_qwen1024')]"

# 3. per-ef target-0.99 calibration, BBQ and FP32 HNSW with all FP32 vectors in RAM (paper_run_20261109/)
taskset -c 20 "$PY" $X/run_adcbq_vs_fp_hnsw_fullvec_ram.py --rounds 5 --result-tag clean_t1_cpu20_20261109

# 4. BBQ with SSD refinement vs in-memory FP32 HNSW, clean T=1 rerun (the figure; clean_rerun_20261110_cpu20/)
"$PY" $X/rerun_calibrated_adcbq_ssd_vs_fp_hnsw_ram_t1.py --cpu 20 --result-tag clean_rerun_20261110_cpu20

# 5. matched-recall profile: BBQ ef=512 full / traversal only / with search counters and FP32 HNSW ef=384 on MS MARCO;
#    DBpedia BBQ ef=1024 and FP32 HNSW ef=256 with counters, BBQ ef=128 traversal only
"$PY" - "$P" <<'PY'
import csv, sys
from pathlib import Path
sys.path.insert(0, "exp/scripts")
import rerun_calibrated_adcbq_ssd_vs_fp_hnsw_ram_t1 as r

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ms, db = r.WORKLOADS

def adc(w, ef, name, rounds, refine=True, stats=False):
    cmd = r.adc_command(w, ef, r.calibration_fit(w, ef), out / name)
    cmd[cmd.index("--rounds") + 1] = str(rounds)
    if not refine:
        cmd = cmd[:cmd.index("--rerank-n")] + ["--no-rerank"]
    if stats:
        cmd += ["--stats-out", str(out / name.replace(".csv", ".search_stats.csv"))]
    r.run(["taskset", "-c", "20", *cmd])

def fp(w, ef, name, rounds):
    cmd = r.fp_command(w, out / name)
    cmd[cmd.index("--rounds") + 1] = str(rounds)
    cmd = cmd[:cmd.index("--efs")] + ["--efs", str(ef)]
    r.run(["taskset", "-c", "20", *cmd])

adc(ms, 512, "msmarco_full_ef512.csv", 5)
adc(ms, 512, "msmarco_traversal_only_ef512.csv", 5, refine=False)
adc(ms, 512, "msmarco_traversal_stats_ef512.csv", 1, refine=False, stats=True)
fp(ms, 384, "msmarco_fp_hnsw_ef384_stats.csv", 1)
adc(db, 128, "dbpedia_traversal_only_ef128.csv", 20, refine=False)
adc(db, 1024, "dbpedia_adcbq_ef1024.csv", 20, stats=True)
fp(db, 256, "dbpedia_fp_hnsw_ef256.csv", 20)

one = lambda name: next(csv.DictReader(open(out / name)))
def write(name, rows):
    with open(out / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

full, trav, ms_stats, ms_fp = (one(n) for n in ("msmarco_full_ef512.csv", "msmarco_traversal_only_ef512.csv",
                                               "msmarco_traversal_stats_ef512.search_stats.csv",
                                               "msmarco_fp_hnsw_ef384_stats.csv"))
ms_time = lambda row: 1000 * float(row["search_seconds_mean"]) / int(row["nq"])
ndis, dim = float(ms_stats["ndis_mean"]), int(ms_fp["dim"])
row = lambda method, mode, ef, src, reads, evals, vbytes: {
    "dataset": "msmarco_qwen1024", "method": method, "mode": mode, "efSearch": ef,
    "recall_at_10": f"{float(src['recall_at_k']):.6f}", "qps_median": src["qps_median"],
    "time_ms_per_query": f"{ms_time(src):.5f}", "distance_evaluations_mean": evals, "fp32_reads_mean": reads,
    "nominal_scored_vector_bytes_per_query": round(float(evals) * vbytes, 2)}
write("matched_recall_breakdown.csv", [
    row("BBQ", "calibrated_ssd_refinement", 512, full, full["adaptive_rerank_count_mean"], ms_stats["ndis_mean"], dim / 8),
    row("BBQ", "traversal_only", 512, trav, 0, ms_stats["ndis_mean"], dim / 8),
    row("In-memory FP32 HNSW", "full_search", 384, ms_fp, 0, ms_fp["distance_evaluations_mean"], dim * 4)])

ad, ad_stats, db_fp = (one(n) for n in ("dbpedia_adcbq_ef1024.csv", "dbpedia_adcbq_ef1024.search_stats.csv",
                                         "dbpedia_fp_hnsw_ef256.csv"))
common = {"dataset": "dbpedia_qwen1024", "queries": ad["nq"], "calibration_queries": db.calibration_rows, "rounds": 20}
write("dbpedia_matched_recall_summary.csv", [
    {**common, "method": "Calibrated ADC-BQ HNSW + SSD FP32 rerank", "efSearch": 1024,
     "recall_at_10": ad["recall_at_k"], "qps_median": ad["qps_median"],
     **{f"distance_evaluations_{s}": ad_stats[f"ndis_{s}"] for s in ("mean", "p50", "p95", "max")},
     **{f"refined_fp32_candidates_{s}": ad[f"adaptive_rerank_count_{s}"] for s in ("mean", "p95", "p99", "max")}},
    {**common, "method": "In-memory FP32 HNSW", "efSearch": 256,
     "recall_at_10": db_fp["recall_at_k"], "qps_median": db_fp["qps_median"],
     "distance_evaluations_mean": db_fp["distance_evaluations_mean"], "distance_evaluations_p50": "",
     "distance_evaluations_p95": "", "distance_evaluations_max": "",
     **{f"refined_fp32_candidates_{s}": 0 for s in ("mean", "p95", "p99", "max")}}])
PY

# 6. stored results and the figure
mkdir -p $OUT/paper_run_20261109 $OUT/time_breakdown_20261124 $OUT/rerun_ndis_20261120
cp $F/recall_qps_fullvec_ram_t1.csv $F/target_recall_summary_t1.csv $OUT/paper_run_20261109/
for key in msmarco_qwen1024 dbpedia_qwen1024; do
  mkdir -p $OUT/clean_rerun_20261110_cpu20/$key/adcbq_ssd_per_ef_target099
  cp $C/$key/fp_hnsw_ram.csv $OUT/clean_rerun_20261110_cpu20/$key/
  cp $C/$key/adcbq_ssd_per_ef_target099/ef*.csv $OUT/clean_rerun_20261110_cpu20/$key/adcbq_ssd_per_ef_target099/
done
cp $C/recall_qps_t1_from_recall096_rerun.{csv,png,pdf} $OUT/clean_rerun_20261110_cpu20/
cp $P/msmarco_*.csv $P/dbpedia_traversal_only_ef128.csv $P/matched_recall_breakdown.csv $OUT/time_breakdown_20261124/
cp $P/dbpedia_adcbq_ef1024*.csv $P/dbpedia_fp_hnsw_ef256.csv $P/dbpedia_matched_recall_summary.csv $OUT/rerun_ndis_20261120/
exp/sec6_3_traversal_efficiency/plot/regen.sh
echo "Sec 6.3 done: $OUT, exp/sec6_3_traversal_efficiency/plot/"
