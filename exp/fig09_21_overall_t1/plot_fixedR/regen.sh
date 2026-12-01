#!/usr/bin/env bash
# Fig 9 (MS MARCO + DBpedia) with an extra BBQ fixed-R curve (Pareto frontier of the (efSearch, R) sweep).
# Regenerate this figure from ../results (gnuplot >= 5.4, python3 + numpy).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
R=../results
# update_recall-qps_full16.py reads every panel range from ONE panels file, so the Fig 21 (a-h) and Fig 9 (i-p)
# panel files are joined for the run and split again afterwards. Markers/curves follow the builder docstring
# (Pareto frontier, monotone trend); the measured values themselves are in $R/recall_qps_as_printed_t1.csv.
tmp=$(mktemp -d); trap "rm -rf $tmp" EXIT
python3 - "$tmp" <<PY
import re, sys
m = open("recall-qps_main_panels.gp").read(); d = open("recall-qps_md_panels.gp").read()
open(sys.argv[1] + "/md_head.gp", "w").write(re.split(r"(?m)^(?=# \\([a-p]\\)\\n)", d)[0])
parts = [p for p in re.split(r"(?m)^(?=# \\([a-p]\\)\\n)", d) if re.match(r"# \\([i-p]\\)\\n", p)]
open("recall-qps_main_panels.gp", "w").write(m.rstrip("\\n") + "\\n\\n" + "".join(parts))
PY
# The paper figure is drawn from recall_qps_as_printed_t1.csv.
# BBQ fixed-R: every (efSearch, R) point of the fixed-R sweep; the builder keeps their Pareto frontier.
# $FIX is stored; it is rebuilt first from FIXED_R_SUMMARY (default: the run_adcbq_fixed_r_pareto_t1.py output) when present.
FIX=$R/bbq_fixed_r_pareto_t1.csv
FIXED_R_SUMMARY=${FIXED_R_SUMMARY:-../../experiment/adcbq_fixed_r_pareto_t1/summary_t1.csv}
[[ -f "$FIXED_R_SUMMARY" ]] && python3 - "$FIX" "$FIXED_R_SUMMARY" <<'PY2'
import csv, sys
src = sys.argv[2]
rows = [r for r in csv.DictReader(open(src)) if r["policy"] == "fixed"]
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["dataset", "method", "search_threads", "search_parameter", "search_parameter_value",
                                      "efSearch", "rerank_n", "recall_at_10", "qps", "fp_vectors_per_query", "fp_4k_pages_per_query", "raw_csv"])
    w.writeheader()
    for r in rows:
        w.writerow(dict(dataset=r["dataset"], method="BBQ fixed-R (ADC-BQ)", search_threads=1, search_parameter="efSearch*10000+R",
                        search_parameter_value=int(r["efSearch"]) * 10000 + int(r["R"]), efSearch=r["efSearch"], rerank_n=r["R"],
                        recall_at_10=r["recall_at_10"], qps=r["qps"], fp_vectors_per_query=r["fp_vectors_per_query"],
                        fp_4k_pages_per_query=r["fp_4k_pages_per_query"], raw_csv=r["raw_csv"]))
PY2
python3 update_recall-qps_full16.py ${CSV:-$R/recall_qps_as_printed_t1.csv} $FIX
python3 - "$tmp" <<PY
import re, sys
c = open("recall-qps_main_panels.gp").read()
parts = re.split(r"(?m)^(?=# \\([a-p]\\)\\n)", c)
open("recall-qps_main_panels.gp", "w").write("".join(p for p in parts if not re.match(r"# \\([i-p]\\)\\n", p)).rstrip("\\n") + "\\n")
open("recall-qps_md_panels.gp", "w").write(open(sys.argv[1] + "/md_head.gp").read() + "".join(p for p in parts if re.match(r"# \\([i-p]\\)\\n", p)))
PY
cp recall-qps_main.dat recall-qps_md.dat
gnuplot recall-qps_md.gp
