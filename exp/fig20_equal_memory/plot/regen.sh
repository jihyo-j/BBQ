#!/usr/bin/env bash
# Regenerate this figure from ../results (gnuplot >= 5.4, font "Carlito", python3).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# ../results/bbq_eqmem_summary.csv <- ../results/bbq_eqmem/<dataset>/<budget>/ef<N>.{csv,log}
python3 ../../scripts/summarize_equal_memory_bbq.py ../results/bbq_eqmem ../results/budget_plan.msmarco_qwen1024.csv \
  ../results/bbq_eqmem_summary.csv
python3 make_equal_memory_dat.py
gnuplot equal_memory.gp
