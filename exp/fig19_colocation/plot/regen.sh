#!/usr/bin/env bash
# Regenerate this figure from ../results (gnuplot >= 5.4, font "Carlito", python3).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# colocation.dat <- ../results/msmarco_te3small1536_adcbq_colocation_ef256_t24/msmarco_openai1536_adcbq_calibrated_4k8k16k_ef256.csv
#   (4K/8K/16K page sizes, ef=256, 24 threads)
python3 make_colocation_dat.py
gnuplot colocation.gp
