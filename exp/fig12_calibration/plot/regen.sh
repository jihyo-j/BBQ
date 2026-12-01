#!/usr/bin/env bash
# Regenerate this figure from ../results (gnuplot >= 5.4, font "Liberation Sans", python3 + numpy).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
R=../results
python3 make_target_sweep_dat.py $R/target_sweep.csv
gnuplot calibration_analysis.gp
# fig:cali (Sec 6.3): (a) target sweep, (b) L_visit/L_select at target 0.99
python3 make_calibration_dat.py $R > calibration.dat
gnuplot calibration.gp
python3 make_loss_split.py $R > $R/loss_split_target099.csv
