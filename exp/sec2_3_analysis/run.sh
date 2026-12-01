#!/usr/bin/env bash
# Secs 2-3 (Figs 2-4, Tables 2-3, the Sec 3 statistics) and Fig 7(a): exhaustive scoring, no index.
# Prerequisites: the conda env of exp/envs/base.yml (numpy, scipy, faiss-cpu) and the encoded corpora (exp/DATA.md).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-python3}"
H=exp/sec2_3_analysis/harness/src

# 1. inputs: every configuration of harness/src/common.py (ORDER + TE3_LARGE), via the dataset registry
"$PY" exp/data_prep/prepare.py \
  msmarco_qwen1024 nq_qwen06_1024 quora_qwen1024 dbpedia_qwen1024 \
  msmarco_bgem3_1024 nq_bge_m3_vanilla quora_bge_m3_vanilla fever_bgem3 \
  dbpedia_bgel1024 dbpedia_bgeb768 dbpedia_ada2_1536 msmarco_ada2_1536 nq_nemotron4096 quora_nemotron4096 \
  msmarco_qwen8_mrl4096 nq_e5mistral4096 quora_e5mistral4096 msmarco_e5mistral4096 dbpedia_e5mistral4096 \
  msmarco_te3large3072 nq_te3large3072 quora_te3large3072 dbpedia_te3large3072 glove gist

# 2. kappa, nu, beta, eta, CandidateRecall and R* for every configuration x quantizer -> harness/out/<key>.json
"$PY" $H/measure.py
"$PY" $H/measure.py msmarco_te3l nq_te3l quora_te3l dbpedia_te3l --arms adc_bq   # Sec 3.2: te3-large, 3072D p95 R*
# Sec 3.2 controls on text-embedding-3-large: Haar-rotated MRL ladder (MS MARCO) and the whitened ladder (DBpedia)
"$PY" $H/dimsweep.py msmarco_te3l 1000 --transform haar --arms adc_bq
"$PY" $H/dimsweep.py dbpedia_te3l 400 --transform whiten --arms adc_bq
"$PY" $H/add_arms.py

# 3. R*(k) curves, the MRL ladder (Fig 3c/d), Table 2, the variance decomposition of Sec 3.3
"$PY" $H/kcurve.py
"$PY" $H/dimsweep.py
"$PY" $H/dimperq.py
"$PY" $H/bitsvsdims.py
"$PY" $H/levels.py

# 4. gnuplot data of Figs 3-4 and the printed tables
"$PY" $H/export_fig4.py
"$PY" $H/export_perq.py
"$PY" $H/export_dimperq.py
"$PY" $H/export_cq.py
"$PY" $H/tables.py > exp/sec2_3_analysis/harness/out/tables.md

# 5. the stored result tables checked by `make verify`
"$PY" exp/sec2_3_analysis/tools/flatten_outputs.py exp/sec2_3_analysis/harness/out exp/sec2_3_analysis/results/sec3_values.csv
"$PY" exp/sec2_3_analysis/tools/sec3_derived.py

# 6. Fig 7(a) is drawn from harness/work/msmarco_bgem3_perq.npz
"$PY" exp/fig07_adc_lut/plot/make_preserve_dat.py
echo "Secs 2-3 done: exp/sec2_3_analysis/results/, plot/"
