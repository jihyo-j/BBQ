#!/usr/bin/env bash
# Sec 1: plain candidate generation on MS MARCO Qwen-1024 (no calibration), 1-bit ADC search, then FP32 rerank of the
# ef-sized pool, Recall@10 on the 5,980 test queries (seed-11 split). Sec 1 quotes no QPS: 8 threads (NUMA node 0 when numactl exists), FP32 rows
# from the page cache (mmap), 1 round.
# Prerequisites: `make faiss workspace` and the encoded corpus (`make data KEYS="msmarco_qwen1024"`).
# Only the HNSW side is re-run; the IVF comparison rows of results/ (nlist 977, top-4,096 rerank) are kept as stored.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source exp/env.sh
PY="${PYTHON:-${CONDA_ROOT}/bin/python}"
X=exp/experiment                                   # binaries laid out by `make workspace`
O="${BBQ_WORK:-${BBQ_ROOT}/exp/experiment}/sec1_hnsw_vs_ivf"
R=exp/sec1_hnsw_vs_ivf/results
K=msmarco_qwen1024
mkdir -p "${O}"

# 1. inputs: base/query/GT and the seed-11 calibration/test split
"$PY" exp/data_prep/prepare.py "${K}"
q() { "$PY" exp/scripts/bbq_data.py "${K}" "$1"; }
TRAIN="$(q base)"; QF="$(q split.test_query)"; GT="$(q split.test_gt)"; IDX="$(q index_dir)"
G="${IDX}/${K}.fpgraph_adcbq.d1024.M24.efC200.faiss"          # FP-built HNSW + 1-bit codes (built on first use)

export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
N0=(); command -v numactl >/dev/null && N0=(numactl --cpunodebind=0 --membind=0)

# 2. HNSW: efSearch 96..512, FP32 rerank of the whole ef-sized pool; --stats-out gives the 1-bit distance evaluations
for ef in 96 112 128 144 160 192 224 256 320 384 512; do
  f="${O}/hnsw.ef${ef}.csv"; [[ -s "${f}" ]] && continue
  ${N0[@]+"${N0[@]}"} "${X}/adcbq_optimized/faiss_adcbq_hnsw_same_pool_calibration" --dataset "${K}" --train "${TRAIN}" \
    --query "${QF}" --gt "${GT}" --index "${G}" --m 24 --ef-construction 200 --k 10 --max-queries 0 --rounds 1 \
    --build-threads 8 --search-threads 8 \
    --adc-mode int16 --lut-mode nibble --graph-build fp --distance-mode adcbq --search-impl inline --code-layout block32 \
    --efs "${ef}" --rerank-n "${ef}" --candidate-pool-size "${ef}" --fp-rerank-qd "${ef}" \
    --rerank-dot fp32 --fp-rerank-source mmap --fp-rerank-norms onfetch \
    --stats-out "${O}/hnsw.ef${ef}.stats.csv" \
    --out "${f}.tmp" --final-labels-out "${O}/hnsw.ef${ef}.labels.csv" > "${O}/hnsw.ef${ef}.log" 2>&1
  mv "${f}.tmp" "${f}"
done

# 3. results/plain_full_rerank.csv and results/first_measured_point_at_recall099.csv: new HNSW rows
#    (work = ndis_mean of the search stats), stored IVF rows kept
"$PY" - "${O}" "${R}" <<'PY'
import csv, sys
from pathlib import Path
o, r = Path(sys.argv[1]), Path(sys.argv[2])
def one(p):
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 1, p
    return rows[0]
rows = []
for ef in (96, 112, 128, 144, 160, 192, 224, 256, 320, 384, 512):
    res, st = one(o / f"hnsw.ef{ef}.csv"), one(o / f"hnsw.ef{ef}.stats.csv")
    rows.append(["HNSW", "efSearch", ef, res["recall_at_k"], st["ndis_mean"], ef])
head = ["method", "parameter", "parameter_value", "recall_at_10", "onebit_distance_evals_per_query",
        "fp32_reranked_per_query"]
rows += [[x[h] for h in head] for x in csv.DictReader(open(r / "plain_full_rerank.csv")) if x["method"] == "IVF"]
with open(r / "plain_full_rerank.csv", "w", newline="") as f:
    csv.writer(f).writerows([head, *rows])
with open(r / "first_measured_point_at_recall099.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(head)
    for m in ("HNSW", "IVF"):
        w.writerow(next(x for x in rows if x[0] == m and float(x[3]) >= 0.99))
PY
echo "Sec 1 done: ${R}/plain_full_rerank.csv, ${R}/first_measured_point_at_recall099.csv"
