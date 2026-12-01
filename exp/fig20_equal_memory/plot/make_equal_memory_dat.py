#!/usr/bin/env python3
"""Build equal_memory.dat (Fig 20) from the equal-memory results of MS MARCO Qwen-1024 (T=1).

Input : ../results/bbq_eqmem_summary.csv  (BBQ, summarize_equal_memory_bbq.py)
        ../results/summary.csv            (DiskANN PQ128, SPANN PQ128 and RaBitQ-SSD rows, run_qwen1024_equal_dram_t1.py)
        ../results/budget_plan.msmarco_qwen1024.csv (budget bytes)
Output: equal_memory.dat, gnuplot index blocks <method>_<budget>, x = Recall@10, y = QPS
        p025 / p050: 25 % / 50 % of BBQ's in-RAM index (80.1 / 160.3 MiB). DiskANN cannot run at 25 % (its PQ codes
        alone exceed the budget). SPANN uses head ratio 0.4; its 62.5 MiB head index fits both budgets, so the same
        curve is drawn in both panels. RaBitQ-SSD: one memdim per budget, the fastest whose in-DRAM index (1-bit code
        prefix + IVF lists + centroids) fits it (448 at 25 %, 512 at 50 %), at five nprobe values like the five
        search settings of the other methods.
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
DATASET = "msmarco_qwen1024"

budgets = {r["budget_label"]: int(r["bytes"]) for r in csv.DictReader(open(RES / "budget_plan.msmarco_qwen1024.csv"))}
RABITQ_MEMDIM = {"p025": "memdim448", "p050": "memdim512"}
RABITQ_NPROBES = (128, 256, 384, 512, 977)

series = {}
for r in csv.DictReader(open(RES / "bbq_eqmem_summary.csv")):
    if r["dataset"] == DATASET:
        series.setdefault(f"bbq_{r['budget_label']}", []).append((float(r["recall_at_10"]), float(r["qps"])))
for r in csv.DictReader(open(RES / "summary.csv")):
    if r["dataset"] != DATASET or not r["recall_at_10"]:
        continue
    pt = (float(r["recall_at_10"]), float(r["qps"]))
    if r["method"] == "DiskANN-Classic PQ128" and r["budget_label"] == "p050":
        series.setdefault("diskann_p050", []).append(pt)
    elif r["method"] == "SPANN PQ128 + FP rerank@80" and r["budget_label"] == "head040":
        for b in ("p025", "p050"):
            series.setdefault(f"spann_{b}", []).append(pt)
    elif r["method"] == "RaBitQ-SSD B9" and int(r["knob_value"]) in RABITQ_NPROBES:
        for b, memdim in RABITQ_MEMDIM.items():
            if r["budget_label"] == memdim:
                assert int(r["accounted_resident_bytes"]) <= budgets[b], (memdim, b)
                series.setdefault(f"rabitq_{b}", []).append(pt)

OUT = HERE / "equal_memory.dat"
with open(OUT, "w") as f:
    f.write("# built by make_equal_memory_dat.py from ../results/bbq_eqmem_summary.csv and ../results/summary.csv\n")
    for name in ("bbq_p025", "spann_p025", "rabitq_p025", "bbq_p050", "diskann_p050", "spann_p050", "rabitq_p050"):
        pts = sorted(series[name])
        assert len(pts) == 5, (name, pts)
        f.write(f"\n\n# {name}\n")
        for x, y in pts:
            f.write(f"{x:.6f} {y:.6g}\n")
print(f"wrote {OUT}")
