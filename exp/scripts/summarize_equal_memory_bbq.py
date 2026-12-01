#!/usr/bin/env python3
"""Summarise the BBQ equal-memory runs of Fig 20 into one table.

usage: summarize_equal_memory_bbq.py <run_root> <budget_plan.{csv,json}> <out.csv>

<run_root>/<dataset>/<pXXX>/ef<N>.csv and ef<N>.log are the per-point outputs of the BBQ binary (the layout written by
`run_qwen1024_equal_dram_t1.py --methods adcbq_eqmem` under adcbq_eqmem/). Each row reports Recall@10, mean QPS over
the rounds, FP32 reads, 4 KiB page reads, the adjacency page-cache hit ratio and, for the pinned-code layout, how many
codes are resident and how often a scored code was resident (`pinned_hit_ratio` lines of the log, averaged over rounds).
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

PAGE = 4096
MIB = 1024 * 1024


def main() -> None:
    root, plan_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if plan_path.suffix == ".csv":  # stored table: budget_label,ratio,bytes,mib,anchor_bytes
        plan = {"budgets": {r["budget_label"]: {"ratio": float(r["ratio"]), "mib": float(r["mib"])}
                            for r in csv.DictReader(plan_path.open())}}
    else:  # budget_plan.json written by run_qwen1024_equal_dram_t1.py
        plan = json.loads(plan_path.read_text())
    rows = []
    for csv_path in sorted(root.glob("*/p*/ef*.csv"), key=lambda p: (p.parts[-3], p.parts[-2], int(p.stem[2:]))):
        dataset, budget_label = csv_path.parts[-3], csv_path.parts[-2]
        raw = next(csv.DictReader(csv_path.open()))
        log = csv_path.with_suffix(".log").read_text(errors="replace")
        nq, nb = int(raw["nq"]), int(raw["nb"])
        pinned = re.search(r"Pinned BQ codes: (\d+)/(\d+)", log)
        hits = [float(x) for x in re.findall(r"pinned_hit_ratio=([0-9.]+)", log)]
        prefetch = re.search(r"--graph-prefetch-depth (\d+)", log)
        budget = plan["budgets"][budget_label]
        pinned_codes = int(pinned.group(1)) if pinned else nb
        fp_pages = float(raw["direct_submitted_bytes_mean"]) / nq / PAGE
        graph_pages = float(raw["index_page_read_bytes_mean"] or 0) / nq / PAGE
        rows.append({
            "dataset": dataset,
            "method": "BBQ equal-memory",
            "budget_label": budget_label,
            "budget_ratio": budget["ratio"],
            "budget_mib": round(budget["mib"], 4),
            "efSearch": int(raw["efSearch"]),
            "graph_prefetch_depth": int(prefetch.group(1)) if prefetch else 0,
            "index_page_cache_mib": int(raw["index_page_cache_mib"]),
            "pinned_codes": pinned_codes,
            "total_codes": nb,
            "pinned_code_share": round(pinned_codes / nb, 6),
            "pinned_hit_ratio": round(statistics.mean(hits), 6) if hits else 1.0,
            "recall_at_10": float(raw["recall_at_k"]),
            "qps": float(raw["qps"]),
            "qps_median": float(raw["qps_median"]),
            "rerank_mean": float(raw["adaptive_rerank_count_mean"]),
            "graph_4k_pages_per_query": round(graph_pages, 4),
            "fp_4k_pages_per_query": round(fp_pages, 4),
            "graph_cache_hit_ratio": float(raw["index_page_hit_ratio"] or 0),
            "nq": nq,
            "rounds": int(raw["rounds"]),
        })
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
