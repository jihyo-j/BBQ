#!/usr/bin/env python3
"""Export paired comparisons and plots after the ADC-BQ campaign completes.

With --fig19-csv PATH it also writes the per-configuration table of Fig 19 (the columns of
exp/fig19_colocation/results/.../msmarco_openai1536_adcbq_calibrated_4k8k16k_ef256.csv) from the measured trials.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bbq_data

ROOT = bbq_data.WORK / "msmarco_te3small1536_adcbq_colocation_ef256_t24"
FIG19_FIELDS = (
    "dataset", "corpus", "model", "method", "page_bytes", "page_kib", "layout", "bq_ram_ratio_target",
    "bq_ram_budget_mib", "page_cache_mib", "efSearch", "threads", "graph_async_qd", "batch_cache",
    "calibration_queries", "test_queries", "calibration_reference_ef", "calibration_tau", "recall_at_10", "qps",
    "qps_stdev", "independent_measured_processes", "rounds_per_process", "discarded_warmup_processes",
    "measurement_protocol", "latency_ms_batch_average", "graph_page_hit_ratio", "graph_page_accesses_per_query",
    "graph_physical_pages_per_query", "graph_physical_4k_reads_per_query", "fp_vectors_mean",
    "fp_physical_4k_reads_per_query", "total_physical_4k_reads_per_query", "source_csv",
)


def export_fig19(destination: Path) -> None:
    """One row per (page size, layout, DRAM ratio): mean of the three measured fresh processes."""
    with (ROOT / "msmarco_te3small1536_colocation_measured_trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    groups = {}
    for row in trials:
        groups.setdefault((int(row["page_bytes"]), row["layout"], float(row["bq_ram_ratio_target"])), []).append(row)
    out = []
    for (page, layout, ratio), group in sorted(groups.items()):
        assert len(group) == 3, (page, layout, ratio, len(group))
        raw = []
        for row in group:
            with open(row["source_csv"]) as stream:
                raw.append(next(csv.DictReader(stream)))
        qps = [float(r["qps"]) for r in group]

        def mean(field, rows=group):
            return statistics.mean(float(r[field]) for r in rows)

        graph_4k = mean("graph_physical_4k_reads_per_query")
        out.append({
            "dataset": "msmarco_openai1536", "corpus": "MSMARCO", "model": "OpenAI-1536",
            "method": "ADC-BQ calibrated", "page_bytes": page, "page_kib": page // 1024, "layout": layout,
            "bq_ram_ratio_target": ratio, "bq_ram_budget_mib": int(group[0]["cache_mib"]),
            "page_cache_mib": int(raw[0]["index_page_cache_mib"]), "efSearch": int(group[0]["efSearch"]),
            "threads": int(group[0]["threads"]), "graph_async_qd": int(raw[0]["index_page_qd"]), "batch_cache": True,
            "calibration_queries": int(group[0]["calibration_queries"]),
            "test_queries": int(group[0]["test_queries"]), "calibration_reference_ef": int(group[0]["efSearch"]),
            "calibration_tau": float(group[0]["calibration_tau"]), "recall_at_10": mean("recall_at_10"),
            "qps": statistics.mean(qps), "qps_stdev": statistics.stdev(qps),
            "independent_measured_processes": 3, "rounds_per_process": 1, "discarded_warmup_processes": 1,
            "measurement_protocol": "fresh_process_trials_1_to_3_arithmetic_qps_mean_batchcache_allhitfast_async_qd16",
            "latency_ms_batch_average": 1000.0 / statistics.mean(qps),
            "graph_page_hit_ratio": mean("graph_page_hit_ratio"),
            "graph_page_accesses_per_query": statistics.mean(
                float(r["index_page_accesses_mean"]) / int(r["nq"]) for r in raw),
            "graph_physical_pages_per_query": graph_4k * 4096 / page,
            "graph_physical_4k_reads_per_query": graph_4k,
            "fp_vectors_mean": mean("fp_vectors_mean"),
            "fp_physical_4k_reads_per_query": mean("fp_physical_4k_reads_per_query"),
            "total_physical_4k_reads_per_query": mean("total_physical_4k_reads_per_query"),
            "source_csv": str(ROOT / "msmarco_te3small1536_colocation_measured_trials.csv"),
        })
    assert len(out) == 24, len(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(FIG19_FIELDS))
        writer.writeheader()
        writer.writerows(out)
    print(f"Wrote {len(out)} Fig 19 rows to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fig19-csv", type=Path, help="also write the Fig 19 table to this path")
    args = parser.parse_args()
    assert json.loads((ROOT / "validation.json").read_text())["status"] == "passed"
    with (ROOT / "msmarco_te3small1536_colocation_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    indexed = {(int(r["page_bytes"]), float(r["bq_ram_ratio_target"]), r["layout"]): r for r in rows}
    assert len(indexed) == 24
    comparison = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row", constrained_layout=True)
    ratios = (0.1, 0.25, 0.5, 0.75)
    for column, page in enumerate((4096, 8192, 16384)):
        for ratio in ratios:
            baseline, coloc = [indexed[page, ratio, layout] for layout in ("baseline", "coloc")]
            for key in ("dataset", "model", "cache_mib", "efSearch", "threads", "calibration_tau"):
                assert baseline[key] == coloc[key], (page, ratio, key)
            assert math.isclose(float(baseline["recall_at_10"]), float(coloc["recall_at_10"]), abs_tol=1e-8)
            speedup = float(coloc["qps"]) / float(baseline["qps"])
            record = {key: baseline[key] for key in ("dataset", "model", "cache_mib", "efSearch", "threads", "calibration_tau")}
            record.update(page_bytes=page, ram_ratio=ratio, measured_trials=3,
                          baseline_qps_median=float(baseline["qps"]),
                          colocation_qps_median=float(coloc["qps"]),
                          qps_speedup=speedup, qps_gain_pct=100 * (speedup - 1),
                          recall_at_10=float(baseline["recall_at_10"]))
            for key in ("graph_physical_4k_reads_per_query", "total_physical_4k_reads_per_query"):
                left, right = float(baseline[key]), float(coloc[key])
                record[f"baseline_{key}"] = left
                record[f"colocation_{key}"] = right
                record[f"{key}_reduction_pct"] = 100 * (1 - right / left)
            comparison.append(record)
        for layout, label, color in (("baseline", "Baseline", "#666666"), ("coloc", "Colocation", "#2474b5")):
            group = [indexed[page, ratio, layout] for ratio in ratios]
            qps = [float(r["qps"]) for r in group]
            errors = [[v - float(r["qps_min"]) for v, r in zip(qps, group)],
                      [float(r["qps_max"]) - v for v, r in zip(qps, group)]]
            x = [100 * r for r in ratios]
            axes[0, column].errorbar(x, qps, yerr=errors, marker="o", capsize=3, label=label, color=color)
            axes[1, column].plot(x, [float(r["graph_physical_4k_reads_per_query"]) for r in group],
                                 marker="o", label=label, color=color)
        axes[0, column].set_title(f"{page // 1024} KiB graph pages")
        for axis in axes[:, column]:
            axis.set_xticks([10, 25, 50, 75])
            axis.grid(alpha=0.25)
        axes[0, column].set_ylabel("QPS (median; bars = min/max of 3 runs)")
        axes[1, column].set_ylabel("Graph SSD reads / query (4 KiB units)")
        axes[1, column].set_xlabel("Page-cache budget (% of 4 KiB baseline footprint)")
    # Set shared ranges after all pages are plotted, including their error bars.
    axes[0, 0].set_ylim(0, max(float(r["qps_max"]) for r in rows) * 1.08)
    axes[1, 0].set_ylim(0, max(float(r["graph_physical_4k_reads_per_query"]) for r in rows) * 1.08)
    axes[0, 0].legend()
    fig.suptitle("MSMARCO text-embedding-3-small, 1536D | ADC-BQ | ef=256 | 24 threads\n"
                 f"Fixed calibrated tau={float(rows[0]['calibration_tau']):.6f}; recall@10={float(rows[0]['recall_at_10']):.6f}")
    destination = ROOT / "msmarco_te3small1536_colocation_comparison.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    assert len(comparison) == 12
    fig.savefig(ROOT / "msmarco_te3small1536_colocation_comparison.png", dpi=160)
    fig.savefig(ROOT / "msmarco_te3small1536_colocation_comparison.pdf")
    plt.close(fig)
    print(f"Exported {len(comparison)} paired comparisons and PNG/PDF plots to {ROOT}")
    if args.fig19_csv:
        export_fig19(args.fig19_csv)


if __name__ == "__main__":
    main()
