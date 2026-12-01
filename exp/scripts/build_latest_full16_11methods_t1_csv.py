#!/usr/bin/env python3
"""Export matched T1 curves, including FP32 HNSW RAM.

Reuse the source selection for the ten-method export. SPANN and Elasticsearch BBQ are excluded.
The MS MARCO / DBpedia BGE-M3 rows are added afterwards by apply_bgem3_swap.py.
"""

from __future__ import annotations

import collections
import json
import math
from datetime import datetime
from pathlib import Path

import build_latest_full16_10methods_t1_csv as base


OUT = base.EXP / "latest_full16_11methods_t1"
FP_SOURCE = (
    base.EXP / "fp_hnsw_ram_main16_t1_t24"
    / "msmarco_dbpedia_quora_nq_fp_hnsw_ram_t1_t24.csv"
)
FP_METHOD = "fp_hnsw_ram"
FIELDS = base.FIELDS + (
    "qps_statistic", "qps_mean", "qps_median", "full_vector_storage",
    "resident_vector_bytes", "process_rss_bytes", "M", "efConstruction",
)


def main() -> None:
    rows, coverage = base.build()
    order, specs = base.metadata()
    fp_rows = []
    for src in base.read_csv(FP_SOURCE):
        if int(src["search_threads"]) != 1:
            continue
        spec = specs[src["dataset"]]
        for key in ("nb", "nq", "dim"):
            assert int(src[key]) == int(spec[key]), (src["dataset"], key)
        assert src["full_vector_storage"] == "process_owned_ram"
        assert int(src["resident_vector_bytes"]) == int(src["nb"]) * int(src["dim"]) * 4
        assert int(src["rounds"]) == 3
        fp_rows.append({
            **{key: src[key] for key in (
                "dataset", "corpus", "model", "dim", "nb", "nq",
                "search_threads", "recall_at_10", "qps", "rounds",
                "qps_statistic", "qps_mean", "qps_median",
                "full_vector_storage", "resident_vector_bytes",
                "process_rss_bytes", "M", "efConstruction",
            )},
            "canonical_method": FP_METHOD,
            "method": "FP32 HNSW RAM",
            "method_group": "fp_hnsw_ram",
            "code_budget_policy": "unquantized FP32 vectors resident in process RAM",
            "search_parameter": "efSearch",
            "search_parameter_value": src["efSearch"],
            "storage": "process-owned RAM: full FP32 vectors and HNSW graph",
            "io_engine": "RAM",
            "query_scope": "held-out test queries",
            "source_group": FP_SOURCE.parent.name,
            "source_summary_csv": base.rel(FP_SOURCE),
            "source_measurement_csv": base.rel(Path(src["source_csv"])),
        })
    assert len(fp_rows) == len(order) * 20
    counts = collections.Counter(row["dataset"] for row in fp_rows)
    for dataset in order:
        assert counts[dataset] == 20
        spec = specs[dataset]
        coverage.append({
            **{key: spec[key] for key in ("dataset", "corpus", "model", "dim")},
            "canonical_method": FP_METHOD,
            "method": "FP32 HNSW RAM",
            "expected_points": 20,
            "available_points": counts[dataset],
            "status": "complete",
            "reason": "",
            "source_summary_csv": base.rel(FP_SOURCE),
        })
    rows.extend(fp_rows)
    dataset_rank = {key: i for i, key in enumerate(order)}
    method_order = (*base.METHOD_ORDER, FP_METHOD)
    method_rank = {key: i for i, key in enumerate(method_order)}
    rows.sort(key=lambda row: (
        dataset_rank[row["dataset"]], method_rank[row["canonical_method"]],
        float(row["search_parameter_value"]),
    ))
    coverage.sort(key=lambda row: (
        dataset_rank[row["dataset"]], method_rank[row["canonical_method"]],
    ))
    seen = set()
    for row in rows:
        assert int(row["search_threads"]) == 1
        assert row["canonical_method"] in method_order
        assert math.isfinite(float(row["qps"])) and float(row["qps"]) > 0
        assert math.isfinite(float(row["recall_at_10"])) and 0 <= float(row["recall_at_10"]) <= 1
        key = (row["dataset"], row["canonical_method"], float(row["search_parameter_value"]))
        assert key not in seen, key
        seen.add(key)
        assert (base.REPO / str(row["source_summary_csv"])).is_file()
        # Some source summaries embed measurements directly; SSD sources list
        # one measurement file per round, separated by semicolons.
        for source in str(row["source_measurement_csv"]).split(";"):
            if source:
                assert (base.REPO / source).is_file(), source
    assert len(coverage) == len(order) * 11
    assert all(int(row["available_points"]) > 0 for row in coverage)
    results = OUT / "recall_qps_all_latest_t1.csv"
    coverage_path = OUT / "coverage_latest_t1.csv"
    base.atomic_csv(results, FIELDS, rows)
    base.atomic_csv(coverage_path, base.COVERAGE_FIELDS, coverage)
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "threads": 1, "datasets": len(order), "methods": 11,
        "result_rows": len(rows),
        "complete_20_point_curves": sum(row["status"] == "complete" for row in coverage),
        "partial_curves": [row for row in coverage if row["status"] != "complete"],
        "missing_curves": 0,
        "excluded_methods": ["SPANN", "Elasticsearch BBQ"],
        "notes": [
            "FP HNSW uses process-owned full FP32 vectors in RAM; QPS is the median of three rounds.",
            "Other methods retain the QPS statistic reported by their source measurements.",
            "Partial curves are exported as measured; no points are interpolated or fabricated.",
        ],
        "results_csv": base.rel(results),
        "coverage_csv": base.rel(coverage_path),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "partial_curves"}, indent=2))


if __name__ == "__main__":
    main()
