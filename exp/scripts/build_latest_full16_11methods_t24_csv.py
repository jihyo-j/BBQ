#!/usr/bin/env python3
"""Export the completed 11-method T24 comparison of the datasets of run_full16_12methods_t24.py.

The MS MARCO / DBpedia BGE-M3 rows are added afterwards by apply_bgem3_swap.py (16 datasets in the paper table)."""
from __future__ import annotations

import collections
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil

import build_latest_full16_10methods_t1_csv as base
from build_latest_full16_11methods_t1_csv import FIELDS, FP_METHOD, FP_SOURCE

ROOT = base.EXP / "full16_12methods_t24"
OUT = base.EXP / "latest_full16_11methods_t24"
METHODS = {**base.METHODS, FP_METHOD: "FP32 HNSW RAM"}


def metadata() -> tuple[list[str], dict[str, dict[str, object]]]:
    """Datasets of the T24 campaign (its dataset_manifest.json); nq is the held-out test count."""
    items = json.loads((ROOT / "dataset_manifest.json").read_text(encoding="utf-8"))["datasets"]
    specs = {str(item["key"]): {"dataset": str(item["key"]), "corpus": item["corpus"], "model": item["model"],
                                "dim": int(item["dim"]), "nb": int(item["nb"]),
                                "nq": int(item["nq"]) - int(item["calibration_rows"])} for item in items}
    return list(specs), specs


def main() -> None:
    order, specs = metadata()
    rows = []

    def add(path: Path, method: str | None = None, *, fp: bool = False) -> None:
        for src in base.read_csv(path):
            threads = int(float(src.get("search_threads") or src.get("threads") or 0))
            if fp and threads != 24:
                continue
            assert threads == 24, path
            key = src["dataset"]
            canonical = method or base.FOUR_METHOD_MAP.get(src.get("method_key"), src.get("method_key"))
            assert canonical in METHODS
            spec = specs[key]
            for field, alternate in (("nb", "nb"), ("dim", "dim"), ("nq", "test_queries")):
                value = src.get(field) or src.get(alternate)
                if value:
                    assert int(float(value)) == int(spec[field]), (path, field, value, spec[field])
            if canonical in ("diskann_pq_onebit_budget", "diskann_rabitq_1bit", "pipeann_rabitq_1bit"):
                parameter, value = "Lsearch", src["Lsearch"]
            elif fp:
                parameter, value = "efSearch", src["efSearch"]
            else:
                parameter, value = src["search_parameter"], src["search_parameter_value"]
            row = base.base_row(spec, canonical) if not fp else {
                **{k: spec[k] for k in ("dataset", "corpus", "model", "dim", "nb", "nq")},
                "canonical_method": canonical, "method": METHODS[canonical],
                "code_budget_policy": "unquantized FP32 vectors resident in process RAM",
            }
            row.update({
                "search_threads": 24, "method_group": canonical,
                "search_parameter": parameter, "search_parameter_value": value,
                "rerank_n": src.get("rerank_n", ""),
                "fp_vectors_per_query": src.get("fp_vectors_per_query") or src.get("fp_vectors_per_query_mean", ""),
                "fp_4k_pages_per_query": src.get("fp_4k_pages_per_query") or src.get("fp_4k_pages_per_query_mean", ""),
                "recall_at_10": src["recall_at_10"], "qps": src["qps"],
                "qps_stddev": src.get("qps_stddev", ""), "rounds": src["rounds"],
                "storage": src.get("storage") or "resident d/8 routing codes + SSD FP32 sidecar",
                "io_engine": src.get("io_engine") or "O_DIRECT io_uring one fixed-R batch per query",
                "query_scope": src.get("query_scope") or "held-out test queries",
                "source_group": "fp_hnsw_ram_main16_t1_t24" if fp else ROOT.name,
                "source_summary_csv": base.rel(path),
                "source_measurement_csv": src.get("source_csv") or base.rel(path),
                "qps_statistic": src.get("qps_statistic") or "source_reported",
                "M": src.get("M", ""),
                "efConstruction": src.get("efConstruction") or src.get("efConstruction_or_Lbuild", ""),
            })
            if fp:
                row.update({k: src[k] for k in ("qps_mean", "qps_median", "full_vector_storage",
                                               "resident_vector_bytes", "process_rss_bytes")})
                row.update(storage="process-owned RAM: full FP32 vectors and HNSW graph", io_engine="RAM")
                assert src["full_vector_storage"] == "process_owned_ram"
                assert int(src["resident_vector_bytes"]) == int(spec["nb"]) * int(spec["dim"]) * 4
            rows.append(row)

    for key in order:
        add(ROOT / "four_methods" / key / "summary_t24.csv")
        for folder, method in (("diskann_classic", "diskann_pq_onebit_budget"),
                               ("diskann_rabitq_1bit_adaptive_fp", "diskann_rabitq_1bit")):
            add(ROOT / "native_matrix/diskann" / key / folder / "search_t24.csv", method)
        add(ROOT / "spann_pipeann" / key / "pipeann/search_t24.csv", "pipeann_rabitq_1bit")
    add(ROOT / "faiss_pq_opq_calibrated/selected_r_heldout_t24.csv")
    add(ROOT / "native_matrix/mrq_rabitq_ssd/summary_t24.csv", "rabitq_ssd")
    add(FP_SOURCE, FP_METHOD, fp=True)

    dataset_rank = {key: i for i, key in enumerate(order)}
    method_rank = {key: i for i, key in enumerate(METHODS)}
    rows.sort(key=lambda r: (dataset_rank[r["dataset"]], method_rank[r["canonical_method"]],
                             float(r["search_parameter_value"])))
    grouped = collections.defaultdict(list)
    for row in rows:
        assert int(row["rounds"]) == 3
        assert math.isfinite(float(row["qps"])) and float(row["qps"]) > 0
        assert math.isfinite(float(row["recall_at_10"])) and 0 <= float(row["recall_at_10"]) <= 1
        assert (base.REPO / row["source_summary_csv"]).is_file()
        for source in row["source_measurement_csv"].split(";"):
            assert (base.REPO / source).is_file(), source
        grouped[(row["dataset"], row["canonical_method"])].append(row)
    assert len(rows) == len(order) * len(METHODS) * 20 and len(grouped) == len(order) * len(METHODS)
    coverage = []
    for key in order:
        for method, label in METHODS.items():
            curve = grouped[(key, method)]
            assert len(curve) == len({float(r["search_parameter_value"]) for r in curve}) == 20
            coverage.append({**{k: specs[key][k] for k in ("dataset", "corpus", "model", "dim")},
                             "canonical_method": method, "method": label,
                             "expected_points": 20, "available_points": 20, "status": "complete", "reason": "",
                             "source_summary_csv": curve[0]["source_summary_csv"]})
    base.atomic_csv(OUT / "recall_qps_all_latest_t24.csv", FIELDS, rows)
    base.atomic_csv(OUT / "coverage_latest_t24.csv", base.COVERAGE_FIELDS, coverage)
    manifest = {"generated_at": datetime.now().astimezone().isoformat(), "threads": 24,
                "datasets": len(order), "methods": len(METHODS), "result_rows": len(rows),
                "complete_20_point_curves": len(coverage), "missing_curves": 0,
                "excluded_methods": ["SPANN", "Elasticsearch BBQ"],
                "notes": [
                          "All curves contain 20 distinct requested search settings and 3 rounds.",
                          "QPS retains each source's reported statistic; FP HNSW RAM uses median-round QPS."]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, target in (("recall_qps_all_latest_t24.csv", "recall-qps_full16_latest_t24.csv"),
                          ("coverage_latest_t24.csv", "recall-qps_full16_latest_t24_coverage.csv")):
        destination = OUT / target
        temporary = destination.with_suffix(".csv.tmp")
        shutil.copyfile(OUT / name, temporary)
        os.replace(temporary, destination)
        print(destination)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
