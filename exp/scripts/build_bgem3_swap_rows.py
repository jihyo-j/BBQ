#!/usr/bin/env python3
"""Rows of the two BGE-M3 campaigns (MS MARCO, DBpedia) in the schema of the full16 recall-QPS tables.

The campaigns (run_msmarco_bgem3_campaign.py, run_dbpedia_bgem3_campaign.py) repeat the full16_12methods_t24 layout
at T=1 and T=24, so every row is built exactly as build_latest_full16_11methods_t24_csv.py builds its rows, with the
thread count as a parameter.  Output: latest_bgem3_swap/rows_t{1,24}.csv (440 rows each = 2 datasets x 11 methods x 20).
These rows replace msmarco_bge1024 (-> msmarco_bgem3_1024) and dbpedia_bgel1024_beir400
(-> dbpedia_bgem3_1024) in the paper tables.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import build_latest_full16_10methods_t1_csv as base
from build_latest_full16_11methods_t1_csv import FIELDS, FP_METHOD

METHODS = {**base.METHODS, FP_METHOD: "FP32 HNSW RAM"}
CAMPAIGNS = {
    "msmarco_bgem3_1024": (base.EXP / "msmarco_bgem3_campaign", "MSMARCO"),
    "dbpedia_bgem3_1024": (base.EXP / "dbpedia_bgem3_campaign", "DBpedia"),
}
OUT = base.EXP / "latest_bgem3_swap"
FP_FILE = "fp_hnsw_ram/msmarco_dbpedia_quora_nq_fp_hnsw_ram_t1_t24.csv"


def spec_of(key: str, root: Path, corpus: str) -> dict[str, object]:
    item = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))["datasets"][0]
    assert item["key"] == key, item["key"]
    return {"dataset": key, "corpus": corpus, "model": "BGE-M3 vanilla", "dim": int(item["dim"]),
            "nb": int(item["nb"]), "nq": int(item["nq"]) - int(item["calibration_rows"])}


def rows_for(threads: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, (root, corpus) in CAMPAIGNS.items():
        spec = spec_of(key, root, corpus)

        def add(path: Path, method: str | None = None, *, fp: bool = False) -> None:
            for src in base.read_csv(path):
                if src.get("dataset") and src["dataset"] != key:
                    continue
                t = int(float(src.get("search_threads") or src.get("threads") or 0))
                if t != threads:
                    continue
                canonical = method or base.FOUR_METHOD_MAP.get(src.get("method_key"), src.get("method_key"))
                assert canonical in METHODS, (path, canonical)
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
                    "search_threads": threads, "method_group": canonical,
                    "search_parameter": parameter, "search_parameter_value": value,
                    "rerank_n": src.get("rerank_n", ""),
                    "fp_vectors_per_query": src.get("fp_vectors_per_query") or src.get("fp_vectors_per_query_mean", ""),
                    "fp_4k_pages_per_query": src.get("fp_4k_pages_per_query") or src.get("fp_4k_pages_per_query_mean", ""),
                    "recall_at_10": src["recall_at_10"], "qps": src["qps"],
                    "qps_stddev": src.get("qps_stddev", ""), "rounds": src["rounds"],
                    "storage": src.get("storage") or "resident d/8 routing codes + SSD FP32 sidecar",
                    "io_engine": src.get("io_engine") or "O_DIRECT io_uring one fixed-R batch per query",
                    "query_scope": src.get("query_scope") or "held-out test queries",
                    "source_group": root.name,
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

        t = f"t{threads}"
        add(root / "four_methods" / key / f"summary_{t}.csv")
        for folder, method in (("diskann_classic", "diskann_pq_onebit_budget"),
                               ("diskann_rabitq_1bit_adaptive_fp", "diskann_rabitq_1bit")):
            add(root / "native_matrix/diskann" / key / folder / f"search_{t}.csv", method)
        add(root / "spann_pipeann" / key / f"pipeann/search_{t}.csv", "pipeann_rabitq_1bit")
        add(root / f"faiss_pq_opq_calibrated/selected_r_heldout_{t}.csv")
        add(root / f"native_matrix/mrq_rabitq_ssd/summary_{t}.csv", "rabitq_ssd")
        add(root / FP_FILE, FP_METHOD, fp=True)

    method_rank = {k: i for i, k in enumerate(METHODS)}
    dataset_rank = {k: i for i, k in enumerate(CAMPAIGNS)}
    rows.sort(key=lambda r: (dataset_rank[r["dataset"]], method_rank[r["canonical_method"]],
                             float(r["search_parameter_value"])))
    grouped = collections.defaultdict(list)
    for row in rows:
        assert int(row["rounds"]) == 3, row
        assert math.isfinite(float(row["qps"])) and float(row["qps"]) > 0
        assert 0 <= float(row["recall_at_10"]) <= 1
        grouped[(row["dataset"], row["canonical_method"])].append(row)
    for key in CAMPAIGNS:
        for method in METHODS:
            curve = grouped[(key, method)]
            assert len(curve) == len({float(r["search_parameter_value"]) for r in curve}) == 20, (key, method, len(curve))
    assert len(rows) == 2 * len(METHODS) * 20, len(rows)
    return rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for threads in (1, 24):
        rows = rows_for(threads)
        base.atomic_csv(OUT / f"rows_t{threads}.csv", FIELDS, rows)
        print(OUT / f"rows_t{threads}.csv", len(rows))


if __name__ == "__main__":
    main()
