#!/usr/bin/env python3
"""Build the matched T=1 CSV for 4 corpora x 4 encoders x 10 methods.

The datasets are those of run_onebit_disk_baselines_t1.py (dataset_manifest.json); the MS MARCO and DBpedia BGE-M3
arms come from their own campaigns and are added by apply_bgem3_swap.py.  The five one-bit-budget baselines are read
from the d/8 master.  The other five methods are read from the main T1 matrix, except that all four OpenAI
panels use the text-embedding-3-small measurements of run_openai_beir_11methods_t1.py.  SPANN and Elasticsearch
BBQ are excluded; `--with-spann-es` keeps them (SPANN-PQ d/8 from the d/8 master, Elasticsearch BBQ from the main
matrix and the OpenAI campaigns) and writes the 12-method table to latest_full16_12methods_t1/ instead
(exp/fig09_21_overall_t1/results/with_spann_es/).
"""

from __future__ import annotations

import bbq_data

import csv
import json
import os
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiment"
MANIFEST = EXP / "onebit_disk_baselines_t1" / "dataset_manifest.json"
ONEBIT = EXP / "onebit_t1_combined" / "all_results_t1_onebit_matched.csv"
LEGACY_MAIN = (
    EXP
    / "diskveclab_full_matrix"
    / "recall_qps_selected_dataset_r_tq_pq_opq_no_pipeann_12methods_16datasets_t1.csv"
)
OUT_DIR = EXP / "latest_full16_10methods_t1"
RESULT_OUT = OUT_DIR / "recall_qps_all_latest_t1.csv"
COVERAGE_OUT = OUT_DIR / "coverage_latest_t1.csv"
MANIFEST_OUT = OUT_DIR / "manifest.json"

OPENAI_ROOTS = {
    "msmarco_te3small1536": EXP / "openai_beir_11methods_t1",
    "dbpedia_te3small1536": EXP / "openai_beir_11methods_t1",
    "nq_te3small1536": EXP / "openai_nq_quora_12methods_t1",
    "quora_te3small1536": EXP / "openai_nq_quora_12methods_t1",
}

OLD_METHODS = {
    "adcbq_pool_top10": "BBQ (calibrated ADC-BQ)",
    "turboquant_tq1_tuned_r": "TurboQuant TQ1+",
    "rabitq_7bit": "RaBitQ 7-bit (RAM)",
    "rabitq_1bit_adaptive": "HNSW RaBitQ 1-bit + adaptive FP",
    "rabitq_ssd": "RaBitQ-SSD B9",
}

NEW_METHODS = {
    "diskann_pq_onebit_budget": "DiskANN-PQ d/8",
    "diskann_rabitq_1bit": "DiskANN-RaBitQ 1-bit",
    "pipeann_rabitq_1bit": "PipeANN-RaBitQ 1-bit",
    "pq8d8": "Faiss PQ d/8",
    "opq8d8": "Faiss OPQ-PQ d/8",
}

METHODS = {**OLD_METHODS, **NEW_METHODS}
METHOD_ORDER = tuple(METHODS)

FOUR_METHOD_MAP = {
    "adc_bq_calibrated": "adcbq_pool_top10",
    "turboquant_tq1": "turboquant_tq1_tuned_r",
    "rabitq_b7": "rabitq_7bit",
    "rabitq_b1_adaptive": "rabitq_1bit_adaptive",
}

FIELDS = (
    "dataset",
    "corpus",
    "model",
    "dim",
    "nb",
    "nq",
    "search_threads",
    "canonical_method",
    "method",
    "method_group",
    "code_budget_policy",
    "code_bytes_per_vector",
    "routing_bits_per_dimension",
    "routing_code_scope",
    "search_parameter",
    "search_parameter_value",
    "rerank_n",
    "fp_vectors_per_query",
    "fp_4k_pages_per_query",
    "recall_at_10",
    "qps",
    "qps_stddev",
    "rounds",
    "storage",
    "io_engine",
    "query_scope",
    "source_group",
    "source_summary_csv",
    "source_measurement_csv",
)

COVERAGE_FIELDS = (
    "dataset",
    "corpus",
    "model",
    "dim",
    "canonical_method",
    "method",
    "expected_points",
    "available_points",
    "status",
    "reason",
    "source_summary_csv",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def rel(path: Path) -> str:
    return bbq_data.rel(path)


def metadata() -> tuple[list[str], dict[str, dict[str, object]]]:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items = payload["datasets"]
    order = [str(item["dataset"]) for item in items]
    return order, {str(item["dataset"]): item for item in items}


def code_metadata(method: str, dim: int) -> tuple[str, int, float, str]:
    if method == "rabitq_7bit":
        return ("7 bits per original dimension", dim * 7 // 8, 7.0, "all database vectors resident")
    if method == "rabitq_ssd":
        return (
            "d/8 resident sign prefix + SSD B9 extra bits",
            dim // 8,
            1.0,
            "1-bit prefix resident; extra bits on SSD",
        )
    return (
        "d/8 bytes per vector",
        dim // 8,
        1.0,
        "all database routing codes resident",
    )


def base_row(spec: dict[str, object], method: str) -> dict[str, object]:
    dim = int(spec["dim"])
    policy, code_bytes, bits, scope = code_metadata(method, dim)
    return {
        "dataset": spec["dataset"],
        "corpus": spec["corpus"],
        "model": spec["model"],
        "dim": dim,
        "nb": spec["nb"],
        "nq": spec["nq"],
        "search_threads": 1,
        "canonical_method": method,
        "method": METHODS[method],
        "code_budget_policy": policy,
        "code_bytes_per_vector": code_bytes,
        "routing_bits_per_dimension": bits,
        "routing_code_scope": scope,
    }


def add_onebit(rows: list[dict[str, object]], specs: dict[str, dict[str, object]]) -> None:
    for src in read_csv(ONEBIT):
        method = src["canonical_method"]
        if method not in NEW_METHODS:
            continue
        spec = specs[src["dataset"]]
        row = base_row(spec, method)
        expected_bytes = int(spec["dim"]) // 8
        assert int(float(src["code_bytes_per_vector"])) == expected_bytes
        assert int(float(src["search_threads"])) == 1
        row.update(
            {
                "method_group": src["method_group"],
                "search_parameter": src["search_parameter"],
                "search_parameter_value": src["search_parameter_value"],
                "rerank_n": src["rerank_n"],
                "fp_vectors_per_query": src["rerank_n"],
                "fp_4k_pages_per_query": "",
                "recall_at_10": src["recall_at_10"],
                "qps": src["qps"],
                "qps_stddev": src["qps_stddev"],
                "rounds": src["rounds"],
                "storage": "resident d/8 routing code + native SSD search/refinement",
                "io_engine": "method-native SSD path",
                "query_scope": "held-out test queries",
                "source_group": src["source_group"],
                "source_summary_csv": rel(ONEBIT),
                "source_measurement_csv": src["source_csv"],
            }
        )
        rows.append(row)


def add_nonopenai_old(rows: list[dict[str, object]], specs: dict[str, dict[str, object]]) -> None:
    for src in read_csv(LEGACY_MAIN):
        dataset = src["dataset"]
        method = src["method_key"]
        if dataset not in specs or dataset in OPENAI_ROOTS:
            continue
        if method not in OLD_METHODS:
            continue
        spec = specs[dataset]
        assert int(float(src["search_threads"])) == 1
        row = base_row(spec, method)
        row.update(
            {
                "method_group": "existing_main_t1_baseline",
                "search_parameter": src["search_parameter"],
                "search_parameter_value": src["search_parameter_value"],
                "rerank_n": src["rerank_n"],
                "fp_vectors_per_query": src["rerank_n"],
                "fp_4k_pages_per_query": "",
                "recall_at_10": src["recall_at_10"],
                "qps": src["qps"],
                "qps_stddev": "",
                "rounds": src["rounds"],
                "storage": src["storage"],
                "io_engine": src["io_engine"],
                "query_scope": "held-out test queries",
                "source_group": "diskveclab_full_matrix",
                "source_summary_csv": rel(LEGACY_MAIN),
                "source_measurement_csv": src["source_csv"],
            }
        )
        rows.append(row)


def add_openai_four(
    rows: list[dict[str, object]],
    dataset: str,
    root: Path,
    spec: dict[str, object],
) -> None:
    summary = root / "four_methods" / dataset / "summary_t1.csv"
    for src in read_csv(summary):
        if src["method_key"] not in FOUR_METHOD_MAP:
            continue
        method = FOUR_METHOD_MAP[src["method_key"]]
        assert int(float(src["search_threads"])) == 1
        row = base_row(spec, method)
        row.update(
            {
                "method_group": "latest_openai_four_methods_t1",
                "search_parameter": src["search_parameter"],
                "search_parameter_value": src["search_parameter_value"],
                "rerank_n": src["rerank_n"],
                "fp_vectors_per_query": src["fp_vectors_per_query"],
                "fp_4k_pages_per_query": src["fp_4k_pages_per_query"],
                "recall_at_10": src["recall_at_10"],
                "qps": src["qps"],
                "qps_stddev": src["qps_stddev"],
                "rounds": src["rounds"],
                "storage": src["storage"],
                "io_engine": src["io_engine"],
                "query_scope": src["query_scope"],
                "source_group": root.name,
                "source_summary_csv": rel(summary),
                "source_measurement_csv": src["source_csv"],
            }
        )
        rows.append(row)


def add_openai_es(
    rows: list[dict[str, object]],
    dataset: str,
    root: Path,
    spec: dict[str, object],
) -> None:
    summary = root / "elasticsearch_bbq" / dataset / "all_results_t1.csv"
    for src in read_csv(summary):
        method = "elasticsearch_bbq"
        assert int(float(src["client_concurrency"])) == 1
        row = base_row(spec, method)
        row.update(
            {
                "method_group": "elasticsearch_bbq",
                "search_parameter": "num_candidates",
                "search_parameter_value": src["num_candidates"],
                "rerank_n": src["fp_rerank"],
                "fp_vectors_per_query": src["fp_vectors_per_query_mean"],
                "fp_4k_pages_per_query": src["fp_4k_pages_per_query_mean"],
                "recall_at_10": src["recall_at_10"],
                "qps": src["qps"],
                "qps_stddev": src["qps_stddev"],
                "rounds": src["rounds"],
                "storage": "Lucene BBQ HNSW + FP rerank",
                "io_engine": src["io_path"],
                "query_scope": src["timing_scope"],
                "source_group": root.name,
                "source_summary_csv": rel(summary),
                "source_measurement_csv": rel(summary),
            }
        )
        rows.append(row)


def add_openai_ssd(
    rows: list[dict[str, object]],
    dataset: str,
    root: Path,
    spec: dict[str, object],
) -> None:
    summary = root / "native_matrix" / "mrq_rabitq_ssd" / "summary_t1.csv"
    for src in read_csv(summary):
        if src["dataset"] != dataset or src["method_key"] != "rabitq_ssd":
            continue
        method = "rabitq_ssd"
        assert int(float(src["search_threads"])) == 1
        row = base_row(spec, method)
        row.update(
            {
                "method_group": "rabitq_ssd",
                "search_parameter": src["search_parameter"],
                "search_parameter_value": src["search_parameter_value"],
                "rerank_n": "",
                "fp_vectors_per_query": "",
                "fp_4k_pages_per_query": "",
                "recall_at_10": src["recall_at_10"],
                "qps": src["qps"],
                "qps_stddev": "",
                "rounds": src["rounds"],
                "storage": src["storage"],
                "io_engine": src["io_engine"],
                "query_scope": "held-out test queries",
                "source_group": root.name,
                "source_summary_csv": rel(summary),
                "source_measurement_csv": src["source_csv"],
            }
        )
        rows.append(row)


def add_openai(rows: list[dict[str, object]], specs: dict[str, dict[str, object]]) -> None:
    for dataset, root in OPENAI_ROOTS.items():
        spec = specs[dataset]
        add_openai_four(rows, dataset, root, spec)
        add_openai_ssd(rows, dataset, root, spec)
        if "elasticsearch_bbq" in METHODS:
            add_openai_es(rows, dataset, root, spec)


def enable_spann_es() -> None:
    """Keep SPANN-PQ d/8 and Elasticsearch BBQ, and write to latest_full16_12methods_t1/."""
    global METHOD_ORDER, OUT_DIR, RESULT_OUT, COVERAGE_OUT, MANIFEST_OUT
    NEW_METHODS["spann_pq_onebit_budget"] = "SPANN-PQ d/8"
    OLD_METHODS["elasticsearch_bbq"] = "Elasticsearch BBQ"
    METHODS.clear()
    METHODS.update({**OLD_METHODS, **NEW_METHODS})
    METHOD_ORDER = tuple(METHODS)
    OUT_DIR = EXP / "latest_full16_12methods_t1"
    RESULT_OUT = OUT_DIR / "recall_qps_t1.csv"
    COVERAGE_OUT = OUT_DIR / "coverage_t1.csv"
    MANIFEST_OUT = OUT_DIR / "manifest.json"


def numeric(value: object) -> float:
    try:
        return float(str(value))
    except ValueError:
        return float("inf")


def build() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    order, specs = metadata()
    dataset_rank = {dataset: index for index, dataset in enumerate(order)}
    method_rank = {method: index for index, method in enumerate(METHOD_ORDER)}

    rows: list[dict[str, object]] = []
    add_onebit(rows, specs)
    add_nonopenai_old(rows, specs)
    add_openai(rows, specs)
    rows.sort(
        key=lambda row: (
            dataset_rank[str(row["dataset"])],
            method_rank[str(row["canonical_method"])],
            numeric(row["search_parameter_value"]),
        )
    )

    assert {str(row["dataset"]) for row in rows} <= set(specs)
    assert {int(float(str(row["search_threads"]))) for row in rows} == {1}
    assert all("digit" not in str(row["source_measurement_csv"]).lower() for row in rows)

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        key = (str(row["dataset"]), str(row["canonical_method"]))
        grouped.setdefault(key, []).append(row)
        point = (*key, str(row["search_parameter_value"]))
        assert point not in seen, f"duplicate curve point: {point}"
        seen.add(point)
        if row["canonical_method"] in NEW_METHODS:
            assert int(row["code_bytes_per_vector"]) == int(row["dim"]) // 8
            assert float(row["routing_bits_per_dimension"]) == 1.0

    expected_pairs = len(order) * len(METHODS)
    assert len(grouped) == expected_pairs, (len(grouped), expected_pairs)

    coverage: list[dict[str, object]] = []
    for dataset in order:
        spec = specs[dataset]
        for method in METHOD_ORDER:
            available = grouped.get((dataset, method), [])
            count = len(available)
            if count == 20:
                status = "complete"
                reason = ""
            elif count:
                status = "partial_grid"
                reason = "latest available curve uses fewer than the standard 20 search points"
            else:
                status = "missing"
                reason = "no matched latest T1 curve found"
            coverage.append(
                {
                    "dataset": dataset,
                    "corpus": spec["corpus"],
                    "model": spec["model"],
                    "dim": spec["dim"],
                    "canonical_method": method,
                    "method": METHODS[method],
                    "expected_points": 20,
                    "available_points": count,
                    "status": status,
                    "reason": reason,
                    "source_summary_csv": (
                        available[0]["source_summary_csv"] if available else ""
                    ),
                }
            )

    assert len(coverage) == len(order) * len(METHODS)
    return rows, coverage


def main() -> None:
    import sys
    if "--with-spann-es" in sys.argv[1:]:
        enable_spann_es()
    rows, coverage = build()
    atomic_csv(RESULT_OUT, FIELDS, rows)
    atomic_csv(COVERAGE_OUT, COVERAGE_FIELDS, coverage)
    payload = {
        "format": f"latest-full16-{len(METHODS)}methods-t1-v1",
        "threads": 1,
        "datasets": len(metadata()[0]),
        "methods": len(METHODS),
        "result_rows": len(rows),
        "available_curves": sum(int(row["available_points"]) > 0 for row in coverage),
        "complete_20_point_curves": sum(row["status"] == "complete" for row in coverage),
        "partial_curves": sum(row["status"] == "partial_grid" for row in coverage),
        "missing_curves": sum(str(row["status"]).startswith("missing") for row in coverage),
        "notes": [
            "All OpenAI panels use text-embedding-3-small measurements.",
            "MS MARCO and DBpedia BGE-M3 are added by apply_bgem3_swap.py.",
            "SPANN and Elasticsearch BBQ are " + ("included." if "elasticsearch_bbq" in METHODS else "excluded."),
            "The disk/Faiss baselines use d/8-byte resident routing codes.",
        ],
        "results_csv": rel(RESULT_OUT),
        "coverage_csv": rel(COVERAGE_OUT),
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST_OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, MANIFEST_OUT)
    print(RESULT_OUT)
    print(COVERAGE_OUT)
    print(MANIFEST_OUT)


if __name__ == "__main__":
    main()
