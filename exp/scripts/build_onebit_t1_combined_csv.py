#!/usr/bin/env python3
"""Combine validated one-bit-budget T1 disk and Faiss curves.

Only curves whose routing code is exactly d/8 bytes per database vector are
accepted.  d/8 Faiss backfill results take precedence over 1024-D M128
results.  Missing curves are recorded in a separate coverage CSV rather
than being silently substituted with an incompatible result.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiment"
DISK_ROOT = EXP / "onebit_disk_baselines_t1"
DISK_CSV = DISK_ROOT / "all_results_t1.csv"
DATASET_MANIFEST = DISK_ROOT / "dataset_manifest.json"
OUTPUT_ROOT = EXP / "onebit_t1_combined"
MAIN4_FINAL_CSV = OUTPUT_ROOT / "msmarco_dbpedia_nq_quora_t1_onebit.csv"

NEW_D8 = (
    EXP / "faiss_pq_opq_d8_main_non1024_t1" / "selected_r_heldout_t1.csv"
)
NEW_D8_RAW = EXP / "faiss_pq_opq_d8_main_non1024_t1" / "raw"
OPENAI_NQ_QUORA_D8 = (
    EXP
    / "openai_nq_quora_12methods_t1"
    / "faiss_pq_opq_calibrated"
    / "selected_r_heldout_t1.csv"
)
LEGACY_SELECTION = (
    EXP
    / "diskveclab_full_matrix"
    / "pq_opq_rerank_pareto_uring"
    / "target99_max_qps_t1.csv"
)
LEGACY_SWEEP = (
    EXP
    / "diskveclab_full_matrix"
    / "pq_opq_rerank_pareto_uring"
    / "summary_t1.csv"
)

DISK_METHODS = {
    "diskann_pq_onebit_budget": "DiskANN-PQ d/8",
    "diskann_rabitq_1bit": "DiskANN-RaBitQ 1-bit",
    "spann_pq_onebit_budget": "SPANN-PQ d/8",
    "pipeann_rabitq_1bit": "PipeANN-RaBitQ 1-bit",
}
FAISS_METHODS = {
    "pq8d8": "Faiss PQ d/8",
    "opq8d8": "Faiss OPQ-PQ d/8",
}
METHOD_ORDER = (*DISK_METHODS, *FAISS_METHODS)
EFS = (
    64, 72, 80, 88, 96, 104, 112, 120, 128, 144,
    160, 176, 192, 208, 224, 240, 256, 320, 512, 1024,
)

ACTIVE_BACKFILL_DATASETS = {
    "msmarco_te3small1536",
    "dbpedia_te3small1536",
    "msmarco_e5mistral4096",
    "dbpedia_e5mistral4096",
    "quora_e5mistral4096",
    "nq_e5mistral4096",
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
    "recall_at_10",
    "qps",
    "qps_stddev",
    "rounds",
    "source_group",
    "source_csv",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_int(value: object) -> int:
    return int(float(str(value)))


def atomic_csv(path: Path, rows: list[dict[str, object]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def canonical_corpus(value: object) -> str:
    names = {
        "msmarco": "MSMARCO",
        "dbpedia": "DBpedia",
        "nq": "NQ",
        "quora": "Quora",
    }
    text = str(value)
    return names.get(text.lower(), text)


def metadata() -> tuple[list[str], dict[str, dict[str, object]]]:
    payload = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    items = payload["datasets"]
    order = [str(item["dataset"]) for item in items]
    return order, {str(item["dataset"]): item for item in items}


def normalize_disk(row: dict[str, str], spec: dict[str, object]) -> dict[str, object]:
    canonical = row["canonical_method"]
    dim = as_int(row["dim"])
    expected_bytes = dim // 8
    actual_bytes = as_int(row["nominal_code_bytes_per_vector"])
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"incompatible disk code budget: {row['dataset']}/{canonical}: "
            f"{actual_bytes} != {expected_bytes}"
        )
    if row["code_budget_policy"] != "one-bit-per-original-dimension":
        raise RuntimeError(f"unexpected disk budget policy: {row}")
    knob = "internal_heads" if canonical == "spann_pq_onebit_budget" else "Lsearch"
    return {
        "dataset": row["dataset"],
        "corpus": row["corpus"],
        "model": row["model"],
        "dim": dim,
        "nb": row["nb"],
        "nq": row["nq"],
        "search_threads": row.get("search_threads") or row.get("threads") or "1",
        "canonical_method": canonical,
        "method": DISK_METHODS[canonical],
        "method_group": "disk_based",
        "code_budget_policy": "d/8 bytes per vector",
        "code_bytes_per_vector": expected_bytes,
        "routing_bits_per_dimension": 1.0,
        "routing_code_scope": row.get("resident_code_scope", ""),
        "search_parameter": knob,
        "search_parameter_value": row.get(knob, ""),
        "rerank_n": row.get("rerank_n", ""),
        "recall_at_10": row["recall_at_10"],
        "qps": row["qps"],
        "qps_stddev": row.get("qps_stddev", ""),
        "rounds": row.get("rounds") or row.get("measurement_rounds", ""),
        "source_group": "onebit_disk_baselines_t1",
        "source_csv": row.get("result_source", str(DISK_CSV)),
    }


def normalize_faiss(
    row: dict[str, str],
    spec: dict[str, object],
    canonical: str,
    source_group: str,
    source_path: Path,
) -> dict[str, object]:
    dim = int(spec["dim"])
    expected_bytes = dim // 8
    return {
        "dataset": row["dataset"],
        "corpus": spec["corpus"],
        "model": spec["model"],
        "dim": dim,
        "nb": spec["nb"],
        "nq": spec["nq"],
        "search_threads": row.get("search_threads", "1"),
        "canonical_method": canonical,
        "method": FAISS_METHODS[canonical],
        "method_group": "faiss_hnsw_ssd_rerank",
        "code_budget_policy": "d/8 bytes per vector",
        "code_bytes_per_vector": expected_bytes,
        "routing_bits_per_dimension": 1.0,
        "routing_code_scope": "all database vectors resident; FP32 sidecar on SSD",
        "search_parameter": row.get("search_parameter", "efSearch"),
        "search_parameter_value": row.get("search_parameter_value") or row.get("efSearch", ""),
        "rerank_n": row.get("rerank_n", ""),
        "recall_at_10": row["recall_at_10"],
        "qps": row["qps"],
        "qps_stddev": row.get("qps_stddev", ""),
        "rounds": row.get("rounds", ""),
        "source_group": source_group,
        "source_csv": row.get("source_csv", str(source_path)),
    }


def validate_curve(
    key: tuple[str, str],
    rows: list[dict[str, str]],
    spec: dict[str, object],
    *,
    explicit_code_bytes: bool,
    expected_points: int | None = 20,
) -> None:
    if expected_points is not None and len(rows) != expected_points:
        raise RuntimeError(
            f"curve must have {expected_points} search points: {key}: {len(rows)}"
        )
    if expected_points is None and not rows:
        raise RuntimeError(f"empty curve: {key}")
    dim = int(spec["dim"])
    expected_bytes = dim // 8
    if explicit_code_bytes:
        values = {as_int(row["code_bytes_per_vector"]) for row in rows}
        if values != {expected_bytes}:
            raise RuntimeError(f"bad Faiss d/8 code budget: {key}: {values}")
    if {as_int(row["search_threads"]) for row in rows} != {1}:
        raise RuntimeError(f"not T1: {key}")
    if {as_int(row.get("test_queries", row.get("nq", -1))) for row in rows} != {int(spec["nq"])}:
        raise RuntimeError(f"held-out query count mismatch: {key}")


def summarize_complete_raw(
    path: Path,
    dataset: str,
    method: str,
    spec: dict[str, object],
) -> list[dict[str, str]] | None:
    """Return a 20-point summary only after all three T1 rounds are durable."""
    rows = read_csv(path)
    grouped: dict[int, list[dict[str, str]]] = {}
    try:
        for row in rows:
            ef = as_int(row["efSearch"])
            grouped.setdefault(ef, []).append(row)
        expected_pairs = {(ef, rid) for ef in EFS for rid in (1, 2, 3)}
        actual_pairs = {
            (as_int(row["efSearch"]), as_int(row["round"])) for row in rows
        }
        expected_bytes = int(spec["dim"]) // 8
        if (
            actual_pairs != expected_pairs
            or {as_int(row["threads"]) for row in rows} != {1}
            or {as_int(row["nq"]) for row in rows} != {int(spec["nq"])}
            or {as_int(row["code_bytes_per_vector"]) for row in rows}
            != {expected_bytes}
            or {row["dataset"] for row in rows} != {dataset}
            or len({as_int(row["rerank_n"]) for row in rows}) != 1
        ):
            return None
    except (KeyError, ValueError):
        return None

    rerank_n = as_int(rows[0]["rerank_n"])
    output: list[dict[str, str]] = []
    for ef in EFS:
        arm = grouped[ef]
        qps_values = [float(row["qps"]) for row in arm]
        output.append(
            {
                "dataset": dataset,
                "method_key": method,
                "search_threads": "1",
                "test_queries": str(spec["nq"]),
                "code_bytes_per_vector": str(int(spec["dim"]) // 8),
                "search_parameter": "efSearch",
                "search_parameter_value": str(ef),
                "efSearch": str(ef),
                "rerank_n": str(rerank_n),
                "recall_at_10": str(
                    statistics.median(float(row["recall_at_10"]) for row in arm)
                ),
                "qps": str(statistics.median(qps_values)),
                "qps_stddev": str(statistics.pstdev(qps_values)),
                "rounds": str(len(arm)),
                "source_csv": str(path),
            }
        )
    return output


def faiss_curves(
    order: list[str], specs: dict[str, dict[str, object]]
) -> tuple[dict[tuple[str, str], tuple[list[dict[str, str]], str, Path]], list[str]]:
    curves: dict[tuple[str, str], tuple[list[dict[str, str]], str, Path]] = {}
    notes: list[str] = []

    def ingest_exact(path: Path, source_group: str) -> None:
        if not path.is_file():
            return
        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in read_csv(path):
            dataset = row.get("dataset", "")
            method = row.get("method_key", "")
            if dataset in specs and method in FAISS_METHODS:
                grouped.setdefault((dataset, method), []).append(row)
        for key, rows in grouped.items():
            validate_curve(key, rows, specs[key[0]], explicit_code_bytes=True)
            curves[key] = (rows, source_group, path)

    # Highest priority: the d/8 non-1024 backfill.
    ingest_exact(NEW_D8, "faiss_d8_non1024_backfill")
    # The runner rewrites its consolidated summary in dataset order after a
    # restart.  Read fully durable raw curves as well so live aggregation never
    # loses a curve that was completed before that restart.
    raw_added = 0
    if NEW_D8_RAW.is_dir():
        for dataset in order:
            for method in FAISS_METHODS:
                candidates = sorted(
                    (NEW_D8_RAW / dataset / method).glob(
                        "heldout_selected.r*.t1.csv"
                    ),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
                for path in candidates:
                    rows = summarize_complete_raw(
                        path, dataset, method, specs[dataset]
                    )
                    if rows is None:
                        continue
                    validate_curve(
                        (dataset, method), rows, specs[dataset],
                        explicit_code_bytes=True,
                    )
                    if (dataset, method) not in curves:
                        raw_added += 1
                    curves[(dataset, method)] = (
                        rows, "faiss_d8_completed_raw", path
                    )
                    break
    notes.append(f"Completed raw backfill curves added: {raw_added}")
    # The NQ/Quora OpenAI campaign uses 192-byte d/8 codes.
    before = set(curves)
    if OPENAI_NQ_QUORA_D8.is_file():
        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in read_csv(OPENAI_NQ_QUORA_D8):
            key = (row.get("dataset", ""), row.get("method_key", ""))
            if key[0] in specs and key[1] in FAISS_METHODS and key not in curves:
                grouped.setdefault(key, []).append(row)
        for key, rows in grouped.items():
            validate_curve(key, rows, specs[key[0]], explicit_code_bytes=True)
            curves[key] = (rows, "openai_nq_quora_d8", OPENAI_NQ_QUORA_D8)
    notes.append(f"OpenAI NQ/Quora exact curves added: {len(set(curves) - before)}")

    # M128 curves are exactly d/8 only for 1024-D datasets.  Use the
    # R selected by the joint ef/R calibration, then retain its full 20-point curve.
    selections: dict[tuple[str, str], int] = {}
    legacy_name = {"pq8m128": "pq8d8", "opq8m128": "opq8d8"}
    if LEGACY_SELECTION.is_file():
        for row in read_csv(LEGACY_SELECTION):
            dataset = row.get("dataset", "")
            old_method = row.get("method_key", "")
            if dataset not in specs or old_method not in legacy_name:
                continue
            if int(specs[dataset]["dim"]) != 1024:
                continue
            selections[(dataset, old_method)] = as_int(row["rerank_n"])
    grouped_legacy: dict[tuple[str, str, int], list[dict[str, str]]] = {}
    if LEGACY_SWEEP.is_file():
        for row in read_csv(LEGACY_SWEEP):
            dataset = row.get("dataset", "")
            old_method = row.get("method_key", "")
            if (dataset, old_method) not in selections:
                continue
            rerank = as_int(row["rerank_n"])
            if rerank == selections[(dataset, old_method)]:
                grouped_legacy.setdefault((dataset, old_method, rerank), []).append(row)
    for (dataset, old_method, _), rows in grouped_legacy.items():
        canonical = legacy_name[old_method]
        key = (dataset, canonical)
        if key in curves:
            continue
        # These calibrated sweeps omit ef values below the selected R because
        # those operating points cannot supply R rerank candidates.  Preserve
        # the complete measured suffix (typically 7, 10, or 20 points).
        validate_curve(
            key,
            rows,
            specs[dataset],
            explicit_code_bytes=False,
            expected_points=None,
        )
        curves[key] = (rows, "legacy_1024_m128_exact_d8", LEGACY_SWEEP)

    return curves, notes


def build(strict: bool) -> tuple[Path, Path]:
    order, specs = metadata()
    dataset_rank = {key: index for index, key in enumerate(order)}
    method_rank = {key: index for index, key in enumerate(METHOD_ORDER)}

    output: list[dict[str, object]] = []
    disk_counts: dict[tuple[str, str], int] = {}
    for row in read_csv(DISK_CSV):
        dataset = row["dataset"]
        canonical = row["canonical_method"]
        if dataset not in specs or canonical not in DISK_METHODS:
            continue
        output.append(normalize_disk(row, specs[dataset]))
        disk_counts[(dataset, canonical)] = disk_counts.get((dataset, canonical), 0) + 1
    for dataset in order:
        for method in DISK_METHODS:
            count = disk_counts.get((dataset, method), 0)
            if count != 20:
                raise RuntimeError(f"disk curve coverage mismatch: {dataset}/{method}: {count}")

    curves, notes = faiss_curves(order, specs)
    for (dataset, canonical), (rows, source_group, source_path) in curves.items():
        for row in rows:
            output.append(
                normalize_faiss(
                    row, specs[dataset], canonical, source_group, source_path
                )
            )

    def value_rank(value: object) -> float:
        try:
            return float(str(value))
        except ValueError:
            return float("inf")

    output.sort(
        key=lambda row: (
            dataset_rank[str(row["dataset"])],
            method_rank[str(row["canonical_method"])],
            value_rank(row["search_parameter_value"]),
        )
    )

    coverage: list[dict[str, object]] = []
    missing: list[str] = []
    for dataset in order:
        spec = specs[dataset]
        for method in METHOD_ORDER:
            if method in DISK_METHODS:
                count = disk_counts.get((dataset, method), 0)
                status = "complete" if count == 20 else "missing"
                source = str(DISK_CSV)
            else:
                count = len(curves.get((dataset, method), ([], "", Path()))[0])
                source_group = curves.get((dataset, method), ([], "", Path()))[1]
                source = str(curves[(dataset, method)][2]) if count else ""
                if count:
                    status = (
                        "complete_legacy_grid"
                        if source_group == "legacy_1024_m128_exact_d8" and count < 20
                        else "complete"
                    )
                elif dataset in ACTIVE_BACKFILL_DATASETS:
                    status = "pending_active_faiss_d8_backfill"
                else:
                    status = "missing"
                if count == 0:
                    missing.append(f"{dataset}/{method}")
            coverage.append(
                {
                    "dataset": dataset,
                    "corpus": spec["corpus"],
                    "model": spec["model"],
                    "dim": spec["dim"],
                    "canonical_method": method,
                    "method": DISK_METHODS.get(method, FAISS_METHODS.get(method, method)),
                    "expected_points": count if count else 20,
                    "available_points": count,
                    "status": status,
                    "source_csv": source,
                }
            )

    if strict and missing:
        raise RuntimeError("missing exact d/8 T1 curves: " + ", ".join(missing))

    combined_path = OUTPUT_ROOT / "all_results_t1_onebit_matched.csv"
    coverage_path = OUTPUT_ROOT / "coverage_t1_onebit_matched.csv"
    atomic_csv(combined_path, output, FIELDS)
    main4_output = [
        {**row, "corpus": canonical_corpus(row["corpus"])} for row in output
    ]
    atomic_csv(MAIN4_FINAL_CSV, main4_output, FIELDS)
    atomic_csv(
        coverage_path,
        coverage,
        (
            "dataset",
            "corpus",
            "model",
            "dim",
            "canonical_method",
            "method",
            "expected_points",
            "available_points",
            "status",
            "source_csv",
        ),
    )
    atomic_json(
        OUTPUT_ROOT / "manifest.json",
        {
            "format": "onebit-t1-combined-v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "threads": 1,
            "datasets": len(order),
            "methods": len(METHOD_ORDER),
            "result_rows": len(output),
            "complete_curves": sum(
                1 for row in coverage if str(row["status"]).startswith("complete")
            ),
            "expected_curves": len(coverage),
            "missing_curves": missing,
            "notes": notes,
            "combined_csv": str(combined_path),
            "main4_final_csv": str(MAIN4_FINAL_CSV),
            "coverage_csv": str(coverage_path),
        },
    )
    return combined_path, coverage_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail unless all 96 curves exist")
    args = parser.parse_args()
    combined, coverage = build(args.strict)
    print(combined)
    print(coverage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
