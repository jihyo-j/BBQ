#!/usr/bin/env python3
"""Swap the two BGE arms of the paper tables for their BGE-M3 measurements.

msmarco_bge1024 -> msmarco_bgem3_1024 and dbpedia_bgel1024_beir400 -> dbpedia_bgem3_1024, using
latest_bgem3_swap/rows_t{1,24}.csv (build_bgem3_swap_rows.py).  In each table the new rows take the place of the old
dataset's rows (in a table built from the registry runs, which has no BGE rows, they follow the OpenAI rows of the same
corpus); every other row is kept byte-for-byte.  Usage: apply_bgem3_swap.py <BBQ>/exp [table.csv ...]
With table arguments only those tables (and the coverage table next to each) are processed.
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

ROWS = Path(__file__).resolve().parents[1] / "experiment" / "latest_bgem3_swap"   # build_bgem3_swap_rows.py output
SWAP = {"msmarco_bge1024": "msmarco_bgem3_1024",
        "dbpedia_bgel1024_beir400": "dbpedia_bgem3_1024"}
ANCHOR = {"msmarco_bgem3_1024": "msmarco_te3small1536", "dbpedia_bgem3_1024": "dbpedia_te3small1536"}
# (table, its coverage table) per thread count
TABLES = {
    1: [("fig09_21_overall_t1/results/recall_qps_as_printed_t1.csv",
         "fig09_21_overall_t1/results/coverage_latest_t1.csv"),
        ("fig09_21_overall_t1/results/with_spann_es/recall_qps_t1.csv",
         "fig09_21_overall_t1/results/with_spann_es/coverage_t1.csv")],
    24: [("fig22_overall_t24/results/recall_qps_all_latest_t24.csv",
          "fig22_overall_t24/results/coverage_latest_t24.csv")],
}


def read(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    with path.open(encoding="utf-8", newline="") as handle:
        text = handle.read()
    newline = "\r\n" if text.split("\n", 1)[0].endswith("\r") else "\n"
    reader = csv.DictReader(io.StringIO(text))
    return list(reader.fieldnames or []), list(reader), newline


def write(path: Path, fields: list[str], rows: list[dict[str, object]], newline: str) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator=newline, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        handle.write(buffer.getvalue())
    tmp.replace(path)


def splice(rows: list[dict[str, str]], new: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    """Put the BGE-M3 rows where the old BGE rows (or earlier BGE-M3 rows) were; in a table built from the registry
    runs, which has neither, put them right after the OpenAI rows of the same corpus."""
    out: list[dict[str, object]] = []
    placed = set()
    for row in rows:
        old = row["dataset"]
        target = SWAP.get(old, old if old in SWAP.values() else None)
        if target is not None:
            if target not in placed:
                out.extend(new[target])
                placed.add(target)
            continue
        out.append(row)
    for target in SWAP.values():
        if target in placed:
            continue
        anchor = max(i for i, row in enumerate(out) if row["dataset"] == ANCHOR[target])
        out[anchor + 1:anchor + 1] = new[target]
        placed.add(target)
    return out


def main() -> None:
    exp = Path(sys.argv[1]).resolve()
    selected = sys.argv[2:]
    for threads, tables in TABLES.items():
        if selected:
            tables = [pair for pair in tables if pair[0] in selected]
        if not tables:
            continue
        _, fresh, _ = read(ROWS / f"rows_t{threads}.csv")
        by_key: dict[str, list[dict[str, object]]] = {}
        for row in fresh:
            by_key.setdefault(row["dataset"], []).append(row)
        for name, coverage_name in tables:
            path = exp / name
            fields, rows, newline = read(path)
            assert set(fields) <= set(fresh[0]), [f for f in fields if f not in fresh[0]]
            methods = {r["canonical_method"] for r in rows}      # only the methods this table compares
            new = {k: [{f: r[f] for f in fields} for r in v if r["canonical_method"] in methods]
                   for k, v in by_key.items()}
            out = splice(rows, new)
            write(path, fields, out, newline)
            print(f"{name}: {len(rows)} -> {len(out)} rows")

            path = exp / coverage_name
            fields, rows, newline = read(path)
            cov = {}
            for key, curve in new.items():
                cov[key] = []
                for method in dict.fromkeys(r["canonical_method"] for r in curve):
                    points = [r for r in curve if r["canonical_method"] == method]
                    first = points[0]
                    cov[key].append({"dataset": key, "corpus": first["corpus"], "model": first["model"],
                                     "dim": first["dim"], "canonical_method": method, "method": first["method"],
                                     "expected_points": 20, "available_points": len(points),
                                     "status": "complete", "reason": "",
                                     "source_summary_csv": first["source_summary_csv"]})
            out = splice(rows, {k: [{f: r.get(f, "") for f in fields} for r in v] for k, v in cov.items()})
            write(path, fields, out, newline)
            print(f"{coverage_name}: {len(rows)} -> {len(out)} rows")


if __name__ == "__main__":
    main()
