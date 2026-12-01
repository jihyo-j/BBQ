#!/usr/bin/env python3
"""Write exp/fig20_equal_memory/results/index_sizes.csv from the build manifests of run_qwen1024_equal_dram_t1.py.

    python3 exp/scripts/build_equal_memory_index_sizes.py [--out exp/fig20_equal_memory/results/index_sizes.csv]

Per dataset: BBQ's in-RAM index (the .faiss of 1-bit codes + HNSW graph, the budget anchor) and its codes alone;
DiskANN's PQ128 codes + pivots (DRAM) and disk index (SSD); SPANN's head index (DRAM) and full index for each head ratio.
RaBitQ-SSD: in-DRAM index and SSD file for each memdim.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import bbq_data
import run_qwen1024_equal_dram_t1 as eq

MIB = 1024 * 1024
HEADER = ["dataset", "method", "config", "component", "bytes", "mib", "pct_of_bbq_index", "where", "source"]


def rows_for(key: str) -> list[list]:
    root = eq.RESULT_ROOT / key
    anchor = json.loads((root / "budget_plan.json").read_text())["anchor_bytes"]
    nb = bbq_data.require(key).base
    with open(nb, "rb") as f:
        n = int.from_bytes(f.read(4), "little")

    def row(method, config, component, nbytes, where, source):
        return [key, method, config, component, int(nbytes), round(nbytes / MIB, 1),
                round(100.0 * nbytes / anchor, 1), where, source]

    out = [
        row("BBQ", "-", "1-bit codes + HNSW graph (.faiss)", anchor, "DRAM (100%+) or SSD-paged (<100%)",
            f"{key}/budget_plan.json anchor_bytes"),
        row("BBQ", "-", "1-bit codes only", n * eq.ADC_CODE_BYTES, "DRAM in codes-in-DRAM layouts",
            "summary.csv accounted_breakdown codes="),
    ]
    dk = root / "diskann" / "build_manifest.json"
    if dk.is_file():
        m = json.loads(dk.read_text())
        cfg = f"PQ{m['pq_bytes_per_vector']}, R={m['max_degree']}, L={m['Lbuild']}"
        src = f"{key}/diskann/build_manifest.json"
        out.append(row("DiskANN", cfg, f"PQ{m['pq_bytes_per_vector']} codes + pivots",
                       m["ram_pq_payload_codebooks_bytes"], "DRAM", src))
        out.append(row("DiskANN", cfg, "disk index (FP32 vectors + adjacency)", m["disk_index_bytes"], "SSD", src))
    for ratio in eq.SPANN_RATIOS:
        lab = f"head{round(ratio * 100):03d}"
        sp = root / "spann" / lab / "build_manifest.json"
        if not sp.is_file():
            continue
        m = json.loads(sp.read_text())
        cfg, src = f"head ratio {ratio:g}", f"{key}/spann/{lab}/build_manifest.json"
        if m.get("head_index_bytes") is not None:
            out.append(row("SPANN", cfg, "head index (PQ128 head codes + BKT + RNG graph)", m["head_index_bytes"],
                           "DRAM", src))
        out.append(row("SPANN", cfg, "full index (head + postings)", m["index_bytes"],
                       "SSD (postings) + DRAM (head)", src))
    for memdim in eq.RABITQ_SSD_MEMDIMS:
        rq = root / "rabitq_ssd" / f"memdim{memdim}" / "summary.json"
        if not rq.is_file():
            continue
        m = json.loads(rq.read_text())[0]
        cfg, src = f"B9, C=977, memdim {memdim}", f"{key}/rabitq_ssd/memdim{memdim}/summary.json"
        out.append(row("RaBitQ-SSD", cfg, "in-DRAM index (1-bit code prefix + IVF lists + centroids)",
                       m["accounted_resident_bytes"], "DRAM", src))
        out.append(row("RaBitQ-SSD", cfg, "SSD file (rest of the 1-bit code + 8 extra bits)", m["index_ssd_bytes"],
                       "SSD", src))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["msmarco_qwen1024", "nq_qwen06_1024"])
    ap.add_argument("--out", type=Path,
                    default=bbq_data.EXP / "fig20_equal_memory" / "results" / "index_sizes.csv")
    a = ap.parse_args()
    rows = [r for key in a.datasets for r in rows_for(key)]
    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
