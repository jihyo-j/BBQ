#!/usr/bin/env python3
"""BBQ (ADC-BQ) with a FIXED rerank budget R instead of the calibrated tau, swept over (efSearch, R).

For the Fig 9 MS MARCO / DBpedia panels: a "BBQ fixed-R" curve = the joint
(efSearch, R) Recall@10-QPS Pareto frontier, drawn next to calibrated BBQ.

Same binary, graph, FP32 sidecar, held-out test split and I/O path as the calibrated BBQ curve of the
figure (O_DIRECT io_uring, inter-query overlap, T=1 pinned to one CPU).  Fixed policy follows the
`fixed80` convention of run_adcbq_calibrated_threshold_overlap.py: candidate pool = efSearch,
FP32 rerank of the top-R ADC candidates, io_uring QD = R.

Every efSearch of the calibrated curve is also measured with its stored per-ef tau (`calib`), in the
same session, so fixed vs calibrated can be compared without binary / host drift.

Raw CSVs: OUT/raw/<key>/{fixed.ef<ef>.R<R>,calib.ef<ef>}.csv; summary: OUT/summary_t1.csv.
Resumable: a raw CSV with one row and the right nq is reused.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import bbq_data

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiment"          # the workspace of `make workspace`: binaries and result roots
BIN = EXP / "adcbq_optimized/faiss_adcbq_hnsw_calibrated"
OUT = EXP / "adcbq_fixed_r_pareto_t1"
DVL = EXP / "diskveclab_full_matrix/calibrated_adcbq_pool_top10_target99_per_ef"
RS = (10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 160, 200)

# The MS MARCO / DBpedia arms of Fig 9 and the result root of the calibrated BBQ curve whose per-ef tau is reused:
# the main matrix (run_diskveclab_full_matrix_adcbq_pool_top10_per_ef.py) or a four-method campaign
# (run_openai_beir_11methods_t1.py, run_{msmarco,dbpedia}_bgem3_campaign.py).
TAU_SOURCE = {
    "msmarco_te3small1536": "openai_beir_11methods_t1",
    "msmarco_bgem3_1024": "msmarco_bgem3_campaign",
    "msmarco_qwen1024": None,
    "msmarco_e5mistral4096": None,
    "dbpedia_te3small1536": "openai_beir_11methods_t1",
    "dbpedia_bgem3_1024": "dbpedia_bgem3_campaign",
    "dbpedia_qwen1024": None,
    "dbpedia_e5mistral4096": None,
}


def tau_path(key: str, ef: int) -> Path:
    campaign = TAU_SOURCE[key]
    if campaign is None:
        return DVL / key / "calibration" / f"pool_top10_target99.ef{ef}.json"
    return (EXP / campaign / "four_methods" / key / "adcbq_pool_top10_target99_per_ef" / key
            / f"pool_top10_target99.ef{ef}.json")


def spec(key: str) -> dict:
    """Registry inputs: base vectors, held-out test split, the dataset's shared FP-built ADC-BQ graph and its
    4 KiB-aligned FP32 copy (the binary writes the copy on first use)."""
    import run_v051_ssd_odirect_multidataset as registry

    ds = bbq_data.require(key)
    split = ds.split()
    return dict(train=ds.base, query=split.test_query, gt=split.test_gt, index=registry.DATASETS[key].adcbq_index,
                sidecar=ds.aligned, tau=lambda ef: tau_path(key, ef))


DATASETS = {key: (lambda k: lambda: spec(k))(key) for key in TAU_SOURCE}


def build_index(key: str, s: dict) -> None:
    """Build a missing graph once, unpinned with 24 threads (the binary builds when --index does not exist)."""
    if s["index"].is_file():
        return
    s["index"].parent.mkdir(parents=True, exist_ok=True)
    out = OUT / "build" / f"{key}.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(BIN), "--dataset", key, "--train", str(s["train"]), "--query", str(s["query"]), "--gt", str(s["gt"]),
           "--index", str(s["index"]), "--out", str(out), "--m", "24", "--ef-construction", "200", "--k", "10",
           "--max-queries", "50", "--rounds", "1", "--build-threads", "24", "--search-threads", "1",
           "--adc-mode", "int16", "--lut-mode", "nibble", "--graph-build", "fp", "--distance-mode", "adcbq",
           "--search-impl", "inline", "--code-layout", "block32", "--efs", "64"]
    env = {**os.environ, "OMP_NUM_THREADS": "24", "OPENBLAS_NUM_THREADS": "24", "MKL_NUM_THREADS": "24"}
    print(f"BUILD {key} -> {s['index']}", flush=True)
    t = time.time()
    with open(out.with_suffix(".log"), "w") as f:
        f.write("RUN " + " ".join(cmd) + "\n"); f.flush()
        subprocess.run(cmd, cwd=REPO, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
    assert s["index"].is_file(), f"build did not write {s['index']}"
    print(f"BUILT {key} in {time.time() - t:.0f}s", flush=True)


def done(out: Path, nq: int) -> bool:
    if not out.is_file():
        return False
    rows = list(csv.DictReader(open(out)))
    return len(rows) == 1 and int(rows[0]["nq"]) == nq


def wait_load(limit: float) -> float:
    while (l := os.getloadavg()[0]) > limit:
        print(f"WAIT load1={l:.1f} > {limit}", flush=True); time.sleep(30)
    return l


def run_one(key, s, ef, R, tau, out, args, nq):
    if done(out, nq):
        return False
    cmd = ["taskset", "-c", str(args.cpu), str(BIN), "--dataset", key, "--train", str(s["train"]),
           "--query", str(s["query"]), "--gt", str(s["gt"]), "--index", str(s["index"]), "--out", str(out),
           "--m", "24", "--ef-construction", "200", "--k", "10", "--max-queries", "0", "--rounds", str(args.rounds),
           "--build-threads", "24", "--search-threads", "1", "--adc-mode", "int16", "--lut-mode", "nibble",
           "--graph-build", "fp", "--distance-mode", "adcbq", "--search-impl", "inline", "--code-layout", "block32",
           "--efs", str(ef), "--rerank-n", str(R), "--rerank-dot", "fp32", "--fp-rerank-source", "odirect-uring",
           "--fp-rerank-norms", "onfetch", "--fp-rerank-path", str(s["sidecar"]), "--fp-rerank-overlap-queries",
           "--fp-rerank-qd", str(R)]
    if tau is not None:
        cmd += ["--calibrated-threshold-rerank-tau", repr(tau)]
    l0 = wait_load(args.max_load)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        f.write("RUN " + " ".join(cmd) + f"\nload1_before={l0}\n"); f.flush()
        subprocess.run(cmd, cwd=REPO, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"load1_after={os.getloadavg()[0]}\n")
    return True


def summarize():
    rows = []
    for key in DATASETS:
        for p in sorted((OUT / "raw" / key).glob("*.csv")) if (OUT / "raw" / key).is_dir() else []:
            r = list(csv.DictReader(open(p)))[0]
            policy = "calibrated" if p.name.startswith("calib") else "fixed"
            sub = float(r["direct_submitted_bytes_mean"]) / int(r["nq"])
            rows.append(dict(dataset=key, policy=policy, efSearch=int(r["efSearch"]),
                             R=int(r["rerank_n"]) if policy == "fixed" else "",
                             tau=r["calibrated_threshold_rerank_tau"] if policy == "calibrated" else "",
                             recall_at_10=float(r["recall_at_k"]), qps=float(r["qps"]), qps_median=float(r["qps_median"]),
                             fp_vectors_per_query=float(r["adaptive_rerank_count_mean"]) if policy == "calibrated" else int(r["rerank_n"]),
                             fp_4k_pages_per_query=sub / 4096, rounds=int(r["rounds"]), nq=int(r["nq"]), search_threads=1,
                             graph="original",
                             raw_csv=bbq_data.rel(str(p))))
    with open(OUT / "summary_t1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"SUMMARY {len(rows)} rows -> {OUT / 'summary_t1.csv'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=39)
    ap.add_argument("--max-load", type=float, default=24.0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.summarize_only:
        return summarize()
    import numpy as np
    printed = Path(__file__).resolve().parents[1] / "fig09_21_overall_t1/results/recall_qps_as_printed_t1.csv"
    efs = {}
    for r in csv.DictReader(open(printed)):
        if r["method"] == "BBQ (calibrated ADC-BQ)":
            efs.setdefault(r["dataset"], set()).add(int(float(r["search_parameter_value"])))
    for key in args.datasets:
        s = DATASETS[key]()
        for k in ("train", "query", "gt"):
            assert s[k].is_file(), (key, k, s[k])
        build_index(key, s)
        nq = int(np.fromfile(s["query"], dtype=np.int32, count=1)[0])
        grid = sorted(efs[key])
        print(f"DATASET {key} nq={nq} efs={grid}", flush=True)
        for ef in grid:
            tau = json.loads(s["tau"](ef).read_text())["tau"]
            if run_one(key, s, ef, ef, float(tau), OUT / "raw" / key / f"calib.ef{ef}.csv", args, nq):
                print(f"  calib ef={ef} done", flush=True)
            for R in [R for R in RS if R <= ef]:
                if run_one(key, s, ef, R, None, OUT / "raw" / key / f"fixed.ef{ef}.R{R}.csv", args, nq):
                    r = list(csv.DictReader(open(OUT / "raw" / key / f"fixed.ef{ef}.R{R}.csv")))[0]
                    print(f"  fixed ef={ef} R={R} recall={float(r['recall_at_k']):.4f} qps={float(r['qps']):.0f}", flush=True)
        summarize()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
