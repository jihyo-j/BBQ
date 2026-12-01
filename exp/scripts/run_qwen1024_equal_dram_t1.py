#!/usr/bin/env python3
"""Equal-DRAM recall/QPS sweep on MSMARCO and NQ Qwen3-0.6B (1024-d), T=1.

Every method gets the same absolute DRAM budget and spends it as its design allows:

* ADC-BQ calibrated (per-ef split-conformal tau, target 0.99):
    budget >= 100%: graph + 1-bit codes resident (the paper configuration,
                    inter-query FP I/O overlap); any surplus is left unused.
    budget <  100%: graph + codes paged from SSD (4 KiB pages, io_uring QD48)
                    through a page cache of (budget - node locators) bytes.
* BBQ equal-memory layouts of Fig 20 (method ``adcbq_eqmem``): codes resident,
  LDG-colocated adjacency paged from SSD with the adjacency pages of the next
  8 candidates prefetched.  At 50% every 1-bit code fits; at 25% the codes of
  the highest-level, highest-in-degree nodes are pinned up to the budget and
  the rest are read from a flat code file with code-page lookahead.
* DiskANN-Classic: RAM PQ128 (= 1-bit BQ code bytes at d=1024) + SSD FP32
  graph nodes; (budget - PQ payload) bytes go to the BFS node cache.
* SPANN-PQ128 + fixed FP rerank@80: memory is set by the head ratio, so it is
  swept over head ratios and placed on the DRAM axis by its measured RSS.
* RaBitQ-SSD B9 (method ``rabitq_ssd``, MS MARCO only in Fig 20): IVF with the
  first memdim dims of each 1-bit code in DRAM and the rest of the code plus
  8 extra bits on SSD; memory is set by memdim (1024/512/448/256), nprobe swept.

100% = the ADC-BQ in-RAM index payload (codes + HNSW graph, .faiss bytes).

Inputs are the registry datasets (exp/scripts/bbq_data.py): base vectors, the seed-11 test split, the
4 KiB-aligned FP32 copy, and the ADC-BQ graph $BBQ_DATA/<key>/index/<key>.fpgraph_adcbq.d1024.M24.efC200.faiss
(built on first use).  tau is fitted per efSearch on the 1,000 calibration queries (pool-top10 split-conformal,
target 0.99).  Paged layouts, DiskANN and SPANN artifacts go to $BBQ_DATA/<key>/index/equal_dram_t1/.

Besides accounted bytes, each search process is sampled from /proc every
20 ms; the reported serving RSS is RssAnon after the method's "loading done"
log marker (ADC-BQ first loads the full index and then releases it when
paging, so peak VmHWM is reported separately and is not the serving size).

Disk: runs one dataset and one index at a time and deletes large artifacts as
soon as they are measured, so peak extra SSD usage stays around 14 GB.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np

from bbq_env import CONDA_ROOT, RABITQ_SSD_ROOT, SPTAG_ROOT
import bbq_data
import bbq_env
import diskveclab_full_matrix as matrix
import run_v051_ssd_odirect_multidataset as registry
import run_nq_qwen_multidim_calibrated_adcbq_tq_t1 as per_ef


REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiment"                      # binaries laid out by `make workspace`
RESULT_ROOT = bbq_data.WORK / "qwen1024_equal_dram_t1"
ARTIFACT_SUBDIR = "equal_dram_t1"             # per-dataset artifacts under $BBQ_DATA/<key>/index/

DATASETS = ("msmarco_qwen1024", "nq_qwen06_1024")
BUDGET_RATIOS = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00)
ROUNDS = 3
K = 10
PAGE = 4096
MIB = 1024 * 1024

# ---------------------------------------------------------------- ADC-BQ
ADC_BIN = EXP / "adcbq_optimized/faiss_adcbq_hnsw_4k_graph_slab_calibrated"
# ADC-BQ graph (FP-built HNSW + packed 1-bit codes) shared with the other registry runners.
ADC_GRAPH = {key: registry.DATASETS[key].adcbq_index for key in DATASETS}
# Per-efSearch tau fits (pool-top10 split-conformal, target 0.99) on these graphs.
# (kept outside RESULT_ROOT, whose *.json files are the summary rows)
ADC_FITS = {key: bbq_data.WORK / "qwen1024_equal_dram_t1_calibration" for key in DATASETS}
# 4 KiB-aligned FP32 copy of the base vectors.
FP_SIDECAR = {key: bbq_data.get(key).aligned for key in DATASETS}
ADC_EFS = (80, 128, 256, 512, 1024)
ADC_PAGE_QD = 48
ADC_LOCATOR_BYTES = 8  # PagedNodeLocator, resident per node when paging
# Codes-in-DRAM variant: 1-bit codes resident, only HNSW adjacency paged (DiskANN-style split).
ADC_GO_BIN = EXP / "adcbq_optimized/faiss_adcbq_hnsw_4k_graphonly_calibrated"
ADC_CODE_BYTES = 128  # 1024-d sign codes
ADC_GO_LAYOUTS = {
    # layout -> budget ratios; colocation gets the denser sweep, baseline is the ablation.
    "coloc": (0.50, 0.625, 0.75, 0.875),
    "base": (0.50, 0.75),
}
ADC_GO_COLOC = ("--colocation-iterations", "20", "--colocation-partition-size", "64")
# Fig 20 layouts (built from scripts/faiss_fpgraph_packed_asym_bq_hnsw_equal_memory.cpp).
ADC_EQMEM_BIN = EXP / "adcbq_optimized/faiss_adcbq_hnsw_4k_equal_memory"
ADC_EQMEM_RATIOS = (0.25, 0.50)
ADC_EQMEM_PREFETCH = 8           # adjacency pages of the next candidates fetched ahead
ADC_EQMEM_PINNED_CACHE_MIB = 2   # adjacency page cache when codes do not all fit
ADC_EQMEM_CODE_CACHE_PAGES = 128 # 4 KiB slots for unpinned code pages

# --------------------------------------------------------------- DiskANN
DISKANN = Path(bbq_env.DISKANN_ROOT) / "build-rerank80/apps"   # exp/baselines/README.md
DISKANN_R = 24
DISKANN_LBUILD = 200
DISKANN_PQ = 128
DISKANN_L = (80, 128, 256, 512, 1024)
DISKANN_BEAM = 2

# ------------------------------------------------------------------ SPANN
SPTAG = Path(SPTAG_ROOT)
SPTAG_QUANTIZER = SPTAG / "Release/quantizer"
SPTAG_BUILDER = SPTAG / "Release/ssdserving"
SPANN_SEARCH = EXP / "spann_instrument/bin/spann_odirect_rerank_benchmark"
SPANN_PQ = 128
SPANN_RATIOS = (0.05, 0.10, 0.20, 0.40)
SPANN_HEADS = (32, 64, 128, 256, 512)
SPANN_POSTING_PAGES = 12
SPANN_RERANK = 80
# ---------------------------------------------------------- RaBitQ-SSD
# IVF-RaBitQ (C = ceil(N/1024), B9: 1-bit code + 8 extra bits).  The first memdim dims of each 1-bit code stay in
# DRAM; the rest of the code and the extra bits are on SSD.  memdim (a multiple of 64) is the method's DRAM knob:
# at 25 % of BBQ's index the largest memdim that fits is 448, at 50 % it is 1024.
RABITQ_SSD = Path(RABITQ_SSD_ROOT)
RABITQ_SSD_QUERY = RABITQ_SSD / "bin/querying"
RABITQ_SSD_MEMDIMS = tuple(int(x) for x in os.environ.get("RABITQ_SSD_MEMDIMS", "1024,512,448,256").split(","))
RABITQ_SSD_NPROBES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 977)
RABITQ_SSD_QD = 8

BUILD_THREADS = 24

MARKERS = {
    "adcbq": re.compile(r"rerank norm"),
    "diskann": re.compile(r"Beamwidth"),
    "spann": re.compile(r"Loaded quantizer"),
    "rabitq": re.compile(r"Loading coarse quantizer"),
}


# ================================================================ helpers
def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def emit(msg: str) -> None:
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    with (RESULT_ROOT / "progress.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def artifact_dir(dataset_key: str) -> Path:
    return bbq_data.get(dataset_key).index(ARTIFACT_SUBDIR)


def free_gb() -> float:
    bbq_data.DATA.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(bbq_data.DATA).free / 1e9


def require_free(gb: float, what: str) -> None:
    free = free_gb()
    if free < gb:
        raise SystemExit(f"need {gb:.1f} GB free for {what}, only {free:.1f} GB")


def budget_bytes(dataset_key: str, ratio: float) -> int:
    return int(ADC_GRAPH[dataset_key].stat().st_size * ratio)


def label(ratio: float) -> str:
    return f"p{round(ratio * 100):03d}"


def query_gt_bytes(split: matrix.SplitFiles) -> int:
    return split.test_query.stat().st_size + split.test_gt.stat().st_size


# ======================================================= measured process
def _status(pid: int) -> dict[str, int] | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    out = {}
    for key in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
        m = re.search(rf"^{key}:\s+(\d+) kB", text, re.MULTILINE)
        if m:
            out[key] = int(m.group(1)) * 1024
    return out if "RssAnon" in out else None


def run_measured(cmd: list[str], log_path: Path, kind: str, cpus: str,
                 env: dict[str, str] | None = None, cwd: Path | None = None) -> dict[str, object]:
    """Run, tee output to log, sample /proc RSS; raise on non-zero exit."""
    pinned = ["taskset", "-c", cpus, *cmd]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    marker = MARKERS[kind]
    marker_time: list[float] = []
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"started_at={now()}\ncommand={' '.join(pinned)}\n")
        log.flush()
        proc = subprocess.Popen(
            pinned, cwd=cwd or REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, errors="replace",
        )

        def pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                if not marker_time and marker.search(line):
                    marker_time.append(time.perf_counter())
                log.write(line)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        samples: list[tuple[float, dict[str, int]]] = []
        while proc.poll() is None:
            st = _status(proc.pid)
            if st:
                samples.append((time.perf_counter(), st))
            time.sleep(0.02)
        reader.join()
        elapsed = time.perf_counter() - t0
        log.write(f"\nfinished_at={now()}\nreturncode={proc.returncode}\nelapsed_s={elapsed:.3f}\n")
    if proc.returncode:
        raise RuntimeError(f"{kind} exited {proc.returncode}; see {log_path}")
    if not samples:
        raise RuntimeError(f"no /proc samples for {log_path}")
    t_end = samples[-1][0]
    start = marker_time[0] if marker_time else t0 + 0.5 * (t_end - t0)
    serving = [s for t, s in samples if t >= start] or [samples[-1][1]]
    anon = [s["RssAnon"] for s in serving]
    return {
        "wall_seconds": elapsed,
        "rss_samples": len(samples),
        "serving_window": "after-marker" if marker_time else "last-50pct-fallback",
        "serving_rss_anon_max_bytes": max(anon),
        "serving_rss_anon_median_bytes": int(statistics.median(anon)),
        "serving_vmrss_max_bytes": max(s.get("VmRSS", 0) for s in serving),
        "serving_rss_file_max_bytes": max(s.get("RssFile", 0) for s in serving),
        "peak_vmhwm_bytes": max(s.get("VmHWM", 0) for _, s in samples),
    }


# ================================================================ ADC-BQ
def adc_tau(dataset_key: str, ef: int) -> float:
    """tau of the per-ef pool-top10 split-conformal fit (target 0.99); fitted on first use."""
    per_ef.ADC_CALIBRATION_ROOT = ADC_FITS[dataset_key]
    per_ef.adc.ensure_binary()
    fit = per_ef.fit_adcbq_per_ef(
        registry.DATASETS[dataset_key],
        matrix.split_for(dataset_key),
        ef,
        argparse.Namespace(force=False, build_threads=BUILD_THREADS, keep_candidates=False),
    )
    if int(fit["ef"]) != ef or float(fit["target_pool_top10_coverage"]) != 0.99:
        raise RuntimeError(f"unexpected fit for {dataset_key} ef={ef}")
    return float(fit["tau"])


def ensure_aligned_fp(dataset_key: str) -> Path:
    """Write the 4 KiB-aligned FP32 copy (same layout the ADC-BQ binary writes) before any measured run."""
    path = FP_SIDECAR[dataset_key]
    train = registry.DATASETS[dataset_key].train
    n, dim = registry.matrix_shape(train)
    expected = PAGE + n * dim * 4
    if path.is_file() and path.stat().st_size == expected and registry.matrix_shape(path) == (n, dim):
        return path
    emit(f"aligned FP copy {dataset_key} -> {path}")
    tmp = path.with_name(path.name + ".tmp")
    with train.open("rb") as src, tmp.open("wb") as out:
        header = src.read(8)
        out.write(header + bytes(PAGE - len(header)))
        shutil.copyfileobj(src, out, length=64 * MIB)
        out.flush()
        os.fsync(out.fileno())
    if tmp.stat().st_size != expected:
        raise RuntimeError(f"aligned FP copy size mismatch: {tmp}")
    os.replace(tmp, path)
    return path


def run_adcbq(dataset_key: str, ratio: float, ef: int, cpus: str) -> dict[str, object]:
    out_dir = RESULT_ROOT / dataset_key / "adcbq" / label(ratio)
    done = out_dir / f"ef{ef}.json"
    if done.is_file():
        return read_json(done)
    dataset = registry.DATASETS[dataset_key]
    split = matrix.split_for(dataset_key)
    tau = adc_tau(dataset_key, ef)
    budget = budget_bytes(dataset_key, ratio)
    resident = ratio >= 1.0
    csv_out = out_dir / f"ef{ef}.csv"
    cmd = [
        str(ADC_BIN),
        "--dataset", dataset_key, "--train", str(dataset.train),
        "--query", str(split.test_query), "--gt", str(split.test_gt),
        "--index", str(ADC_GRAPH[dataset_key]), "--out", str(csv_out),
        "--m", "24", "--ef-construction", "200", "--k", str(K),
        "--max-queries", "0", "--rounds", str(ROUNDS),
        "--build-threads", str(BUILD_THREADS), "--search-threads", "1",
        "--adc-mode", "int16", "--lut-mode", "nibble", "--graph-build", "fp",
        "--distance-mode", "adcbq", "--search-impl", "inline", "--code-layout", "block32",
        "--efs", str(ef), "--rerank-n", str(ef), "--rerank-dot", "fp32",
        "--fp-rerank-source", "odirect-uring", "--fp-rerank-norms", "onfetch",
        "--fp-rerank-path", str(FP_SIDECAR[dataset_key]), "--fp-rerank-qd", str(ef),
        "--calibrated-threshold-rerank-tau", repr(tau),
    ]
    cache_mib = 0
    if resident:
        cmd.append("--fp-rerank-overlap-queries")
    else:
        locators = split_nb(dataset_key) * ADC_LOCATOR_BYTES
        cache_mib = max(1, (budget - locators) // MIB)
        cmd += [
            "--index-page-cache-mib", str(cache_mib),
            "--paged-index-path", str(artifact_dir(dataset_key) / "adcbq.baseline.paged4k"),
            "--index-page-async", "--index-page-qd", str(ADC_PAGE_QD),
        ]
    artifact_dir(dataset_key).mkdir(parents=True, exist_ok=True)
    emit(f"ADC-BQ {dataset_key} {label(ratio)} ef={ef} resident={resident} cache_mib={cache_mib}")
    mem = run_measured(cmd, out_dir / f"ef{ef}.log", "adcbq", cpus)
    rows = read_csv(csv_out)
    if len(rows) != 1:
        raise RuntimeError(f"expected one row in {csv_out}")
    raw = rows[0]
    nq = int(raw["nq"])
    if nq != split.test_rows or int(raw["index_page_cache_mib"]) != cache_mib:
        raise RuntimeError(f"ADC-BQ output mismatch in {csv_out}")
    fp_pages = float(raw["direct_submitted_bytes_mean"]) / nq / PAGE
    graph_pages = float(raw["index_page_read_bytes_mean"] or 0) / nq / PAGE
    nb = int(raw["nb"])
    accounted = (
        ADC_GRAPH[dataset_key].stat().st_size
        if resident
        else cache_mib * MIB + nb * ADC_LOCATOR_BYTES
    )
    row = {
        "dataset": dataset_key,
        "method": "ADC-BQ calibrated",
        "config": "graph+codes in DRAM" if resident else "graph+codes paged (4KiB, QD48)",
        "budget_label": label(ratio),
        "budget_ratio": ratio,
        "budget_mib": budget / MIB,
        "knob": "efSearch",
        "knob_value": ef,
        "tau": tau,
        "recall_at_10": float(raw["recall_at_k"]),
        "qps": float(raw["qps"]),
        "qps_median": float(raw["qps_median"]),
        "rerank_mean": float(raw["adaptive_rerank_count_mean"]),
        "graph_4k_pages_per_query": graph_pages,
        "fp_4k_pages_per_query": fp_pages,
        "ssd_4k_pages_per_query": graph_pages + fp_pages,
        "graph_cache_hit_ratio": float(raw["index_page_hit_ratio"] or 0) if not resident else 1.0,
        "accounted_resident_bytes": accounted,
        "accounted_breakdown": (
            f"codes+graph={ADC_GRAPH[dataset_key].stat().st_size}"
            if resident
            else f"page_cache={cache_mib * MIB};locators={nb * ADC_LOCATOR_BYTES}"
        ),
        "paged_index_status": raw["paged_index_status"],
        "query_gt_bytes": query_gt_bytes(split),
        **mem,
    }
    write_json(done, row)
    return row


def run_adcbq_graphonly(dataset_key: str, layout: str, ratio: float, ef: int, cpus: str) -> dict:
    """Paged adjacency + resident 1-bit codes; optional LDG colocation of adjacency records."""
    out_dir = RESULT_ROOT / dataset_key / "adcbq_go" / layout / label(ratio)
    done = out_dir / f"ef{ef}.json"
    if done.is_file():
        return read_json(done)
    method = "ADC-BQ codes-in-DRAM" + (" + coloc" if layout == "coloc" else "")
    dataset = registry.DATASETS[dataset_key]
    split = matrix.split_for(dataset_key)
    nb = split_nb(dataset_key)
    budget = budget_bytes(dataset_key, ratio)
    mandatory = nb * (ADC_CODE_BYTES + ADC_LOCATOR_BYTES)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_row = {
        "dataset": dataset_key, "method": method, "budget_label": label(ratio),
        "budget_ratio": ratio, "budget_mib": budget / MIB,
        "knob": "efSearch", "knob_value": ef,
    }
    cache_mib = (budget - mandatory) // MIB
    if cache_mib < 1:
        row = {**base_row, "feasible": False,
               "infeasible_reason": f"budget {budget} B < resident codes+locators {mandatory} B"}
        write_json(done, row)
        return row
    tau = adc_tau(dataset_key, ef)
    csv_out = out_dir / f"ef{ef}.csv"
    art = artifact_dir(dataset_key)
    cmd = [
        str(ADC_GO_BIN),
        "--dataset", dataset_key, "--train", str(dataset.train),
        "--query", str(split.test_query), "--gt", str(split.test_gt),
        "--index", str(ADC_GRAPH[dataset_key]), "--out", str(csv_out),
        "--m", "24", "--ef-construction", "200", "--k", str(K),
        "--max-queries", "0", "--rounds", str(ROUNDS),
        "--build-threads", str(BUILD_THREADS), "--search-threads", "1",
        "--adc-mode", "int16", "--lut-mode", "nibble", "--graph-build", "fp",
        "--distance-mode", "adcbq", "--search-impl", "inline", "--code-layout", "block32",
        "--efs", str(ef), "--rerank-n", str(ef), "--rerank-dot", "fp32",
        "--fp-rerank-source", "odirect-uring", "--fp-rerank-norms", "onfetch",
        "--fp-rerank-path", str(FP_SIDECAR[dataset_key]), "--fp-rerank-qd", str(ef),
        "--calibrated-threshold-rerank-tau", repr(tau),
        "--index-page-cache-mib", str(cache_mib), "--paged-graph-only",
    ]
    if layout == "coloc":
        cmd += [*ADC_GO_COLOC, "--colocation-map-path", str(art / "coloc.ldg20.p64.map"),
                "--paged-index-path", str(art / "adcbq.graphonly.coloc.paged4k")]
    else:
        cmd += ["--paged-index-path", str(art / "adcbq.graphonly.paged4k")]
    art.mkdir(parents=True, exist_ok=True)
    emit(f"ADC-BQ-GO {dataset_key} {layout} {label(ratio)} ef={ef} cache_mib={cache_mib}")
    mem = run_measured(cmd, out_dir / f"ef{ef}.log", "adcbq", cpus)
    rows = read_csv(csv_out)
    if len(rows) != 1:
        raise RuntimeError(f"expected one row in {csv_out}")
    raw = rows[0]
    nq = int(raw["nq"])
    if nq != split.test_rows or int(raw["index_page_cache_mib"]) != cache_mib:
        raise RuntimeError(f"ADC-BQ-GO output mismatch in {csv_out}")
    if "Released RAM HNSW adjacency; BQ codes stay resident" not in (out_dir / f"ef{ef}.log").read_text(errors="replace"):
        raise RuntimeError(f"graph-only mode not active in {out_dir / f'ef{ef}.log'}")
    fp_pages = float(raw["direct_submitted_bytes_mean"]) / nq / PAGE
    graph_pages = float(raw["index_page_read_bytes_mean"] or 0) / nq / PAGE
    row = {
        **base_row,
        "config": "codes in DRAM + adjacency paged (4KiB)" + (", LDG colocation" if layout == "coloc" else ""),
        "feasible": True,
        "tau": tau,
        "recall_at_10": float(raw["recall_at_k"]),
        "qps": float(raw["qps"]),
        "qps_median": float(raw["qps_median"]),
        "rerank_mean": float(raw["adaptive_rerank_count_mean"]),
        "graph_4k_pages_per_query": graph_pages,
        "fp_4k_pages_per_query": fp_pages,
        "ssd_4k_pages_per_query": graph_pages + fp_pages,
        "graph_cache_hit_ratio": float(raw["index_page_hit_ratio"] or 0),
        "accounted_resident_bytes": cache_mib * MIB + mandatory,
        "accounted_breakdown": f"codes={nb * ADC_CODE_BYTES};locators={nb * ADC_LOCATOR_BYTES};page_cache={cache_mib * MIB}",
        "paged_index_status": raw["paged_index_status"],
        "query_gt_bytes": query_gt_bytes(split),
        **mem,
    }
    write_json(done, row)
    return row


def eqmem_pin_count(nb: int, budget: int) -> int:
    """Largest number of resident codes that fits the budget next to the node locators, the pin bitmap
    (1 bit per node plus a uint32 rank per 64-bit word), the code-page slots and the adjacency cache."""
    words = (nb + 63) // 64
    fixed = (nb * ADC_LOCATOR_BYTES + words * 8 + words * 4
             + ADC_EQMEM_CODE_CACHE_PAGES * PAGE + ADC_EQMEM_PINNED_CACHE_MIB * MIB)
    return max(0, (budget - fixed) // ADC_CODE_BYTES)


def run_adcbq_eqmem(dataset_key: str, ratio: float, ef: int, cpus: str) -> dict:
    out_dir = RESULT_ROOT / dataset_key / "adcbq_eqmem" / label(ratio)
    done = out_dir / f"ef{ef}.json"
    if done.is_file():
        return read_json(done)
    dataset = registry.DATASETS[dataset_key]
    split = matrix.split_for(dataset_key)
    nb = split_nb(dataset_key)
    budget = budget_bytes(dataset_key, ratio)
    all_codes = nb * (ADC_CODE_BYTES + ADC_LOCATOR_BYTES)
    pinned = None
    if budget - all_codes >= MIB:
        cache_mib = (budget - all_codes) // MIB
        accounted = all_codes + cache_mib * MIB
    else:
        cache_mib = ADC_EQMEM_PINNED_CACHE_MIB
        pinned = eqmem_pin_count(nb, budget)
        words = (nb + 63) // 64
        accounted = (nb * ADC_LOCATOR_BYTES + pinned * ADC_CODE_BYTES + words * 12
                     + ADC_EQMEM_CODE_CACHE_PAGES * PAGE + cache_mib * MIB)
    tau = adc_tau(dataset_key, ef)
    csv_out = out_dir / f"ef{ef}.csv"
    art = artifact_dir(dataset_key)
    cmd = [
        str(ADC_EQMEM_BIN),
        "--dataset", dataset_key, "--train", str(dataset.train),
        "--query", str(split.test_query), "--gt", str(split.test_gt),
        "--index", str(ADC_GRAPH[dataset_key]), "--out", str(csv_out),
        "--m", "24", "--ef-construction", "200", "--k", str(K),
        "--max-queries", "0", "--rounds", str(ROUNDS),
        "--build-threads", str(BUILD_THREADS), "--search-threads", "1",
        "--adc-mode", "int16", "--lut-mode", "nibble", "--graph-build", "fp",
        "--distance-mode", "adcbq", "--search-impl", "inline", "--code-layout", "block32",
        "--efs", str(ef), "--rerank-n", str(ef), "--rerank-dot", "fp32",
        "--fp-rerank-source", "odirect-uring", "--fp-rerank-norms", "onfetch",
        "--fp-rerank-path", str(FP_SIDECAR[dataset_key]), "--fp-rerank-qd", str(ef),
        "--calibrated-threshold-rerank-tau", repr(tau),
        "--index-page-cache-mib", str(cache_mib), "--paged-graph-only",
        *ADC_GO_COLOC, "--colocation-map-path", str(art / "coloc.ldg20.p64.map"),
        "--paged-index-path", str(art / "adcbq.graphonly.coloc.paged4k"),
        "--graph-prefetch-depth", str(ADC_EQMEM_PREFETCH),
    ]
    if pinned is not None:
        cmd += ["--pin-codes", str(pinned), "--code-file-path", str(art / "adcbq.codes.coloc.flat4k"),
                "--code-cache-pages", str(ADC_EQMEM_CODE_CACHE_PAGES), "--code-lookahead"]
    art.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    emit(f"BBQ-EQMEM {dataset_key} {label(ratio)} ef={ef} cache_mib={cache_mib} pinned={pinned}")
    log = out_dir / f"ef{ef}.log"
    mem = run_measured(cmd, log, "adcbq", cpus)
    rows = read_csv(csv_out)
    if len(rows) != 1:
        raise RuntimeError(f"expected one row in {csv_out}")
    raw = rows[0]
    nq = int(raw["nq"])
    if nq != split.test_rows or int(raw["index_page_cache_mib"]) != cache_mib:
        raise RuntimeError(f"BBQ-EQMEM output mismatch in {csv_out}")
    hits = [float(m) for m in re.findall(r"pinned_hit_ratio=([0-9.]+)", log.read_text(errors="replace"))]
    if pinned is not None and not hits:
        raise RuntimeError(f"no pinned-code statistics in {log}")
    fp_pages = float(raw["direct_submitted_bytes_mean"]) / nq / PAGE
    graph_pages = float(raw["index_page_read_bytes_mean"] or 0) / nq / PAGE
    row = {
        "dataset": dataset_key, "method": "BBQ equal-memory", "budget_label": label(ratio),
        "budget_ratio": ratio, "budget_mib": budget / MIB, "knob": "efSearch", "knob_value": ef,
        "config": ("all codes in DRAM" if pinned is None else f"{pinned} pinned codes + code file")
                  + f", colocated adjacency paged (4KiB), prefetch {ADC_EQMEM_PREFETCH}",
        "feasible": True,
        "tau": tau,
        "recall_at_10": float(raw["recall_at_k"]),
        "qps": float(raw["qps"]),
        "qps_median": float(raw["qps_median"]),
        "rerank_mean": float(raw["adaptive_rerank_count_mean"]),
        "graph_4k_pages_per_query": graph_pages,
        "fp_4k_pages_per_query": fp_pages,
        "ssd_4k_pages_per_query": graph_pages + fp_pages,
        "graph_cache_hit_ratio": float(raw["index_page_hit_ratio"] or 0),
        "pinned_codes": nb if pinned is None else pinned,
        "pinned_code_share": 1.0 if pinned is None else pinned / nb,
        "pinned_code_hit_ratio": 1.0 if pinned is None else statistics.mean(hits),
        "accounted_resident_bytes": accounted,
        "paged_index_status": raw["paged_index_status"],
        "query_gt_bytes": query_gt_bytes(split),
        **mem,
    }
    write_json(done, row)
    return row


def run_rabitq_ssd(dataset_key: str, memdim: int, cpus: str, build_cpus: str) -> list[dict]:
    out_dir = RESULT_ROOT / dataset_key / "rabitq_ssd" / f"memdim{memdim}"
    done = out_dir / "summary.json"
    if done.is_file():
        return read_json(done)
    dataset = registry.DATASETS[dataset_key]
    split = matrix.split_for(dataset_key)
    nb = split_nb(dataset_key)
    nlist = (nb + 1023) // 1024
    if nlist != RABITQ_SSD_NPROBES[-1]:
        raise RuntimeError(f"nprobe grid assumes C=977, got C={nlist}")
    art = artifact_dir(dataset_key) / "rabitq"
    clustering = art / "clustering"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "DATA_ENV": str(dataset.train), "OUTDIR_ENV": str(clustering), "INDEX_ROOT": str(art),
        "CL_ENV": str(clustering), "C_ENV": str(nlist), "MEMDIM_ENV": str(memdim),
        "METRIC_ENV": "ip", "ORDER_ENV": "ordered", "STORE_ENV": "exbits", "B_ENV": "9",
        "COARSE_ENV": "flat", "BUDGET_GB_ENV": "128", "PYTHON_ENV": str(Path(CONDA_ROOT) / "bin/python"),
        "RABITQ_BUILD_SCRATCH_DIR": str(art / "scratch"), "OMP_NUM_THREADS": str(BUILD_THREADS),
    }
    token = f"C{nlist}_cpu_B9_memdim{memdim}_ip_ordered"
    stem = art / dataset_key / f"idx_{token}" / f"ss_{dataset_key}_{token}"
    base_f, ssd_f, coarse_f = (stem.with_suffix(x) for x in (".base", ".ssd", ".coarse_flat"))
    clustered = clustering / "clustering.done"
    if not clustered.is_file():
        require_free(8, "RaBitQ-SSD clustering")
        emit(f"RaBitQ-SSD clustering {dataset_key} C={nlist}")
        with (RESULT_ROOT / dataset_key / "rabitq_ssd" / "clustering.log").open("w") as fh:
            subprocess.run(["taskset", "-c", build_cpus, str(RABITQ_SSD / "clustering/run_kmeans.sh"), dataset_key],
                           cwd=RABITQ_SSD, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
        clustered.write_text(now() + "\n")
    if not all(p.is_file() for p in (base_f, ssd_f, coarse_f)):
        require_free(12, "RaBitQ-SSD build")
        emit(f"RaBitQ-SSD build {dataset_key} memdim={memdim}")
        with (out_dir / "build_index.log").open("w") as fh:
            subprocess.run(["taskset", "-c", build_cpus, str(RABITQ_SSD / "scripts/build_index/build_index.sh"), dataset_key],
                           cwd=RABITQ_SSD, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
        missing = [str(p) for p in (base_f, ssd_f, coarse_f) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"missing RaBitQ-SSD artifacts: {missing}")
    search_env = {**env, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                  "RABITQ_QD_PER_THREAD": str(RABITQ_SSD_QD)}
    runs = []
    for rnd in range(1, ROUNDS + 1):
        raw = out_dir / f"round{rnd}.csv"
        emit(f"RaBitQ-SSD {dataset_key} memdim={memdim} round={rnd}")
        mem = run_measured(
            [str(RABITQ_SSD_QUERY), str(base_f), str(ssd_f), str(coarse_f),
             str(split.test_query), str(split.test_gt), "1",
             "topk=10", f"memdim={memdim}", "use_hacc=true", "drain_alpha=0.4",
             "nprobes=" + ",".join(map(str, RABITQ_SSD_NPROBES)), f"csv={raw}",
             f"run_id={dataset_key}_b9_memdim{memdim}_round{rnd}", "system=RaBitQ-SSD-B9",
             f"dataset={dataset_key}", "metric_space=ip"],
            out_dir / f"round{rnd}.log", "rabitq", cpus, env=search_env, cwd=RABITQ_SSD)
        measured = read_csv(raw)
        if [int(r["op_param"]) for r in measured] != list(RABITQ_SSD_NPROBES):
            raise RuntimeError(f"unexpected nprobe sweep in {raw}")
        if any(int(r["nq"]) != split.test_rows for r in measured):
            raise RuntimeError(f"RaBitQ-SSD query count mismatch in {raw}")
        runs.append((measured, mem))
    resident = base_f.stat().st_size + coarse_f.stat().st_size
    rows = []
    for i, nprobe in enumerate(RABITQ_SSD_NPROBES):
        pts = [m[i] for m, _ in runs]
        mems = [mm for _, mm in runs]
        qps = [float(p["qps"]) for p in pts]
        rows.append({
            "dataset": dataset_key, "method": "RaBitQ-SSD B9",
            "config": f"memdim {memdim} (RAM 1-bit prefix; rest + 8 extra bits on SSD)",
            "budget_label": f"memdim{memdim}", "budget_ratio": "", "budget_mib": "",
            "knob": "nprobe", "knob_value": nprobe,
            "recall_at_10": statistics.fmean(float(p["recall_at_topk"]) for p in pts),
            "qps": statistics.fmean(qps), "qps_stdev": statistics.pstdev(qps),
            "ssd_4k_pages_per_query": statistics.fmean(float(p["io_pages_mean"]) for p in pts),
            "accounted_resident_bytes": resident,
            "accounted_breakdown": f"base(in-RAM codes+ivf)={base_f.stat().st_size};coarse={coarse_f.stat().st_size}",
            "index_ssd_bytes": ssd_f.stat().st_size,
            "query_gt_bytes": query_gt_bytes(split),
            "serving_rss_anon_max_bytes": max(m["serving_rss_anon_max_bytes"] for m in mems),
            "serving_rss_anon_median_bytes": int(statistics.median(m["serving_rss_anon_median_bytes"] for m in mems)),
            "serving_vmrss_max_bytes": max(m["serving_vmrss_max_bytes"] for m in mems),
            "peak_vmhwm_bytes": max(m["peak_vmhwm_bytes"] for m in mems),
            "serving_window": mems[0]["serving_window"],
        })
    write_json(done, rows)
    return rows


def split_nb(dataset_key: str) -> int:
    n, _ = registry.matrix_shape(registry.DATASETS[dataset_key].train)
    return n


# =============================================================== DiskANN
def diskann_prefix(dataset_key: str) -> Path:
    return (
        artifact_dir(dataset_key) / "diskann" /
        f"{dataset_key}.R{DISKANN_R}.L{DISKANN_LBUILD}.ramPQ{DISKANN_PQ}.classic_fpnode"
    )


def build_diskann(dataset_key: str, cpus_build: str) -> dict:
    manifest_path = RESULT_ROOT / dataset_key / "diskann" / "build_manifest.json"
    prefix = diskann_prefix(dataset_key)
    disk_index = Path(f"{prefix}_disk.index")
    if manifest_path.is_file() and disk_index.is_file():
        return read_json(manifest_path)
    root = prefix.parent
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    require_free(16, "DiskANN build (8 GB FP-node index + normalized copy)")
    dataset = registry.DATASETS[dataset_key]
    cmd = [
        str(DISKANN / "build_disk_index"),
        "--data_type", "float", "--dist_fn", "cosine",
        "--data_path", str(dataset.train), "--index_path_prefix", str(prefix),
        "--max_degree", str(DISKANN_R), "--Lbuild", str(DISKANN_LBUILD),
        "--search_DRAM_budget", "1", "--build_DRAM_budget", "64",
        "--num_threads", str(BUILD_THREADS), "--QD", str(DISKANN_PQ),
        "--PQ_disk_bytes", "0", "--build_PQ_bytes", "0",
    ]
    log = RESULT_ROOT / dataset_key / "diskann" / "build.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    emit(f"DiskANN build {dataset_key}")
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        fh.write(f"command={' '.join(cmd)}\n")
        fh.flush()
        subprocess.run(["taskset", "-c", cpus_build, *cmd], stdout=fh, stderr=subprocess.STDOUT, check=True)
    text = log.read_text(errors="replace")
    if f"into {DISKANN_PQ} bytes per vector" not in text:
        raise RuntimeError(f"DiskANN did not build PQ{DISKANN_PQ}; see {log}")
    ram_files = [Path(f"{prefix}_pq_compressed.bin"), Path(f"{prefix}_pq_pivots.bin")]
    # Drop build-only intermediates (normalized copy, sample, mem index).
    for path in root.iterdir():
        if path not in ram_files and path != disk_index:
            emit(f"remove DiskANN build intermediate {path.name} ({path.stat().st_size / 1e9:.2f} GB)")
            path.unlink()
    manifest = {
        "dataset": dataset_key,
        "build_seconds": time.perf_counter() - started,
        "disk_index_bytes": disk_index.stat().st_size,
        "ram_pq_payload_codebooks_bytes": sum(p.stat().st_size for p in ram_files),
        "pq_bytes_per_vector": DISKANN_PQ,
        "max_degree": DISKANN_R,
        "Lbuild": DISKANN_LBUILD,
    }
    write_json(manifest_path, manifest)
    return manifest


def parse_diskann_table(text: str) -> dict[int, dict[str, float]]:
    row_re = re.compile(
        r"^\s*(?P<L>\d+)\s+(?P<beam>\d+)\s+(?P<qps>[0-9.]+)\s+(?P<lat>[0-9.]+)\s+"
        r"(?P<p999>[0-9.]+)\s+(?P<ios>[0-9.]+)\s+(?P<rios>[0-9.]+)\s+(?P<r4k>[0-9.]+)\s+"
        r"(?P<io_us>[0-9.]+)\s+(?P<cpu>[0-9.]+)\s+(?P<recall>[0-9.]+)\s*$"
    )
    out = {}
    for line in text.splitlines():
        m = row_re.match(line)
        if m:
            out[int(m["L"])] = {
                "qps": float(m["qps"]),
                "recall_at_10": float(m["recall"]) / 100.0,
                "mean_latency_us": float(m["lat"]),
            }
    return out


def run_diskann(dataset_key: str, ratio: float, manifest: dict, cpus: str) -> list[dict]:
    out_dir = RESULT_ROOT / dataset_key / "diskann" / label(ratio)
    done = out_dir / "summary.json"
    if done.is_file():
        return read_json(done)
    split = matrix.split_for(dataset_key)
    budget = budget_bytes(dataset_key, ratio)
    mandatory = int(manifest["ram_pq_payload_codebooks_bytes"])
    node_bytes = math.ceil(1024 / 8) * 8 * 4 + (DISKANN_R + 1) * 4
    if budget < mandatory:
        rows = [{
            "dataset": dataset_key, "method": "DiskANN-Classic PQ128",
            "budget_label": label(ratio), "budget_ratio": ratio, "budget_mib": budget / MIB,
            "feasible": False,
            "infeasible_reason": f"budget {budget} B < RAM PQ128 payload {mandatory} B",
        }]
        write_json(done, rows)
        return rows
    nodes = (budget - mandatory) // node_bytes
    per_round: list[tuple[dict[int, dict], dict[int, dict], dict]] = []
    for rnd in range(1, ROUNDS + 1):
        rdir = out_dir / f"round{rnd}"
        cmd = [
            str(DISKANN / "search_disk_index"),
            "--data_type", "float", "--dist_fn", "cosine",
            "--index_path_prefix", str(diskann_prefix(dataset_key)),
            "--result_path", str(rdir / "result"),
            "--query_file", str(split.test_query), "--gt_file", str(split.test_gt),
            "--recall_at", str(K), "--search_list", *map(str, DISKANN_L),
            "--beamwidth", str(DISKANN_BEAM), "--num_nodes_to_cache", str(nodes),
            "--num_threads", "1",
        ]
        rdir.mkdir(parents=True, exist_ok=True)
        emit(f"DiskANN {dataset_key} {label(ratio)} round={rnd} cached_nodes={nodes}")
        mem = run_measured(cmd, rdir / "search.log", "diskann", cpus)
        table = parse_diskann_table((rdir / "search.log").read_text(errors="replace"))
        stats = {}
        for L in DISKANN_L:
            qs = read_csv(Path(f"{rdir / 'result'}_{L}_query_stats.csv"))
            hits = sum(float(r["cache_hits"]) for r in qs)
            miss = sum(float(r["graph_io_requests"]) for r in qs)
            stats[L] = {
                "ssd_4k_pages_per_query": statistics.fmean(float(r["total_4k_pages"]) for r in qs),
                "graph_cache_hit_ratio": hits / (hits + miss) if hits + miss else 0.0,
            }
            Path(f"{rdir / 'result'}_{L}_idx_uint32.bin").unlink(missing_ok=True)
            Path(f"{rdir / 'result'}_{L}_dists_float.bin").unlink(missing_ok=True)
        if sorted(table) != sorted(DISKANN_L):
            raise RuntimeError(f"DiskANN table parse failed in {rdir / 'search.log'}")
        per_round.append((table, stats, mem))
    rows = []
    for L in DISKANN_L:
        qps = [t[L]["qps"] for t, _, _ in per_round]
        mems = [m for _, _, m in per_round]
        rows.append({
            "dataset": dataset_key,
            "method": "DiskANN-Classic PQ128",
            "config": "RAM PQ128 + node cache; SSD FP32 graph nodes",
            "budget_label": label(ratio), "budget_ratio": ratio, "budget_mib": budget / MIB,
            "feasible": True,
            "knob": "Lsearch", "knob_value": L,
            "recall_at_10": statistics.fmean(t[L]["recall_at_10"] for t, _, _ in per_round),
            "qps": statistics.fmean(qps), "qps_stdev": statistics.pstdev(qps),
            "ssd_4k_pages_per_query": statistics.fmean(s[L]["ssd_4k_pages_per_query"] for _, s, _ in per_round),
            "graph_cache_hit_ratio": statistics.fmean(s[L]["graph_cache_hit_ratio"] for _, s, _ in per_round),
            "cached_nodes": nodes,
            "accounted_resident_bytes": mandatory + nodes * node_bytes,
            "accounted_breakdown": f"pq128+pivots={mandatory};node_cache={nodes * node_bytes}",
            "query_gt_bytes": query_gt_bytes(split),
            "serving_rss_anon_max_bytes": max(m["serving_rss_anon_max_bytes"] for m in mems),
            "serving_rss_anon_median_bytes": int(statistics.median(m["serving_rss_anon_median_bytes"] for m in mems)),
            "serving_vmrss_max_bytes": max(m["serving_vmrss_max_bytes"] for m in mems),
            "peak_vmhwm_bytes": max(m["peak_vmhwm_bytes"] for m in mems),
            "serving_window": mems[0]["serving_window"],
        })
    write_json(done, rows)
    return rows


# ================================================================= SPANN
def spann_sidecar(dataset_key: str) -> Path:
    """Normalized FP32, each vector padded to 4 KiB, 4 KiB <QQQQ> header."""
    path = artifact_dir(dataset_key) / "spann" / "base.normalized.fp32.padded4k.bin"
    dataset = registry.DATASETS[dataset_key]
    n, dim = registry.matrix_shape(dataset.train)
    record = math.ceil(dim * 4 / PAGE) * PAGE
    expected = PAGE + n * record
    if path.is_file() and path.stat().st_size == expected:
        return path
    require_free(6, "SPANN FP sidecar")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    emit(f"SPANN sidecar {dataset_key}")
    with dataset.train.open("rb") as src, tmp.open("wb") as out:
        if struct.unpack("<II", src.read(8)) != (n, dim):
            raise RuntimeError("fbin header mismatch")
        meta = struct.pack("<QQQQ", n, dim, record, PAGE)
        out.write(meta + bytes(PAGE - len(meta)))
        done = 0
        while done < n:
            cnt = min(4096, n - done)
            raw = np.fromfile(src, dtype=np.float32, count=cnt * dim).reshape(cnt, dim)
            norms = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
            block = np.zeros((cnt, record // 4), dtype=np.float32)
            block[:, :dim] = raw / norms
            block.tofile(out)
            done += cnt
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)
    return path


def spann_quantized(dataset_key: str) -> tuple[Path, Path]:
    work = artifact_dir(dataset_key) / "spann"
    vec, quant = work / f"base.pq{SPANN_PQ}.bin", work / f"pq{SPANN_PQ}.quantizer.bin"
    marker = work / "quantize.done"
    if marker.is_file() and vec.is_file() and quant.is_file():
        return vec, quant
    work.mkdir(parents=True, exist_ok=True)
    dataset = registry.DATASETS[dataset_key]
    n, dim = registry.matrix_shape(dataset.train)
    cmd = [
        str(SPTAG_QUANTIZER), "-d", str(dim), "-v", "Float", "-f", "DEFAULT",
        "-i", str(dataset.train), "-o", str(vec), "-t", str(BUILD_THREADS),
        "-norm", "true", "-oq", str(quant), "-qt", "PQQuantizer",
        "-qd", str(SPANN_PQ), "-ts", str(min(100_000, n)), "-dist", "L2",
    ]
    log = RESULT_ROOT / dataset_key / "spann" / "quantize.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    emit(f"SPANN quantize {dataset_key}")
    with log.open("w") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True)
    marker.touch()
    return vec, quant


def spann_config(index: Path, tmp: Path, vec: Path, quant: Path, ratio: float) -> str:
    return f"""[Base]
ValueType=UInt8
DistCalcMethod=L2
IndexAlgoType=BKT
Dim={SPANN_PQ}
VectorPath={vec}
VectorType=DEFAULT
IndexDirectory={index}
QuantizerFilePath={quant}
DeleteHeadVectors=true

[SelectHead]
isExecute=true
TreeNumber=1
BKTKmeansK=32
BKTLeafSize=8
SamplesNumber=1000
SelectThreshold=10
SplitFactor=6
SplitThreshold=25
Ratio={ratio}
NumberOfThreads={BUILD_THREADS}
BKTLambdaFactor=1.0

[BuildHead]
isExecute=true
NeighborhoodSize=24
TPTNumber=32
TPTLeafSize=2000
MaxCheck=4096
MaxCheckForRefineGraph=4096
RefineIterations=3
NumberOfThreads={BUILD_THREADS}
BKTLambdaFactor=-1.0

[BuildSSDIndex]
isExecute=true
BuildSsdIndex=true
InternalResultNum=64
ReplicaCount=8
PostingPageLimit={SPANN_POSTING_PAGES}
NumberOfThreads={BUILD_THREADS}
MaxCheck=4096
TmpDir={tmp}
SearchInternalResultNum=64
SearchPostingPageLimit={SPANN_POSTING_PAGES}
UseDirectIO=true
IOThreadsPerHandler=4

[SearchSSDIndex]
isExecute=false
"""


def run_spann(dataset_key: str, ratio: float, cpus: str, keep: bool) -> list[dict]:
    rlabel = f"head{round(ratio * 100):03d}"
    out_dir = RESULT_ROOT / dataset_key / "spann" / rlabel
    done = out_dir / "summary.json"
    if done.is_file():
        return read_json(done)
    split = matrix.split_for(dataset_key)
    sidecar = spann_sidecar(dataset_key)
    vec, quant = spann_quantized(dataset_key)
    work = artifact_dir(dataset_key) / "spann" / rlabel
    index = work / "index"
    if not (index / "indexloader.ini").is_file():
        if work.exists():
            shutil.rmtree(work)
        require_free(4, "SPANN index")
        (work / "tmp").mkdir(parents=True)
        index.mkdir()
        cfg = out_dir / "build_config.ini"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.write_text(spann_config(index, work / "tmp", vec, quant, ratio))
        emit(f"SPANN build {dataset_key} ratio={ratio}")
        t = time.perf_counter()
        with (out_dir / "build.log").open("w") as fh:
            subprocess.run([str(SPTAG_BUILDER), str(cfg)], stdout=fh, stderr=subprocess.STDOUT, check=True)
        write_json(out_dir / "build_manifest.json", {
            "head_ratio": ratio, "build_seconds": time.perf_counter() - t,
            "index_bytes": sum(p.stat().st_size for p in index.rglob("*") if p.is_file()),
            "head_index_bytes": sum(
                p.stat().st_size for p in (index / "HeadIndex").rglob("*") if p.is_file()
            ) if (index / "HeadIndex").is_dir() else None,
        })
    build = read_json(out_dir / "build_manifest.json")
    result_re = re.compile(r"^SPANN_RESULT (.*)$")
    stats_re = re.compile(r"^SPANN_QUERY_STATS metric=total_pages_4k mean=([-+0-9.eE]+)")
    rows = []
    for heads in SPANN_HEADS:
        runs = []
        for rnd in range(1, ROUNDS + 1):
            log = out_dir / f"heads{heads}.round{rnd}.log"
            emit(f"SPANN {dataset_key} ratio={ratio} heads={heads} round={rnd}")
            mem = run_measured(
                [str(SPANN_SEARCH), str(index), str(split.test_query), str(split.test_gt),
                 str(sidecar), "1", str(heads), str(SPANN_POSTING_PAGES),
                 str(SPANN_RERANK), str(K)],
                log, "spann", cpus,
            )
            vals, pages = None, None
            for line in log.read_text(errors="replace").splitlines():
                if m := result_re.match(line.strip()):
                    vals = dict(kv.split("=", 1) for kv in m.group(1).split())
                if m := stats_re.match(line.strip()):
                    pages = float(m.group(1))
            if vals is None or pages is None:
                raise RuntimeError(f"SPANN parse failed: {log}")
            runs.append((float(vals["qps"]), float(vals["recall_at_k"]), pages, mem))
        qps = [r[0] for r in runs]
        rows.append({
            "dataset": dataset_key,
            "method": "SPANN PQ128 + FP rerank@80",
            "config": f"head ratio {ratio}",
            "budget_label": rlabel, "budget_ratio": "", "budget_mib": "",
            "head_ratio": ratio,
            "knob": "internal_heads", "knob_value": heads,
            "recall_at_10": statistics.fmean(r[1] for r in runs),
            "qps": statistics.fmean(qps), "qps_stdev": statistics.pstdev(qps),
            "ssd_4k_pages_per_query": statistics.fmean(r[2] for r in runs),
            "accounted_resident_bytes": build.get("head_index_bytes") or "",
            "accounted_breakdown": "on-disk HeadIndex bytes (PQ128 head codes + BKT + RNG graph)",
            "query_gt_bytes": query_gt_bytes(split),
            "serving_rss_anon_max_bytes": max(r[3]["serving_rss_anon_max_bytes"] for r in runs),
            "serving_rss_anon_median_bytes": int(statistics.median(r[3]["serving_rss_anon_median_bytes"] for r in runs)),
            "serving_vmrss_max_bytes": max(r[3]["serving_vmrss_max_bytes"] for r in runs),
            "peak_vmhwm_bytes": max(r[3]["peak_vmhwm_bytes"] for r in runs),
            "serving_window": runs[0][3]["serving_window"],
        })
    write_json(done, rows)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return rows


# ================================================================== main
def summarize() -> None:
    rows: list[dict] = []
    for path in sorted(RESULT_ROOT.rglob("*.json")):
        if path.name in ("build_manifest.json", "budget_plan.json"):
            continue
        payload = read_json(path)
        rows += payload if isinstance(payload, list) else [payload]
    for row in rows:
        for key in ("serving_rss_anon_max_bytes", "serving_rss_anon_median_bytes", "peak_vmhwm_bytes",
                    "accounted_resident_bytes", "serving_vmrss_max_bytes"):
            if isinstance(row.get(key), (int, float)):
                row[key.replace("_bytes", "_mib")] = row[key] / MIB
    if rows:
        write_csv(RESULT_ROOT / "summary.csv", rows)
        emit(f"summary rows={len(rows)} -> {RESULT_ROOT / 'summary.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", choices=("adcbq", "adcbq_go", "adcbq_eqmem", "diskann", "spann", "rabitq_ssd"),
                    default=["adcbq", "diskann", "spann"])
    ap.add_argument("--cpus", default="36-39", help="CPU set for T=1 searches")
    ap.add_argument("--build-cpus", default="0-23")
    ap.add_argument("--keep-index", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.summarize_only:
        summarize()
        return
    if "spann" in args.methods and not SPANN_SEARCH.is_file():
        import run_nq_quora_spann_pipeann as spann_tools  # compiles the instrumented SPANN search driver

        spann_tools.build_spann_driver()
    needed = {"adcbq": [ADC_BIN], "adcbq_go": [ADC_GO_BIN], "adcbq_eqmem": [ADC_EQMEM_BIN],
              "diskann": [DISKANN / "build_disk_index", DISKANN / "search_disk_index"],
              "spann": [SPTAG_QUANTIZER, SPTAG_BUILDER, SPANN_SEARCH],
              "rabitq_ssd": [RABITQ_SSD_QUERY, RABITQ_SSD / "bin/build_invlist", RABITQ_SSD / "bin/build_coarse"]}
    for path in (p for m in args.methods for p in needed[m]):
        if not path.is_file():
            raise SystemExit(f"missing binary {path}")
    emit(f"START datasets={args.datasets} methods={args.methods} free={free_gb():.1f}GB")
    for key in args.datasets:
        registry.validate(registry.DATASETS[key])
        # tau fits first: the first fit builds the ADC-BQ graph, whose size anchors every budget
        for ef in ADC_EFS:
            adc_tau(key, ef)
        ensure_aligned_fp(key)
        anchor = ADC_GRAPH[key].stat().st_size
        write_json(RESULT_ROOT / key / "budget_plan.json", {
            "anchor": "ADC-BQ in-RAM index payload (.faiss bytes: 1-bit codes + HNSW graph)",
            "anchor_bytes": anchor,
            "budgets": {label(r): {"ratio": r, "bytes": budget_bytes(key, r),
                                   "mib": budget_bytes(key, r) / MIB} for r in BUDGET_RATIOS},
        })
        if "adcbq" in args.methods:
            for ratio in BUDGET_RATIOS:
                for ef in ADC_EFS:
                    run_adcbq(key, ratio, ef, args.cpus)
            if not args.keep_index:
                (artifact_dir(key) / "adcbq.baseline.paged4k").unlink(missing_ok=True)
            summarize()
        if "adcbq_go" in args.methods:
            for layout, ratios in ADC_GO_LAYOUTS.items():
                for ratio in ratios:
                    for ef in ADC_EFS:
                        run_adcbq_graphonly(key, layout, ratio, ef, args.cpus)
            # p025 cannot hold the resident codes; record it once as infeasible.
            run_adcbq_graphonly(key, "coloc", 0.25, ADC_EFS[0], args.cpus)
            if not args.keep_index:
                for name in ("adcbq.graphonly.paged4k", "adcbq.graphonly.coloc.paged4k"):
                    (artifact_dir(key) / name).unlink(missing_ok=True)
            summarize()
        if "adcbq_eqmem" in args.methods:
            for ratio in ADC_EQMEM_RATIOS:
                for ef in ADC_EFS:
                    run_adcbq_eqmem(key, ratio, ef, args.cpus)
            summarize()
        if "diskann" in args.methods:
            manifest = build_diskann(key, args.build_cpus)
            for ratio in BUDGET_RATIOS:
                run_diskann(key, ratio, manifest, args.cpus)
            if not args.keep_index:
                shutil.rmtree(diskann_prefix(key).parent, ignore_errors=True)
            summarize()
        if "spann" in args.methods:
            for ratio in SPANN_RATIOS:
                run_spann(key, ratio, args.cpus, args.keep_index)
            if not args.keep_index:
                shutil.rmtree(artifact_dir(key) / "spann", ignore_errors=True)
            summarize()
        if "rabitq_ssd" in args.methods:
            for memdim in RABITQ_SSD_MEMDIMS:
                run_rabitq_ssd(key, memdim, args.cpus, args.build_cpus)
            if not args.keep_index:
                shutil.rmtree(artifact_dir(key) / "rabitq", ignore_errors=True)
            summarize()
    emit("DONE")


if __name__ == "__main__":
    main()
