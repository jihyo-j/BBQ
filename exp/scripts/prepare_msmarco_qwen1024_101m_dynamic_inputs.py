#!/usr/bin/env python3
"""Prepare the inputs of the 1M + {10M,30M,50M,100M} insertion run (Fig 18), registry key msmarco_qwen1024_dynamic_101m.

    python3 exp/data_prep/prepare.py msmarco_qwen1024 msmarco_qwen1024_v2_100m
    python3 exp/scripts/prepare_msmarco_qwen1024_101m_dynamic_inputs.py

The initial 1M corpus is the MS MARCO base of `msmarco_qwen1024`. The inserted rows are the rows of
`msmarco_qwen1024_v2_100m` (MS MARCO v2.1 segments, already a seeded permutation), in order, so inserting N rows inserts
the first N of them. Queries are the MS MARCO v2 document dev queries of `msmarco_qwen1024_v2_100m`. All vectors are
Qwen3-Embedding-0.6B, 1024-D, L2-normalised by exp/data_prep/prepare.py.

Everything is written to $BBQ_DATA/msmarco_qwen1024_dynamic_101m/:
  base.fbin                              -> symlink to msmarco_qwen1024/base.fbin (the initial 1M index)
  query.fbin                             the 4,552 v2 doc dev queries
  gt.ibin                                exact top-100 over the 1M base
  gt.insert<N>.ibin                      exact top-100 over the 1M base + the first N inserted rows
  combined101m.fp32.header4096.fbin      1M base rows then the 100M inserted rows, 4 KiB-aligned (O_DIRECT / FP rerank)
  splits/<tag>.{cal,test}.{query.fbin,gt.ibin}, splits/<tag>.insert<N>.test.gt.ibin
                                         seed-11 split, first 1,000 permuted queries calibrate (same algorithm as prepare.py)
  stage_gt/qwen1024_1m_plus_<N>_random_gt_k10_q<Q>.ibin
                                         the first Q test queries' top-10 at each checkpoint, under the names the dynamic
                                         runners read (--gt-dir / --stage-gt-dir)
  base_1m_to_combined_ids.i64bin, new_100m_selected_ids.i64bin
                                         row maps of the dynamic runners (uint64 count + int64 ids)
Exact top-k uses exp/data_prep/prepare.exact_topk (set BBQ_GT_DEVICE=cuda to run it on a GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data_prep"))

import bbq_data  # noqa: E402

KEY = "msmarco_qwen1024_dynamic_101m"
INSERT_SIZES = (10_000_000, 30_000_000, 50_000_000, 100_000_000)
STAGE_GT_QUERIES = 1000      # the dynamic runners evaluate the first 1,000 test queries (--max-queries 1000)
STAGE_GT_K = 10
POLICY = "random"
ALIGN = 4096


def dataset() -> bbq_data.Dataset:
    return bbq_data.get(KEY)


def combined_path() -> Path:
    return dataset().dir / "combined101m.fp32.header4096.fbin"


def insert_gt_path(insert_size: int) -> Path:
    return dataset().dir / f"gt.insert{insert_size}.ibin"


def insert_test_gt_path(insert_size: int) -> Path:
    sp = dataset().split()
    return sp.test_gt.parent / f"{sp.tag}.insert{insert_size}.test.gt.ibin"


def stage_gt_dir() -> Path:
    return dataset().dir / "stage_gt"


def stage_gt_path(insert_size: int) -> Path:
    q = STAGE_GT_QUERIES
    return stage_gt_dir() / f"qwen1024_1m_plus_{insert_size}_{POLICY}_gt_k{STAGE_GT_K}_q{q}.ibin"


def base_map_path() -> Path:
    return dataset().dir / "base_1m_to_combined_ids.i64bin"


def selected_ids_path() -> Path:
    return dataset().dir / "new_100m_selected_ids.i64bin"


# ---------------------------------------------------------------------------------------------- helpers
def log(message: str) -> None:
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + message, flush=True)


def header(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        return struct.unpack("<ii", handle.read(8))


def aligned_complete(path: Path, rows: int, dim: int) -> bool:
    try:
        return path.stat().st_size == ALIGN + rows * dim * 4 and header(path) == (rows, dim)
    except OSError:
        return False


def write_i64_range(path: Path, start: int, stop: int, batch: int = 2_000_000) -> None:
    import numpy as np

    if path.is_file() and path.stat().st_size == 8 + (stop - start) * 8:
        return
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(struct.pack("<Q", stop - start))
        for first in range(start, stop, batch):
            np.arange(first, min(stop, first + batch), dtype=np.int64).tofile(handle)
    os.replace(tmp, path)


def materialize_combined(base: Path, inserts: Path, output: Path, write_batch: int) -> None:
    """1M base rows, then the inserted rows in order, behind a 4 KiB header."""
    import numpy as np
    from common import mmap_bin

    nb, d = header(base)
    ni, di = header(inserts)
    if d != di:
        raise ValueError(f"dimension mismatch: {base} has {d}, {inserts} has {di}")
    if aligned_complete(output, nb + ni, d):
        log(f"reuse {output}")
        return
    required = ALIGN + (nb + ni) * d * 4
    required += min(required, 8 * 1024**3)           # headroom
    st = os.statvfs(output.parent)
    if st.f_bavail * st.f_frsize < required:
        raise RuntimeError(f"{output.parent}: need {required / 1024**3:.1f} GiB free")
    tmp = output.with_name(output.name + ".tmp")
    started = time.perf_counter()
    with tmp.open("wb", buffering=16 * 1024 * 1024) as handle:
        head = np.zeros(ALIGN, dtype=np.uint8)
        head[:8] = np.frombuffer(struct.pack("<ii", nb + ni, d), dtype=np.uint8)
        head.tofile(handle)
        for src in (base, inserts):
            rows = mmap_bin(src)
            for first in range(0, rows.shape[0], write_batch):
                np.asarray(rows[first:first + write_batch], dtype=np.float32).tofile(handle)
            log(f"  combined: copied {rows.shape[0]} rows of {src}")
    os.replace(tmp, output)
    if not aligned_complete(output, nb + ni, d):
        raise RuntimeError(f"combined fbin verification failed: {output}")
    log(f"combined fbin ready in {time.perf_counter() - started:.1f}s -> {output}")


def combined_prefix(path: Path, rows: int):
    import numpy as np

    n, d = header(path)
    return np.memmap(path, dtype=np.float32, mode="r", offset=ALIGN, shape=(n, d))[:rows]


# ------------------------------------------------------------------------------------------------- main
def prepare(write_batch: int, force: bool) -> None:
    import numpy as np
    from common import mmap_bin, write_fbin, write_ibin
    from prepare import exact_topk

    ds = dataset()
    base_ds = bbq_data.require(ds.source["base_key"])
    insert_ds = bbq_data.require(ds.source["insert_key"])
    ds.dir.mkdir(parents=True, exist_ok=True)
    (ds.dir / "splits").mkdir(exist_ok=True)
    stage_gt_dir().mkdir(exist_ok=True)

    nb, dim = header(base_ds.base)
    ni, _ = header(insert_ds.base)
    if ni < max(INSERT_SIZES):
        raise ValueError(f"{insert_ds.base} has {ni} rows; need {max(INSERT_SIZES)}")

    # base.fbin: the initial 1M index; query.fbin: the v2 doc dev queries
    if not ds.base.exists():
        ds.base.symlink_to(os.path.relpath(base_ds.base, ds.dir))
    if force or not ds.query.exists():
        write_fbin(ds.query, mmap_bin(insert_ds.query))
    queries = np.ascontiguousarray(mmap_bin(ds.query))

    combined = combined_path()
    materialize_combined(base_ds.base, insert_ds.base, combined, write_batch)
    write_i64_range(base_map_path(), 0, nb)
    write_i64_range(selected_ids_path(), nb, nb + ni)

    # exact top-100 over the 1M base and over the 1M base + first N inserts
    targets = [(ds.gt, nb)] + [(insert_gt_path(n), nb + n) for n in INSERT_SIZES]
    for path, rows in targets:
        if path.exists() and not force:
            log(f"reuse {path}")
            continue
        log(f"exact top-{bbq_data.GT_K} over the first {rows} rows -> {path}")
        write_ibin(path, exact_topk(combined_prefix(combined, rows), queries))

    # seed-11 split (the algorithm of exp/data_prep/prepare.write_split), plus each checkpoint's test GT
    sp = ds.split()
    perm = np.random.default_rng(bbq_data.SPLIT_SEED).permutation(queries.shape[0])
    cal, test = perm[: sp.calibration_rows], perm[sp.calibration_rows:]
    gt = mmap_bin(ds.gt, np.int32)
    write_fbin(sp.cal_query, queries[cal])
    write_ibin(sp.cal_gt, gt[cal])
    write_fbin(sp.test_query, queries[test])
    write_ibin(sp.test_gt, gt[test])
    np.save(sp.cal_query.parent / f"{sp.tag}.calibration_ids.npy", cal)
    np.save(sp.cal_query.parent / f"{sp.tag}.test_ids.npy", test)
    for n in INSERT_SIZES:
        g = mmap_bin(insert_gt_path(n), np.int32)
        write_ibin(insert_test_gt_path(n), g[test])
        write_ibin(stage_gt_path(n), g[test[:STAGE_GT_QUERIES], :STAGE_GT_K])

    (ds.dir / "prepare.json").write_text(json.dumps(dict(
        key=KEY, source=ds.source, base_rows=nb, insert_rows=ni, dim=dim, queries=int(queries.shape[0]),
        insert_sizes=list(INSERT_SIZES), combined=combined.name, gt_k=bbq_data.GT_K,
        split_seed=bbq_data.SPLIT_SEED, calibration_rows=sp.calibration_rows, test_rows=sp.test_rows,
        stage_gt_queries=STAGE_GT_QUERIES), indent=1))
    log(f"{KEY}: done -> {ds.dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=32, help="BLAS threads of the exact top-k")
    parser.add_argument("--write-batch", type=int, default=250_000)
    parser.add_argument("--force", action="store_true", help="recompute query/GT files that exist")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)      # before numpy is imported
    prepare(args.write_batch, args.force)


if __name__ == "__main__":
    main()
