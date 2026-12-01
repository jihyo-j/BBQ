#!/usr/bin/env python3
"""Build the runner inputs of one or more dataset keys (see `python3 exp/scripts/bbq_data.py` for the list).

    python3 exp/data_prep/prepare.py msmarco_qwen1024 nq_qwen06_1024
    python3 exp/data_prep/prepare.py --main16          # the 16 configurations of Table 5
    python3 exp/data_prep/prepare.py --all             # every key whose sources are fetched and encoded

For each key it writes $BBQ_DATA/<key>/{base.fbin, query.fbin, gt.ibin, splits/...}:
  * base/query: the encoder output (exp/data_prep/encode.py), L2-normalised float32. MRL keys take the first d
    coordinates of the Qwen3-Embedding-8B vectors and renormalise. ann-benchmarks keys come from the HDF5 file.
    MS MARCO v2.1 scale keys are prefixes of a seeded permutation of the 100M encoded segments.
  * gt: exact cosine top-100 over base for every query, ties broken by the smaller id.
  * splits: a seeded permutation of the queries (seed 11); the first C rows calibrate, the rest are the test set.
The Fig 18 key (msmarco_qwen1024_dynamic_101m) is prepared by exp/scripts/prepare_msmarco_qwen1024_101m_dynamic_inputs.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from common import bbq_data, header, log, mmap_bin, normalize, shard_paths, write_fbin, write_ibin


# ------------------------------------------------------------------------------------------ exact GT
def exact_topk(base: np.ndarray, queries: np.ndarray, k: int = bbq_data.GT_K, block: int = 32768,
               qbatch: int = 2048, device: str | None = None) -> np.ndarray:
    """Exact cosine top-k (rows are renormalised, so files that are only nearly unit-norm are scored exactly);
    ties broken by the smaller base id."""
    device = device or os.environ.get("BBQ_GT_DEVICE", "cpu")
    torch = None
    if device != "cpu":
        import torch  # noqa: F811
    queries = normalize(queries)
    nq = queries.shape[0]
    best_s = np.full((nq, k), -np.inf, np.float32)
    best_i = np.full((nq, k), np.iinfo(np.int32).max, np.int64)
    for b0 in range(0, base.shape[0], block):
        xb = np.ascontiguousarray(normalize(base[b0:b0 + block]), dtype=np.float32)
        xt = torch.from_numpy(xb).to(device) if torch else None
        for q0 in range(0, nq, qbatch):
            q = queries[q0:q0 + qbatch]
            if torch:
                s = (torch.from_numpy(q).to(device) @ xt.T).cpu().numpy()
            else:
                s = q @ xb.T
            kk = min(k, s.shape[1])
            # every candidate scoring at least the block's k-th best score, so boundary ties are kept
            kth = -np.partition(-s, kk - 1, axis=1)[:, kk - 1:kk]
            rows, cols = np.nonzero(s >= kth)
            cand_s = np.concatenate([best_s[q0:q0 + len(q)].ravel(), s[rows, cols]])
            cand_i = np.concatenate([best_i[q0:q0 + len(q)].ravel(), cols + b0])
            cand_q = np.concatenate([np.repeat(np.arange(len(q)), k), rows])
            order = np.lexsort((cand_i, -cand_s, cand_q))        # by query, score desc, id asc
            cand_q, cand_s, cand_i = cand_q[order], cand_s[order], cand_i[order]
            starts = np.searchsorted(cand_q, np.arange(len(q)))
            take = (starts[:, None] + np.arange(k)[None, :])
            best_s[q0:q0 + len(q)] = cand_s[take]
            best_i[q0:q0 + len(q)] = cand_i[take]
        log(f"  gt: {min(b0 + block, base.shape[0])}/{base.shape[0]} base rows")
    return best_i.astype(np.int32)


# --------------------------------------------------------------------------------------------- inputs
def load_encoded(corpus: str, encoder: str, width: int | None = None) -> tuple[list[Path], np.ndarray]:
    d = bbq_data.EMB / corpus / encoder
    queries = np.load(d / "queries.npy")
    return shard_paths(d / "docs"), queries[:, :width] if width else queries


def write_base(ds, shards: list[Path], width: int | None = None, rows: np.ndarray | None = None) -> None:
    """Concatenate encoder shards into base.fbin (optionally truncated to `width` and/or a row selection)."""
    sizes = [np.load(p, mmap_mode="r").shape[0] for p in shards]
    total = sum(sizes) if rows is None else len(rows)
    dim = width or np.load(shards[0], mmap_mode="r").shape[1]
    ds.dir.mkdir(parents=True, exist_ok=True)
    tmp = ds.base.with_name("base.fbin.tmp")
    with open(tmp, "wb") as f:
        f.write(np.array([total, dim], np.int32).tobytes())
    out = np.memmap(tmp, dtype=np.float32, mode="r+", offset=8, shape=(total, dim))
    if rows is None:
        pos = 0
        for p, n in zip(shards, sizes):
            out[pos:pos + n] = normalize(np.load(p, mmap_mode="r")[:, :dim])
            pos += n
    else:   # gather a permutation prefix across shards
        starts = np.cumsum([0] + sizes)
        for s, p in enumerate(shards):
            sel = np.nonzero((rows >= starts[s]) & (rows < starts[s + 1]))[0]
            if len(sel):
                out[sel] = normalize(np.load(p, mmap_mode="r")[rows[sel] - starts[s], :dim])
            log(f"  base: shard {s + 1}/{len(shards)}")
    out.flush()
    del out
    os.replace(tmp, ds.base)


def write_split(ds) -> None:
    if ds.calibration_rows <= 0:
        return
    q, g = mmap_bin(ds.query), mmap_bin(ds.gt, np.int32)
    perm = np.random.default_rng(bbq_data.SPLIT_SEED).permutation(q.shape[0])
    sp = ds.split()
    cal, test = perm[: sp.calibration_rows], perm[sp.calibration_rows:]
    write_fbin(sp.cal_query, q[cal])
    write_ibin(sp.cal_gt, g[cal])
    write_fbin(sp.test_query, q[test])
    write_ibin(sp.test_gt, g[test])
    np.save(sp.cal_query.parent / f"{sp.tag}.calibration_ids.npy", cal)
    np.save(sp.cal_query.parent / f"{sp.tag}.test_ids.npy", test)


def prepare(key: str, force: bool = False) -> None:
    ds = bbq_data.get(key)
    src = ds.source
    if ds.base.exists() and ds.gt.exists() and not force:
        log(f"{key}: prepared")
        return
    log(f"{key}: {src}")
    kind = src["kind"]
    if kind == "beir":
        shards, q = load_encoded(src["corpus"], src["encoder"])
        write_base(ds, shards)
    elif kind == "mrl":
        shards, q = load_encoded(src["corpus"], src["encoder"], src["width"])
        write_base(ds, shards, width=src["width"])
    elif kind == "ann":
        import h5py
        with h5py.File(bbq_data.RAW / "ann-benchmarks" / f"{src['name']}.hdf5", "r") as f:
            write_fbin(ds.base, normalize(f["train"][:]))
            q = f["test"][:]
    elif kind == "msmarco_v21":
        shards, q = load_encoded("msmarco_v21", src["encoder"])
        total = sum(np.load(p, mmap_mode="r").shape[0] for p in shards)
        perm = np.random.default_rng(bbq_data.MSMARCO_V21["shuffle_seed"]).permutation(total)
        rows = perm[: src["rows"]]
        write_base(ds, shards, rows=rows)
        np.save(ds.dir / "source_rows.npy", rows)
    elif kind == "pyserini_ada2":
        import faiss
        index = faiss.read_index(str(bbq_data.RAW / "pyserini_ada2" / "index"))
        cfg = bbq_data.PYSERINI_ADA2
        rows = np.sort(np.random.default_rng(cfg["seed"]).choice(index.ntotal, size=cfg["sample"], replace=False))
        ds.dir.mkdir(parents=True, exist_ok=True)
        tmp = ds.base.with_name("base.fbin.tmp")
        with open(tmp, "wb") as f:
            f.write(np.array([len(rows), index.d], np.int32).tobytes())
            for s in range(0, len(rows), 65536):
                f.write(normalize(index.reconstruct_batch(rows[s:s + 65536].astype(np.int64))).tobytes())
        os.replace(tmp, ds.base)
        np.save(ds.dir / "source_rows.npy", rows)
        q = np.load(bbq_data.EMB / "msmarco" / "text-embedding-ada-002" / "queries.npy")
    elif kind == "hf_dbpedia_ada2":
        raw = bbq_data.RAW / "dbpedia_ada2"
        write_fbin(ds.base, normalize(np.load(raw / "train.npy")))
        q = np.load(raw / "test.npy")
    else:
        raise SystemExit(f"{key}: prepared by exp/scripts/prepare_msmarco_qwen1024_101m_dynamic_inputs.py")
    write_fbin(ds.query, normalize(q))
    n, d = header(ds.base)
    log(f"{key}: base {n} x {d}, {len(q)} queries; computing exact top-{bbq_data.GT_K}")
    write_ibin(ds.gt, exact_topk(mmap_bin(ds.base), mmap_bin(ds.query)))
    write_split(ds)
    (ds.dir / "prepare.json").write_text(json.dumps(dict(key=key, source=src, base_rows=n, dim=d,
                                                         queries=len(q), gt_k=bbq_data.GT_K,
                                                         split_seed=bbq_data.SPLIT_SEED,
                                                         calibration_rows=ds.calibration_rows), indent=1))
    log(f"{key}: done -> {ds.dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--main16", action="store_true", help="the 16 configurations of Table 5")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild even if the files exist")
    a = ap.parse_args()
    keys = list(a.keys)
    if a.main16:
        keys += bbq_data.MAIN16
    if a.all:
        keys += [k for k, d in bbq_data.DATASETS.items() if d.source.get("kind") != "dynamic"]
    if not keys:
        ap.error("name dataset keys, or pass --main16 / --all")
    for k in dict.fromkeys(keys):
        prepare(k, a.force)


if __name__ == "__main__":
    main()
