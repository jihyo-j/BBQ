"""Shared helpers of the data-preparation steps (fetch.py, encode.py, prepare.py)."""
from __future__ import annotations

import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bbq_data  # noqa: E402  (registry: paths, sources, encoders)


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def write_fbin(path: Path, rows: np.ndarray, dtype=np.float32) -> None:
    rows = np.ascontiguousarray(rows, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<ii", *rows.shape))
        rows.tofile(f)
    os.replace(tmp, path)


def write_ibin(path: Path, rows: np.ndarray) -> None:
    write_fbin(path, rows, np.int32)


def header(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        return struct.unpack("<ii", f.read(8))


def mmap_bin(path: Path, dtype=np.float32) -> np.memmap:
    n, d = header(path)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-30)


def shard_paths(directory: Path) -> list[Path]:
    """Encoder output: either <dir>.npy or a directory of ordered shards <dir>/NNNNNNNN.npy."""
    if directory.with_suffix(".npy").exists():
        return [directory.with_suffix(".npy")]
    shards = sorted(directory.glob("*.npy"))
    if not shards:
        raise FileNotFoundError(f"no encoder output at {directory}(.npy); run exp/data_prep/encode.py")
    return shards
