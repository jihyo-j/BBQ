"""BBQETA - measure kappa, beta, eta and R* (Secs. 2-3 of the BBQ paper) on the
evaluated datasets, for every quantizer.

Inputs come from the dataset registry (exp/scripts/bbq_data.py; files under $BBQ_DATA written by
exp/data_prep/prepare.py). Other locations come from the environment:
  BBQETA_OUT / BBQETA_WORK         harness outputs         (harness/out, harness/work)
  BBQETA_PLOT                      gnuplot figure sources  (exp/sec2_3_analysis/plot)
  BBQETA_THREADS                   thread count            (24)
"""
import os
import sys
from pathlib import Path

NTHREADS = int(os.environ.get("BBQETA_THREADS", "24"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(NTHREADS)
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import struct
import numpy as np

HARNESS = Path(__file__).resolve().parents[1]      # exp/sec2_3_analysis/harness
REPO = HARNESS.parents[2]
sys.path.insert(0, str(REPO / "exp" / "scripts"))
import bbq_data  # noqa: E402


def _env(name, default):
    return os.environ.get(name) or str(default)


WORK = _env("BBQETA_WORK", HARNESS / "work")
OUT = _env("BBQETA_OUT", HARNESS / "out")
PLOT = _env("BBQETA_PLOT", HARNESS.parent / "plot")

SEED = 20261116
NQ_MAX = 2000          # queries used per configuration
K = 10                 # Recall@k / CandidateRecall@R target depth
RANK_FIT = 100         # beta is fit on exact ranks 1..RANK_FIT


# ---------------------------------------------------------------- loaders
def fbin(path, n=None):
    with open(path, "rb") as f:
        N, D = struct.unpack("<II", f.read(8))
    n = N if n is None else min(n, N)
    a = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(N, D))
    return np.array(a[:n], dtype=np.float32, order="C")


# ---------------------------------------------------------------- configs
# group: 'qwen' = corpus axis at a fixed encoder (Qwen3-0.6B, 1024d)
#        'bge'  = encoder axis
#        'classic' = conventional (non-learned) descriptors
# Harness key -> registry key. The harness keys name the files under out/ and work/.
CONFIGS = {
    # ---- Qwen3-Embedding-0.6B, 1024d: the corpus axis -------------------
    "msmarco_qw06": dict(corpus="MS MARCO", encoder="Qwen3-0.6B", d=1024, group="qwen", key="msmarco_qwen1024"),
    "nq_qw06": dict(corpus="NQ", encoder="Qwen3-0.6B", d=1024, group="qwen", key="nq_qwen06_1024"),
    "quora_qw06": dict(corpus="Quora", encoder="Qwen3-0.6B", d=1024, group="qwen", key="quora_qwen1024"),
    "dbpedia_qw06": dict(corpus="DBpedia", encoder="Qwen3-0.6B", d=1024, group="qwen", key="dbpedia_qwen1024"),
    # ---- BGE-M3: the encoder axis --------------------------------------
    "msmarco_bgem3": dict(corpus="MS MARCO", encoder="BGE-M3", d=1024, group="bge", key="msmarco_bgem3_1024"),
    "nq_bgem3": dict(corpus="NQ", encoder="BGE-M3", d=1024, group="bge", key="nq_bge_m3_vanilla"),
    "quora_bgem3": dict(corpus="Quora", encoder="BGE-M3", d=1024, group="bge", key="quora_bge_m3_vanilla"),
    "fever_bgem3": dict(corpus="FEVER", encoder="BGE-M3", d=1024, group="bge", key="fever_bgem3"),
    "dbpedia_bgel": dict(corpus="DBpedia", encoder="BGE-large-en-v1.5", d=1024, group="bge", key="dbpedia_bgel1024"),
    "dbpedia_bgeb": dict(corpus="DBpedia", encoder="BGE-base-en-v1.5", d=768, group="bge", key="dbpedia_bgeb768"),
    "msmarco_ada2": dict(corpus="MS MARCO", encoder="ada-002", d=1536, group="bge", key="msmarco_ada2_1536"),
    "dbpedia_ada2": dict(corpus="DBpedia", encoder="ada-002", d=1536, group="bge", key="dbpedia_ada2_1536"),
    # ---- 4096d encoders ------------------------------------------------
    "msmarco_qw8": dict(corpus="MS MARCO", encoder="Qwen3-8B", d=4096, group="eval", key="msmarco_qwen8_mrl4096"),
    "nq_nem8": dict(corpus="NQ", encoder="Nemotron", d=4096, group="eval", key="nq_nemotron4096"),
    "quora_nem8": dict(corpus="Quora", encoder="Nemotron", d=4096, group="eval", key="quora_nemotron4096"),
    "nq_e5m": dict(corpus="NQ", encoder="E5-Mistral", d=4096, group="eval", key="nq_e5mistral4096"),
    "quora_e5m": dict(corpus="Quora", encoder="E5-Mistral", d=4096, group="eval", key="quora_e5mistral4096"),
    "msmarco_e5m": dict(corpus="MS MARCO", encoder="E5-Mistral", d=4096, group="eval", key="msmarco_e5mistral4096"),
    "dbpedia_e5m": dict(corpus="DBpedia", encoder="E5-Mistral", d=4096, group="eval", key="dbpedia_e5mistral4096"),
    # ---- text-embedding-3-large, 3072d (Sec 3.2) -------------------------
    "msmarco_te3l": dict(corpus="MS MARCO", encoder="te3-large", d=3072, group="eval", key="msmarco_te3large3072"),
    "nq_te3l": dict(corpus="NQ", encoder="te3-large", d=3072, group="eval", key="nq_te3large3072"),
    "quora_te3l": dict(corpus="Quora", encoder="te3-large", d=3072, group="eval", key="quora_te3large3072"),
    "dbpedia_te3l": dict(corpus="DBpedia", encoder="te3-large", d=3072, group="eval", key="dbpedia_te3large3072"),
    # ---- conventional controls (ann-benchmarks) --------------------------
    "glove": dict(corpus="GloVe", encoder="-", d=100, group="classic", key="glove"),
    "gist": dict(corpus="GIST", encoder="-", d=960, group="classic", key="gist"),
}
for _c in CONFIGS.values():
    _k = _c["key"]
    _c["base"] = lambda _k=_k: fbin(bbq_data.require(_k).base)
    _c["query"] = lambda _k=_k: fbin(bbq_data.require(_k).query)

ORDER = ["msmarco_qw06", "nq_qw06", "quora_qw06", "dbpedia_qw06",
         "msmarco_bgem3", "nq_bgem3", "quora_bgem3", "fever_bgem3",
         "dbpedia_bgel", "dbpedia_bgeb", "dbpedia_ada2", "msmarco_ada2",
         "msmarco_qw8", "nq_nem8", "quora_nem8", "nq_e5m", "quora_e5m", "msmarco_e5m",
         "dbpedia_e5m", "glove", "gist"]
TE3_LARGE = ["msmarco_te3l", "nq_te3l", "quora_te3l", "dbpedia_te3l"]   # Sec 3.2: 3072D p95 R* per corpus


def load(key, nq=NQ_MAX):
    """Unit-normalised base and query matrices; every configuration is scored by
    cosine similarity, matching Section 4 of the paper."""
    c = CONFIGS[key]
    X = c["base"]().astype(np.float32, copy=False)
    Q = c["query"]().astype(np.float32, copy=False)[:nq]
    X = np.require(X, np.float32, ["C", "W", "O"])
    Q = np.require(Q, np.float32, ["C", "W", "O"])
    X /= np.linalg.norm(X, axis=1, keepdims=True).clip(1e-30)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True).clip(1e-30)
    return X, Q, c


def label(key):
    c = CONFIGS[key]
    return f"{c['corpus']} / {c['encoder']}" if c["encoder"] != "-" else c["corpus"]
