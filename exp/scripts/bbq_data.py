"""Dataset registry: the single place that knows where every input file lives.

All data sits under one root, ``$BBQ_DATA`` (default ``<repo>/data``), in a fixed layout written by
``exp/data_prep/prepare.py``:

    $BBQ_DATA/
      raw/                       downloads: BEIR corpora, ann-benchmarks HDF5 files, MS MARCO v2.1
      emb/<corpus>/<encoder>/    encoder output: docs.npy, queries.npy, manifest.json
      <key>/                     one directory per dataset key below
        base.fbin                L2-normalised float32 vectors (int32 n, int32 d, then n*d floats)
        query.fbin               L2-normalised float32 queries
        gt.ibin                  exact cosine top-100 of every query (ties broken by smaller id)
        splits/seed11.cal<C>.test<T>.{cal,test}.{query.fbin,gt.ibin}
        base.fp32.header4096.fbin   the same rows, 4 KiB-aligned for O_DIRECT (written by bbq_hnsw on first use)
        index/                   indexes built by the runners

Runner outputs go to ``$BBQ_WORK`` (default ``exp/experiment``).

The datasets are the ones the paper cites: the BEIR corpora [Thakur et al., 2021] encoded with BGE-M3, Qwen3-Embedding
(0.6B, 8B), OpenAI text-embedding-3-small and E5-Mistral-7B-instruct; GIST-960, SIFT-128 and GloVe-100 from
ann-benchmarks [Aumüller et al., 2020]; and, for the 10M-101M runs, the MS MARCO v2.1 segmented document corpus.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent

DATA = Path(os.environ.get("BBQ_DATA") or ROOT / "data")
WORK = Path(os.environ.get("BBQ_WORK") or EXP / "experiment")
RAW = DATA / "raw"
EMB = DATA / "emb"
SPLIT_SEED = 11
GT_K = 100

# --------------------------------------------------------------------------------------------- sources

# BEIR corpora: Hugging Face dataset name and the qrels split whose queries are evaluated.
BEIR = {
    "nq": dict(hf="BeIR/nq", split="test", queries=3452, docs=1_000_000),
    "quora": dict(hf="BeIR/quora", split="test", queries=10_000, docs=522_931),
    "msmarco": dict(hf="BeIR/msmarco", split="validation", queries=6980, docs=1_000_000),
    "dbpedia-entity": dict(hf="BeIR/dbpedia-entity", split="test", queries=400, docs=1_000_000),
    "fever": dict(hf="BeIR/fever", split="test", queries=6666, docs=1_000_000),
}
BEIR_SAMPLE_SEED = 42      # corpora above 1M rows: every qrels-relevant document plus random documents up to 1M

# MS MARCO v2.1 segmented documents (TREC RAG 2024) and the MS MARCO v2 document dev queries.
MSMARCO_V21 = dict(
    corpus_url="https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco_v2.1_doc_segmented.tar",
    queries_url="https://msmarco.z22.web.core.windows.net/msmarcoranking/docv2_dev_queries.tsv",
    rows=100_000_000,       # the first 100M segments in corpus order
    shuffle_seed=11,        # scale prefixes are prefixes of this permutation of the 100M rows
)

# OpenAI ada-002 sets of the Sec 2-3 analysis: MS MARCO passages from Pyserini's prebuilt ada-002 flat index (8.8M,
# 1M sampled with numpy default_rng(42).choice, queries = the 6,980 dev queries encoded with ada-002), and the DBpedia
# entities of KShivendu/dbpedia-entities-openai-1M split as ANN-Benchmarks' dbpedia-openai-1000k-angular
# (10,000 test rows, sklearn train_test_split random_state 42).
PYSERINI_ADA2 = dict(
    index_url="https://rgw.cs.uwaterloo.ca/pyserini/indexes/faiss/"
              "faiss-flat.msmarco-v1-passage.openai-ada2.20230530.e3a58f.tar.gz",
    sample=1_000_000, seed=42)
DBPEDIA_ADA2 = dict(hf="KShivendu/dbpedia-entities-openai-1M", test=10_000, seed=42)

# ann-benchmarks HDF5 files.
ANN_BENCHMARKS = {
    "gist": "http://ann-benchmarks.com/gist-960-euclidean.hdf5",
    "sift": "http://ann-benchmarks.com/sift-128-euclidean.hdf5",
    "glove": "http://ann-benchmarks.com/glove-100-angular.hdf5",
}

# Encoders as cited, with the recipe from each model card.
_QWEN_INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
ENCODERS = {
    "bge-m3": dict(hf="BAAI/bge-m3", revision="5617a9f61b028005a4858fdac845db406aefb181", dim=1024,
                   pooling="cls", padding_side="right", query_prefix="", append_eos=False, max_len=512),
    "qwen3-0.6b": dict(hf="Qwen/Qwen3-Embedding-0.6B", revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", dim=1024,
                       pooling="last", padding_side="left", query_prefix=_QWEN_INSTRUCTION, append_eos=False,
                       max_len=512),
    "qwen3-8b": dict(hf="Qwen/Qwen3-Embedding-8B", revision=None, dim=4096,
                     pooling="last", padding_side="left", query_prefix=_QWEN_INSTRUCTION, append_eos=False,
                     max_len=512),
    "e5-mistral-7b": dict(hf="intfloat/e5-mistral-7b-instruct", revision=None, dim=4096,
                          pooling="last", padding_side="left", query_prefix=_QWEN_INSTRUCTION, append_eos=True,
                          max_len=512),
    # Sec 2-3 analysis only
    "bge-large-en-v1.5": dict(hf="BAAI/bge-large-en-v1.5", revision=None, dim=1024, pooling="cls", padding_side="right",
                              query_prefix="Represent this sentence for searching relevant passages: ", append_eos=False,
                              max_len=512),
    "bge-base-en-v1.5": dict(hf="BAAI/bge-base-en-v1.5", revision=None, dim=768, pooling="cls", padding_side="right",
                             query_prefix="Represent this sentence for searching relevant passages: ", append_eos=False,
                             max_len=512),
    "llama-embed-nemotron-8b": dict(hf="nvidia/llama-embed-nemotron-8b", revision=None, dim=4096, pooling="mean",
                                    padding_side="right", trust_remote_code=True, append_eos=False, max_len=512,
                                    query_prefix="Instruct: Given a question, retrieve passages that answer the question\nQuery: "),
    "text-embedding-ada-002": dict(openai=True, dim=1536, max_tokens=8000),
    "text-embedding-3-small": dict(openai=True, dim=1536, max_tokens=8000),
    "text-embedding-3-large": dict(openai=True, dim=3072, max_tokens=8000),
}

# ------------------------------------------------------------------------------------------- datasets


@dataclass(frozen=True)
class SplitFiles:
    cal_query: Path
    cal_gt: Path
    test_query: Path
    test_gt: Path
    calibration_rows: int
    test_rows: int
    seed: int = SPLIT_SEED

    # names used by the older runners
    @property
    def calibration_query(self) -> Path:
        return self.cal_query

    @property
    def calibration_gt(self) -> Path:
        return self.cal_gt

    @property
    def tag(self) -> str:
        return f"seed{self.seed}.cal{self.calibration_rows}.test{self.test_rows}"


@dataclass(frozen=True)
class Dataset:
    key: str            # the key used in every result file
    corpus: str         # label: NQ, Quora, MS MARCO, DBpedia, ...
    model: str          # label of the encoder
    dim: int
    calibration_rows: int
    source: dict = field(default_factory=dict, compare=False)   # how prepare.py builds it

    @property
    def dir(self) -> Path:
        return DATA / self.key

    @property
    def base(self) -> Path:
        return self.dir / "base.fbin"

    train = base        # older runners call the base vectors "train"

    @property
    def query(self) -> Path:
        return self.dir / "query.fbin"

    @property
    def gt(self) -> Path:
        return self.dir / "gt.ibin"

    @property
    def aligned(self) -> Path:
        """4 KiB-aligned copy of base.fbin for O_DIRECT reads (bbq_hnsw writes it on first use)."""
        return self.dir / "base.fp32.header4096.fbin"

    @property
    def index_dir(self) -> Path:
        return self.dir / "index"

    def index(self, name: str) -> Path:
        return self.index_dir / name

    @property
    def title(self) -> str:
        return f"{self.corpus} {self.model} ({self.dim}D)"

    def split(self, calibration_rows: int | None = None, seed: int = SPLIT_SEED) -> SplitFiles:
        """Calibration/test split: a seeded permutation of the queries, first C rows calibrate, the rest test."""
        c = self.calibration_rows if calibration_rows is None else calibration_rows
        n = _rows(self.query) if self.query.exists() else self.source.get("queries")
        if n is None:
            raise FileNotFoundError(f"{self.query} (run exp/data_prep/prepare.py {self.key})")
        t = int(n) - c
        tag = f"seed{seed}.cal{c}.test{t}"
        d = self.dir / "splits"
        return SplitFiles(d / f"{tag}.cal.query.fbin", d / f"{tag}.cal.gt.ibin",
                          d / f"{tag}.test.query.fbin", d / f"{tag}.test.gt.ibin", c, t, seed)


def _rows(path: Path) -> int:
    with open(path, "rb") as f:
        return struct.unpack("<ii", f.read(8))[0]


DATASETS: dict[str, Dataset] = {}


def _add(key_, corpus_label_, model_, dim_, cal_, **source):
    DATASETS[key_] = Dataset(key_, corpus_label_, model_, dim_, cal_, source)


# The 16 configurations of Table 5 (Figs 9, 21, 22). Keys are the ones in the stored results.
_CORPUS_LABEL = {"nq": "NQ", "quora": "Quora", "msmarco": "MS MARCO", "dbpedia-entity": "DBpedia", "fever": "FEVER"}
_MAIN_KEYS = {
    ("nq", "bge-m3"): "nq_bge_m3_vanilla",
    ("nq", "qwen3-0.6b"): "nq_qwen06_1024",
    ("nq", "text-embedding-3-small"): "nq_te3small1536",
    ("nq", "e5-mistral-7b"): "nq_e5mistral4096",
    ("quora", "bge-m3"): "quora_bge_m3_vanilla",
    ("quora", "qwen3-0.6b"): "quora_qwen1024",
    ("quora", "text-embedding-3-small"): "quora_te3small1536",
    ("quora", "e5-mistral-7b"): "quora_e5mistral4096",
    ("msmarco", "bge-m3"): "msmarco_bgem3_1024",
    ("msmarco", "qwen3-0.6b"): "msmarco_qwen1024",
    ("msmarco", "text-embedding-3-small"): "msmarco_te3small1536",
    ("msmarco", "e5-mistral-7b"): "msmarco_e5mistral4096",
    ("dbpedia-entity", "bge-m3"): "dbpedia_bgem3_1024",
    ("dbpedia-entity", "qwen3-0.6b"): "dbpedia_qwen1024",
    ("dbpedia-entity", "text-embedding-3-small"): "dbpedia_te3small1536",
    ("dbpedia-entity", "e5-mistral-7b"): "dbpedia_e5mistral4096",
}
_MODEL_LABEL = {"bge-m3": "BGE-M3", "qwen3-0.6b": "Qwen3-Embedding-0.6B", "qwen3-8b": "Qwen3-Embedding-8B",
                "text-embedding-3-small": "OpenAI text-embedding-3-small",
                "text-embedding-3-large": "OpenAI text-embedding-3-large", "e5-mistral-7b": "E5-Mistral-7B"}
for (_c, _e), _k in _MAIN_KEYS.items():
    # 1,000 calibration queries; DBpedia has 400 queries: 100 calibration + 300 test with Qwen and E5,
    # 200 + 200 with BGE-M3 and OpenAI (the splits of the stored runs).
    _cal = (100 if _e in ("qwen3-0.6b", "e5-mistral-7b") else 200) if _c == "dbpedia-entity" else 1000
    _add(_k, _CORPUS_LABEL[_c], _MODEL_LABEL[_e], ENCODERS[_e]["dim"], _cal,
         kind="beir", corpus=_c, encoder=_e, queries=BEIR[_c]["queries"])
MAIN16 = list(_MAIN_KEYS.values())

# Fig 16 and Sec 3.2: Qwen3-Embedding-8B, MRL-truncated to d coordinates and renormalised, own exact GT per width.
MRL_WIDTHS = (32, 64, 128, 256, 512, 1024, 2048, 2560, 4096)
for _c, _tag in (("nq", "nq"), ("msmarco", "msmarco")):
    for _d in MRL_WIDTHS:
        _add(f"{_tag}_qwen8_mrl{_d}", _CORPUS_LABEL[_c], f"Qwen3-Embedding-8B MRL-{_d}", _d, 1000,
             kind="mrl", corpus=_c, encoder="qwen3-8b", width=_d, queries=BEIR[_c]["queries"])

# Sec 2-3 analysis: FEVER with BGE-M3; text-embedding-3-large on the four corpora (Sec 3.2).
_add("fever_bgem3", "FEVER", "BGE-M3", 1024, 1000, kind="beir", corpus="fever", encoder="bge-m3",
     queries=BEIR["fever"]["queries"])
for _c in ("nq", "quora", "msmarco", "dbpedia-entity"):
    _add(f"{_c.replace('-entity', '')}_te3large3072", _CORPUS_LABEL[_c], _MODEL_LABEL["text-embedding-3-large"],
         3072, 200 if _c == "dbpedia-entity" else 1000, kind="beir", corpus=_c, encoder="text-embedding-3-large",
         queries=BEIR[_c]["queries"])

# Further Sec 2-3 configurations: BGE-large/base on DBpedia, Llama-Embed-Nemotron-8B on NQ and Quora, ada-002 sets.
_add("dbpedia_bgel1024", "DBpedia", "BGE-large-en-v1.5", 1024, 200, kind="beir", corpus="dbpedia-entity",
     encoder="bge-large-en-v1.5", queries=BEIR["dbpedia-entity"]["queries"])
_add("dbpedia_bgeb768", "DBpedia", "BGE-base-en-v1.5", 768, 200, kind="beir", corpus="dbpedia-entity",
     encoder="bge-base-en-v1.5", queries=BEIR["dbpedia-entity"]["queries"])
for _c in ("nq", "quora"):
    _add(f"{_c}_nemotron4096", _CORPUS_LABEL[_c], "Llama-Embed-Nemotron-8B", 4096, 1000, kind="beir", corpus=_c,
         encoder="llama-embed-nemotron-8b", queries=BEIR[_c]["queries"])
_add("msmarco_ada2_1536", "MS MARCO", "OpenAI text-embedding-ada-002", 1536, 1000, kind="pyserini_ada2",
     queries=BEIR["msmarco"]["queries"])
_add("dbpedia_ada2_1536", "DBpedia", "OpenAI text-embedding-ada-002", 1536, 1000, kind="hf_dbpedia_ada2",
     queries=DBPEDIA_ADA2["test"])

# Conventional control workloads (ann-benchmarks).
_add("gist", "GIST", "-", 960, 0, kind="ann", name="gist", queries=1000)
_add("sift", "SIFT", "-", 128, 0, kind="ann", name="sift", queries=1000)
_add("glove", "GloVe", "-", 100, 0, kind="ann", name="glove", queries=1000)

# Fig 17: shuffled prefixes of MS MARCO v2.1 segments (Qwen3-Embedding-0.6B), MS MARCO v2 document dev queries.
for _n, _tag in ((10_000_000, "10m"), (30_000_000, "30m"), (50_000_000, "50m"), (100_000_000, "100m")):
    _add(f"msmarco_qwen1024_v2_{_tag}", "MS MARCO v2.1", f"Qwen3-Embedding-0.6B ({_tag.upper()})", 1024, 1000,
         kind="msmarco_v21", encoder="qwen3-0.6b", rows=_n, queries=4552)

# Fig 18: the 1M MS MARCO Qwen-1024 base, then 100M MS MARCO v2.1 segments inserted online.
_add("msmarco_qwen1024_dynamic_101m", "MS MARCO + v2.1", "Qwen3-Embedding-0.6B (1M + 100M)", 1024, 1000,
     kind="dynamic", base_key="msmarco_qwen1024", insert_key="msmarco_qwen1024_v2_100m", queries=4552)


def get(key: str) -> Dataset:
    try:
        return DATASETS[key]
    except KeyError:
        raise KeyError(f"unknown dataset key {key!r}; known: {', '.join(sorted(DATASETS))}") from None


def require(key: str) -> Dataset:
    """The dataset, after checking that prepare.py has produced its files."""
    ds = get(key)
    missing = [p for p in (ds.base, ds.query, ds.gt) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{key}: missing {', '.join(map(str, missing))}; run `python3 exp/data_prep/prepare.py {key}`")
    return ds


def rel(path) -> str:
    """A path for the provenance columns of result files: relative to exp/ (so experiment/... for runner outputs), also
    when $BBQ_WORK or exp/experiment points outside the repository; $BBQ_DATA/... for data files."""
    p = Path(path).absolute()
    bases = ((EXP, ""), (WORK, "experiment/"), (EXP / "experiment", "experiment/"), (DATA, "$BBQ_DATA/"))
    for q, resolve in ((p, False), (p.resolve(), True)):          # as given first, then with symlinks resolved
        for base, prefix in bases:
            try:
                return prefix + str(q.relative_to(base.resolve() if resolve else base.absolute()))
            except ValueError:
                pass
    return str(p)


def work(*parts: str) -> Path:
    """A directory under $BBQ_WORK for runner outputs."""
    p = WORK.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:                     # e.g. `python3 bbq_data.py msmarco_qwen1024 base`
        ds = get(sys.argv[1])
        attr = sys.argv[2]
        if attr.startswith("split."):
            print(getattr(ds.split(), attr.split(".", 1)[1]))
        else:
            v = getattr(ds, attr)
            print(v() if callable(v) else v)
    else:
        for k, d in DATASETS.items():
            print(f"{k:36s} {d.corpus:14s} {d.model:36s} d={d.dim:<5d} cal={d.calibration_rows:<5d} "
                  f"{'ready' if d.base.exists() and d.gt.exists() else 'not prepared'}")
