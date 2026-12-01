#!/usr/bin/env python3
"""Download the corpora the paper cites into $BBQ_DATA/raw.

    python3 exp/data_prep/fetch.py beir nq quora msmarco dbpedia-entity   # BEIR (Thakur et al., 2021), via Hugging Face
    python3 exp/data_prep/fetch.py ann gist sift glove                    # ann-benchmarks HDF5 files
    python3 exp/data_prep/fetch.py msmarco_v21                            # MS MARCO v2.1 segmented docs + v2 doc dev queries
    python3 exp/data_prep/fetch.py pyserini_ada2                          # Pyserini's ada-002 MS MARCO passage index (Sec 2-3)
    python3 exp/data_prep/fetch.py dbpedia_ada2                           # ada-002 DBpedia entities from Hugging Face (Sec 2-3)

BEIR: the evaluated queries are those of the qrels split (bbq_data.BEIR) that have query text. A corpus above 1M rows
is subsampled to every document relevant (score > 0) in that split plus random documents (seed 42) up to 1M, kept in
corpus order. Output per corpus: raw/beir/<corpus>/{corpus.jsonl, queries.jsonl, qrels.tsv}; row i of corpus.jsonl is
row i of the base vectors.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import tarfile
import urllib.request
from pathlib import Path

from common import bbq_data, log


def fetch_beir(name: str) -> None:
    from datasets import load_dataset   # pip install datasets

    cfg = bbq_data.BEIR[name]
    out = bbq_data.RAW / "beir" / name
    if (out / "corpus.jsonl").exists() and (out / "queries.jsonl").exists():
        log(f"beir/{name}: present")
        return
    out.mkdir(parents=True, exist_ok=True)
    q = load_dataset(cfg["hf"], "queries", split="queries")
    qtext = {str(r["_id"]): r["text"] for r in q}
    qr = load_dataset(cfg["hf"] + "-qrels", split=cfg["split"])
    qids = sorted({str(x) for x in qr["query-id"]} & qtext.keys())
    with open(out / "qrels.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for a, b, c in zip(qr["query-id"], qr["corpus-id"], qr["score"]):
            f.write(f"{a}\t{b}\t{c}\n")
    c = load_dataset(cfg["hf"], "corpus", split="corpus")
    cid = [str(x) for x in c["_id"]]
    limit = cfg["docs"]
    if len(cid) > limit:
        rel = {str(x) for x, s in zip(qr["corpus-id"], qr["score"]) if s > 0}
        must = [i for i, x in enumerate(cid) if x in rel]
        ms = set(must)
        rest = [i for i in range(len(cid)) if i not in ms]
        idx = sorted(must + random.Random(bbq_data.BEIR_SAMPLE_SEED).sample(rest, limit - len(must)))
        log(f"beir/{name}: {len(must)} relevant + {limit - len(must)} random of {len(cid)} documents")
    else:
        idx = list(range(len(cid)))
    cs = c.select(idx)
    with open(out / "corpus.jsonl.tmp", "w") as f:
        for i, t, x in zip(cs["_id"], cs["title"], cs["text"]):
            f.write(json.dumps({"_id": str(i), "title": t, "text": x}, ensure_ascii=False) + "\n")
    (out / "corpus.jsonl.tmp").rename(out / "corpus.jsonl")
    with open(out / "queries.jsonl", "w") as f:
        for i in qids:
            f.write(json.dumps({"_id": i, "text": qtext[i]}, ensure_ascii=False) + "\n")
    log(f"beir/{name}: {len(qids)} queries, {len(idx)} documents")
    if len(qids) != cfg["queries"] or (len(cid) > limit and len(idx) != limit):
        log(f"beir/{name}: WARNING expected {cfg['queries']} queries / {limit} documents")


def download(url: str, path: Path) -> None:
    if path.exists():
        log(f"{path.name}: present")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {url}")
    tmp = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def fetch_ann(name: str) -> None:
    download(bbq_data.ANN_BENCHMARKS[name], bbq_data.RAW / "ann-benchmarks" / f"{name}.hdf5")


def fetch_msmarco_v21() -> None:
    """Segments in corpus order (shard 00, 01, ...); row i of corpus.jsonl.gz is row i of the encoded corpus."""
    src = bbq_data.MSMARCO_V21
    out = bbq_data.RAW / "msmarco_v21"
    download(src["queries_url"], out / "docv2_dev_queries.tsv")
    tar = out / "msmarco_v2.1_doc_segmented.tar"
    done = out / "segments.jsonl.gz"
    if done.exists():
        log("msmarco_v21: segments present")
        return
    download(src["corpus_url"], tar)
    n = 0
    with tarfile.open(tar) as t, gzip.open(str(done) + ".tmp", "wt") as w:
        members = sorted((m for m in t.getmembers() if m.name.endswith(".json.gz")), key=lambda m: m.name)
        for m in members:
            with gzip.open(t.extractfile(m), "rt") as f:
                for line in f:
                    if n >= src["rows"]:
                        break
                    r = json.loads(line)
                    w.write(json.dumps({"_id": r["docid"], "title": r.get("title", ""), "text": r["segment"]},
                                       ensure_ascii=False) + "\n")
                    n += 1
            log(f"msmarco_v21: {m.name} -> {n} segments")
            if n >= src["rows"]:
                break
    Path(str(done) + ".tmp").rename(done)


def fetch_pyserini_ada2() -> None:
    """Pyserini's prebuilt FAISS flat index of the 8.8M MS MARCO passages encoded with text-embedding-ada-002."""
    out = bbq_data.RAW / "pyserini_ada2"
    tgz = out / "index.tar.gz"
    if (out / "index").exists():
        log("pyserini_ada2: present")
        return
    download(bbq_data.PYSERINI_ADA2["index_url"], tgz)
    with tarfile.open(tgz) as t:
        t.extractall(out / "extract")
    found = sorted((out / "extract").rglob("index"))
    if not found:
        raise SystemExit(f"no FAISS 'index' file inside {tgz}")
    found[0].rename(out / "index")
    log(f"pyserini_ada2: {out / 'index'}")


def fetch_dbpedia_ada2() -> None:
    """KShivendu/dbpedia-entities-openai-1M, split like ANN-Benchmarks' dbpedia-openai-1000k-angular."""
    import numpy as np
    from datasets import load_dataset
    from sklearn.model_selection import train_test_split   # pip install scikit-learn

    cfg = bbq_data.DBPEDIA_ADA2
    out = bbq_data.RAW / "dbpedia_ada2"
    if (out / "train.npy").exists():
        log("dbpedia_ada2: present")
        return
    out.mkdir(parents=True, exist_ok=True)
    data = load_dataset(cfg["hf"], split="train")
    x = np.vstack(data.to_pandas()["openai"].to_numpy()).astype(np.float32).reshape(-1, 1536)
    train, test = train_test_split(x, test_size=cfg["test"], random_state=cfg["seed"])
    np.save(out / "test.npy", test)
    np.save(out / "train.npy", train)
    log(f"dbpedia_ada2: train {train.shape}, test {test.shape}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["beir", "ann", "msmarco_v21", "pyserini_ada2", "dbpedia_ada2"])
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    if a.what == "beir":
        for n in a.names or list(bbq_data.BEIR):
            fetch_beir(n)
    elif a.what == "ann":
        for n in a.names or list(bbq_data.ANN_BENCHMARKS):
            fetch_ann(n)
    elif a.what == "msmarco_v21":
        fetch_msmarco_v21()
    elif a.what == "pyserini_ada2":
        fetch_pyserini_ada2()
    else:
        fetch_dbpedia_ada2()


if __name__ == "__main__":
    main()
