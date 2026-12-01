#!/usr/bin/env python3
"""Fetch, encode and prepare dataset keys in one go (what `make data` runs).

    python3 exp/data_prep/make_data.py                       # the 16 configurations of Table 5
    python3 exp/data_prep/make_data.py msmarco_qwen1024 gist # named keys (`python3 exp/scripts/bbq_data.py` lists them)
    python3 exp/data_prep/make_data.py --all

Each step skips work that is already done, so the command can be rerun after an interruption.
OpenAI encoders need OPENAI_API_KEY; the Hugging Face encoders need a GPU (BBQ_ENCODE_DEVICE, default cuda).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import bbq_data, log

HERE = Path(__file__).resolve().parent


def run(*args: str) -> None:
    log(" ".join(args))
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    keys = list(bbq_data.DATASETS) if a.all else (a.keys or bbq_data.MAIN16)

    fetched, encoded = set(), set()
    for key in keys:
        src = bbq_data.get(key).source
        kind = src["kind"]
        if kind == "dynamic":
            for k in (src["base_key"], src["insert_key"]):
                if k not in keys:
                    keys.append(k)
            continue
        if kind == "pyserini_ada2":
            run(str(HERE / "fetch.py"), "pyserini_ada2")
            run(str(HERE / "fetch.py"), "beir", "msmarco")
            if not (bbq_data.EMB / "msmarco" / "text-embedding-ada-002" / "queries.npy").exists():
                run(str(HERE / "encode.py"), "msmarco", "text-embedding-ada-002", "--queries-only")
            continue
        if kind == "hf_dbpedia_ada2":
            run(str(HERE / "fetch.py"), "dbpedia_ada2")
            continue
        if kind == "ann":
            if src["name"] not in fetched:
                run(str(HERE / "fetch.py"), "ann", src["name"])
                fetched.add(src["name"])
            continue
        corpus = "msmarco_v21" if kind == "msmarco_v21" else src["corpus"]
        if corpus not in fetched:
            run(str(HERE / "fetch.py"), *(["msmarco_v21"] if corpus == "msmarco_v21" else ["beir", corpus]))
            fetched.add(corpus)
        if (corpus, src["encoder"]) not in encoded:
            if not (bbq_data.EMB / corpus / src["encoder"] / "manifest.json").exists():
                run(str(HERE / "encode.py"), corpus, src["encoder"])
            encoded.add((corpus, src["encoder"]))
    plain = [k for k in keys if bbq_data.get(k).source["kind"] != "dynamic"]
    run(str(HERE / "prepare.py"), *plain)
    for key in keys:
        if bbq_data.get(key).source["kind"] == "dynamic":
            run(str(bbq_data.EXP / "scripts" / "prepare_msmarco_qwen1024_101m_dynamic_inputs.py"))


if __name__ == "__main__":
    main()
