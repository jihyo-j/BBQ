#!/usr/bin/env python3
"""Encode a fetched corpus with one of the cited encoders (recipes in bbq_data.ENCODERS).

    python3 exp/data_prep/encode.py nq qwen3-0.6b              # BEIR corpus x encoder
    python3 exp/data_prep/encode.py msmarco_v21 qwen3-0.6b     # the 100M MS MARCO v2.1 segments
    OPENAI_API_KEY=... python3 exp/data_prep/encode.py quora text-embedding-3-small

Documents are encoded as (title + " " + text).strip(); queries get the encoder's query instruction, documents none.
Output: $BBQ_DATA/emb/<corpus>/<encoder>/{docs/NNNNNNNN.npy shards, queries.npy, manifest.json}, float32 and
L2-normalised. Shards are resumable: rerunning skips finished shards.

Hugging Face encoders need torch + transformers and a GPU (exp/envs/encode.yml); --device cpu works but is slow.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from common import bbq_data, log

SHARD = 1_000_000 // 8          # rows per shard file


def read_jsonl(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def doc_text(r: dict) -> str:
    return ((r.get("title") or "") + " " + (r.get("text") or "")).strip() or "."


def corpus_files(corpus: str) -> tuple[Path, list[str]]:
    if corpus == "msmarco_v21":
        raw = bbq_data.RAW / "msmarco_v21"
        qs = [line.rstrip("\n").split("\t", 1)[1] for line in open(raw / "docv2_dev_queries.tsv")]
        return raw / "segments.jsonl.gz", qs
    raw = bbq_data.RAW / "beir" / corpus
    return raw / "corpus.jsonl", [r["text"] for r in read_jsonl(raw / "queries.jsonl")]


# ------------------------------------------------------------------------------- Hugging Face encoders
class HFEncoder:
    def __init__(self, recipe: dict, device: str, batch: int):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.r, self.batch = torch, recipe, batch
        kw = {} if recipe["revision"] is None else {"revision": recipe["revision"]}
        if recipe.get("trust_remote_code"):
            kw["trust_remote_code"] = True
        self.tok = AutoTokenizer.from_pretrained(recipe["hf"], padding_side=recipe["padding_side"], **kw)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(recipe["hf"], torch_dtype=dtype, **kw).to(device).eval()
        self.device = device

    def __call__(self, texts: list[str]) -> np.ndarray:
        torch, r = self.torch, self.r
        order = np.argsort([-len(t) for t in texts])          # length-sorted batches, restored afterwards
        out = np.empty((len(texts), r["dim"]), np.float32)
        for s in range(0, len(texts), self.batch):
            idx = order[s:s + self.batch]
            batch = [texts[i] for i in idx]
            if r["append_eos"]:
                enc = self.tok(batch, max_length=r["max_len"] - 1, truncation=True, padding=False)
                enc["input_ids"] = [ids + [self.tok.eos_token_id] for ids in enc["input_ids"]]
                enc["attention_mask"] = [m + [1] for m in enc["attention_mask"]]
                enc = self.tok.pad(enc, return_tensors="pt")
            else:
                enc = self.tok(batch, max_length=r["max_len"], truncation=True, padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
            if r["pooling"] == "cls":
                v = h[:, 0]
            elif r["pooling"] == "mean":
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            else:                                              # last token (left padding puts it at -1)
                mask = enc["attention_mask"]
                if r["padding_side"] == "left":
                    v = h[:, -1]
                else:
                    v = h[torch.arange(h.shape[0], device=h.device), mask.sum(1) - 1]
            v = torch.nn.functional.normalize(v.float(), dim=-1)
            out[idx] = v.cpu().numpy()
        return out


# ------------------------------------------------------------------------------------ OpenAI encoders
class OpenAIEncoder:
    def __init__(self, model: str, recipe: dict, workers: int = 24, batch: int = 512):
        import tiktoken
        from openai import OpenAI

        self.client, self.model, self.r = OpenAI(max_retries=0), model, recipe
        self.enc, self.workers, self.batch = tiktoken.get_encoding("cl100k_base"), workers, batch

    def _clip(self, t: str) -> str:
        ids = self.enc.encode(t or ".", disallowed_special=())
        return self.enc.decode(ids[: self.r["max_tokens"]]) if len(ids) > self.r["max_tokens"] else (t or ".")

    def _call(self, texts: list[str]) -> np.ndarray:
        for a in range(10):
            try:
                resp = self.client.embeddings.create(model=self.model, input=texts)
                return np.asarray([d.embedding for d in sorted(resp.data, key=lambda d: d.index)], np.float32)
            except Exception as e:   # rate limits and transient errors
                log(f"retry {a}: {type(e).__name__} {str(e)[:100]}")
                time.sleep(min(60, 2 ** a))
        raise RuntimeError("embedding failed")

    def __call__(self, texts: list[str]) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        texts = [self._clip(t) for t in texts]
        with ThreadPoolExecutor(self.workers) as ex:
            parts = list(ex.map(lambda i: self._call(texts[i:i + self.batch]), range(0, len(texts), self.batch)))
        x = np.concatenate(parts)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", choices=list(bbq_data.BEIR) + ["msmarco_v21"])
    ap.add_argument("encoder", choices=list(bbq_data.ENCODERS))
    ap.add_argument("--device", default=os.environ.get("BBQ_ENCODE_DEVICE", "cuda"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--queries-only", action="store_true",
                    help="encode only the queries (msmarco x text-embedding-ada-002: the documents come from Pyserini)")
    a = ap.parse_args()

    recipe = bbq_data.ENCODERS[a.encoder]
    out = bbq_data.EMB / a.corpus / a.encoder
    (out / "docs").mkdir(parents=True, exist_ok=True)
    enc = OpenAIEncoder(a.encoder, recipe) if recipe.get("openai") else HFEncoder(recipe, a.device, a.batch)
    corpus_path, queries = corpus_files(a.corpus)
    prefix = recipe.get("query_prefix", "")

    if not (out / "queries.npy").exists():
        np.save(out / "queries.tmp.npy", enc([prefix + q for q in queries]))
        os.replace(out / "queries.tmp.npy", out / "queries.npy")
    log(f"{a.corpus}/{a.encoder}: {len(queries)} queries")
    if a.queries_only:
        return

    t0, n, shard, buf = time.time(), 0, 0, []

    def flush() -> None:
        nonlocal shard, buf
        p = out / "docs" / f"{shard:08d}.npy"
        if buf and not p.exists():
            np.save(out / "docs" / "tmp.npy", enc(buf))
            os.replace(out / "docs" / "tmp.npy", p)
        shard, buf = shard + 1, []

    for r in read_jsonl(corpus_path):
        if (out / "docs" / f"{shard:08d}.npy").exists():     # resume: skip finished shards without encoding
            buf.append("")
        else:
            buf.append(doc_text(r))
        n += 1
        if len(buf) == SHARD:
            flush()
            log(f"{a.corpus}/{a.encoder}: {n} documents ({(time.time() - t0) / 60:.1f} min)")
    if buf:
        flush()
    manifest = dict(corpus=a.corpus, encoder=a.encoder, recipe=recipe, documents=n, queries=len(queries),
                    shard_rows=SHARD, document_text="(title + ' ' + text).strip()")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"{a.corpus}/{a.encoder}: done, {n} documents -> {out}")


if __name__ == "__main__":
    main()
