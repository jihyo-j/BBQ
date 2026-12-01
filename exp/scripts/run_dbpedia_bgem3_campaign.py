#!/usr/bin/env python3
"""DBpedia BGE-M3 arm of the main matrix: same methods/arguments as the MS MARCO BGE-M3 campaign.

Uses the registry dataset dbpedia_bgem3_1024 (BAAI/bge-m3 embeddings of the 1M BEIR DBpedia-entity corpus;
exp/data_prep/prepare.py).  Everything except the dataset is inherited from ``run_msmarco_bgem3_campaign.py``
(M=24, efC=200, 20-point ef grid, 3 rounds, d/8-byte codes, T=1 and T=24, same phase order and cleanup).  The corpus
has 400 queries; the registry's seed-11 split is 200 calibration / 200 test.
"""

from __future__ import annotations

import argparse

import run_msmarco_bgem3_campaign as base

KEY = "dbpedia_bgem3_1024"


def configure() -> None:
    """Point the inherited campaign at DBpedia BGE-M3 (module globals are read at call time)."""
    base.KEY = KEY
    base.RESULT_ROOT = base.EXP / "dbpedia_bgem3_campaign"
    base.MANIFEST = base.RESULT_ROOT / "dataset_manifest.json"
    base.STATUS = base.RESULT_ROOT / "campaign_status.json"
    base.LOG_ROOT = base.RESULT_ROOT / "logs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pilot-rounds", type=int, default=1)
    parser.add_argument("--cpu", type=int, default=39)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    configure()
    campaign = base.Campaign(args)
    campaign.state.setdefault("format", "dbpedia-bgem3-campaign-v1")
    if args.prepare_only:
        campaign.spec = base.prepare()
        return 0
    try:
        campaign.execute()
    except BaseException as error:
        campaign.save(stage="failed", error=f"{type(error).__name__}: {error}")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
