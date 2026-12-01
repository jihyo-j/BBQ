#!/usr/bin/env python3
"""MS MARCO BGE-M3 arm of the main matrix (Figs 9/21 at T=1, Fig 22 at T=24).

Uses the registry dataset msmarco_bgem3_1024 (BAAI/bge-m3 embeddings of the MS MARCO 1M corpus with its 6,980 dev
queries; exp/data_prep/prepare.py) -- the same vectors as the Sec 2-3 analysis.

Every method runs through the same sub-runners and arguments as the full16
campaigns (``run_full16_12methods_t24.py``, ``run_fp_hnsw_ram_main16_t1_t24.py``):
M=24, efConstruction=200, the 20-point efSearch grid, 3 rounds, the registry's seed-11 split
(1,000 calibration queries), d/8-byte codes, search pinned from CPU 39.
T=1 and T=24 share one set of indexes; the RaBitQ indexes are removed once both thread
settings are measured.  Restartable: completed phases are recorded in STATUS.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bbq_env import CONDA_ROOT
import bbq_data
from run_openai_beir_11methods_t1 import dataset_spec

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiment"
KEY = "msmarco_bgem3_1024"

RESULT_ROOT = EXP / "msmarco_bgem3_campaign"
MANIFEST = RESULT_ROOT / "dataset_manifest.json"
STATUS = RESULT_ROOT / "campaign_status.json"
LOG_ROOT = RESULT_ROOT / "logs"

RABITQ_PYTHON = Path(f"{CONDA_ROOT}/envs/rabitq-cfr/bin/python")
SYSTEM_PYTHON = Path("/usr/bin/python3")

THREADS = (1, 24)
BUILD_THREADS = 24
EFS = (
    64, 72, 80, 88, 96, 104, 112, 120, 128, 144,
    160, 176, 192, 208, 224, 240, 256, 320, 512, 1024,
)
MIN_FREE_GIB = 12.0


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**3


# --------------------------------------------------------------------- inputs
def prepare() -> dict[str, object]:
    """The registry dataset KEY (and its aligned FP32 copy), recorded in MANIFEST for the table builders."""
    spec = dataset_spec(KEY)
    atomic_json(MANIFEST, {
        "format": "registry-datasets-v1",
        "created_at": now(),
        "datasets": [spec],
    })
    return spec


# ------------------------------------------------------------------- campaign
class Campaign:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        for path in (RESULT_ROOT, LOG_ROOT):
            path.mkdir(parents=True, exist_ok=True)
        self.state = (json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.is_file()
                      else {"format": "msmarco-bgem3-campaign-v1", "dataset": KEY, "completed": []})
        self.spec: dict[str, object] = {}

    def save(self, **updates: object) -> None:
        self.state.update(updates, updated_at=now())
        atomic_json(STATUS, self.state)

    def done(self, phase: str) -> bool:
        return phase in self.state.get("completed", [])

    def mark(self, phase: str) -> None:
        self.state.setdefault("completed", []).append(phase)
        self.save(stage="checkpoint", last_completed=phase)
        log(f"DONE {phase}")

    def check_space(self, phase: str) -> None:
        free = free_gib(bbq_data.DATA)
        if free < MIN_FREE_GIB:
            self.save(stage="blocked", current_phase=phase, free_gib=round(free, 1))
            raise RuntimeError(f"only {free:.1f} GiB free on the NVMe before {phase}")

    def env(self) -> dict[str, str]:
        return {
            **os.environ,
            "DISKVECLAB_DATASETS": KEY,
            "DISKVECLAB_RESULT_ROOT": str(RESULT_ROOT / "native_matrix"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

    def run(self, phase: str, command: list[str], env: dict[str, str] | None = None) -> None:
        if self.done(phase):
            log(f"SKIP {phase}")
            return
        self.check_space(phase)
        self.save(stage="running", current_phase=phase, command=command)
        log(f"START {phase}: {shlex.join(command)}")
        with (LOG_ROOT / f"{phase}.log").open("a", encoding="utf-8") as handle:
            handle.write(f"\n[{now()}] RUN {shlex.join(command)}\n")
            handle.flush()
            rc = subprocess.run(command, cwd=REPO, env=env or self.env(),
                                stdout=handle, stderr=subprocess.STDOUT, text=True).returncode
        if rc:
            self.save(stage="failed", current_phase=phase, returncode=rc)
            raise RuntimeError(f"{phase} failed rc={rc}; see {LOG_ROOT / (phase + '.log')}")
        self.mark(phase)

    def remove(self, field: str) -> None:
        path = Path(str(self.spec[field]))
        root = Path(bbq_data.DATA).resolve()
        if root not in path.resolve().parents:
            raise RuntimeError(f"refusing to remove outside {root}: {path}")
        if path.is_file():
            size = path.stat().st_size
            path.unlink()
            log(f"REMOVED {field} ({size / 1024**3:.2f} GiB): {path}")

    # -- phases ------------------------------------------------------------
    def four_methods(self, threads: int) -> None:
        phase = f"adcbq_turboquant_rabitq1_rabitq7_t{threads}"
        if self.done(phase):
            return
        self.check_space(phase)
        self.save(stage="running", current_phase=phase)
        os.environ.update(self.env())
        sys.path.insert(0, str(EXP))
        import run_four_methods_series_t1 as four

        four.run_one(
            dict(self.spec),
            result_base=RESULT_ROOT / "four_methods",
            external_base=bbq_data.DATA,
            efs=EFS,
            rounds=self.args.rounds,
            pilot_rounds=self.args.pilot_rounds,
            build_threads=BUILD_THREADS,
            cpu=self.args.cpu,
            cleanup_indexes=False,
            search_threads=threads,
        )
        self.mark(phase)

    def fp_hnsw(self) -> None:
        """In-RAM FP32 HNSW on the same FP-built topology (the shared ADC-BQ graph of KEY)."""
        phase = "fp_hnsw_ram_t1_t24"
        if self.done(phase):
            return
        env = {
            **os.environ,
            "FP_HNSW_DATASETS": KEY,
            "FP_HNSW_RESULT_ROOT": str(RESULT_ROOT / "fp_hnsw_ram"),
        }
        self.run(phase, [str(RABITQ_PYTHON), "-u", str(EXP / "run_fp_hnsw_ram_main16_t1_t24.py"),
                         "--rounds", str(self.args.rounds), "--start-cpu", str(self.args.cpu)], env)

    def faiss_pq_opq(self, threads: int) -> None:
        self.run(f"faiss_pq_opq_calibrated_t{threads}", [
            str(RABITQ_PYTHON), "-u", str(EXP / "run_openai_pq_opq_calibrated_selected_r_t1.py"),
            "--rounds", str(self.args.rounds), "--pilot-rounds", str(self.args.pilot_rounds),
            "--build-threads", str(BUILD_THREADS), "--search-threads", str(threads),
            "--cpu", str(self.args.cpu),
            "--result-root", str(RESULT_ROOT / "faiss_pq_opq_calibrated"),
        ])

    def diskann(self, threads: int) -> None:
        self.run(f"diskann_pq_rabitq_d_over_8_t{threads}", [
            str(SYSTEM_PYTHON), "-u", str(EXP / "run_diskveclab_full_matrix_diskann.py"),
            "--datasets", KEY, "--rounds", str(self.args.rounds),
            "--build-threads", str(BUILD_THREADS), "--search-threads", str(threads),
            "--pq-code-budget", "one-bit",
        ])

    def pipeann(self, threads: int) -> None:
        self.run(f"pipeann_rabitq_1bit_t{threads}", [
            str(RABITQ_PYTHON), "-u", str(EXP / "run_nq_quora_spann_pipeann.py"),
            "--method", "pipeann", "--rounds", str(self.args.rounds),
            "--search-threads", str(threads), "--heldout-matrix", "--pq-code-budget", "one-bit",
            "--result-root", str(RESULT_ROOT / "spann_pipeann"),
            "--dataset", KEY,
        ])

    def rabitq_ssd(self, threads: int) -> None:
        self.run(f"rabitq_ssd_9bit_t{threads}", [
            str(RABITQ_PYTHON), "-u", str(EXP / "run_diskveclab_full_matrix_mrq_rabitq_ssd.py"),
            "--datasets", KEY, "--methods", "rabitq", "--rounds", str(self.args.rounds),
            "--build-threads", "20", "--search-threads", str(threads),
        ])

    def execute(self) -> None:
        self.spec = prepare()

        for threads in THREADS:                     # BBQ, TurboQuant, RaBitQ 1-bit + adaptive, RaBitQ 7-bit
            self.four_methods(threads)
        if not self.done("cleanup_rabitq_indexes"):
            self.remove("b1_index")
            self.remove("b7_index")
            self.mark("cleanup_rabitq_indexes")
        self.fp_hnsw()                              # FP32 HNSW (RAM), same graph
        for threads in THREADS:                     # Faiss PQ / OPQ, d/8 bytes, on the same graph
            self.faiss_pq_opq(threads)
        for threads in THREADS:
            self.diskann(threads)                   # DiskANN-PQ d/8, DiskANN-RaBitQ 1-bit
        for threads in THREADS:
            self.pipeann(threads)                   # PipeANN-RaBitQ 1-bit
        for threads in THREADS:
            self.rabitq_ssd(threads)                # RaBitQ-SSD 9-bit
        self.save(stage="complete", current_phase=None)
        log(f"COMPLETE {KEY}: {RESULT_ROOT}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pilot-rounds", type=int, default=1)
    parser.add_argument("--cpu", type=int, default=39)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    campaign = Campaign(args)
    if args.prepare_only:
        campaign.spec = prepare()
        return 0
    try:
        campaign.execute()
    except BaseException as error:
        campaign.save(stage="failed", error=f"{type(error).__name__}: {error}")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
