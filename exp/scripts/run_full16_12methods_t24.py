#!/usr/bin/env python3
"""Restartable 24-search-thread campaign for the main dataset arms.

The campaign uses the registry datasets with OpenAI text-embedding-3-small 1536-D, BGE-M3 (NQ, Quora),
Qwen-1024 and E5-Mistral-4096 across MS MARCO, DBpedia, Quora, and NQ; the MS MARCO and DBpedia BGE-M3 arms are
measured by run_msmarco_bgem3_campaign.py / run_dbpedia_bgem3_campaign.py.  Faiss PQ/OPQ, DiskANN-PQ, and SPANN-PQ
use exactly d/8 bytes per vector.  The RaBitQ C16 indexes are removed after their durable result CSVs exist; the
shared ADC-BQ graph ($BBQ_DATA/<key>/index) and the aligned FP32 copy ($BBQ_DATA/<key>) stay for the other figures.

SPANN and Elasticsearch BBQ are intentionally excluded from this
comparison; PipeANN is included.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from bbq_env import CONDA_ROOT
import bbq_data
from run_openai_beir_11methods_t1 import dataset_spec


REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiment"
RESULT_ROOT = EXP / "full16_12methods_t24"
MANIFEST = RESULT_ROOT / "dataset_manifest.json"
STATUS = RESULT_ROOT / "campaign_status.json"
LOG_ROOT = RESULT_ROOT / "logs"

HNSW_PYTHON = Path(f"{CONDA_ROOT}/envs/rabitq-cfr/bin/python")
RABITQ_PYTHON = HNSW_PYTHON
SYSTEM_PYTHON = Path("/usr/bin/python3")

SEARCH_THREADS = 24
BUILD_THREADS = 24
EFS = (
    64, 72, 80, 88, 96, 104, 112, 120, 128, 144,
    160, 176, 192, 208, 224, 240, 256, 320, 512, 1024,
)
DATASET_KEYS = (
    "msmarco_te3small1536",
    "msmarco_qwen1024",
    "msmarco_e5mistral4096",
    "dbpedia_te3small1536",
    "dbpedia_qwen1024",
    "dbpedia_e5mistral4096",
    "quora_te3small1536",
    "quora_bge_m3_vanilla",
    "quora_qwen1024",
    "quora_e5mistral4096",
    "nq_te3small1536",
    "nq_bge_m3_vanilla",
    "nq_qwen06_1024",
    "nq_e5mistral4096",
)
D8_T1_BACKFILL_KEYS = (
    "msmarco_te3small1536",
    "dbpedia_te3small1536",
    "msmarco_e5mistral4096",
    "dbpedia_e5mistral4096",
    "quora_e5mistral4096",
    "nq_e5mistral4096",
)
CALIBRATION_ROWS = {key: bbq_data.get(key).calibration_rows for key in DATASET_KEYS}
METHODS = (
    "calibrated_adcbq",
    "turboquant",
    "rabitq_1bit_adaptive",
    "rabitq_7bit",
    "faiss_pq_d_over_8",
    "faiss_opq_d_over_8",
    "diskann_pq_d_over_8",
    "diskann_rabitq_1bit",
    "pipeann_rabitq_1bit",
    "rabitq_ssd_9bit",
)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_manifest() -> list[dict[str, object]]:
    specs = [dataset_spec(key) for key in DATASET_KEYS]
    atomic_json(
        MANIFEST,
        {
            "format": "full16-12methods-t24-v1",
            "created_at": now(),
            "search_threads": SEARCH_THREADS,
            "datasets": specs,
        },
    )
    return specs


class Campaign:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        RESULT_ROOT.mkdir(parents=True, exist_ok=True)
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        self.specs = make_manifest()
        if STATUS.is_file():
            self.state = json.loads(STATUS.read_text(encoding="utf-8"))
            if tuple(self.state.get("datasets", ())) != DATASET_KEYS:
                raise RuntimeError("T24 campaign dataset selection changed")
        else:
            self.state = {
                "format": "full16-12methods-t24-v1",
                "stage": "queued",
                "datasets": list(DATASET_KEYS),
                "methods": list(METHODS),
                "search_threads": SEARCH_THREADS,
                "completed": [],
            }
            self.save()

    def save(self, **updates: object) -> None:
        self.state.update(updates)
        self.state["updated_at"] = now()
        atomic_json(STATUS, self.state)

    def complete(self, phase: str) -> bool:
        return phase in self.state.get("completed", [])

    def mark(self, phase: str) -> None:
        completed = self.state.setdefault("completed", [])
        if phase not in completed:
            completed.append(phase)
        self.save(stage="checkpoint", last_completed=phase)

    def environment(
        self, datasets: tuple[str, ...] = DATASET_KEYS
    ) -> dict[str, str]:
        return {
            **os.environ,
            "DISKVECLAB_DATASETS": ",".join(datasets),
            "DISKVECLAB_RESULT_ROOT": str(RESULT_ROOT / "native_matrix"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

    def run(
        self,
        phase: str,
        command: list[str],
        env: dict[str, str] | None = None,
    ) -> None:
        if self.complete(phase):
            print(f"SKIP completed phase={phase}", flush=True)
            return
        log_path = LOG_ROOT / f"{phase}.log"
        self.save(stage="running", current_phase=phase, command=command)
        print(f"[{now()}] START {phase}: {shlex.join(command)}", flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[{now()}] RUN {shlex.join(command)}\n")
            log.flush()
            completed = subprocess.run(
                command,
                cwd=REPO,
                env=env or self.environment(),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            log.write(f"[{now()}] returncode={completed.returncode}\n")
        if completed.returncode:
            self.save(
                stage="failed",
                current_phase=phase,
                returncode=completed.returncode,
                log=str(log_path),
            )
            raise RuntimeError(f"phase failed: {phase}; see {log_path}")
        self.mark(phase)
        print(f"[{now()}] DONE {phase}", flush=True)

    def remove_owned_file(self, path: Path) -> None:
        resolved = path.resolve()
        root = Path(bbq_data.DATA).resolve()
        if root not in resolved.parents:
            raise RuntimeError(f"refusing cleanup outside {root}: {resolved}")
        if path.is_file():
            size = path.stat().st_size
            path.unlink()
            print(f"REMOVED completed T24 artifact bytes={size}: {path}", flush=True)

    def four_methods(self) -> None:
        phase = "adcbq_turboquant_rabitq1_rabitq7_t24"
        if self.complete(phase):
            return
        self.save(stage="running", current_phase=phase)
        os.environ.update(self.environment())
        import run_four_methods_series_t1 as four

        for spec in self.specs:
            four.run_one(
                dict(spec),
                result_base=RESULT_ROOT / "four_methods",
                external_base=bbq_data.DATA,
                efs=EFS,
                rounds=self.args.rounds,
                pilot_rounds=self.args.pilot_rounds,
                build_threads=BUILD_THREADS,
                cpu=self.args.cpu,
                cleanup_indexes=False,
                search_threads=SEARCH_THREADS,
            )
            # PQ/OPQ reuse the FP-built graph, but not these two RaBitQ indexes.
            for field in ("b1_index", "b7_index"):
                self.remove_owned_file(Path(str(spec[field])))
        self.mark(phase)

    def faiss_pq_opq(self) -> None:
        self.run(
            "faiss_pq_opq_calibrated_t24",
            [
                str(HNSW_PYTHON), "-u",
                str(EXP / "run_openai_pq_opq_calibrated_selected_r_t1.py"),
                "--rounds", str(self.args.rounds),
                "--pilot-rounds", str(self.args.pilot_rounds),
                "--build-threads", str(BUILD_THREADS),
                "--search-threads", str(SEARCH_THREADS),
                "--cpu", str(self.args.cpu),
                "--result-root", str(RESULT_ROOT / "faiss_pq_opq_calibrated"),
            ],
        )

    def faiss_pq_opq_non1024_t1_backfill(self) -> None:
        """Replace main-set fixed-M128 T1 results without overwriting them."""
        self.run(
            "faiss_pq_opq_d8_main_non1024_t1_backfill",
            [
                str(HNSW_PYTHON), "-u",
                str(EXP / "run_openai_pq_opq_calibrated_selected_r_t1.py"),
                "--rounds", str(self.args.rounds),
                "--pilot-rounds", str(self.args.pilot_rounds),
                "--build-threads", str(BUILD_THREADS),
                "--search-threads", "1",
                "--cpu", str(self.args.cpu),
                "--result-root", str(
                    EXP / "faiss_pq_opq_d8_main_non1024_t1"
                ),
            ],
            self.environment(D8_T1_BACKFILL_KEYS),
        )

    def native_methods(self) -> None:
        self.run(
            "diskann_pq_rabitq_d_over_8_t24",
            [
                str(SYSTEM_PYTHON), "-u",
                str(EXP / "run_diskveclab_full_matrix_diskann.py"),
                "--datasets", *DATASET_KEYS,
                "--rounds", str(self.args.rounds),
                "--build-threads", str(BUILD_THREADS),
                "--search-threads", str(SEARCH_THREADS),
                "--pq-code-budget", "one-bit",
            ],
        )
        command = [
            str(RABITQ_PYTHON), "-u",
            str(EXP / "run_nq_quora_spann_pipeann.py"),
            "--method", "pipeann",
            "--rounds", str(self.args.rounds),
            "--search-threads", str(SEARCH_THREADS),
            "--heldout-matrix",
            "--pq-code-budget", "one-bit",
            "--result-root", str(RESULT_ROOT / "spann_pipeann"),
        ]
        for key in DATASET_KEYS:
            command.extend(("--dataset", key))
        self.run("pipeann_rabitq_1bit_t24", command)

        self.run(
            "rabitq_ssd_9bit_t24",
            [
                str(HNSW_PYTHON), "-u",
                str(EXP / "run_diskveclab_full_matrix_mrq_rabitq_ssd.py"),
                "--datasets", *DATASET_KEYS,
                "--methods", "rabitq",
                "--rounds", str(self.args.rounds),
                "--build-threads", "20",
                "--search-threads", str(SEARCH_THREADS),
            ],
        )

    @staticmethod
    def require_rows(
        path: Path,
        count: int,
        *,
        thread_field: str = "search_threads",
    ) -> list[dict[str, str]]:
        rows = read_csv(path)
        if len(rows) != count:
            raise RuntimeError(f"unexpected row count {len(rows)} != {count}: {path}")
        if any(int(float(row.get(thread_field, -1))) != SEARCH_THREADS for row in rows):
            raise RuntimeError(f"not a T24 result: {path}")
        return rows

    def validate(self) -> Path:
        artifacts: list[dict[str, object]] = []
        for key in DATASET_KEYS:
            path = RESULT_ROOT / "four_methods" / key / "summary_t24.csv"
            rows = self.require_rows(path, 4 * len(EFS))
            if len({row["method_key"] for row in rows}) != 4:
                raise RuntimeError(f"missing four-method family: {path}")
            artifacts.append({"dataset": key, "method_group": "four_methods", "rows": len(rows), "path": path})

        path = RESULT_ROOT / "faiss_pq_opq_calibrated/selected_r_heldout_t24.csv"
        rows = self.require_rows(path, len(DATASET_KEYS) * 2 * len(EFS))
        for row in rows:
            key = row["dataset"]
            spec = next(item for item in self.specs if item["key"] == key)
            if (
                int(row.get("code_bytes_per_vector", -1)) != int(spec["dim"]) // 8
                or float(row.get("routing_bits_per_dimension", -1)) != 1.0
            ):
                raise RuntimeError(f"Faiss result is not exact 1-bit/dim: {row}")
        artifacts.append({"dataset": "all16", "method_group": "faiss_pq_opq", "rows": len(rows), "path": path})

        for key in DATASET_KEYS:
            for method in ("diskann_classic", "diskann_rabitq_1bit_adaptive_fp"):
                path = RESULT_ROOT / "native_matrix/diskann" / key / method / "search_t24.csv"
                rows = self.require_rows(path, 20)
                artifacts.append({"dataset": key, "method_group": method, "rows": len(rows), "path": path})
            path = RESULT_ROOT / "spann_pipeann" / key / "pipeann" / "search_t24.csv"
            rows = self.require_rows(path, 20, thread_field="threads")
            artifacts.append({"dataset": key, "method_group": "pipeann", "rows": len(rows), "path": path})

        path = RESULT_ROOT / "native_matrix/mrq_rabitq_ssd/summary_t24.csv"
        rows = self.require_rows(path, len(DATASET_KEYS) * 20)
        artifacts.append({"dataset": "all16", "method_group": "rabitq_ssd_9bit", "rows": len(rows), "path": path})

        output = RESULT_ROOT / "artifact_index.csv"
        fields = ("dataset", "method_group", "rows", "path")
        temporary = output.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(artifacts)
        os.replace(temporary, output)
        return output

    def execute(self) -> None:
        self.four_methods()
        self.faiss_pq_opq_non1024_t1_backfill()
        self.faiss_pq_opq()
        self.native_methods()
        artifact_index = self.validate()
        self.save(
            stage="complete",
            artifact_index=str(artifact_index),
            datasets=list(DATASET_KEYS),
            methods=list(METHODS),
            search_threads=SEARCH_THREADS,
        )
        print(f"COMPLETE full16 T24 campaign: {STATUS}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pilot-rounds", type=int, default=1)
    parser.add_argument("--cpu", type=int, default=39)
    args = parser.parse_args()
    if min(args.rounds, args.pilot_rounds, args.cpu) < 1:
        parser.error("numeric arguments must be positive")
    Campaign(args).execute()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
