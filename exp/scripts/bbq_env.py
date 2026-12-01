"""Machine-specific locations used by the runners.

Every value comes from the environment (set them in exp/env.sh, then `source exp/env.sh`). The defaults below are
repository-relative, so nothing points at the authors' machine. exp/DATA.md describes the data.
"""
import os
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent


def _env(name: str, default) -> str:
    return os.environ.get(name) or str(default)


# Data: datasets, splits and indexes (exp/DATA.md). Runners resolve every input through bbq_data.py.
BBQ_DATA = _env("BBQ_DATA", ROOT / "data")
BBQ_WORK = _env("BBQ_WORK", EXP / "experiment")

# Toolchain and compared systems (exp/baselines/README.md pins each commit).
THIRD_PARTY = _env("THIRD_PARTY", ROOT / "third_party")
FAISS_ROOT = _env("FAISS_ROOT", Path(THIRD_PARTY) / "faiss")
FAISS_BUILD = _env("FAISS_BUILD", Path(FAISS_ROOT) / "build" / "faiss")
DISKVECLAB_ROOT = _env("DISKVECLAB_ROOT", Path(THIRD_PARTY) / "DiskVecLab")
PIPEANN_ROOT = _env("PIPEANN_ROOT", Path(THIRD_PARTY) / "PipeANN")
SPTAG_ROOT = _env("SPTAG_ROOT", Path(THIRD_PARTY) / "SPTAG")
RABITQ_SSD_ROOT = _env("RABITQ_SSD_ROOT", Path(THIRD_PARTY) / "RaBitQ-SSD")
RESQ_ROOT = _env("RESQ_ROOT", Path(THIRD_PARTY) / "RESQ")
DISKANN_ROOT = _env("DISKANN_ROOT", Path(THIRD_PARTY) / "DiskANN-rerank80")
QDRANT_ROOT = _env("QDRANT_ROOT", Path(THIRD_PARTY) / "qdrant")
RABITQ_LIB_ROOT = _env("RABITQ_LIB_ROOT", EXP / "experiment" / "_deps" / "RaBitQ-Library")

# Conda installation holding the environments of exp/envs/*.yml (base, hnsw, rabitq-cfr).
_conda_exe = os.environ.get("CONDA_EXE")
CONDA_ROOT = _env("CONDA_ROOT", Path(_conda_exe).parents[1] if _conda_exe else Path.home() / "miniconda3")

# Export the resolved values, so that child processes and "$VAR" references in manifests see the same locations.
for _name, _value in list(globals().items()):
    if _name.isupper() and isinstance(_value, str):
        os.environ.setdefault(_name, _value)
