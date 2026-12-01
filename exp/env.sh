# Locations used by the BBQ build and the experiment runners.   Usage:  source exp/env.sh
# Every variable keeps a value you exported before sourcing; the defaults are relative to this repository.
# The Python runners read the same variables through exp/scripts/bbq_env.py.

BBQ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export BBQ_ROOT

# --- toolchain ----------------------------------------------------------------------------
# Upstream FAISS 46def469 built with AVX2 (`make faiss` puts it in third_party/faiss).
export THIRD_PARTY="${THIRD_PARTY:-${BBQ_ROOT}/third_party}"
export FAISS_ROOT="${FAISS_ROOT:-${THIRD_PARTY}/faiss}"
export FAISS_BUILD="${FAISS_BUILD:-${FAISS_ROOT}/build/faiss}"        # holds libfaiss_avx2.{a,so}
export BLAS_LIB="${BLAS_LIB:-}"                                      # directory of libopenblas, if not on the default path
export CONDA_LIB="${BLAS_LIB}"                                       # alias of BLAS_LIB read by some runners

# --- compared systems (exp/baselines/README.md: pinned commit + patch for each) -------------
export DISKVECLAB_ROOT="${DISKVECLAB_ROOT:-${THIRD_PARTY}/DiskVecLab}"
export PIPEANN_ROOT="${PIPEANN_ROOT:-${THIRD_PARTY}/PipeANN}"
export SPTAG_ROOT="${SPTAG_ROOT:-${THIRD_PARTY}/SPTAG}"
export RABITQ_SSD_ROOT="${RABITQ_SSD_ROOT:-${THIRD_PARTY}/RaBitQ-SSD}"
export RESQ_ROOT="${RESQ_ROOT:-${THIRD_PARTY}/RESQ}"
export QDRANT_ROOT="${QDRANT_ROOT:-${THIRD_PARTY}/qdrant}"
export DISKANN_ROOT="${DISKANN_ROOT:-${THIRD_PARTY}/DiskANN-rerank80}"   # microsoft/DiskANN 78256bb + patches/diskann, built in build-rerank80/
export RABITQ_LIB_ROOT="${RABITQ_LIB_ROOT:-${BBQ_ROOT}/exp/experiment/_deps/RaBitQ-Library}"   # made by `make workspace`

# --- data (exp/DATA.md): datasets, splits and indexes under one root (put it on the NVMe SSD under test) --------------
export BBQ_DATA="${BBQ_DATA:-${BBQ_ROOT}/data}"                       # written by `make data`; read through exp/scripts/bbq_data.py
export BBQ_WORK="${BBQ_WORK:-${BBQ_ROOT}/exp/experiment}"             # runner outputs

# --- Python environments (exp/envs/*.yml) ---------------------------------------------------
#   base        python 3.12: plotting, data preparation
#   hnsw        python 3.11: FAISS-side runners
#   rabitq-cfr  python 3.11: RaBitQ-Library v0.5.1 binding
if [[ -z "${CONDA_ROOT:-}" ]]; then
  if [[ -n "${CONDA_EXE:-}" ]]; then CONDA_ROOT="$(dirname "$(dirname "${CONDA_EXE}")")"
  else CONDA_ROOT="$(conda info --base 2>/dev/null || echo "${HOME}/miniconda3")"; fi
fi
export CONDA_ROOT
