#!/usr/bin/env bash
# Fetch upstream FAISS at the commit pinned in exp/baselines/patches/faiss/BASE (no patch) and build the AVX2 CPU
# library that BBQ and the FAISS-based drivers link against.   Usage: make faiss   (or: exp/tools/build_faiss.sh)
#   FAISS_ROOT   checkout location (default third_party/faiss); an existing checkout must be at the pinned commit
#   BLAS_LIB     directory holding libopenblas, when it is not a system package (e.g. a conda env's lib/)
#   JOBS         parallel build jobs (default: all cores)
# Needs git, cmake >= 3.24, a C++17 compiler, OpenMP and OpenBLAS (Ubuntu: apt install libopenblas-dev).
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../env.sh
source "${EXP}/env.sh"
commit=$(sed -n 's/^commit: *//p' "${EXP}/baselines/patches/faiss/BASE")
repo=$(sed -n 's/^repo: *//p' "${EXP}/baselines/patches/faiss/BASE")

if [[ ! -d "${FAISS_ROOT}/.git" ]]; then
  git init -q "${FAISS_ROOT}"
  git -C "${FAISS_ROOT}" fetch -q --depth 1 "${repo}" "${commit}"
  git -C "${FAISS_ROOT}" checkout -q FETCH_HEAD
fi
head=$(git -C "${FAISS_ROOT}" rev-parse HEAD)
[[ "${head}" == "${commit}" ]] || { echo "error: ${FAISS_ROOT} is at ${head}, expected ${commit}" >&2; exit 1; }

cmake_args=(-DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF -DFAISS_OPT_LEVEL=avx2
            -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS)
[[ -n "${BLAS_LIB}" ]] && cmake_args+=(-DCMAKE_PREFIX_PATH="$(dirname "${BLAS_LIB}")")
cmake -S "${FAISS_ROOT}" -B "${FAISS_ROOT}/build" "${cmake_args[@]}"
cmake --build "${FAISS_ROOT}/build" -j "${JOBS:-$(nproc)}" --target faiss_avx2
ls "${FAISS_BUILD}"/libfaiss_avx2.* >/dev/null
echo "FAISS ${commit} built in ${FAISS_BUILD}"
