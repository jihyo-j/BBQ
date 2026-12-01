#!/usr/bin/env bash
# Recreate the layout the runners expect: they resolve REPO = exp/ and address everything as
# REPO/"experiment/<name>" (scripts, C++ sources, binaries, result dirs). This builds exp/experiment/
# from symlinks and compiles the BBQ binaries under the names the runners call. Run it via `make workspace`.
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; ROOT="$(cd "${EXP}/.." && pwd)"
W="${EXP}/experiment"; mkdir -p "${W}/adcbq_optimized"

for f in "${EXP}"/scripts/*; do ln -sfn "$f" "${W}/$(basename "$f")"; done
ln -sfn "${ROOT}/bbq/src/bbq_hnsw.cpp"            "${W}/faiss_fpgraph_packed_asym_bq_hnsw.cpp"
ln -sfn "${ROOT}/bbq/src/bbq_hnsw.cpp"            "${W}/bbq_hnsw.cpp"
ln -sfn "${ROOT}/bbq/src/adcbq_sign_packing.hpp"  "${W}/adcbq_sign_packing.hpp"
ln -sfn "${ROOT}/bbq/src/bbq_dynamic_insert.cpp"  "${W}/adcbq_fpgraph_dynamic_5m.cpp"
ln -sfn "${EXP}/baselines/qdrant_tq_ffi"          "${W}/qdrant_tq_ffi"
for f in "${EXP}"/baselines/patches/qdrant/*.patch; do ln -sfn "$f" "${W}/$(basename "$f")"; done

# RaBitQ-Library v0.5.1 + the cumulative patch (baselines/patches/rabitq-library/README.md). One tree serves both the
# FAISS-based drivers (-I REPO/include, REPO = exp/) and the Python binding of the RaBitQ baselines
# (pip install "${W}/_deps/RaBitQ-Library").
if [[ ! -d "${EXP}/include/rabitqlib" ]]; then
  base=$(sed -n 's/^commit: \([0-9a-f]*\).*/\1/p' "${EXP}/baselines/patches/rabitq-library/BASE")
  dep="${RABITQ_LIB_ROOT:-${W}/_deps/RaBitQ-Library}"
  [[ -d "${dep}" ]] || git clone -q https://github.com/VectorDB-NTU/RaBitQ-Library.git "${dep}"
  git -C "${dep}" checkout -q "${base}"
  git -C "${dep}" apply "${EXP}/baselines/patches/rabitq-library/rabitq_v051_adaptive_odirect.cumulative.patch"
  ln -sfn "${dep}/include" "${EXP}/include"
fi

# rabitq_core: the compiled SIMD-dispatch part of RaBitQ-Library v0.5.1, linked by the FAISS drivers that include its
# headers (faiss_hnsw_bq_budget_paged_codes.cpp, faiss_exact_matched_budget_compare.cpp, query_preprocess_overhead_qwen1024.cpp).
RQS="$(readlink -f "${EXP}/include")/.."
if [[ ! -f "${W}/lib/librabitq_core.a" ]]; then
  cmake -S "${RQS}" -B "${RQS}/build-core" -DCMAKE_BUILD_TYPE=Release > /dev/null
  cmake --build "${RQS}/build-core" -j "${JOBS:-$(nproc)}" --target rabitq_core > /dev/null
  mkdir -p "${W}/lib" && ln -sfn "${RQS}/build-core/librabitq_core.a" "${W}/lib/librabitq_core.a"
fi

# Python binding _rabitqlib of the same patched tree, for the RaBitQ baselines. The runners add one of these directories
# to sys.path; they all hold the one build (baselines/patches/rabitq-library/README.md).
RQPY="${RABITQ_PYTHON:-${CONDA_ROOT:-}/envs/rabitq-cfr/bin/python}"; [[ -x "${RQPY}" ]] || RQPY=python3
RQT="${W}/rabitq_v051_build/site"; RQB="${RQT}/rabitqlib"        # pip puts the package (with _rabitqlib*.so) here
if ! compgen -G "${RQB}/_rabitqlib*.so" > /dev/null; then
  "${RQPY}" -m pip install --quiet --no-deps --target "${RQT}" "$(readlink -f "${EXP}/include")/.."
fi
for name in rabitq_v051_adaptive_odirect_build rabitq_v051_adaptive_odirect_aligned4k_build \
            rabitq_v051_adaptive_odirect_aligned4k_add_build rabitq_v051_adaptive_odirect_io_timing_build; do
  mkdir -p "${W}/${name}" && ln -sfn "${RQB}" "${W}/${name}/rabitqlib"
done

# Patched Qdrant (TurboQuant codec) for the Rust FFI in exp/baselines/qdrant_tq_ffi (Cargo path ../qdrant).
# Reuses $QDRANT_ROOT if it already is the patched checkout; otherwise fetches the pinned commit and patches it.
Q="${EXP}/baselines/qdrant"
if [[ ! -e "${Q}" ]]; then
  qbase=$(sed -n 's/^commit: //p' "${EXP}/baselines/patches/qdrant/BASE")
  if [[ -n "${QDRANT_ROOT:-}" && -d "${QDRANT_ROOT}/.git" && "$(git -C "${QDRANT_ROOT}" rev-parse HEAD)" == "${qbase}" ]]; then
    ln -sfn "${QDRANT_ROOT}" "${Q}"
  else
    git init -q "${W}/_deps/qdrant" && git -C "${W}/_deps/qdrant" fetch -q --depth 1 https://github.com/qdrant/qdrant.git "${qbase}"
    # LFS test fixtures are not needed; skip them so the checkout works without git-lfs
    GIT_LFS_SKIP_SMUDGE=1 git -C "${W}/_deps/qdrant" -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false \
      checkout -q FETCH_HEAD
    git -C "${W}/_deps/qdrant" apply "${EXP}/baselines/patches/qdrant/qdrant.patch"
    ln -sfn "${W}/_deps/qdrant" "${Q}"
  fi
fi
# The Cargo path dependencies of qdrant_tq_ffi are ../qdrant relative to the copy the runners build (experiment/qdrant_tq_ffi).
ln -sfn "$(readlink -f "${Q}")" "${W}/qdrant"

# experiment/adcbq_optimized/build.sh (called by runners with OUT=<binary>)
cat > "${W}/adcbq_optimized/build.sh" <<SH
#!/usr/bin/env bash
exec "${ROOT}/bbq/build.sh" search
SH
chmod +x "${W}/adcbq_optimized/build.sh"
cat > "${W}/build_adcbq_fpgraph_dynamic_101m.sh" <<SH
#!/usr/bin/env bash
BBQ_WITH_TQ=1 OUT_DIR="${W}" "${ROOT}/bbq/build.sh" dynamic && mv -f "${W}/bbq_dynamic_insert" "${W}/adcbq_fpgraph_dynamic_101m"
SH
chmod +x "${W}/build_adcbq_fpgraph_dynamic_101m.sh"

# The runners call these binary names; all are built from bbq/src/bbq_hnsw.cpp.
for name in faiss_adcbq_hnsw faiss_adcbq_hnsw_calibrated faiss_adcbq_hnsw_same_pool_calibration faiss_adcbq_hnsw_equal_pool_qd; do
  OUT="${W}/adcbq_optimized/${name}" "${ROOT}/bbq/build.sh" search
done
for p in 4096:4k 8192:8k 16384:16k; do
  PAGE_BYTES="${p%%:*}" OUT="${W}/adcbq_optimized/faiss_adcbq_hnsw_${p##*:}_graph_batchcache_calibrated" "${ROOT}/bbq/build.sh" search
done
# Ablation builds: LUT on/off (Fig 7(b)) and query bit-width (Sec. 5.1)
OUT="${W}/adcbq_optimized/faiss_adcbq_hnsw_lut_ablation" "${ROOT}/bbq/build.sh" search
ADCBQ_FORCE_FP32_DIRECT_SCALAR=1 OUT="${W}/adcbq_optimized/faiss_adcbq_hnsw_scalar_direct_ablation" "${ROOT}/bbq/build.sh" search
SRC="${EXP}/scripts/faiss_fpgraph_packed_asym_bq_hnsw_intquery.cpp" OUT="${W}/adcbq_optimized/faiss_adcbq_hnsw_intquery" \
  "${ROOT}/bbq/build.sh" search
cat > "${W}/adcbq_optimized/build_intquery.sh" <<SH
#!/usr/bin/env bash
SRC="${EXP}/scripts/faiss_fpgraph_packed_asym_bq_hnsw_intquery.cpp" OUT="\${OUT:-${W}/adcbq_optimized/faiss_adcbq_hnsw_intquery}" exec "${ROOT}/bbq/build.sh" search
SH
chmod +x "${W}/adcbq_optimized/build_intquery.sh"
# Equal-memory builds (Fig 20; run_qwen1024_equal_dram_t1.py): graph+codes paged, codes resident with paged
# adjacency, and the Fig 20 layouts with adjacency prefetch and pinned codes.
for name in faiss_adcbq_hnsw_4k_graph_slab_calibrated faiss_adcbq_hnsw_4k_graphonly_calibrated faiss_adcbq_hnsw_4k_equal_memory; do
  SRC="${EXP}/scripts/faiss_fpgraph_packed_asym_bq_hnsw_equal_memory.cpp" PAGE_BYTES=4096 OUT="${W}/adcbq_optimized/${name}" \
    "${ROOT}/bbq/build.sh" search
done
cp -f "${W}/adcbq_optimized/faiss_adcbq_hnsw" "${W}/faiss_fpgraph_packed_asym_bq_hnsw"
echo "workspace ready: ${W}"
