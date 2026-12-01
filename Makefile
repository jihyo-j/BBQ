# BBQ artifact: top-level entry points (see README.md).
SHELL := /bin/bash
.PHONY: all verify plots faiss bbq test smoke workspace data reproduce check-clean clean

all: verify

build/verify: exp/verify.cpp exp/common/verify.h
	@mkdir -p build && $(CXX) -std=c++17 -O2 -Wall -Wextra -o $@ exp/verify.cpp

verify: build/verify ## check every paper number in exp/claims.csv against exp/*/results
	./build/verify --root exp

plots:               ## re-draw every figure from exp/*/results (gnuplot >= 5.4, python3 + numpy)
	@for f in exp/fig*/plot/regen.sh; do echo "== $$f"; $$f > /dev/null || exit 1; done

faiss:               ## fetch upstream FAISS at the pinned commit and build libfaiss_avx2 into third_party/faiss
	./exp/tools/build_faiss.sh

bbq:                 ## build build/bbq_hnsw
	. exp/env.sh && ./bbq/build.sh search

test:                ## AVX-512 sign-packing unit test
	. exp/env.sh && ./bbq/build.sh test && ./build/test_adcbq_sign_packing

smoke:               ## ~1 min end-to-end run on synthetic data (build, search, calibrate, serve from SSD)
	. exp/env.sh && ./bbq/build.sh search && ./exp/smoke/run.sh

workspace:           ## lay out exp/experiment/ for the paper runners and build their binaries
	. exp/env.sh && ./exp/tools/setup_workspace.sh

data:                ## download, encode and prepare datasets: make data [KEYS="msmarco_qwen1024 ..."] (default: Table 5)
	. exp/env.sh && python3 exp/data_prep/make_data.py $(KEYS)

reproduce:           ## re-run every experiment (exp/*/run.sh); needs `make faiss workspace data` and the testbed of exp/README.md
	@failed=; for f in exp/sec*/run.sh exp/fig*/run.sh; do echo "== $$f"; $$f || failed="$$failed $$f"; done; \
	 if [ -n "$$failed" ]; then echo "failed:$$failed"; exit 1; fi

check-clean:         ## fail if verify/plots changed any tracked file
	@git diff --quiet --exit-code && echo "working tree unchanged" || { git status --short; exit 1; }

clean:
	rm -rf build exp/experiment exp/include exp/baselines/qdrant
