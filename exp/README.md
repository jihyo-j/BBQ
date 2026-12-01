# Experiments

One directory per paper figure (`figNN_*`) or text-only experiment (`secN_*`). Each holds the result files the figure
or text was drawn from, the gnuplot sources with a `regen.sh` that re-draws the figure from those results, and a
README naming the runner scripts and every number the paper quotes from it. [`MATRIX.md`](MATRIX.md) maps each paper
item to its directory.

```
exp/
├── claims.csv          every paper number -> (result file, row selector, column[, aggregate]) or a formula over other claims
├── claims.source       the manuscript revision the expected values were transcribed from
├── verify.cpp          checks claims.csv against */results (make verify); common/verify.h is the checker
├── MATRIX.md           paper item -> experiment directory -> number of claims
├── DATA.md             the datasets: sources, encoders, the $BBQ_DATA layout, every key
├── figNN_*/  secN_*/   README.md, run.sh (re-runs the experiment), results/ (outputs of the runs), plot/ (sources + regen.sh)
├── sec2_3_analysis/    workload-analysis harness of Secs 2-3 (exhaustive scoring; Figs 1-4, Tables 2-3)
├── scripts/            the runners, in one flat directory because they import each other; bbq_data.py is the dataset registry,
│                       bbq_env.py the toolchain locations
├── baselines/          every compared system: pinned upstream commit + our patch (README.md)
├── data_prep/          download, encode and prepare the datasets (make data)
├── envs/               conda environment specs (base / hnsw / rabitq-cfr / encode)
├── smoke/              synthetic end-to-end run (make smoke)
├── tools/              build_faiss.sh, setup_workspace.sh (make workspace), gen_readmes.py
├── common/plot/        shared gnuplot style and the legend generator
└── env.sh              toolchain, compared systems and data locations
```

## Three levels of reproduction

**1. Check the numbers (seconds; a C++17 compiler).** `make verify` checks every number of `claims.csv` against the manuscript named in
`claims.source` (Secs 1-6 of the 14-page submission, and Appendix B of the extended version in `paper/`) against
the stored results:
- numbers printed in the text and tables;
- ranges, checked as the min/max over the rows they summarise;
- ratios and percentages, recomputed from the measured values they reference;
- corpus-wide counts and medians (e.g. "14 of 16"), computed by `scripts/summarize_full16.py` from the
  16-configuration tables.

A claim passes when its value is within one unit of the last printed digit; counts must match exactly. Each
`fig*/README.md` lists its claims. The ones that currently fail are listed under
[Manuscript and stored data](#manuscript-and-stored-data).

**2. Re-draw the figures (a minute; gnuplot >= 5.4 with Liberation Sans, python3 + numpy).** `make plots` runs every
`regen.sh`. The regenerated `.dat` and panel files are identical to the committed ones (`make check-clean` confirms).

**3. Re-run the experiments (days; the paper's hardware).** The testbed was 2 x Intel Xeon Gold 6442Y (AVX-512),
1 TiB DDR5, a Samsung PM1743 NVMe SSD, Ubuntu 24.04 with Linux 6.8.

```bash
export BBQ_DATA=/path/on/the/nvme/ssd        # datasets, splits and indexes (default: data/ in this repository)
# 1. toolchain and compared systems
export BLAS_LIB=$CONDA_PREFIX/lib             # only if OpenBLAS is not a system package (../README.md, Requirements)
make faiss                                    # upstream FAISS 46def469 -> third_party/faiss
#    baselines/README.md: clone each system at its pinned commit under third_party/ and apply its patch
#    conda env create -f exp/envs/{base,hnsw,rabitq-cfr,encode}.yml   (CONDA_ROOT defaults to `conda info --base`)
make workspace                                # exp/experiment/: runner layout, BBQ binaries, RaBitQ-Library v0.5.1, Qdrant
# 2. data: download the cited corpora, encode them, write $BBQ_DATA/<key>/ (DATA.md)
make data                                     # Table 5; other keys with make data KEYS="..."
# 3. one experiment, or all of them
./exp/fig15_io_modes/run.sh
make reproduce
```

Each `run.sh` prepares the keys it needs (if their encoder outputs exist), runs the runners in order with the paper's
parameters, and rebuilds the files under its `results/`. Runners find inputs through `scripts/bbq_data.py` and tools
through `scripts/bbq_env.py`; none contains a machine-specific path. They write under `exp/experiment/<run>/`
(`$BBQ_WORK`), in the layout copied into each `results/` directory.

## Manuscript and stored data

`make verify` reports every claim of `exp/claims.csv`.

The MS MARCO and DBpedia BGE configurations are BGE-M3 (exp/DATA.md).

A few claims are marked "not printed": the paper states the result in words ("most equal-code-size alternatives",
"omitted due to generally lower throughput", "despite BBQ reading fewer FP32 vectors"), and the claim checks the
measured value behind those words.

Statements that `verify` does not check because no stored result holds them: the text-embedding-3-large result
(Sec 3.2, 3072D p95 R* 17-31; `sec2_3_analysis/run.sh` measures it), the Haar-rotation sweep (Sec 3.2, 25,123 -> 21), the whitening result (Sec 3.2, c_Q
0.74-0.76 on DBpedia), and BBQ's 31.3 GiB index footprint at 100M (Sec 6.5; 100x the 1M index of
`fig20_equal_memory/results/index_sizes.csv` gives 31.31 GiB, but no 100M BBQ size is stored).

Statements that the stored data reproduces but `verify` cannot express (they need a per-query array, a geometric
mean, or a count over several tables), checked by hand:
- Sec 3.1, the Quora example (5 of the exact top-10 in the quantized top-10, all 10 within the top 15): query 1874 of
  Quora BGE-M3, ADC-BQ (`sec2_3_analysis/harness/work/quora_bgem3_perq.npz`).
- Sec 3.3, R_c/M_c of Fig 4(b) (`sec2_3_analysis/plot/fig4/p_overpay.dat`): 2.16 / 2.43 / 3.07 at 95% and
  3.74 / 4.30 / 5.64 at 99% (Quora/Qwen, MS MARCO/Qwen, MS MARCO/BGE).
- Table 3 normalized c_Q: geometric mean and min-max over the eight d = 1024 configurations of
  `sec2_3_analysis/harness/src/export_cq.py`, from `arms.*.nu/kappa` in `sec2_3_analysis/results/sec3_values.csv`;
  all 21 printed values reproduce ("+ shared centroid" is the `adc_bq_c` arm).
- Sec 6.2, "under the same fixed-R policy, BBQ also wins six of eight MS MARCO and DBpedia configurations": best QPS
  at Recall@10 >= 0.99 of `fig09_21_overall_t1/results/bbq_fixed_r_pareto_t1.csv` against TurboQuant-1bit in
  `full16_summary_t1.csv` (losses: DBpedia BGE and DBpedia E5).
- Sec 6.2, "OPQ refines fewer candidates than PQ in 12 of 16 configurations yet runs slower": 12 configurations
  have both fewer OPQ reads and lower OPQ QPS at Recall@10 >= 0.99 (`recall_qps_as_printed_t1.csv`).
- Sec 6.5, the 451 MiB compressed index of Fig 19: the stored page-cache budgets (46 / 113 / 226 / 339 MiB at
  10-75%, rounded up) bound it to 450.7-452 MiB.
- Sec 2.1 and Fig 2(a), the 100M x 4096D sizes (1.49 TiB, 47.7 GiB, 19.4 GiB; 23x and 3.1x in 1007 GiB): computed
  in `sec2_3_analysis/plot/fig2/f2.gp`.

## Provenance

- **BBQ.** `bbq/src/bbq_hnsw.cpp` is the source of every BBQ binary of the paper runs; `make workspace` builds it under
  the binary names the runners call. `ADCBQ_FORCE_FP32_DIRECT_SCALAR` (compile time) is used only by the LUT ablation
  of Fig 7(b); the query bit-width variant of Sec 5.1 is `scripts/faiss_fpgraph_packed_asym_bq_hnsw_intquery.cpp`.
  The equal-memory layouts of Fig 20 (paged adjacency with prefetch, pinned codes) are
  `scripts/faiss_fpgraph_packed_asym_bq_hnsw_equal_memory.cpp`, the same search code with those paging modes added.
  Online insertion (Fig 18) is `bbq/src/bbq_dynamic_insert.cpp`.
- **FAISS.** "FAISS 1.14.1" in Sec 6.1 is upstream commit `46def469` (version string 1.14.1); no patch is needed
  (`baselines/patches/faiss/README.md`).
- **Secs 2-3.** The harness in `sec2_3_analysis/` produced the Sec 2-3 measurements (`sec2_3_analysis/run.sh`).
- **Splits.** Every dataset is split into calibration and test queries (seed 11); `ef_search` is chosen on the test
  queries.

Fig 6 and Table 1 involve no measurements. Fig 1 is drawn by `sec2_3_analysis/plot/fig1/` from Hugging Face download counts and
the survey of 40 VLDB papers.
