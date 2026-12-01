#!/usr/bin/env python3
"""Write exp/<fig>/README.md from <fig>/title.txt, <fig>/run.txt, the files on disk and exp/claims.csv."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

EXP = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])

NOTES = {
 "fig05_preprocessing_io": [
  "The ADC-BQ bar uses the fixed-R operating point of Sec. 4 (R = 120 on MS MARCO, R = 80 on NQ) at Recall@10 >= 0.99.",
  "`plot_qwen1024_diskann_adaptive_compare_t1.py` merges the four timing campaigns into the five-method CSV used by the figure.",
 ],
 "fig07_adc_lut": [
  "(a) `plot/make_preserve_dat.py` builds `preserve.dat` from the per-query ranks of the Sec 2-3 harness "
  "(`../sec2_3_analysis/harness/work/msmarco_bgem3_perq.npz`: MS MARCO BGE-M3, 2,000 queries, exhaustive 1M scan). "
  "`remeasure_preserve.sh` re-runs that measurement from the raw BGE-M3 vectors (`harness/src/measure.py msmarco_bgem3`) into "
  "`remeasure/` and redraws the panel. CandidateRecall@30 at R = 30 is checked as claims S3.1-S3.2.",
  "(b) is rebuilt from `results/quora_bge_m3/paired_ef_comparison_t1.csv`, produced by "
  "`run_nq_quora_qwen1024_adcbq_lut_no_calibration_t1.py --datasets quora_bge_m3_vanilla`: same graph and efSearch, scalar FP32 "
  "ADC (`bbq/build.sh` with `ADCBQ_FORCE_FP32_DIRECT_SCALAR=1`) against the int16 nibble LUT, no calibration, no rerank.",
 ],
 "fig08_graph_build_precision": [
  "`plot/make_index_quality_dat.py` builds `index_quality.dat` from `results/graph_construction_precision/*_paired.csv` "
  "(`run_msmarco_quora_qwen1024_graph_construction_precision.py`); the `*.raw.csv` / `*.stats.csv` files are the per-run "
  "measurements behind them, and `fresh_build_timing/` the build-time runs of Table 4.",
  "Single-thread QPS varies between repeated measurements (up to about 20 % on this testbed); Recall@10 at each efSearch does not.",
 ],
 "fig09_21_overall_t1": [
  "Figs 9 and 21 are drawn from `results/recall_qps_as_printed_t1.csv` (3,477 rows); `regen.sh` rebuilds both figures from it.",
  "`results/full16_summary_t1.csv` (and `with_spann_es/full16_summary_t1.csv` for the 12-method table) are written by "
  "`exp/scripts/summarize_full16.py`: best QPS per (configuration, method, recall target), maximum recall, and the corpus-wide "
  "counts / medians / ranges quoted in the text. SPANN and MRQ, which the figures omit, are in `results/with_spann_es/` (the 12-method table "
  "with SPANN-PQ and Elasticsearch BBQ, `build_latest_full16_10methods_t1_csv.py --with-spann-es`) and "
  "`results/mrq_rabitq_ssd_summary_t1.csv`.",
  "Markers and curves are a monotone trend through each method's Pareto frontier (see the docstring of "
  "`plot/update_recall-qps_full16.py`); quote numbers from the CSV, not from the plot.",
  "'RaBitQ-SSD attains the highest maximum recall in 15 of 16' compares it with BBQ (claim F9.26).",
  "`plot_fixedR/` draws Fig 9 with an extra BBQ fixed-R curve: the Pareto frontier of a fixed rerank depth R swept with "
  "efSearch (`results/bbq_fixed_r_pareto_t1.csv`, from `run_adcbq_fixed_r_pareto_t1.py`; graphs built with the same code, "
  "M=24, efC=200). `FIXED_R_SUMMARY=<summary_t1.csv> ./regen.sh` rebuilds that CSV from a new sweep.",
  "MS MARCO BGE and DBpedia BGE are BGE-M3 (`msmarco_bgem3_1024`, `dbpedia_bgem3_1024`, exp/DATA.md). Every method was "
  "measured on them at T=1 and T=24 by `run_msmarco_bgem3_campaign.py` / `run_dbpedia_bgem3_campaign.py`; "
  "`build_bgem3_swap_rows.py` turns those outputs into table rows and `apply_bgem3_swap.py` puts them in place of the "
  "BGE rows (`msmarco_bge1024`, `dbpedia_bgel1024_beir400`) of every table here.",
 ],
 "fig10_recall_at_k": [
  "`results/nq_recall_k30_50_100_with_inmemory_fp.csv` adds the in-memory FP32 HNSW curves to the BBQ / TurboQuant / RaBitQ runs.",
  "TurboQuant uses the Pareto-selected fixed R = 160 / 320 / 512 for k = 30 / 50 / 100.",
 ],
 "fig11_ablation": [
  "Panel (b) is built by `plot/make_recall_groups.py` from the per-query output of "
  "`run_msmarco_qwen1024_calibration_analysis.py` "
  "(`results/per_query_target099.csv`): 5,636 queries (94.25 %) with their full top-10, "
  "51.7 / 84.8 / 120.2 FP32 reads and 0.920 / 1.100 / 1.195 ms.",
  "Fixed R=75 vs calibrated (1,109 vs 1,191 QPS; 26.0-40.5 % fewer reads and 2.7-19.9 % more QPS over the sweep) is the "
  "equal-pool / equal-queue-depth run in `results/equal_pool_qd_ablation/`.",
 ],
 "fig12_calibration": [
  "(a) the target sweep (reads 28.3 -> 58.6, "
  "pool preservation 0.9928 at target 0.99); (b) L_visit = 0.0071 (307 queries), L_select = 0.0007 (40 queries), "
  "1 - Recall@10 = 0.0078, traversal share 91 % (`loss_split_target099.csv`, by `plot/make_loss_split.py`).",
 ],
 "fig13_bbq_vs_tq_same_calibration": [
  "The Faiss PQ8-M128 curves (`results/faiss_pq/`) come from `run_turboquant_calibrated_target099_main4_t1.py --method pq8m128`; "
  "NQ in its own file (`--graph-override`, `--result-tag nq_rebuilt_graph`). The PQ ratios compare equal efSearch (MS MARCO "
  "ef=320, 972.4 vs 561.1 QPS) or the quoted recall (NQ: BBQ ef=128 vs PQ ef=144, 1.76x; BBQ ef=512 vs PQ ef=1024, 3.40x).",
  "NQ '2.01x' compares BBQ at ef=512 (651 QPS, Recall@10 0.9976) with TurboQuant at ef=1024 (324 QPS, 0.9973). The reads and the "
  "1.77x distance evaluations compare the same two points.",
 ],
 "fig14_page_io": [
  "`plot/make_page_io_dat.py` builds `page_io.dat` from `results/page_io/`. TurboQuant on OpenAI-1536 uses R = 60 vectors, "
  "i.e. 120 pages/query at d = 1536 (`tq_selected_r_heldout_t1.csv`).",
 ],
 "fig15_io_modes": [
  "Claims use ef=192 (Qwen) / ef=88 (OpenAI), the first points at Recall@10 >= 0.99 (0.9901 / 0.9902 for all "
  "three modes).",
 ],
 "fig16_17_dimension_scale": [
  "Fig. 16 uses the DiskVecLab TurboQuant arm (`turboquant_tq1`).",
  "Fig. 17: TurboQuant's best QPS at Recall@10 >= 0.99 is 237 / 457 / 273 at 10M / 50M / 100M. The 105.1 GiB RaBitQ-7bit "
  "footprint is `index_bytes` in the 100M summary.",
 ],
 "fig18_insertion": [
  "Inserts of 10M, 30M, 50M and 100M vectors, each starting from the same 1M-vector index. "
  "`plot/make_insertion_scale_dat.py` builds `insertion_scale.dat`; the RaBitQ series is the 1-bit run "
  "(`rabitq_b1_adaptive_c16_random_independent_t32.csv`).",
 ],
 "fig20_equal_memory": [
  "Budgets are fractions of BBQ's in-RAM index (1-bit codes + HNSW graph, 336,166,998 B = 320.6 MiB; "
  "`results/budget_plan.msmarco_qwen1024.csv`): 25 % = 80.1 MiB, 50 % = 160.3 MiB. `results/index_sizes.csv` lists what each "
  "method keeps in DRAM (DiskANN PQ128 codes 123.1 MiB, SPANN head index 62.5 MiB at head ratio 0.4).",
  "BBQ (`run_qwen1024_equal_dram_t1.py --methods adcbq_eqmem`, binary built from "
  "`scripts/faiss_fpgraph_packed_asym_bq_hnsw_equal_memory.cpp`): LDG-colocated adjacency pages on SSD with the adjacency pages "
  "of the next 8 candidates prefetched. At 50 % all 1-bit codes are in DRAM with a 30 MiB adjacency cache. At 25 % the codes "
  "of 572,131 nodes (highest HNSW level, then level-0 in-degree) are pinned next to a 2 MiB adjacency cache and 128 code-page "
  "slots; the other codes are read from a flat code file with code-page lookahead. Raw outputs are in "
  "`results/bbq_eqmem/msmarco_qwen1024/{p025,p050}/ef<N>.{csv,log}`; `scripts/summarize_equal_memory_bbq.py` writes "
  "`results/bbq_eqmem_summary.csv` (the code-access hit rate comes from the `pinned_hit_ratio` lines of the logs).",
  "DiskANN (classic, PQ128 in DRAM, FP32 graph nodes on SSD, the rest of the budget as node cache; microsoft/DiskANN with "
  "`baselines/patches/diskann/DiskANN.patch`) and SPANN (PQ128 head index in DRAM, postings on SSD, FP32 rerank of 80) come from "
  "`results/summary.csv`, which also holds the other budgets (25-200 %), layouts and NQ rows of the same runner. DiskANN does "
  "not run at 25 %: its PQ codes alone exceed the budget. SPANN's head index fits both budgets, so its curve is the same in "
  "both panels.",
  "RaBitQ-SSD (B9: 1-bit code + 8 extra bits, IVF with C = 977, flat coarse quantizer; VectorDB-NTU/RaBitQ-SSD with `baselines/patches/rabitq-ssd/RaBitQ-SSD.patch`, `run_qwen1024_equal_dram_t1.py --methods rabitq_ssd`) keeps the first `memdim` dimensions of each 1-bit code in DRAM and reads the rest of the code and the extra bits from SSD (query depth 8). `memdim` is its memory knob: 1024, 512, 448 and 256 are measured (RaBitQ-SSD's k-means is randomly seeded; in the stored results 448 was built on a second clustering, the other three share one; `run.sh` builds all four on one), and `results/index_sizes.csv` lists each in-DRAM index (code prefix + IVF lists + centroids). Each panel uses one `memdim`, the fastest whose in-DRAM index fits the budget (448 = 77.3 MiB at 25 %, 512 = 85.0 MiB at 50 %; 1024 = 146.9 MiB also fits 50 % but is slower below Recall@10 0.99), at nprobe 128/256/384/512/977.",
  "Every search is single-threaded with 3 rounds over the 5,980 test queries (calibration split of Sec 6.1); QPS is the mean "
  "over rounds.",
 ],
 "fig19_colocation": [
  "Data: `results/msmarco_te3small1536_adcbq_colocation_ef256_t24/msmarco_openai1536_adcbq_calibrated_4k8k16k_ef256.csv`, "
  "the 4K / 8K / 16K page-size runs combined (`run.sh` rebuilds it; `page{8k,16k}_qps_rerun_summary.csv` are the per-page-size "
  "summaries of the 8K and 16K runs) (ADC-BQ calibrated rows; ef=256, 24 threads, "
  "tau_256 = 0.9291 for all 24 configurations; Recall@10 0.9853 everywhere). QPS is from 3 fresh processes after one discarded "
  "warm-up process (`measurement_protocol` column). `plot/make_colocation_dat.py` builds `colocation.dat` from the combined CSV.",
  "Colocation is `build_colocation_physical_rows()` in `bbq/src/bbq_hnsw.cpp` (LDG partitioning + page-aware reorder), ported from "
  "the pgvector implementation of Shim et al.",
 ],
 "fig22_overall_t24": [
  "`regen.sh` rebuilds the figure from `results/recall_qps_all_latest_t24.csv`. `results/full16_summary_t24.csv` carries the "
  "Appendix B numbers, including the median thread speedups against the single-thread table.",
  "MS MARCO BGE and DBpedia BGE are BGE-M3 (`msmarco_bgem3_1024`, `dbpedia_bgem3_1024`, exp/DATA.md). Every method was "
  "measured on them at T=1 and T=24 by `run_msmarco_bgem3_campaign.py` / `run_dbpedia_bgem3_campaign.py`; "
  "`build_bgem3_swap_rows.py` turns those outputs into table rows and `apply_bgem3_swap.py` puts them in place of the "
  "BGE rows (`msmarco_bge1024`, `dbpedia_bgel1024_beir400`) of every table here.",
 ],
 "sec1_hnsw_vs_ivf": [
  "Plain candidate generation with 1-bit ADC and an FP32 rerank of the whole candidate list (HNSW: the ef-sized pool; IVF: the "
  "top 4,096 ADC candidates), no calibration. The first measured points at >= 0.99 are HNSW "
  "efSearch 192 (0.9907, 4,080 1-bit evaluations) and IVF nprobe 384 of 977 (0.9914, 392,078 codes) "
  "(`results/first_measured_point_at_recall099.csv`, the first rows >= 0.99 of `results/plain_full_rerank.csv`).",
  "IVF index: nlist 977, FP inner-product k-means, 25 iterations, 24 build threads. `run.sh` re-runs the HNSW side only; "
  "the IVF rows of `results/` are kept as stored.",
 ],
 "sec2_3_analysis": [
  "`harness/src` produces `harness/out/*.json` by exhaustive scoring of 20 configurations x up to 10 quantizers (plus the four text-embedding-3-large sets of Sec 3.2). Those JSON "
  "files are not stored: `results/sec3_values.csv` holds every value they contain (`tools/flatten_outputs.py`), and re-running "
  "`harness/src` writes them again. "
  "`harness/work/*_perq.npz` (6.6 MB) holds the per-query R* arrays behind Figs 3-4 and the Sec 3.3 quantiles. `plot/` holds the "
  "gnuplot sources of Figs 1-4 and of the capacity / exact_re / profile panels. The export scripts write their tables into it "
  "(`export_fig4.py`, `export_dimperq.py`, `export_cq.py` -> `plot/fig3/`; `export_perq.py` -> `plot/fig4/`) and reproduce the "
  "stored `.dat` files byte for byte from a re-run `harness/out` and `harness/work`. Inputs come from the dataset registry "
  "(`exp/scripts/bbq_data.py`); outputs default to `harness/out` / `harness/work` (override with `BBQETA_OUT`, "
  "`BBQETA_WORK`, `BBQETA_PLOT`, `BBQETA_GP`; see the docstring of `harness/src/common.py`).",
  "Sources: CandidateRecall / R* / kappa / nu / eta per configuration and quantizer = `harness/out/<corpus>_<enc>.json` "
  "(`src/measure.py`, `src/add_arms.py`); Fig 3(a) z(r) and 3(b) p95 R*(k) = `src/export_fig4.py`; Fig 3(c) MRL ladder = "
  "`out/dimsweep_msmarco_qw8.json` (`src/dimsweep.py`); Fig 3(d) = `out/dimperq_msmarco_qw8.json` (`src/dimperq.py`, "
  "`src/export_dimperq.py`); R*(k) up to k = 100 (`plot/fig3b_smooth`) = `out/kcurve_*.dat` (`src/kcurve.py`); Table 2 = "
  "`out/bitsvsdims.txt` (`src/bitsvsdims.py`); Fig 4 = `src/export_perq.py`.",
  "Two tables feed verify: `tools/flatten_outputs.py` copies every harness value into `results/sec3_values.csv`; "
  "`tools/sec3_derived.py` (needs scipy) recomputes, with the harness's own functions, what the harness prints but does not store: "
  "the eta Spearman of `src/tables.py` `diagnostics()`, per-query median / p95 / p99 R*, and the `src/levels.py` decomposition, "
  "into `results/sec3_derived.csv`.",
  "The sweep has 20 configurations, two of them OpenAI ada-002 (`msmarco_ada2`, `dbpedia_ada2`). The Sec 3 statistics are over "
  "the other 18: `tools/sec3_derived.py` writes both scopes (`eta.*` / `levels.7settings.*` over all 20, `eta.paper.*` / "
  "`levels.paper.*` without ada-002), and the claims use the latter.",
 ],
 "sec5_1_query_bits": [
  "Query bit-width sweep at efSearch 256: 8-bit queries reach Recall@10 0.9934 on NQ against 0.9956 with FP32 queries.",
 ],
 "sec6_3_traversal_efficiency": [
  "`results/time_breakdown_20261124/` is the matched-recall profile quoted in Sec. 6.3 (9,533 vs 7,256 evaluations, 1.31 ms "
  "traversal, 0.24 ms exposed refinement, 29.72 vs 1.22 MB scored-vector payload; Recall@10 0.995050 BBQ ef=512 vs 0.995117 FP32 HNSW ef=384 in "
  "`matched_recall_breakdown.csv`).",
  "`results/paper_run_20261109/`, `clean_rerun_20261110_cpu20/` and `rerun_ndis_20261120/` hold the full BBQ / FP32 HNSW curves "
  "and the DBpedia distance-evaluation counts.",
 ],
}

import re
all_claims = list(csv.DictReader(open(EXP / "claims.csv")))
file_of = {r["id"]: r["file"] for r in all_claims if r["file"]}
claims = defaultdict(list)
for r in all_claims:
    if not r["expected"]:
        continue  # reference rows are inputs to derived claims, not claims
    f = r["file"] or next((file_of[t] for t in re.findall(r"[A-Z][0-9.]*[0-9]", r["derive"]) if t in file_of), "")
    claims[f.split("/")[0]].append(r)

rows = []
for d in sorted([p for p in EXP.glob("fig*") if p.is_dir()] + [p for p in EXP.glob("sec*") if p.is_dir()]):
    title = (d / "title.txt").read_text().strip()
    run = [l for l in (d / "run.txt").read_text().split() if l]
    res = sorted(p.relative_to(d) for p in (d / "results").rglob("*") if p.is_file() and p.suffix.lower() != ".pdf")
    cl = claims.get(str(d.relative_to(EXP)).split("/")[0], [])
    md = [f"# {title}", "",
          "| | |", "|---|---|",
          f"| Verify | `make build/verify && ./build/verify --root exp --only {(lambda ps: max(dict.fromkeys(ps), key=ps.count))([c['id'].split('.')[0] for c in cl])}.`  ({len(cl)} claims here) |" if cl else "| Verify | — |",
          f"| Re-plot | `./exp/{d.relative_to(EXP)}/plot/regen.sh` |" if (d / "plot" / "regen.sh").exists() else "| Re-plot | see `plot/` |", ""]
    md += ["## Re-run the experiment", "",
           "Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); "
           "see \"Three levels of reproduction\" in [`exp/README.md`](../README.md). Then:", "",
           f"    ./exp/{d.relative_to(EXP)}/run.sh", "", "It runs, in order:", ""]
    md += [f"- `{s}`" if s.startswith("exp/") else f"- `exp/scripts/{s}`" if "/" not in s else f"- `exp/{d.relative_to(EXP)}/{s}`"
           for s in run] + [""]
    md += ["## Stored results", "", "Result files behind the figure:", ""]
    md += [f"- `{p}`" for p in res if len(res) <= 40] or [f"- {len(res)} files under `results/`"]
    md += [""]
    if cl:
        md += ["## Claims checked by `verify`", "", "| id | claim | paper |", "|---|---|---|"]
        md += [f"| {c['id']} | {c['claim']}" + (f" (= `{c['derive']}`)" if c['derive'] else "") + f" | {c['expected']} |" for c in cl] + [""]
    if NOTES.get(d.name):
        md += ["## Notes", ""] + [f"- {n}" for n in NOTES[d.name]] + [""]
    (d / "README.md").write_text("\n".join(md))
    rows.append((str(d.relative_to(EXP)), title, len(cl)))

(EXP / "MATRIX.md").write_text("\n".join(
    ["| Experiment | Paper item | Claims |", "|---|---|---|"] +
    [f"| [`{n}`]({n}/README.md) | {t} | {c} |" for n, t, c in rows]) + "\n")
print(f"{len(rows)} READMEs written")
