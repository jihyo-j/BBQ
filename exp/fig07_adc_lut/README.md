# Fig 7: (a) ADC vs sym-BQ candidate preservation (MS MARCO BGE); (b) LUT vs scalar ADC throughput (Quora BGE-M3, no calibration, T=1)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F7.`  (5 claims here) |
| Re-plot | `./exp/fig07_adc_lut/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig07_adc_lut/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/scripts/run_nq_quora_qwen1024_adcbq_lut_no_calibration_t1.py`
- `exp/fig07_adc_lut/plot/regen.sh`
- `exp/scripts/(panel`
- `exp/scripts/(a):`
- `exp/sec2_3_analysis/run.sh,`
- `exp/scripts/or`
- `exp/scripts/remeasure_preserve.sh)`

## Stored results

Result files behind the figure:

- `results/quora_bge_m3/paired_ef_comparison_t1.csv`
- `results/quora_bge_m3/summary_t1.csv`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| F7.3 | scalar ADC QPS, Quora ef=256 | 71.1 |
| F7.4 | LUT ADC QPS, Quora ef=256 | 1906.3 |
| F7.5 | LUT speedup, Quora ef=256 | 26.8 |
| F7.6 | LUT speedup, low end (ef 80-1024) | 20.5 |
| F7.7 | LUT speedup, high end | 29.4 |

## Notes

- (a) `plot/make_preserve_dat.py` builds `preserve.dat` from the per-query ranks of the Sec 2-3 harness (`../sec2_3_analysis/harness/work/msmarco_bgem3_perq.npz`: MS MARCO BGE-M3, 2,000 queries, exhaustive 1M scan). `remeasure_preserve.sh` re-runs that measurement from the raw BGE-M3 vectors (`harness/src/measure.py msmarco_bgem3`) into `remeasure/` and redraws the panel. CandidateRecall@30 at R = 30 is checked as claims S3.1-S3.2.
- (b) is rebuilt from `results/quora_bge_m3/paired_ef_comparison_t1.csv`, produced by `run_nq_quora_qwen1024_adcbq_lut_no_calibration_t1.py --datasets quora_bge_m3_vanilla`: same graph and efSearch, scalar FP32 ADC (`bbq/build.sh` with `ADCBQ_FORCE_FP32_DIRECT_SCALAR=1`) against the int16 nibble LUT, no calibration, no rerank.
