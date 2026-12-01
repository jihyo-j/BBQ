# Fig 14 / Sec 6.4: 4-KiB SSD pages per query vs Recall@10 (MS MARCO OpenAI-1536, Qwen-1024)

| | |
|---|---|
| Verify | `make build/verify && ./build/verify --root exp --only F14.`  (24 claims here) |
| Re-plot | `./exp/fig14_page_io/plot/regen.sh` |

## Re-run the experiment

Prerequisites: `make faiss workspace` and the encoded datasets (`make data`, [`exp/DATA.md`](../DATA.md)); see "Three levels of reproduction" in [`exp/README.md`](../README.md). Then:

    ./exp/fig14_page_io/run.sh

It runs, in order:

- `exp/data_prep/prepare.py`
- `exp/fig09_21_overall_t1/run.sh`
- `exp/scripts/run_bbq_calibrated_io_modes_t1.py`
- `exp/scripts/plot_msmarco_four_method_page_io.py`
- `exp/scripts/plot_page_io_text_embedding_3_small.py`
- `exp/fig14_page_io/plot/regen.sh`

## Stored results

Result files behind the figure:

- `results/page_io/normalized_page_io.csv`
- `results/page_io/operating_points.csv`
- `results/page_io/page_io.png`

## Claims checked by `verify`

| id | claim | paper |
|---|---|---|
| I.10 | page-read reduction vs DiskANN-RaBitQ, Qwen-1024 @0.99 (= `F14.10/F14.9`) | 14.7 |
| I.11 | page-read reduction vs DiskANN, Qwen-1024 @0.99 (= `F14.11/F14.9`) | 14.7 |
| F14.1 | BBQ pages, OpenAI-1536 @0.98 | 64.5 |
| F14.2 | TurboQuant pages, OpenAI-1536 @0.98 | 120 |
| F14.3 | DiskANN-RaBitQ pages, OpenAI-1536 @0.98 | 184.4 |
| F14.4 | DiskANN pages, OpenAI-1536 @0.98 | 184.2 |
| F14.5 | BBQ pages, OpenAI-1536 @0.99 | 67.6 |
| F14.6 | DiskANN-RaBitQ pages, OpenAI-1536 @0.99 | 342.4 |
| F14.7 | DiskANN pages, OpenAI-1536 @0.99 | 373.9 |
| F14.8 | BBQ pages, Qwen-1024 @0.98 | 45.5 |
| F14.9 | BBQ pages, Qwen-1024 @0.99 | 53.4 |
| F14.10 | DiskANN-RaBitQ pages, Qwen-1024 @0.99 | 786.2 |
| F14.11 | DiskANN pages, Qwen-1024 @0.99 | 786.8 |
| F14.12 | TurboQuant pages, Qwen-1024 @0.99 | 60 |
| F14.13 | DiskANN-RaBitQ pages, Qwen-1024 @0.98 | 277.8 |
| F14.14 | DiskANN pages, Qwen-1024 @0.98 | 309.9 |
| F14.15 | TurboQuant / BBQ pages, OpenAI @0.98 (low end of 1.86-2.86x) (= `F14.2/F14.1`) | 1.86 |
| F14.16 | DiskANN / BBQ pages, OpenAI @0.98 (high end) (= `F14.3/F14.1`) | 2.86 |
| F14.17 | BBQ page growth 0.98->0.99, OpenAI (= `F14.5/F14.1`) | 1.05 |
| F14.18 | BBQ page growth 0.98->0.99, Qwen (= `F14.9/F14.8`) | 1.17 |
| F14.19 | DiskANN-RaBitQ growth, OpenAI (low end of 1.86-2.83x) (= `F14.6/F14.3`) | 1.86 |
| F14.20 | DiskANN-RaBitQ growth, Qwen (high end) (= `F14.10/F14.13`) | 2.83 |
| F14.21 | DiskANN growth, OpenAI (low end of 2.03-2.54x) (= `F14.7/F14.4`) | 2.03 |
| F14.22 | DiskANN growth, Qwen (high end) (= `F14.11/F14.14`) | 2.54 |

## Notes

- `plot/make_page_io_dat.py` builds `page_io.dat` from `results/page_io/`. TurboQuant on OpenAI-1536 uses R = 60 vectors, i.e. 120 pages/query at d = 1536 (`tq_selected_r_heldout_t1.csv`).
