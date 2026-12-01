# Refinement schedules in `bbq_hnsw.cpp`

`bbq/README.md` maps each design element of Sec. 5 to its code. This note details how the SSD refinement of Sec. 5.4
is scheduled. No schedule speculates: each reads exactly the FP32 rows of the final candidate set C_τ(q) (or the
fixed rerank set), so recall and the number of SSD requests do not depend on the schedule.

## The three modes of Fig. 15

| Mode | Flags |
|---|---|
| Sequential | `--fp-rerank-source odirect` (blocking aligned `pread`, one row at a time) |
| Async batch | `--fp-rerank-source odirect-uring --fp-rerank-qd N` (all reads of a query submitted as one `io_uring` batch) |
| Async batch + overlap | the above plus `--fp-rerank-overlap-queries` |

All three need the FP32 vectors 4 KiB-aligned (`--fp-rerank-path *.fp32.header4096.fbin`; the binary writes this
copy next to the base file on first use).

## Overlap with the next query (`--fp-rerank-overlap-queries`)

A search thread:

1. finishes the ADC-BQ traversal of query A and selects its rerank set;
2. submits exactly those row reads to its persistent `io_uring`;
3. runs the complete traversal of query B while A's reads are in flight;
4. drains the remaining completions, scores A exactly, and returns A's top-k; then submits B.

At most two queries are active per thread, with one outstanding I/O batch. The last query of each thread cannot hide
its I/O. The mode requires the inline search (`--search-impl inline`) and a DRAM-resident graph and codes. The output
CSV reports the overlapped queries and requests, the completions already available after the next traversal, the
residual wait, and the scoring time.

## Row-cache modes (not used in the paper)

`--fp-rerank-cache --fp-rerank-cache-rows N` keeps fetched FP32 rows in a fixed slab with a lock-free id-to-slot
table (rows are never evicted during a run). With `--fp-rerank-overlap-cache-hits`, a thread submits only the cache
misses and scores the hits while the misses are in flight; combined with `--fp-rerank-overlap-queries`, the miss I/O
overlaps first with the hit scoring and then with the next query's traversal. None of the paper's figures uses a row
cache.
