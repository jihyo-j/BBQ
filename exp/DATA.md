# Data

No vectors are stored in this repository. `make data` downloads the corpora the paper cites, encodes them with the cited
encoders and writes every runner input under one directory, `$BBQ_DATA` (default `data/` in the repository; set it in
the environment or `exp/env.sh`, ideally on the NVMe SSD under test). Runner outputs go to `$BBQ_WORK` (default
`exp/experiment/`).

```bash
conda env create -f exp/envs/encode.yml && conda activate encode   # torch, transformers, datasets, openai
export OPENAI_API_KEY=...                                         # only for the text-embedding-3 rows
make data                                    # the 16 configurations of Table 5
make data KEYS="nq_qwen8_mrl512 gist"        # any other keys
python3 exp/scripts/bbq_data.py              # every key, and whether it is prepared
```

`exp/scripts/bbq_data.py` is the registry: every runner finds its inputs through it, by key. `make data` runs three
steps for each key, and each step skips finished work:

| Step | Script | Output |
|---|---|---|
| download | `exp/data_prep/fetch.py` | `$BBQ_DATA/raw/` |
| encode | `exp/data_prep/encode.py` | `$BBQ_DATA/emb/<corpus>/<encoder>/` (L2-normalised float32 shards, `manifest.json`) |
| prepare | `exp/data_prep/prepare.py` | `$BBQ_DATA/<key>/` |

## Layout of a prepared key

```
$BBQ_DATA/<key>/
  base.fbin                  int32 n, int32 d, then n*d float32, row-major, L2-normalised (cosine = inner product)
  query.fbin                 the queries, same format
  gt.ibin                    int32 n, int32 k, then n*k int32 ids: exact cosine top-100 of every query, ties to the smaller id
  splits/seed11.cal<C>.test<T>.{cal,test}.{query.fbin,gt.ibin}
                             a permutation of the queries (numpy default_rng(11)); the first C calibrate, the rest are the test set
  base.fp32.header4096.fbin  base.fbin with a 4096 B header, so every row is 4 KiB-aligned for O_DIRECT (bbq_hnsw writes it on first use)
  index/                     indexes, built by the runners on first use
```

Calibration uses 1,000 queries per dataset. DBpedia has 400: 100 calibrate with Qwen3-0.6B and E5-Mistral (300 test),
200 with BGE-M3 and text-embedding-3-small (200 test).

## Sources

| Data | Source | Used for |
|---|---|---|
| NQ, Quora, MS MARCO, DBpedia-Entity, FEVER | BEIR on the Hugging Face hub (`BeIR/<name>`, `BeIR/<name>-qrels`) | Table 5, Secs 2-6 |
| GIST-960, SIFT-128, GloVe-100 | ANN-Benchmarks HDF5 files (`gist-960-euclidean`, `sift-128-euclidean`, `glove-100-angular`) | Secs 2-3 (control workloads) |
| ada-002 MS MARCO passages; ada-002 DBpedia entities | Pyserini prebuilt index `faiss-flat.msmarco-v1-passage.openai-ada2.20230530.e3a58f` (1M sampled with `default_rng(42).choice`); `KShivendu/dbpedia-entities-openai-1M` (split as ANN-Benchmarks' `dbpedia-openai-1000k-angular`) | Secs 2-3 |
| MS MARCO v2.1 segmented documents, MS MARCO v2 document dev queries | `msmarco_v2.1_doc_segmented.tar`, `docv2_dev_queries.tsv` from the MS MARCO site | Figs 17-18 (10M-101M) |

BEIR queries are those of the evaluated qrels split (NQ test 3,452; Quora test 10,000; MS MARCO dev 6,980; DBpedia-Entity
test 400; FEVER test 6,666). A corpus with more than 1M documents is reduced to every document relevant in that split plus
random documents (seed 42) up to 1M, kept in corpus order; Quora (522,931) is used whole. Documents are encoded as
`(title + " " + text).strip()`. The MS MARCO v2.1 keys use the first 100M segments in corpus order; the 10M / 30M / 50M /
100M keys are prefixes of one seeded permutation (seed 11) of those rows, and Fig 18 inserts the same rows into the 1M
MS MARCO index.

## Encoders

Recipes are in `bbq_data.ENCODERS`. Queries get the instruction below, documents none; vectors are L2-normalised.

| Encoder | Checkpoint | d | Pooling | Query instruction |
|---|---|---|---|---|
| BGE-M3 | `BAAI/bge-m3` @ `5617a9f6` | 1024 | CLS | none |
| Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B` @ `97b0c614` | 1024 | last token | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ` |
| Qwen3-Embedding-8B | `Qwen/Qwen3-Embedding-8B` | 4096 | last token | same |
| E5-Mistral-7B | `intfloat/e5-mistral-7b-instruct` | 4096 | last token (EOS appended) | same |
| BGE-large / BGE-base v1.5 (Secs 2-3) | `BAAI/bge-large-en-v1.5`, `BAAI/bge-base-en-v1.5` | 1024 / 768 | CLS | `Represent this sentence for searching relevant passages: ` |
| Llama-Embed-Nemotron-8B (Secs 2-3) | `nvidia/llama-embed-nemotron-8b` (remote code) | 4096 | mean | `Instruct: Given a question, retrieve passages that answer the question\nQuery: ` |
| OpenAI text-embedding-ada-002 (Secs 2-3) | API (MS MARCO queries only) | 1536 | — | none |
| OpenAI text-embedding-3-small / -large | API | 1536 / 3072 | — | none |

Inputs are truncated at 512 tokens (8,000 for OpenAI).

## Keys

| Key | Corpus | Encoder | d | Used in |
|---|---|---|---|---|
| `nq_bge_m3_vanilla`, `nq_qwen06_1024`, `nq_te3small1536`, `nq_e5mistral4096` | NQ (1M) | BGE-M3, Qwen3-0.6B, te3-small, E5-Mistral | 1024-4096 | Table 5 |
| `quora_bge_m3_vanilla`, `quora_qwen1024`, `quora_te3small1536`, `quora_e5mistral4096` | Quora (522,931) | same | | Table 5 |
| `msmarco_bgem3_1024`, `msmarco_qwen1024`, `msmarco_te3small1536`, `msmarco_e5mistral4096` | MS MARCO (1M) | same | | Table 5 |
| `dbpedia_bgem3_1024`, `dbpedia_qwen1024`, `dbpedia_te3small1536`, `dbpedia_e5mistral4096` | DBpedia (1M) | same | | Table 5 |
| `nq_qwen8_mrl<d>`, `msmarco_qwen8_mrl<d>` | NQ, MS MARCO | Qwen3-Embedding-8B, first d coordinates renormalised | 32-4096 | Fig 16, Figs 2-3 |
| `fever_bgem3`, `<corpus>_te3large3072` | FEVER; the four corpora | BGE-M3; text-embedding-3-large | 1024; 3072 | Secs 2-3 |
| `dbpedia_bgel1024`, `dbpedia_bgeb768` | DBpedia (1M) | BGE-large-en-v1.5, BGE-base-en-v1.5 | 1024, 768 | Secs 2-3 |
| `nq_nemotron4096`, `quora_nemotron4096` | NQ, Quora | Llama-Embed-Nemotron-8B | 4096 | Secs 2-3 |
| `msmarco_ada2_1536` | MS MARCO passages (1M of 8.8M) | text-embedding-ada-002 (Pyserini's prebuilt index; queries encoded with the API) | 1536 | Secs 2-3 |
| `dbpedia_ada2_1536` | DBpedia entities (990k + 10k queries) | text-embedding-ada-002 (`KShivendu/dbpedia-entities-openai-1M`, ANN-Benchmarks split) | 1536 | Secs 2-3 |
| `gist`, `sift`, `glove` | ANN-Benchmarks | — | 960, 128, 100 | Secs 2-3 |
| `msmarco_qwen1024_v2_{10m,30m,50m,100m}` | MS MARCO v2.1 | Qwen3-0.6B | 1024 | Fig 17 |
| `msmarco_qwen1024_dynamic_101m` | 1M MS MARCO + 100M v2.1 inserts | Qwen3-0.6B | 1024 | Fig 18 (`exp/scripts/prepare_msmarco_qwen1024_101m_dynamic_inputs.py`) |

Approximate sizes: 4 GB per 1M x 1024 key, 16 GB per 1M x 4096 key, 410 GB for the 100M MS MARCO v2.1 key.

## References

Cite the corpora and encoders below when you use these vectors. Corpus sizes, query counts and splits are given above.

**Corpora and benchmarks**

| Data | Used in | Reference |
|---|---|---|
| BEIR (NQ, Quora, MS MARCO, DBpedia-Entity, FEVER as retrieval sets) | all text workloads | N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks, 2021. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663) |
| MS MARCO (passages via BEIR; v2.1 segmented documents and v2 document dev queries for Figs 17-18) | MS MARCO rows, Figs 17-18 | T. Nguyen, M. Rosenberg, X. Song, J. Gao, S. Tiwary, R. Majumder, L. Deng. *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset.* CoCo@NeurIPS, 2016. [arXiv:1611.09268](https://arxiv.org/abs/1611.09268) |
| Natural Questions | NQ rows, Fig 16 | T. Kwiatkowski et al. *Natural Questions: A Benchmark for Question Answering Research.* TACL 7:452-466, 2019. [doi:10.1162/tacl_a_00276](https://doi.org/10.1162/tacl_a_00276) |
| Quora (BEIR's duplicate-question retrieval set) | Quora rows | S. Iyer, N. Dandekar, K. Csernai. *First Quora Dataset Release: Question Pairs.* Quora, 2017 |
| DBpedia-Entity v2 | DBpedia rows | F. Hasibi, F. Nikolaev, C. Xiong, K. Balog, S. E. Bratsberg, A. Kotov, J. Callan. *DBpedia-Entity v2: A Test Collection for Entity Search.* SIGIR, 2017. [doi:10.1145/3077136.3080751](https://doi.org/10.1145/3077136.3080751) |
| FEVER | Secs 2-3 | J. Thorne, A. Vlachos, C. Christodoulopoulos, A. Mittal. *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL, 2018. [doi:10.18653/v1/N18-1074](https://doi.org/10.18653/v1/N18-1074) |
| SIFT1M, GIST1M (`sift-128-euclidean`, `gist-960-euclidean` from ANN-Benchmarks) | Secs 2-3, Table 5 (control workloads) | H. Jégou, M. Douze, C. Schmid. *Product Quantization for Nearest Neighbor Search.* IEEE TPAMI 33(1), 2011. [doi:10.1109/TPAMI.2010.57](https://doi.org/10.1109/TPAMI.2010.57) |
| GloVe-100 (`glove-100-angular`) | Secs 2-3 (control workload) | J. Pennington, R. Socher, C. D. Manning. *GloVe: Global Vectors for Word Representation.* EMNLP, 2014. [doi:10.3115/v1/D14-1162](https://doi.org/10.3115/v1/D14-1162); file from ANN-Benchmarks: M. Aumüller, E. Bernhardsson, A. Faithfull. *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms.* Information Systems 87, 2020. [doi:10.1016/j.is.2019.02.006](https://doi.org/10.1016/j.is.2019.02.006) |

**Encoders**

| Encoder (checkpoint) | Used in | Reference |
|---|---|---|
| BGE-M3 (`BAAI/bge-m3`) | BGE rows, Secs 2-3 | J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, Z. Liu. *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.* Findings of ACL, 2024. [arXiv:2402.03216](https://arxiv.org/abs/2402.03216) |
| Qwen3-Embedding-0.6B / -8B (`Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-8B`) | Qwen rows; 8B MRL ladder (Figs 2-3, 16) | Y. Zhang et al. *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models.* 2025. [arXiv:2506.05176](https://arxiv.org/abs/2506.05176) |
| E5-Mistral-7B (`intfloat/e5-mistral-7b-instruct`) | E5 rows | L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, F. Wei. *Improving Text Embeddings with Large Language Models.* ACL, 2024. [arXiv:2401.00368](https://arxiv.org/abs/2401.00368) |
| BGE-large / BGE-base v1.5 (`BAAI/bge-large-en-v1.5`, `BAAI/bge-base-en-v1.5`) | Secs 2-3 (DBpedia) | S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, et al. *C-Pack: Packed Resources For General Chinese Embeddings.* SIGIR, 2024. [arXiv:2309.07597](https://arxiv.org/abs/2309.07597) |
| Llama-Embed-Nemotron-8B (`nvidia/llama-embed-nemotron-8b`) | Secs 2-3 (NQ, Quora) | Y. Babakhin et al. *Llama-Embed-Nemotron-8B: A Universal Text Embedding Model for Multilingual and Cross-Lingual Tasks.* 2025. [arXiv:2511.07025](https://arxiv.org/abs/2511.07025) |
| OpenAI text-embedding-3-small / -large | OpenAI rows; Sec 3.2 width sweep | OpenAI. *New embedding models and API updates.* January 25, 2024. <https://openai.com/index/new-embedding-models-and-api-updates/> |
| OpenAI text-embedding-ada-002 | Secs 2-3 (`msmarco_ada2`, `dbpedia_ada2`) | OpenAI. *New and improved embedding model.* December 15, 2022. <https://openai.com/index/new-and-improved-embedding-model/> |

The truncated widths of the Qwen3-Embedding-8B ladder rely on Matryoshka representation learning: A. Kusupati et al.
*Matryoshka Representation Learning.* NeurIPS, 2022. [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
