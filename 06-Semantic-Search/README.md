# 06 — Semantic Search: BM25 vs. Sentence Embeddings + FAISS on BEIR FiQA-2018

Exact keyword search misses paraphrases and financial terminology mismatches (*"lowering taxes on stocks"* vs. *"capital gains harvesting"*), while brute-force neural search scales poorly to large corpora.
On **BEIR FiQA-2018** (57,638 financial passages, 648 test queries, 1,706 human relevance judgments), this module benchmarks lexical **BM25** against dense `all-MiniLM-L6-v2` sentence embeddings indexed with FAISS **Flat**, **IVF**, and **HNSW** — measuring true IR quality (`Recall@10`, `MRR@10`, `nDCG@10`) alongside query latency.
**Headline result:** **Dense `all-MiniLM-L6-v2` + FAISS `IndexFlatIP`** jumped **+69.5% in `nDCG@10`** over lexical **BM25** (**0.3687 vs. 0.2175**, `Recall@10`: **0.4413 vs. 0.2784**, `MRR@10`: **0.4451 vs. 0.2713**) at **0.230 ms/query** — while **HNSW (`ef=64`)** retained **99.1%** of exact quality (**0.3655 `nDCG@10`**).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `BeIR/fiqa` (`corpus`, `queries`) + `BeIR/fiqa-qrels` (`test`) |
| **Scale** | 57,638 financial documents, 648 evaluatable test queries, 1,706 positive query–doc relevance pairs (`qrels`) |
| **Text Domain** | Financial opinion Q&A posts, personal finance advice, and investment StackExchange answers |
| **Target / Task** | Ad-hoc passage retrieval (rank top-10 relevant financial docs for each natural-language question) |
| **Key Linguistic Challenges** | Paraphrasing & vocabulary mismatch between casual user questions and technical financial answers, variable passage lengths, acronyms/tickers (*"IRA"*, *"401(k)"*, *"ETF"*), and multiple relevant passages per query |

## 2. Theoretical Foundations

### 2.0 Overview

Information Retrieval (IR) ranks corpus documents $\mathcal{D}$ by relevance score $s(q, d)$ to query $q$. Modern RAG and search engines combine **lexical matching** (inverted indices like BM25), **dense semantic retrieval** (bi-encoder embeddings + ANN vector indices), and optionally **cross-encoder reranking**.

### 2.1 Lexical Retrieval: BM25 (`BM25Okapi`)

- **How it works:** Improves upon TF-IDF with **term-frequency saturation** ($k_1$) and **document-length normalization** ($b$):

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

- **Advantages:** Blazing fast via inverted indices, excels on exact tickers/acronyms/rare proper nouns, zero GPU required.
- **Disadvantages:** Zero synonym/paraphrase awareness (*"mortgage"* vs. *"home loan"*); cannot match conceptual similarity without shared tokens.
- **When to use:** Exact-match search, legal/SKU/ID queries, and the lexical arm of **hybrid search**.

### 2.2 Bi-Encoders vs. Cross-Encoders & Hybrid Search (Syllabus Context)

- **Bi-Encoder** *(used in notebook: `all-MiniLM-L6-v2`)*: Encodes query $q$ and document $d$ **independently** into normalized vectors $\mathbf{e}_q, \mathbf{e}_d \in \mathbb{R}^{384}$ and scores via cosine similarity (inner product on unit vectors). Document embeddings are precomputed once and indexed in FAISS for millisecond search.
- **Cross-Encoder** *(syllabus reranker)*: Feeds `[CLS] q [SEP] d [SEP]` jointly through self-attention for full token-to-token interaction. Far more accurate than bi-encoders, yet $O(|\mathcal{D}|)$ per query — hence used strictly as a **Stage-2 reranker** over top-$K$ (e.g., 100) bi-encoder/BM25 candidates.
- **Hybrid Search:** Fuses BM25 + dense rankings via **Reciprocal Rank Fusion (RRF)**: $\text{RRF}(d) = \sum_{r \in \text{systems}} \frac{1}{k + \text{rank}_r(d)}$, capturing both exact acronyms and semantic paraphrases.

### 2.3 FAISS Vector Indices: Exact Flat vs. IVF vs. HNSW

- **Exact `IndexFlatIP`:** Brute-force dot product against every vector. Guarantees **100% recall** of the embedding space ($O(N \cdot d)$ per query).
- **Inverted File `IndexIVFFlat`:** Runs $k$-means to partition vectors into `nlist` Voronoi cells. At query time, searches only the nearest `nprobe` cells — reducing latency and RAM overhead at a slight recall cost near cell boundaries. *(Can combine with Product Quantization `IVF-PQ` for massive compression.)*
- **Graph-Based `IndexHNSWFlat`:** Hierarchical Navigable Small World multi-layer proximity graph (like a skip-list in vector space). Top layers take long greedy hops; bottom layers refine locally. Delivers sub-millisecond latency with near-exact recall at the cost of higher RAM and slower index construction.

### 2.4 IR Evaluation Metrics

- **`Recall@K`:** Fraction of all relevant documents found within the top $K$ results.
- **`MRR@K` (Mean Reciprocal Rank):** Average of $1 / \text{rank}$ of the *first* relevant hit within top $K$ (rewards placing a good answer at rank 1).
- **`nDCG@K` (Normalized Discounted Cumulative Gain):** Rewards placing relevant (and graded-score) documents as high as possible with logarithmic rank discount:

$$\text{DCG}@K = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i+1)}, \qquad \text{nDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["BEIR FiQA-2018<br/>(57.6K docs, 648 test q)"] --> B["EDA: Lengths & qrels<br/>(01_eda.png)"]
    B --> C1["Tokenize Corpus<br/>(Lexical)"]
    B --> C2["all-MiniLM-L6-v2<br/>L2-Normalized (384-D)"]
    C1 --> D1["BM25Okapi<br/>Baseline"]
    C2 --> D2["FAISS IndexFlatIP<br/>(Exact)"]
    C2 --> D3["FAISS IndexIVFFlat<br/>(nlist=256, nprobe=16)"]
    C2 --> D4["FAISS IndexHNSWFlat<br/>(M=32, efSearch=64)"]
    D1 & D2 & D3 & D4 --> E["Recall@10, MRR@10,<br/>nDCG@10 & ms/query"]
    E --> F["Frontier Plot & Config<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Retriever / Index | Input | Key Configuration | Output | Metrics |
| :--- | :--- | :--- | :--- | :--- |
| `BM25 (Lexical)` | Tokenized title + text | `BM25Okapi` default ($k_1=1.5, b=0.75$) | Top-10 doc IDs | `Recall@10`, `MRR@10`, `nDCG@10`, ms/query |
| `FAISS IndexFlatIP` | L2-norm 384-D embeddings | Exact inner product (= cosine) | Top-10 doc IDs | `Recall@10`, `MRR@10`, `nDCG@10`, ms/query |
| `FAISS IndexIVFFlat` | L2-norm 384-D embeddings | `nlist=256`, `nprobe=16`, `METRIC_INNER_PRODUCT` | Approx. Top-10 doc IDs | `Recall@10`, `MRR@10`, `nDCG@10`, ms/query |
| `FAISS IndexHNSWFlat` | L2-norm 384-D embeddings | `M=32`, `efConstruction=100`, `efSearch=64` | Approx. Top-10 doc IDs | `Recall@10`, `MRR@10`, `nDCG@10`, ms/query |

### Key Design Choices

- **BEIR FiQA-2018 with real `qrels`:** Enables genuine IR ranking metrics (`nDCG@10`, `MRR@10`, `Recall@10`) instead of anecdotal "looks similar" cosine checks.
- **L2-normalized embeddings + `METRIC_INNER_PRODUCT`:** Makes fast SIMD dot products mathematically identical to cosine similarity.
- **Comparing Flat, IVF, and HNSW on the *exact same* embeddings:** Isolates pure indexing speed/recall tradeoffs without confounding encoder quality.
- **Concatenating `title + text`:** Captures concise topic headers present in FiQA passages.

## 5. Complexity & Model Assumptions

| System | Index Build Time | Query Time Complexity | Memory Footprint | Max Seq Len | OOV / Synonym Handling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| BM25Okapi | $O(N \cdot L)$ | $O(\text{avg postings})$ | Inverted index | Unbounded | Exact token match only |
| FAISS `IndexFlatIP` | $O(1)$ (copy) | $O(N \cdot d)$ | $4Nd$ bytes (~88 MB for 57K×384) | `256` tokens (MiniLM) | Dense semantic matching |
| FAISS `IndexIVFFlat` | $O(I \cdot N \cdot \text{nlist} \cdot d)$ | $O(\frac{\text{nprobe}}{\text{nlist}} N \cdot d)$ | $4Nd$ + centroids | `256` tokens (MiniLM) | Dense semantic (approx.) |
| FAISS `IndexHNSWFlat` | $O(N \log N \cdot M \cdot d)$ | $O(\log N \cdot \text{efSearch} \cdot d)$ | $4Nd + 8NM$ graph links | `256` tokens (MiniLM) | Dense semantic (approx.) |

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** Full official BEIR FiQA-2018 corpus (`57,638` passages, `648` test queries, `1,706` qrels, `SEED = 42`). Exact numbers pulled from `outputs/metrics.json`.

| System | Recall@10 | MRR@10 | nDCG@10 | Latency (ms/query) |
| :--- | :---: | :---: | :---: | :---: |
| **FAISS `IndexFlatIP` (Exact)** | **0.4413** | **0.4451** | **0.3687** | **0.230** |
| FAISS `IndexHNSWFlat` (`ef=64`) | 0.4380 | 0.4419 | 0.3655 | 0.269 |
| FAISS `IndexIVFFlat` (`nprobe=16`) | 0.4201 | 0.4277 | 0.3522 | 0.348 |
| BM25 (Lexical, `BM25Okapi`) | 0.2784 | 0.2713 | 0.2175 | 262.42 |

### Why Did X Happen?

- **Why did dense `all-MiniLM-L6-v2` beat lexical BM25 by +15.1 `nDCG@10` points (+69.5% relative)?**
  Financial StackExchange queries are conversational and paraphrased, while relevant answers use domain phrasing with minimal token overlap. Dense bi-encoder embeddings match semantic intent directly rather than relying solely on exact stem overlap.
- **Why was exact `IndexFlatIP` (`0.230 ms/query`) slightly faster than HNSW (`0.269`) and IVF (`0.348`) here?**
  At only `N = 57,638` × `384-D` (`~88 MB`), vectorized AVX2/BLAS matrix multiplication in `IndexFlatIP` fits comfortably in CPU cache and batches all 648 queries simultaneously, beating pointer-chasing graph traversal (`HNSW`) and Python-level cell dispatch (`IVF`). ANN indices pull decisively ahead once `N` reaches **1M–100M+ vectors**.
- **Why is BM25 latency (`262.42 ms/query`) 1,100× slower?**
  `rank_bm25.BM25Okapi` evaluates every query across all 57.6K tokenized docs in pure Python without an inverted index; production lexical engines (Lucene/Elasticsearch/Tantivy) cut that to ~2–10 ms.
- **Why did HNSW retain 99.1% of exact `nDCG@10` vs. IVF's 95.5%?**
  HNSW's multi-layer proximity graph avoids Voronoi cell boundary misses that affect `IndexIVFFlat` when `nprobe=16` out of `nlist=256` cells (`6.25%` of space).

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Inspect passage lengths (checking MiniLM 256-token truncation risk), query lengths, and relevance multiplicity. | Most passages cluster at 40–150 words with a long tail clipped at 500 words (~1,350+ passages); queries peak around 6–15 words; many queries have 2–6+ relevant passages. | Strong multi-relevant qrels justify `Recall@10` & `nDCG@10`; chunking long posts is the next retrieval upgrade. |
| `02_eval.png` | Show `Recall@10`/`MRR@10`/`nDCG@10` side by side and plot the Pareto frontier of log latency vs. `nDCG@10`. | All 3 FAISS indices cluster tightly in the ideal **upper-left** quadrant (`~0.23–0.35 ms/query`, `0.35–0.37 nDCG@10`), far above and left of pure-Python BM25 (`262 ms`, `0.2175`). | **Dense FAISS dominates FiQA retrieval**; exact `FlatIP` suffices at 57K scale while HNSW preserves 99.1% accuracy for scaling to millions. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `nlist` ($\approx 4\sqrt{N}$) and `nprobe` (higher = higher recall, slower search) for IVF; `M`, `efConstruction`, `efSearch` for HNSW; embedding model (`BAAI/bge-base-en-v1.5` or `E5` often boosts FiQA `nDCG@10` strongly over MiniLM).
- **Failure Modes & Error Costs:** Truncating long answers at 256 tokens hides relevant facts deep in the post; dense encoders can miss exact ticker/form codes (`"1099-B"`) where BM25 excels; strict metadata pre-filtering can break HNSW graph connectivity (causing latency/recall spikes).
- **Production Notes & Next Steps:** Add **hybrid retrieval** (BM25 + Dense via RRF) followed by a **cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`) on top-50 candidates; apply **chunking with overlap** for long docs; use **IVF-PQ** or scalar quantization (SQ8) when corpora exceed RAM.

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why use `IndexFlatIP` on L2-normalized vectors instead of `IndexFlatL2`?**
   For unit vectors ($\|\mathbf{u}\|=\|\mathbf{v}\|=1$), inner product equals cosine similarity directly, and $\|\mathbf{u}-\mathbf{v}\|^2 = 2 - 2\mathbf{u}^\top\mathbf{v}$ gives the identical ranking with fewer operations.
2. **Why compare `IndexIVFFlat` and `IndexHNSWFlat` when 57K vectors already fit easily in RAM?**
   To measure exact recall degradation vs. latency savings against the ground-truth `IndexFlatIP` ceiling before scaling to millions of vectors.
3. **Why report `nDCG@10` instead of just `Recall@10`?**
   `Recall@10` treats rank 1 and rank 10 identically, whereas users (and RAG prompt windows) heavily favor placing the most relevant passage at the very top.

### General Topic Interview Questions

1. **Compare a Bi-Encoder and a Cross-Encoder.**
   Bi-encoders embed query and document separately (enabling precomputation & fast ANN search, zero cross-attention). Cross-encoders concatenate both and attend jointly (far higher accuracy, $O(N)$ per query). Production systems pair them in two-stage retrieve-then-rerank pipelines.
2. **How do IVF and HNSW differ conceptually?**
   IVF partitions space into $k$-means Voronoi cells and probes only the closest `nprobe` cells (lower RAM, boundary miss risk). HNSW builds a multi-layer proximity graph for logarithmic greedy traversal (ultra-fast & high recall, higher RAM & build time).
3. **When does keyword search (BM25) beat semantic vector search?**
   Exact codes, SKUs, tickers, error IDs, rare proper nouns, and exact phrase requirements — making **hybrid search** the standard default.
4. **What is Product Quantization (PQ)?**
   A lossy vector compression technique splitting high-D vectors into sub-vectors quantized against small codebooks, allowing millions/billions of vectors to fit inside RAM (e.g., `IVF-PQ`).
5. **Compare metadata pre-filtering vs. post-filtering in production vector search.**
   Post-filtering runs ANN first and drops non-matching docs (risks empty top-$K$ on selective filters). Pre-filtering applies hard predicates (like `tenant_id` or `date`) before search — safer for ACLs/correctness, though highly selective filters can fragment HNSW graphs without filtered-ANN support.

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr>
      <th>Concept</th>
      <th>Subtype / Variant</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">Retrieval Paradigms</td>
      <td>BM25 (Lexical)</td>
      <td>TF-IDF successor adding term-frequency saturation (<i>k</i><sub>1</sub>) and document-length normalization (<i>b</i>).</td>
    </tr>
    <tr>
      <td>Bi-Encoder (Dense)</td>
      <td>Encodes queries and docs independently into vector space for precomputed fast cosine/IP search.</td>
    </tr>
    <tr>
      <td>Cross-Encoder (Reranker)</td>
      <td>Jointly encodes <code>[CLS] q [SEP] d [SEP]</code> with full cross-attention to rerank top candidates accurately.</td>
    </tr>
    <tr>
      <td rowspan="3">FAISS Index Types</td>
      <td><code>IndexFlatIP</code></td>
      <td>Brute-force exact inner product search; 100% recall ceiling, O(N · d) query time.</td>
    </tr>
    <tr>
      <td><code>IndexIVFFlat</code></td>
      <td>Voronoi clustering via <i>k</i>-means; trades boundary recall for faster search controlled by <code>nprobe</code>.</td>
    </tr>
    <tr>
      <td><code>IndexHNSWFlat</code></td>
      <td>Multi-layer proximity graph delivering fast sub-ms traversal &amp; high recall controlled by <code>efSearch</code>.</td>
    </tr>
    <tr>
      <td rowspan="3">IR Evaluation Metrics</td>
      <td><code>Recall@K</code></td>
      <td>Fraction of all relevant <code>qrels</code> documents retrieved within the top <i>K</i> positions.</td>
    </tr>
    <tr>
      <td><code>MRR@K</code></td>
      <td>Mean reciprocal rank of the first relevant result in the top <i>K</i>.</td>
    </tr>
    <tr>
      <td><code>nDCG@K</code></td>
      <td>Logarithmically discounted ranking quality normalized against the ideal relevance ordering.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 06-Semantic-Search
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

GPU drastically accelerates the initial 57.6K-passage MiniLM encoding cell; all FAISS CPU indices run locally in milliseconds.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/retriever_config.json`.
