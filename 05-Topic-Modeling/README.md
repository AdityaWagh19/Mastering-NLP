# 05 — Topic Modeling: NMF vs. LDA vs. BERTopic on ML arXiv Papers

Manually cataloging tens of thousands of rapidly evolving machine learning papers is infeasible, yet classical word-count topic models often blur closely related subfields.
On **ML arXiv Papers** (`CShorten/ML-ArXiv-Papers`; ~117,592 titles and abstracts, 15,000-paper subsample), this module benchmarks NMF (TF-IDF baseline), Latent Dirichlet Allocation (LDA), and neural **BERTopic** (Sentence-BERT + UMAP + HDBSCAN + c-TF-IDF) using a shared `C_v` coherence and topic-diversity framework.
**Headline result:** **BERTopic (`all-MiniLM-L6-v2` + UMAP + HDBSCAN)** achieved the top topic coherence (**`C_v` = `0.7050`**, diversity **`0.9333`**, `28.75%` outliers), narrowly ahead of **NMF (TF-IDF)** (**`C_v` = `0.6858`**, diversity **`0.9533`**, `0%` outliers) and far ahead of **LDA (Gensim)** (**`C_v` = `0.5094`**, diversity **`0.7000`**) — uncovering crisp ML subfields from *reinforcement learning* to *federated privacy* and *graph networks*.

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `CShorten/ML-ArXiv-Papers` |
| **Full Scale** | ~117,592 machine learning papers (`title`, `abstract`) filtered from Cornell arXiv (`cs.LG` etc.) |
| **Working Split** | Deterministic 15,000-paper sample → 85% Train (12,750) / 15% Held-out (2,250) |
| **Text Domain** | Scientific ML/AI abstracts with dense technical terminology and mathematical phrasing |
| **Target / Task** | Unsupervised latent topic discovery & held-out document-topic assignment |
| **Key Linguistic Challenges** | Domain-wide filler words (*"paper"*, *"propose"*, *"algorithm"*, *"model"*), overlapping subfields (e.g., RL vs. robotics vs. control), multi-word technical concepts (*"graph neural network"*, *"differential privacy"*), and emerging acronyms |

## 2. Theoretical Foundations

### 2.0 Overview

Topic modeling discovers $K$ latent semantic themes from an unlabeled document collection. Classical approaches factorize sparse **document-term matrices** (NMF, LDA) relying on word co-occurrence statistics, whereas modern neural approaches embed documents into dense **semantic vector spaces**, cluster them geometrically, and extract human-readable labels via class-based TF-IDF (BERTopic).

### 2.1 Non-Negative Matrix Factorization (NMF)

- **How it works:** Approximates the non-negative TF-IDF document-term matrix $V \in \mathbb{R}_{\ge 0}^{N \times |\mathcal{V}|}$ as a product of two low-rank non-negative matrices:

$$V \approx W H, \qquad W \in \mathbb{R}_{\ge 0}^{N \times K}, \; H \in \mathbb{R}_{\ge 0}^{K \times |\mathcal{V}|}$$

  minimizing Frobenius reconstruction loss $\|V - WH\|_F^2$ with NNDSVD initialization. Non-negativity enforces purely *additive* parts-based topics.
- **Advantages:** Fast, deterministic (`nndsvda`), produces sharp, crisp keywords on TF-IDF matrices.
- **Disadvantages:** Linear bag-of-words model; requires choosing $K$ upfront; no probabilistic uncertainty over document mixtures.
- **When to use:** Fast, strong classical baseline for medium/long documents with distinctive jargon.

### 2.2 Latent Dirichlet Allocation (LDA)

- **How it works:** A generative probabilistic model where each document $d$ is a Dirichlet-drawn mixture over $K$ topics $\theta_d \sim \text{Dir}(\alpha)$, and each topic $k$ is a Dirichlet-drawn distribution over vocabulary words $\phi_k \sim \text{Dir}(\beta)$:

$$P(\mathbf{w}, \mathbf{z}, \boldsymbol{\theta}, \boldsymbol{\phi} \mid \alpha, \beta) = \prod_{k=1}^{K} P(\phi_k \mid \beta) \prod_{d=1}^{N} P(\theta_d \mid \alpha) \prod_{n=1}^{L_d} P(z_{d,n} \mid \theta_d) P(w_{d,n} \mid \phi_{z_{d,n}})$$

  Inference approximates the intractable posterior via Variational Bayes (online multi-core in `gensim`) or Collapsed Gibbs Sampling.
- **Advantages:** Principled soft mixed-membership (a paper can be 60% *RL* + 40% *transformers*); scales cleanly on long documents via online streaming.
- **Disadvantages:** Bag-of-words ignores syntax & semantics; struggles on short/noisy text; requires tuning $K, \alpha, \beta$; sensitive to generic domain stopwords.
- **When to use:** Long-form corpora (scientific papers, legal filings, reports) where soft topic proportions matter and GPU is unavailable.

### 2.3 BERTopic (`all-MiniLM-L6-v2` + UMAP + HDBSCAN + c-TF-IDF)

- **How it works:** Decouples *semantic clustering* from *lexical topic naming* across four stages:
  1. **Dense Embeddings:** Encodes each abstract with `SentenceTransformer("all-MiniLM-L6-v2")` into a 384-D unit vector.
  2. **UMAP Reduction:** Projects embeddings nonlinearly from 384-D to 5-D (cosine metric), preserving local semantic neighborhoods without PCA's linearity constraint.
  3. **HDBSCAN Clustering:** Density-based hierarchical clustering automatically discovers clusters of varying shape/density and tags ambiguous documents as outliers (`-1`) instead of forcing garbage assignments.
  4. **Class-based TF-IDF (c-TF-IDF):** Concatenates all documents within each cluster $c$ into one pseudo-document and scores terms by cluster distinctiveness:

$$W_{t,c} = \text{tf}_{t,c} \cdot \log\!\left(1 + \frac{A}{f_t}\right)$$

     where $A$ is the average words per cluster and $f_t$ is total frequency of term $t$ across all clusters.
- **Advantages:** Captures semantic paraphrasing & synonyms; handles short text naturally; isolates outliers (`-1`); supports n-gram labels and dynamic topics-over-time.
- **Disadvantages:** Higher compute cost (GPU helps for encoding); UMAP introduces stochasticity; non-outlier assignment drops noisy documents (`outlier_pct`).
- **When to use:** Modern exploratory analytics, short/noisy texts (tickets, reviews), and rich executive visualization dashboards.

### 2.4 Evaluation Metrics: Coherence ($C_v$) vs. Perplexity (Syllabus Context)

- **Perplexity** ($\exp\!\left(-\frac{1}{M}\sum \log P(w_d)\right)$) measures held-out likelihood fit in LDA, yet Chang et al. (2009) famously showed **lower perplexity correlates poorly (even negatively) with human topic interpretability**.
- **Topic Coherence ($C_v$)** measures semantic co-occurrence among a topic's top words using a sliding window, Normalized Pointwise Mutual Information (NPMI), and cosine similarity of context vectors — correlating far better with human judgment.
- **Topic Diversity** = $\frac{|\text{unique top-}k\text{ words across all topics}|}{K \cdot k}$; catches redundant, collapsing topics that might individually look coherent.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["ML arXiv Papers<br/>(117K abstracts)"] --> B["Subsample & Clean<br/>(15K papers)"]
    B --> C["EDA: Lengths & Top N-grams<br/>(01_eda.png)"]
    C --> D["Train / Held-Out Split<br/>(85 / 15)"]
    D --> E1["NMF<br/>(TF-IDF Baseline)"]
    D --> E2["LDA<br/>(Gensim Multicore)"]
    D --> E3["BERTopic<br/>(MiniLM → UMAP → HDBSCAN → c-TF-IDF)"]
    E1 & E2 & E3 --> F["Shared C_v Coherence,<br/>Diversity & Outlier %"]
    F --> G["Diagnostics & Keywords<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Model | Input | Key Hyperparameters | Output | Evaluation Metrics |
| :--- | :--- | :--- | :--- | :--- |
| `NMF (TF-IDF)` | Train TF-IDF (`min_df=10, max_df=0.5, ≤20K`) | `n_components=15`, `init="nndsvda"`, `max_iter=400` | Topic-word matrix $H$, doc weights $W$ | Shared `C_v`, Diversity, `0%` outliers |
| `LDA (Gensim)` | Train Gensim BoW dictionary (`keep_n=20K`) | `num_topics=15`, `passes=5`, `chunksize=2000` | Topic-word & doc-topic Dirichlet mixtures | Shared `C_v`, Diversity, `0%` outliers |
| `BERTopic (MiniLM)` | Raw title + abstract → 384-D embeddings | `UMAP(n=15, d=5, cosine)`, `HDBSCAN(min_cluster_size=60)`, `nr_topics=16` | Cluster IDs (`-1` outlier) + c-TF-IDF n-grams | Shared `C_v` (unigram-projected), Diversity, Outlier % |

### Key Design Choices

- **Domain-specific academic stopword list:** Removes ubiquitous arXiv boilerplate (*"paper"*, *"propose"*, *"method"*, *"results"*, *"algorithm"*) that would otherwise pollute every single topic across all three models.
- **Shared Gensim dictionary for `C_v`:** Evaluating NMF, LDA, and BERTopic on the exact same reference corpus prevents metric mismatch across vectorizers.
- **Reporting Topic Diversity alongside `C_v`:** Prevents favoring a model that gets high coherence merely by repeating the same high-frequency subfield words across multiple topics.
- **Explicit `LOKY_MAX_CPU_COUNT`:** Eliminates UMAP/HDBSCAN/joblib CPU-detection warnings on Windows and containerized environments.

## 5. Complexity & Model Assumptions

| Model | Fit Complexity | Memory | Max Seq Len | OOV Handling | Key Inductive Bias |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NMF | $O(I \cdot K \cdot \text{nnz})$ | Sparse $V$ + $O((N+\|\mathcal{V}\|)K)$ | Unbounded | Ignored | Additive non-negative lexical parts |
| LDA | $O(P \cdot N \cdot L \cdot K)$ | $O((N+\|\mathcal{V}\|)K)$ | Unbounded | Ignored | Exchangeable bag-of-words Dirichlet mixture |
| BERTopic | $O(N \cdot L^2 d_{\text{enc}} + N \log N)$ | Dense $O(N \cdot 384)$ + UMAP graph | `256` tokens (MiniLM) | WordPiece subwords | Smooth semantic manifold; density-separable clusters |

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** 15,000 ML arXiv abstracts (`12,750` train / `2,250` held-out, `N_TOPICS = 15`, `SEED = 42`). Exact numbers pulled from `outputs/metrics.json`.

| Model | # Topics | Coherence (`C_v`) | Topic Diversity | Outlier % |
| :--- | :---: | :---: | :---: | :---: |
| **BERTopic (MiniLM)** | 15 | **0.7050** | 0.9333 | 28.75% |
| NMF (TF-IDF) | 15 | 0.6858 | **0.9533** | **0.0%** |
| LDA (Gensim) | 15 | 0.5094 | 0.7000 | 0.0% |

### Why Did X Happen?

- **Why did BERTopic win on `C_v` coherence (`0.7050`) while leaving `28.75%` outliers?**
  By clustering dense semantic embeddings via HDBSCAN before naming topics with c-TF-IDF, BERTopic groups genuinely related subfields (*speech/audio*, *RL/policy/reward*, *federated privacy*, *EEG/clinical sleep*, *time series/traffic*) and refuses to force cross-disciplinary or noisy abstracts into ill-fitting buckets.
- **Why did NMF (TF-IDF) score nearly as high (`0.6858` `C_v`) with the highest diversity (`0.9533`) and zero outliers?**
  Technical ML abstracts (~170 words) are packed with distinctive domain jargon (`graph`, `federated`, `stochastic`, `kmeans`). Non-negative low-rank factorization over IDF-weighted terms separates sharp additive vocabularies effortlessly — making NMF an unbeatable fast CPU baseline.
- **Why did LDA trail substantially (`0.5094` `C_v`, `0.7000` diversity)?**
  With only 5 online variational passes and 15 Dirichlet topics over a large technical vocabulary, LDA lets high-frequency overlapping words bleed across multiple topics (cutting unique top-10 word diversity to 70%). More passes (`15–30`), tuned `alpha`/`eta`, or tighter `max_df` typically narrow that gap.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Verify abstract length distribution and confirm domain stopwords were filtered before modeling. | Near-Gaussian distribution centered at ~170 words (range ~50–300); top TF-IDF terms are real ML signals (`neural`, `deep`, `graph`, `classification`, `optimization`) with boilerplate stripped. | Clean abstract lengths fit well inside MiniLM's 256-token window and give LDA/NMF strong word co-occurrence. |
| `02_eval.png` | Compare `C_v` coherence vs. topic diversity across all 3 models and show top-10 BERTopic cluster sizes. | Left panel shows BERTopic & NMF clustered near ~0.70 coherence and >0.93 diversity while LDA lags; right panel reveals 10 clearly named ML subfields (`neural/adversarial`, `speech/audio`, `RL`, `optimization`, `graphs/molecular`, `federated privacy`, `EEG/sleep`, `recommendation`, `time series`, `clustering`). | **BERTopic delivers the sharpest semantic coherence (`0.7050`)**, while NMF offers a strong zero-outlier CPU baseline (`0.6858`). |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `N_TOPICS` (sweep `10–40` using `C_v` elbow), `min_df`/`max_df`, `passes` (LDA), `n_neighbors`/`min_dist` (UMAP), `min_cluster_size` (HDBSCAN — higher reduces micro-clusters and raises outlier `%`), and `nr_topics` (BERTopic cluster merging).
- **Failure Modes & Error Costs:** Overlapping research areas (e.g., *"diffusion models for RL"*) forced into a single hard cluster in BERTopic; excessive `outlier_pct` discarding niche emerging topics; `C_v` favoring frequent unigrams over multi-word technical phrases (`"reinforcement learning"`).
- **Production Notes & Next Steps:** **Always pair automated metrics with human topic labeling.** Next upgrades: swap in `UniverseTBD/arxiv-abstracts-large` to run **Topics-over-Time**, add KeyBERTInspired/LLM topic representations in BERTopic, and persist precomputed embeddings for fast re-clustering.

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why include an academic stopword list beyond standard English stopwords?**
   Words like *"paper"*, *"propose"*, *"method"*, and *"results"* appear in nearly every arXiv abstract and dominate raw co-occurrence, causing overlapping, uninformative topics.
2. **Why does BERTopic report an outlier percentage (`Topic -1`) while NMF and LDA show `0%`?**
   HDBSCAN is density-based and deliberately marks sparse/ambiguous documents as noise (`-1`) rather than forcing them into ill-fitting clusters.
3. **Why did we project BERTopic's multi-word phrases into unigrams when scoring `C_v`?**
   Our shared Gensim dictionary holds unigrams; splitting phrases ensures an apples-to-apples reference-corpus `C_v` comparison (though multi-word interpretability can still exceed unigram scores).

### General Topic Interview Questions

1. **Why is perplexity often a poor metric for topic modeling?**
   Perplexity measures held-out word prediction likelihood, not semantic interpretability. Models with lower perplexity frequently produce messy, overlapping topics humans find unintelligible.
2. **Why does BERTopic use UMAP + HDBSCAN instead of PCA + K-Means?**
   UMAP preserves nonlinear local semantic neighborhoods better than linear PCA. HDBSCAN detects arbitrarily shaped clusters of varying density and isolates outliers (`-1`), unlike K-Means which forces spherical equal-variance assignment of every point.
3. **What is c-TF-IDF in BERTopic?**
   Class-based TF-IDF concatenates all documents in each discovered cluster into one mega-document, then computes TF-IDF *across clusters* to identify terms most distinctive to each topic.
4. **How do you choose between LDA and BERTopic in production?**
   Use LDA on massive long-form text corpora without GPUs when soft multi-topic mixtures are required. Use BERTopic on short/noisy text (tweets, support tickets, reviews) when semantic precision, nuance, and rich visualizations matter.
5. **What do LDA's Dirichlet priors $\alpha$ and $\beta$ control?**
   **Low $\alpha$** pushes each document toward a few focused topics; **low $\beta$** pushes each topic toward a few sharp, interpretable words (high values create smooth, overlapping mixtures).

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
      <td rowspan="2">Classical Topic Models</td>
      <td>NMF (TF-IDF)</td>
      <td>Non-negative low-rank matrix factorization producing sparse additive topics with crisp keywords.</td>
    </tr>
    <tr>
      <td>LDA (Dirichlet Mixture)</td>
      <td>Generative probabilistic model assigning soft topic mixtures per document and word mixtures per topic.</td>
    </tr>
    <tr>
      <td rowspan="3">BERTopic Components</td>
      <td>UMAP</td>
      <td>Nonlinear manifold reduction preserving local semantic structure prior to clustering.</td>
    </tr>
    <tr>
      <td>HDBSCAN</td>
      <td>Density-based clustering discovering variable-shape topics while isolating noisy docs as topic <code>-1</code>.</td>
    </tr>
    <tr>
      <td>c-TF-IDF</td>
      <td>Scores word distinctiveness per cluster-concatenated mega-document to label topics cleanly.</td>
    </tr>
    <tr>
      <td rowspan="3">Topic Evaluation Metrics</td>
      <td>Coherence (C<sub>v</sub>)</td>
      <td>Measures semantic similarity among top topic words via sliding-window NPMI and cosine vector similarity.</td>
    </tr>
    <tr>
      <td>Perplexity</td>
      <td>Held-out probabilistic surprise in LDA; useful for fit diagnostics but poorly correlated with human readability.</td>
    </tr>
    <tr>
      <td>Topic Diversity</td>
      <td>Fraction of unique top-<i>k</i> words across all topics; detects redundant or collapsing themes.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 05-Topic-Modeling
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

GPU speeds up the `all-MiniLM-L6-v2` encoding cell in BERTopic substantially; NMF and LDA run cleanly on multi-core CPU.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/topic_keywords.json`.
