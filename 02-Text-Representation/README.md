# 02 — Text Representation: BoW vs. TF-IDF vs. Word2Vec on Multi-Category News

Text models require numerical vectors, yet choosing between high-dimensional sparse counts and low-dimensional dense embeddings fundamentally shapes interpretability, memory, and semantic generalization.
Using **HuffPost News Category Dataset** (209,527 headlines + short descriptions across 42 categories; balanced top-10 subset of 30,000 articles), this module compares Bag-of-Words, TF-IDF, Word2Vec CBOW, and Word2Vec Skip-gram head to head.
**Headline result:** **TF-IDF (1–2 grams)** led the downstream news probe (**0.7358 Test Macro-F1**, 99.92% sparse, `dim=21,936`), ahead of **BoW** (**0.7099**), **Word2Vec Skip-gram** (**0.6645**, `dim=150`), and **CBOW** (**0.5486**, `dim=150`) — while Skip-gram produced crisp, semantically coherent word clusters in 2D t-SNE.

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `heegyu/news-category-dataset` (mirror of `rishabhmisra/news-category-dataset` / Kaggle `rmisra/news-category-dataset`) |
| **Full Scale** | 209,527 HuffPost articles (2012–2022) across 42 categories |
| **Working Split** | Balanced top-10 categories (3,000 docs/class = 30,000 docs) → stratified 70% Train (21,000) / 15% Val (4,500) / 15% Test (4,500) |
| **Text Domain** | Short editorial news headlines paired with 1–2 sentence summary decks |
| **Target / Task** | Representation analysis (sparsity, keywords, analogies, t-SNE) + downstream linear probe predicting `category` |
| **Key Linguistic Challenges** | Short document length (sparse co-occurrence), topical overlap across lifestyle/politics/entertainment categories, proper nouns, evolving vocabulary across 2012–2022, and class skew in the full 42-class corpus |

## 2. Theoretical Foundations

### 2.0 Overview

Text representation maps a variable-length token sequence into a fixed-size vector $\mathbf{x} \in \mathbb{R}^d$. Representations fall along a spectrum from **local, sparse, count-based** vectors (high $d = |\mathcal{V}|$, orthogonal words) to **distributed, dense, predictive/factorized** embeddings (small $d \in [50, 300]$, continuous semantic geometry grounded in the *Distributional Hypothesis*: words appearing in similar contexts share similar meanings).

### 2.1 Bag-of-Words (BoW)

- **How it works:** Builds a vocabulary $\mathcal{V}$ and represents document $d$ as a raw frequency vector $\mathbf{x}_d \in \mathbb{N}^{|\mathcal{V}|}$, where $x_{d,t} = \text{count}(t, d)$.
- **Advantages:** Trivial to compute, exact lexical matching, fully interpretable feature weights.
- **Disadvantages:** Extremely sparse and high-dimensional; ignores word order and syntax; treats frequent stopwords/common words as dominant; orthogonal dimensions cannot link synonyms (*"car"* ⊥ *"vehicle"*).
- **When to use:** Fast sanity-check baselines, exact keyword counting, or small-data Naive Bayes classifiers.

### 2.2 TF-IDF (Term Frequency – Inverse Document Frequency)

- **How it works:** Re-weights term counts by how rare/discriminative a term is across the corpus of $N$ documents. With sublinear TF scaling (used in our notebook):

$$\text{tf}_{\text{sub}}(t, d) = 1 + \log(\text{tf}_{t,d}), \qquad \text{idf}(t) = \log\!\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$

$$\text{tfidf}(t, d) = \text{tf}_{\text{sub}}(t, d) \times \text{idf}(t)$$

  Followed by $L_2$ normalization so long and short documents compare fairly under dot products.
- **Advantages:** Suppresses uninformative frequent words, surfaces strong class-discriminative keywords, supports n-grams (`(1, 2)`) for local phrasing, and remains remarkably competitive on linear text classification.
- **Disadvantages:** Still sparse and lexical (no synonym sharing); cannot capture long-range word order or polysemy.
- **When to use:** Production-ready classical baselines, document retrieval (BM25 family), and interpretable keyword extraction.

### 2.3 Word2Vec: CBOW vs. Skip-gram & Negative Sampling

- **How it works:** Shallow neural networks learn dense word vectors $\mathbf{u}_w, \mathbf{v}_w \in \mathbb{R}^d$ over a sliding context window of radius $c$:
  - **CBOW (Continuous Bag-of-Words, `sg=0`):** Averages context vectors around position $t$ to predict the center word $w_t$.
  - **Skip-gram (`sg=1`):** Uses center word $w_t$ to predict each surrounding context word $w_{t+j}$ ($-c \le j \le c, j \ne 0$).
  - **Negative Sampling (SGNS):** Replaces the expensive full-vocabulary softmax ($O(|\mathcal{V}|)$ per step) with binary logistic classification contrasting 1 true context pair against $k$ noise words drawn from the smoothed unigram distribution $P_n(w) \propto U(w)^{3/4}$:

$$\mathcal{L}_{\text{SGNS}} = -\log \sigma(\mathbf{u}_o^\top \mathbf{v}_c) - \sum_{i=1}^{k} \mathbb{E}_{w_i \sim P_n}\!\left[\log \sigma(-\mathbf{u}_{w_i}^\top \mathbf{v}_c)\right]$$

- **Advantages:** Compact dense vectors (zero sparsity), captures linear semantic analogies ($\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$), strong nearest-neighbor clustering.
- **Disadvantages:** **Static** embeddings assign a single vector per word (fails on polysemy like river *bank* vs. financial *bank*); ignores word order when averaged into doc vectors; cannot embed unseen OOV words.
- **When to use:** Domain-specific lexical discovery, synonym expansion, low-memory embedding features, or initialization for RNNs/CNNs.

### 2.4 Related Syllabus Representations: GloVe & FastText

- **GloVe (Global Vectors):** Combines global corpus statistics with local context windows by factorizing the log word-word co-occurrence matrix $X_{ij}$ via weighted least squares:

$$J = \sum_{i,j=1}^{|\mathcal{V}|} f(X_{ij})\bigl(\mathbf{w}_i^\top \tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \log X_{ij}\bigr)^2$$

  where $f(X_{ij})$ caps influence of ultra-frequent pairs. Often trains faster on global counts than streaming Skip-gram.
- **FastText:** Extends Skip-gram by representing every word as a bag of character $n$-grams (e.g., `<app`, `app`, `ppl`, `ple>`). A word's vector is the sum of its subword vectors — enabling meaningful embeddings for **rare words, typos, and unseen OOV tokens**.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["HuffPost News Dataset<br/>(209K articles, 42 classes)"] --> B["Top-10 Balanced Subset<br/>(30K articles)"]
    B --> C["EDA: Classes, Lengths,<br/>Top Terms (01_eda.png)"]
    C --> D["Stratified Split<br/>(70/15/15)"]
    D --> E1["BoW<br/>(CountVectorizer)"]
    D --> E2["TF-IDF<br/>(1-2 grams, sublinear)"]
    D --> E3["Word2Vec CBOW<br/>(mean doc pool)"]
    D --> E4["Word2Vec Skip-gram<br/>(mean doc pool)"]
    E1 & E2 & E3 & E4 --> F["Logistic Regression Probe<br/>+ Keyword / Neighbor Audit"]
    F --> G["t-SNE Map & Metrics<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Representation / Submodel | Input | Representation / Hyperparams | Output Vector Shape | Downstream Probe & Metric |
| :--- | :--- | :--- | :--- | :--- |
| `BoW (unigrams)` | Headline + description text | `CountVectorizer(min_df=3, max_features=20000)` | Sparse `(n, ≤20,000)` | `LogisticRegression` → Sparsity%, Val/Test Macro-F1, Test Acc |
| `TF-IDF (1-2 grams)` | Headline + description text | `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, max_features=25000)` | Sparse `(n, ≤25,000)` | `LogisticRegression(C=2.0)` → Macro-F1, Acc, Top-6 keywords/class |
| `Word2Vec CBOW` | Lowercased alpha tokens (`[a-z]{2,}`) | `sg=0, vector_size=150, window=5, epochs=10` + mean pooling | Dense `(n, 150)` | `LogisticRegression` → Macro-F1, Acc, fit time |
| `Word2Vec Skip-gram` | Lowercased alpha tokens (`[a-z]{2,}`) | `sg=1, vector_size=150, window=5, epochs=10` + mean pooling | Dense `(n, 150)` | `LogisticRegression` → Macro-F1, Acc, neighbors, 2D t-SNE |

### Key Design Choices

- **Combining `headline + short_description`:** Headlines alone average ~9 words; concatenating the deck yields richer context windows for Word2Vec without pulling external article HTML.
- **Top-10 balanced categories (3K each):** Prevents majority classes (`POLITICS`, `WELLNESS`) from dominating Word2Vec vocabulary and linear probe accuracy.
- **Sublinear TF + bigrams in TF-IDF:** Dampens repeated buzzwords in short blurbs while capturing key editorial phrases (e.g., *"supreme court"*, *"red carpet"*).
- **Skip-gram neighbors + PCA-initialized t-SNE:** Evaluating *both* supervised probe accuracy and unsupervised lexical neighborhoods verifies embedding quality beyond one number.

## 5. Complexity & Model Assumptions

| Representation | Fit Complexity | Transform / Memory | Max Sequence Length | OOV Handling | Key Inductive Bias |
| :--- | :--- | :--- | :--- | :--- | :--- |
| BoW | $O(N \cdot L)$ | Sparse $O(\text{nnz})$ | Unbounded | Ignored | Exchangeability (order ignored), additive counts |
| TF-IDF (1–2 grams) | $O(N \cdot L)$ | Sparse $O(\text{nnz})$ | Unbounded | Ignored | Discriminative rarity weighting; local bigrams only |
| Word2Vec CBOW | $O(E \cdot N \cdot L \cdot d \cdot k)$ | Dense $O(\|\mathcal{V}\| \cdot d)$ | Unbounded (pooled) | Dropped in mean | Local distributional similarity; smooths rare words |
| Word2Vec Skip-gram | $O(E \cdot N \cdot L \cdot c \cdot d \cdot k)$ | Dense $O(\|\mathcal{V}\| \cdot d)$ | Unbounded (pooled) | Dropped in mean | Predicts every context pair; sharper rare-word geometry |

*(Where $N$ = docs, $L$ = avg doc length, $d$ = embedding dim, $c$ = window radius, $k$ = negative samples, $E$ = epochs.)*

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** 30,000 balanced HuffPost articles across 10 categories (`SEED = 42`). Exact numbers pulled from `outputs/metrics.json`.

| Representation | Dim | Sparsity (%) | Val Macro-F1 | Test Macro-F1 | Test Acc | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF (1–2 grams)** | 21,936 | 99.92% | **0.7397** | **0.7358** | **0.7342** | 5.25 |
| BoW (unigrams) | 13,707 | 99.90% | 0.7150 | 0.7099 | 0.7058 | 3.13 |
| Word2Vec Skip-gram | 150 | 0.0% | 0.6636 | 0.6645 | 0.6647 | 11.43 |
| Word2Vec CBOW | 150 | 0.0% | 0.5589 | 0.5486 | 0.5480 | 7.02 |

### Why Did X Happen?

- **Why did sparse TF-IDF (1–2 grams) beat dense Word2Vec (`0.7358` vs. `0.6645` / `0.5486`)?**
  News headlines + short descriptions are ~25–35 words long and pack decisive editorial keywords and bigrams (*"white house"*, *"fashion week"*, *"mental health"*). Mean-pooling 150-D static word vectors averages away sharp class-specific words into generic centroid vectors, whereas 21,936-D TF-IDF gives the linear classifier direct access to every discriminative term.
- **Why did Word2Vec Skip-gram crush CBOW by +11.6 Macro-F1 points (`0.6645` vs. `0.5486`)?**
  On a moderate 21K-doc training split, Skip-gram generates multiple target-context updates per rare topical word, learning far sharper representations for domain nouns (*"couture"*, *"pumpkin"*, *"debates"*, *"booking"*) than CBOW, which smooths over averaged context windows and favors frequent generic words.
- **Why is the 146× smaller dense space (`dim=150` vs. `dim=21,936`) still hugely valuable?**
  Zero sparsity enables fast dense neural layers, low-RAM vector indexing, and genuine synonym/neighborhood geometry — clearly visible in the t-SNE plot where semantically related unseen combinations cluster tightly together.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Verify category balance, headline+deck length distribution, and dominant non-stopword vocabulary before vectorization. | Uniform bars confirm 3,000 docs per category across 10 classes; lengths peak sharply around 25–35 words; top terms reflect editorial buzzwords (`new`, `photos`, `time`, `trump`). | Clean, balanced 30K benchmark with compact documents well suited for `window=5` Word2Vec. |
| `02_eval.png` | Compare downstream test macro-F1 alongside dimensionality/sparsity and inspect 2D t-SNE Skip-gram word clusters. | Bar annotations show the sparse-vs-dense tradeoff; t-SNE forms crisp, color-coded semantic islands (`recipe/butter/cookie/salad`, `election/polls/debates`, `fashion/designer/couture`, `health/insurance/mental`, `travel/booking/travelers`). | **TF-IDF leads linear classification (`0.7358`), while Skip-gram learns sharp semantic clusters in 150-D.** |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `max_features`, `min_df`, `ngram_range` for BoW/TF-IDF; `vector_size` (`100–300`), `window` (`5` syntactic/topical, `10` broader topic), `min_count`, `epochs`, and `negative` (`5–15`) for Word2Vec.
- **Failure Modes & Error Costs:** Mean-pooling Word2Vec vectors washes out sharp discriminative keywords in short articles; static vectors conflate homonyms; newly coined terms after training date fall OOV; overlapping lifestyle categories (`STYLE & BEAUTY` vs. `QUEER VOICES`) produce natural confusion.
- **Production Notes & Next Steps:** For low-latency topical classification, sparse TF-IDF + linear models remain hard to beat on cost/interpretability. Next upgrades: compare `FastText` for OOV resilience, TF-IDF-weighted Word2Vec pooling, or pretrained contextual embeddings (`all-MiniLM-L6-v2`).

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why can TF-IDF outperform averaged Word2Vec on news classification?**
   Averaging 25 static word vectors dilutes single decisive keywords (*"senate"*, *"recipe"*, *"runway"*), whereas high-dimensional TF-IDF preserves exact topical indicators and bigrams directly for the linear separator.
2. **Why did we initialize t-SNE with PCA and cap perplexity?**
   PCA initialization improves global stability and reproducibility over random init, and `perplexity` must remain strictly below the number of plotted probe words to preserve local clusters cleanly.
3. **Why train Word2Vec strictly on `train_tokens` instead of the entire 30K dataset?**
   Even though Word2Vec is unsupervised, exposing validation/test text during training leaks test-set vocabulary and co-occurrence statistics into the downstream evaluation.

### General Topic Interview Questions

1. **What is Negative Sampling and why is it used in Word2Vec?**
   Computing full softmax over $|\mathcal{V}|$ words per training pair is $O(|\mathcal{V}|)$. Negative sampling reframes it as binary logistic regression distinguishing 1 true context word from $k$ random noise words sampled from $P_n(w)^{3/4}$, cutting per-step cost to $O(k \cdot d)$.
2. **Why raise the unigram distribution to the $3/4$ power when sampling negatives?**
   Raising probabilities to $0.75$ dampens ultra-frequent words (*"the"*, *"is"*) and slightly boosts rare words, improving gradient diversity and embedding quality.
3. **Compare CBOW vs. Skip-gram.**
   CBOW predicts the center word from averaged context (faster, smoother representations for frequent words). Skip-gram predicts each context word from the center word (slower, excels on smaller corpora and rare words).
4. **How does GloVe differ from Word2Vec?**
   Word2Vec is a *local predictive* model trained via SGD on sliding windows; GloVe is a *global count-based* model factorizing the corpus-wide log co-occurrence matrix.
5. **What problem does FastText solve over Word2Vec and GloVe?**
   FastText represents words as bags of character $n$-grams, letting it synthesize embeddings for rare words, morphological variants, typos, and unseen OOV tokens.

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
      <td rowspan="2">Sparse Representations</td>
      <td>Bag-of-Words (BoW)</td>
      <td>High-dimensional count vector per document; ignores word order and treats all terms equally.</td>
    </tr>
    <tr>
      <td>TF-IDF (Sublinear)</td>
      <td>Weights term frequency by inverse document frequency and L<sub>2</sub> normalization to emphasize discriminative terms.</td>
    </tr>
    <tr>
      <td rowspan="2">Word2Vec Architectures</td>
      <td>CBOW (<code>sg=0</code>)</td>
      <td>Predicts target center word from surrounding context average; faster, favors frequent words.</td>
    </tr>
    <tr>
      <td>Skip-gram (<code>sg=1</code>)</td>
      <td>Predicts surrounding context words from target center word; stronger on rare words and smaller datasets.</td>
    </tr>
    <tr>
      <td rowspan="2">Related Static Embeddings</td>
      <td>GloVe</td>
      <td>Weighted least-squares factorization of global log word-word co-occurrence counts.</td>
    </tr>
    <tr>
      <td>FastText</td>
      <td>Sums character <i>n</i>-gram embeddings per word to handle typos and OOV vocabulary gracefully.</td>
    </tr>
    <tr>
      <td rowspan="2">Softmax Approximations</td>
      <td>Negative Sampling (SGNS)</td>
      <td>Contrasts 1 true pair against <i>k</i> noise words drawn from U(w)<sup>3/4</sup> using binary sigmoid loss.</td>
    </tr>
    <tr>
      <td>Hierarchical Softmax</td>
      <td>Replaces flat |V|-way softmax with a Huffman binary tree reducing complexity to O(log |V|).</td>
    </tr>
    <tr>
      <td rowspan="2">Document Pooling &amp; Viz</td>
      <td>Mean Embedding Pooling</td>
      <td>Averages constituent word vectors into a fixed-size document vector; fast but loses word order and keyword sharpness.</td>
    </tr>
    <tr>
      <td>PCA / t-SNE</td>
      <td>PCA extracts linear variance axes; t-SNE preserves local neighborhood probabilities for 2D semantic inspection.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 02-Text-Representation
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

Also runs seamlessly on Google Colab (zero auth required; downloads directly from Hugging Face Hub).

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/skipgram_metadata.json`.
