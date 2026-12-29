# 01 — Text Preprocessing: Real-World Social Support Normalization Pipeline

Noisy customer-support text breaks naive NLP pipelines with `@mentions`, URLs, emojis, contractions, typos, and inflectional variants that inflate vocabulary size and OOV rates.
Using a deterministic 50,000-tweet balanced subsample of **Customer Support on Twitter** (2,811,774 rows via Kaggle CLI), this module benchmarks six tokenization, stemming, lemmatization, and subword pipelines end to end.
**Headline result:** **WordPiece (`bert-base-uncased`)** slashed train vocabulary by **79.94%** (`74,812 → 15,007`) and cut validation OOV from **8.13% → 0.44%**, while keeping stopwords & raw `@mentions` gave `01_baseline_whitespace` the top inbound probe score (**0.9695 Test Macro-F1**) — proving aggressive preprocessing must match the downstream task.

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Kaggle CLI: `thoughtvector/customer-support-on-twitter` (`twcs.csv`) |
| **Full Scale** | 2,811,774 tweets across 7 columns (`tweet_id`, `author_id`, `inbound`, `created_at`, `text`, etc.) |
| **Working Split** | Deterministic balanced subsample of 50,000 unique tweets → stratified 70% Train (35,000) / 15% Val (7,500) / 15% Test (7,500) |
| **Text Domain** | Multi-brand customer support conversations on Twitter (real user complaints & agent replies) |
| **Target / Task** | Normalization benchmark + binary inbound classification probe (`inbound`: `1` = customer, `0` = brand reply) |
| **Key Linguistic Challenges** | High rate of `@mentions`, shortened URLs, Unicode emojis, contractions (*"can't"*, *"won't"*), elongated spellings (*"sooo"*), slang, typos, capitalization noise, and short documents (< 280 chars) |

## 2. Theoretical Foundations

### 2.0 Overview

Text preprocessing maps raw Unicode strings $x \in \Sigma^*$ into discrete token sequences $\mathbf{t} = (t_1, t_2, \dots, t_L)$ drawn from a finite vocabulary $\mathcal{V}$. Its central engineering tradeoff is **variance reduction vs. information preservation**: collapsing morphological or formatting noise shrinks $|\mathcal{V}|$ and lowers out-of-vocabulary (OOV) rate, but overly aggressive normalization destroys negation, punctuation cues, entity casing, or semantic distinctions (e.g., *"university"* vs. *"universe"*).

### 2.1 Whitespace & Regex / Social-Aware Tokenization (`TweetTokenizer`)

- **How it works:** Whitespace splitting partitions on spaces (`x.lower().split()`), leaving attached punctuation (`"help!"`, `"$50,"`) inside tokens. Social-aware tokenization (`TweetTokenizer`) applies ordered regular expressions that preserve URLs, hashtags, handles, emoticons, and optionally collapse elongated character runs (`"heyyyy"` → `"heyyy"`). Our normalization layer further masks URLs (`<url>`), mentions (`<user>`), expands contractions, and demojizes Unicode emojis into descriptive tokens.
- **Advantages:** Fast ($O(n)$ in character length), interpretable, retains social cues (emoji sentiment, elongation) while standardizing high-cardinality tokens like URLs and usernames.
- **Disadvantages:** Still word-level — unseen typos or rare brand names become OOV tokens; regex rules require language-specific maintenance.
- **When to use:** Classical bag-of-words baselines, noisy social media/support logs, and lexicon-based sentiment or topic pipelines.

### 2.2 Stemming: Porter vs. Snowball

- **How it works:** Stemmers apply deterministic, cascaded suffix-stripping rewrite rules (Porter uses 5 sequential phases based on consonant-vowel measure $m$, e.g., `[C](VC)^m[V]`) to map inflected forms to a common root *stem* without consulting a dictionary. **Snowball (Porter2)** refines Porter's rules, handles edge cases more consistently, and supports multiple European languages.
- **Advantages:** Extremely fast, zero external lexicon memory, high vocabulary compression.
- **Disadvantages:** Produces non-words (*"studies"* → *"studi"*, *"happily"* → *"happili"*), suffers **over-stemming** (collapsing unrelated words like *"universe"* / *"universal"* → *"univers"*) and **under-stemming** (failing to merge *"alumnus"* / *"alumni"*).
- **When to use:** High-throughput search indexing, quick keyword matching, or CPU-bound baselines where readability of tokens is secondary.

### 2.3 Lemmatization (WordNet POS-Aware & spaCy)

- **How it works:** Lemmatizers combine morphological dictionaries and Part-of-Speech (POS) tags to recover the canonical dictionary **lemma**. For example, *"better"* (ADJ) maps to *"good"*, whereas *"saw"* maps to *"see"* (VERB) or *"saw"* (NOUN) depending on its syntactic context:

$$\text{lemma}(w, \text{POS}) = \arg\min_{l \in \mathcal{L}} \text{cost}_{\text{morph}}(w \to l \mid \text{POS})$$

- **Advantages:** Outputs valid, human-readable words; avoids conflating unrelated homographs; preserves interpretability for topic modeling and feature inspection.
- **Disadvantages:** Slower than stemming due to POS tagging and lexicon lookups; still vulnerable to typos and slang absent from the lexicon.
- **When to use:** Topic modeling (LDA/NMF), interpretable keyword analysis, legal/medical NLP, and downstream tasks sensitive to grammatical meaning.

### 2.4 Subword Tokenization: BPE vs. WordPiece vs. Unigram (Syllabus Context)

Modern neural models eliminate rigid word vocabularies by learning a bounded subword vocabulary ($|\mathcal{V}| \approx 30\text{K}\text{--}128\text{K}$) directly from a corpus:

| Algorithm | Merge / Pruning Criterion | Example Representation | Primary Models |
| :--- | :--- | :--- | :--- |
| **Byte-Pair Encoding (BPE)** | Iteratively merges the most **frequent** adjacent symbol pair $(a, b)$ | `"unbreakable"` → `["un", "break", "able"]` | GPT-2/3/4, RoBERTa, Llama |
| **WordPiece** *(trained/used in notebook)* | Iteratively merges the pair maximizing corpus **language-model likelihood** score: $\frac{\text{freq}(a,b)}{\text{freq}(a)\cdot\text{freq}(b)}$ | `"unbreakable"` → `["un", "##break", "##able"]` | BERT, DistilBERT, Electra |
| **Unigram LM** *(SentencePiece)* | Starts with a **large** candidate vocab and iteratively **prunes** subwords that least reduce corpus unigram log-likelihood $\sum \log P(t_i)$ | `["▁un", "break", "able"]` | T5, ALBERT, XLNet, mBART |

- **Advantages:** Virtually eliminates OOV (`<UNK>`), shares morphological roots across rare words and typos, and balances sequence length against embedding-table memory.
- **Disadvantages:** Splits familiar domain terms awkwardly if pretrained on general text; increases sequence length relative to word tokenization (higher attention cost).
- **When to use:** All pretrained Transformer pipelines (classification, NER, QA, summarization, LLMs).

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Twitter CSV<br/>(2.81M tweets)"] --> B["Clean & Stratified Subsample<br/>(50K tweets)"]
    B --> C["EDA & Noise Audit<br/>(01_eda.png)"]
    C --> D["Stratified Split<br/>(70/15/15)"]
    D --> E1["Whitespace<br/>Baseline"]
    D --> E2["Social Normalization<br/>+ TweetTokenizer"]
    D --> E3["Porter / Snowball<br/>Stemming"]
    D --> E4["POS-Aware WordNet<br/>Lemmatization"]
    D --> E5["BERT WordPiece<br/>Tokenizer"]
    E1 & E2 & E3 & E4 & E5 --> F["Train-Only TF-IDF<br/>+ Logistic Probe"]
    F --> G["Metrics & Visuals<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Pipeline Stage / Method | Input | Transform / Artifact | Output | Primary Evaluation Metric |
| :--- | :--- | :--- | :--- | :--- |
| `01_baseline_whitespace` | Raw tweet string | `text.lower().split()` | List of raw space-delimited tokens | Reference vocab size, OOV%, docs/s, Val Macro-F1 |
| `02_social_tweet_tokenizer` | Raw tweet string | URL/mention mask + contraction expand + demojize + `TweetTokenizer` + stopword filter | Normalized social tokens | Vocab reduction %, OOV%, docs/s, Val Macro-F1 |
| `03_porter_stemming` | Raw tweet string | Social tokens + `PorterStemmer` | Porter-stemmed tokens | Vocab reduction %, OOV%, docs/s, Val Macro-F1 |
| `04_snowball_stemming` | Raw tweet string | Social tokens + `SnowballStemmer("english")` | Snowball-stemmed tokens | Vocab reduction %, OOV%, docs/s, Val Macro-F1 |
| `05_wordnet_lemmatization` | Raw tweet string | Social tokens + `nltk.pos_tag` + `WordNetLemmatizer` | POS-aware dictionary lemmas | Vocab reduction %, OOV%, docs/s, Val Macro-F1 |
| `06_wordpiece_bert` | Raw tweet string | Social normalization + `bert-base-uncased` WordPiece | Fixed-vocab subword tokens (`##...`) | Vocab reduction %, OOV%, docs/s, Val Macro-F1 |

### Key Design Choices

- **Masking `@mentions` and URLs instead of deleting them:** Presence of a URL or handle signals brand replies (e.g., links to help pages), so replacing them with `<url>`/`<user>` cuts cardinality to 1 token without discarding signal.
- **Demojizing rather than stripping emojis:** Customer frustration/gratitude often lives exclusively in emojis (`😡`, `🙏`). Converting them to text tokens preserves sentiment for classical models.
- **Macro-F1 on a fixed `LogisticRegression` probe:** Fitting an identical linear probe strictly on train tokens isolates the *preprocessing* effect without conflating it with model capacity.
- **WordPiece alongside classical methods:** Demonstrates directly why Transformer subword vocabularies drop OOV rate near 0% even on noisy typos and slang.

## 5. Complexity & Model Assumptions

| Method | Time Complexity (per doc of length $n$) | Memory / Vocabulary Footprint | OOV Handling | Key Inductive Bias / Limit |
| :--- | :--- | :--- | :--- | :--- |
| Whitespace Split | $O(n)$ | Highest $\|\mathcal{V}\|$ (every typo/punctuation variant) | None (dropped/UNK) | Assumes spaces cleanly delimit semantic units |
| `TweetTokenizer` + Norm | $O(n)$ (compiled regex) | Moderate $\|\mathcal{V}\|$ | None for unseen typos | Assumes English contractions & social markers |
| Porter / Snowball Stemming | $O(n \cdot k)$ ($k$ avg word len) | Smallest word-level $\|\mathcal{V}\|$ | Collapses suffix variants only | Assumes English suffix regularity; ignores POS |
| WordNet Lemmatization | $O(n)$ + POS tagger pass | Moderate $\|\mathcal{V}\|$ + WordNet lexicon | Fails on slang/typos | Assumes valid dictionary tokens & accurate POS |
| BERT WordPiece | $O(n \cdot k)$ (longest-match) | Fixed 30,522 subword tokens | Decomposes to known subwords/chars | Pretrained on Wikipedia/Books; splits rare hashtags |

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** 50,000 balanced unique tweets (`SEED = 42`), held-out **Test Macro-F1 = 0.9695** (`01_baseline_whitespace`). Exact numbers pulled from `outputs/metrics.json`.

| Strategy | Train Vocab Size | Vocab Reduction (%) | Avg Tokens/Doc | Val OOV Rate (%) | Throughput (docs/s) | Val Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_baseline_whitespace` | 74,812 | 0.00% | 19.75 | 8.13% | 53,748.8 | **0.9663** |
| `06_wordpiece_bert` | **15,007** | **79.94%** | 29.71 | **0.44%** | 3,714.2 | 0.9556 |
| `02_social_tweet_tokenizer` | 22,917 | 69.37% | 10.79 | 3.26% | 976.1 | 0.9113 |
| `03_porter_stemming` | 17,955 | 76.00% | 10.79 | 2.62% | 3,116.8 | 0.9081 |
| `04_snowball_stemming` | 17,978 | 75.97% | 10.79 | 2.62% | 3,541.1 | 0.9081 |
| `05_wordnet_lemmatization` | 20,402 | 72.73% | 10.79 | 3.01% | 977.5 | 0.9066 |

### Why Did X Happen?

- **Why did `01_baseline_whitespace` beat every cleaned pipeline on Macro-F1 (`0.9663` vs. `0.9066–0.9113`)?**
  Our stopword-filtered pipelines (`02`–`05`) dropped pronouns (*"we"*, *"you"*, *"your"*, *"my"*, *"i"*) and masked `@mentions` to `<user>`. In customer-support Twitter, **brand replies disproportionately use *"we"* / *"your"* and tag customer handles**, while customers use *"i"* / *"my"* and tag brand handles! Removing stopwords and handles threw away the single strongest task signal.
- **Why did `06_wordpiece_bert` recover almost all F1 (`0.9556`) while cutting vocab by 79.94% and OOV by 94.6% (`8.13% → 0.44%`)?**
  `wordpiece_tokenize` kept stopwords (including pronouns!) and decomposed typos/rare words into known subwords — delivering both ultra-low OOV and strong classification signal at the cost of longer sequences (`29.71` vs. `19.75` avg tokens/doc).
- **Why did Porter & Snowball stemming tie (`0.9081` F1, `2.62%` OOV) and outperform lemmatization on speed (`3×` faster)?**
  Both rule-based stemmers run in pure suffix-rewrite loops without POS tagging; WordNet lemmatization adds Penn Treebank POS tagging per tweet (`977.5` docs/s vs. `3,541.1` docs/s) while producing cleaner dictionary lemmas (`20,402` vs. `17,955` vocab).
- **Practical lesson:** *Blindly applying "standard" stopword removal + stemming hurts pronoun- and entity-sensitive tasks.* Always benchmark preprocessing against a raw baseline on the actual downstream metric.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Quantify raw length skew, class balance, noise artifact prevalence, and top raw n-grams before choosing cleaning rules. | Tweets cluster tightly around 15–28 words; nearly 98% contain `@mentions`, ~39% contractions, ~24% URLs, ~6% emojis, ~5% hashtags. Top raw n-grams (`to`, `the`, `you`, `we`, `your`, `https co`) already reveal pronoun asymmetry. | Massive social noise exists, **and** raw pronouns/mentions carry strong inbound-vs-brand signal (`25,000` balanced per class). |
| `02_eval.png` | Compare all six strategies side by side on vocab compactness, validation OOV rate, and downstream macro-F1. | WordPiece achieves the shortest vocab & OOV bars (`15,007` / `0.44%`); stopword-filtered pipelines (`02`–`05`) drop ~5.5 F1 points compared to pronoun-preserving whitespace (`0.9663`) and WordPiece (`0.9556`). | **WordPiece delivers the best compression-OOV-F1 balance**; blind stopword removal drops key conversational pronouns. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `SAMPLE_SIZE` (scale from 50K to 250K+ for tighter rare-word stats), `min_df` / `max_features` in TF-IDF (controls tail noise vs. memory), `reduce_len=True` in `TweetTokenizer` (collapses character elongation), and custom `CONTRACTIONS` / `STOP_WORDS` lists (never blindly strip `"not"` / `"no"` for sentiment tasks).
- **Failure Modes & Error Costs:** Stripping negations flips sentiment; aggressive stemming conflates product names/acronyms; WordNet misses internet slang (`"dm"`, `"btw"`, `"thx"`); and English-only rules corrupt multilingual tweets.
- **Production Notes & Next Steps:** Cache compiled regexes, keep a versioned normalization step shared identically between training and serving (avoid train-serve skew), benchmark spaCy batched `nlp.pipe()` for faster lemmatization, and skip stemming/lemmatization entirely when feeding modern Transformers.

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why mask `@mentions` and URLs to `<user>` and `<url>` instead of deleting them?**
   Deleting them destroys a strong structural signal (brands frequently link help docs or reply to specific users), while leaving raw handles explodes vocabulary cardinality with single-occurrence tokens.
2. **Why fit TF-IDF and count vocab statistics strictly on `train_df`?**
   Fitting on the combined dataset leaks validation/test token frequencies and document-frequency weights (IDF), producing optimistically biased OOV rates and probe metrics.
3. **Why did we evaluate a WordPiece tokenizer in a classical TF-IDF probe?**
   It measures how subword segmentation affects sequence length, OOV rate, and downstream bag-of-subwords discriminability directly against word-level stemmers and lemmatizers.

### General Topic Interview Questions

1. **What is the core difference between stemming and lemmatization?**
   Stemming applies fast heuristic suffix-stripping rules and may output non-words (*"studies"* → *"studi"*); lemmatization uses morphological dictionaries and POS context to return valid dictionary roots (*"better"* → *"good"*, *"studies"* → *"study"*).
2. **When would you choose stemming over lemmatization?**
   When processing speed and aggressive recall matter more than grammatical exactness (e.g., inverted-index search expansion on CPU). Use lemmatization when semantic fidelity and readable features matter (topic modeling, QA, sentiment).
3. **How do Byte-Pair Encoding (BPE) and WordPiece differ?**
   Both iteratively merge subword pairs from a character seed vocabulary, but **BPE** merges the most *frequent* adjacent pair, while **WordPiece** merges the pair that maximizes corpus language-model likelihood (roughly $\text{freq}(a,b)/(\text{freq}(a)\text{freq}(b))$).
4. **Do modern LLMs like GPT-4 or Llama use stemming, lemmatization, or stopword removal?**
   No. Modern LLMs rely directly on subword tokenizers (BPE / byte-level BPE) so morphological variants share subword pieces while preserving punctuation, casing, negation, and stopwords essential for syntax and reasoning.
5. **What is the tradeoff of choosing a very large subword vocabulary size?**
   A larger vocabulary produces shorter token sequences (faster attention and more effective context length) but enlarges the embedding matrix and softmax output layer, increasing memory and parameter count.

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
      <td rowspan="3">Tokenization</td>
      <td>Whitespace / Regex</td>
      <td>Splits text on spaces or hand-crafted patterns; preserves punctuation rules like URLs, handles, and contractions via <code>TweetTokenizer</code>.</td>
    </tr>
    <tr>
      <td>Character-level</td>
      <td>Splits text into individual characters; zero OOV rate but very long sequences that dilute word-level meaning.</td>
    </tr>
    <tr>
      <td>Subword (BPE / WordPiece / Unigram)</td>
      <td>Learns frequent morpheme/character chunks balancing vocabulary size, sequence length, and near-zero OOV rate.</td>
    </tr>
    <tr>
      <td rowspan="2">Stemming</td>
      <td>Porter Stemmer</td>
      <td>Classic 5-phase English suffix-stripping rule cascade; fast and aggressive, prone to over-/under-stemming.</td>
    </tr>
    <tr>
      <td>Snowball (Porter2)</td>
      <td>Refined, cleaner version of Porter with consistent edge-case rules and multilingual support.</td>
    </tr>
    <tr>
      <td rowspan="2">Lemmatization</td>
      <td>WordNet (POS-aware)</td>
      <td>Dictionary lookup guided by Penn Treebank POS tags mapped to WordNet categories (noun, verb, adj, adv).</td>
    </tr>
    <tr>
      <td>Statistical / spaCy</td>
      <td>Combines contextual POS tagging with lookup/rule tables for fast batched lemmatization in pipelines.</td>
    </tr>
    <tr>
      <td rowspan="2">Subword Algorithms</td>
      <td>BPE vs. WordPiece</td>
      <td>Bottom-up merging: BPE picks highest pair frequency; WordPiece picks highest likelihood gain (uses <code>##</code> continuation prefix).</td>
    </tr>
    <tr>
      <td>Unigram LM</td>
      <td>Top-down pruning from a large seed vocabulary by removing tokens with smallest drop in unigram corpus log-likelihood.</td>
    </tr>
    <tr>
      <td rowspan="2">Normalization Metrics</td>
      <td>Vocabulary Reduction (%)</td>
      <td>Percentage drop in unique train tokens relative to raw whitespace baseline: 100 × (1 − |V| / |V<sub>raw</sub>|).</td>
    </tr>
    <tr>
      <td>OOV Rate (%)</td>
      <td>Fraction of validation tokens absent from the train-only vocabulary; measures generalization to unseen forms.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 01-Text-Preprocessing
pip install -r requirements.txt
# Configure Kaggle auth: KAGGLE_API_TOKEN env var, ~/.kaggle/access_token, or ~/.kaggle/kaggle.json
jupyter notebook walkthrough.ipynb
```

Or open `walkthrough.ipynb` directly in Google Colab — the setup cell auto-detects Colab, installs packages via `%pip`, and prompts you to upload Kaggle credentials if missing.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/vocab_stats.json`.
