# 03 — Text Classification: Naive Bayes vs. BiLSTM vs. BERT on Banking77

Fine-grained customer intent routing fails when models rely only on overlapping keywords (*"card swallowed"* vs. *"lost or stolen card"* vs. *"card arrival"*).
On **Banking77** (13,083 real retail-banking queries across 77 single-label intents), this module benchmarks a probabilistic bag-of-words baseline (Multinomial Naive Bayes), a recurrent sequence model (PyTorch BiLSTM), and a contextual Transformer (fine-tuned `bert-base-uncased`).
**Headline result:** **BERT (`bert-base-uncased`)** topped the official Banking77 test set (**0.8951 Acc / 0.8910 Macro-F1**), outperforming **BiLSTM** (**0.8708 / 0.8707**) and **Multinomial Naive Bayes** (**0.8477 / 0.8453**) — with nearly all remaining errors concentrated in semantically overlapping sibling intents and the rarest class (`virtual_card_not_working`, F1 `0.049`).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `PolyAI/banking77` |
| **Official Splits** | Train: 10,003 rows / Test: 3,080 rows (we carve a stratified 15% validation split from train → 8,502 Train / 1,501 Val / 3,080 Official Test) |
| **Text Domain** | Short, real-world customer-service banking chat queries |
| **Target / Task** | Single-label 77-class intent classification (`label` ∈ {0..76}, mapped to readable intent strings) |
| **Key Linguistic Challenges** | Fine-grained semantic overlap between sibling intents (e.g., *transfer fee* vs. *card payment fee*), short utterances (often < 15 words), class count (77 classes; random baseline ≈ 1.3%), and informal customer phrasing |

## 2. Theoretical Foundations

### 2.0 Overview

Text classification estimates a posterior distribution $P(y = c \mid \mathbf{x})$ over $C$ discrete classes and predicts $\hat{y} = \arg\max_c P(y = c \mid \mathbf{x})$. In NLP, modeling has progressed through three eras: **independent count models** (Naive Bayes), **sequential neural encoders** (RNN/LSTM/BiLSTM), and **bidirectional self-attention Transformers** (BERT).

### 2.1 Naive Bayes: Multinomial vs. Bernoulli (Syllabus Context)

- **How it works:** Applies Bayes' theorem with the conditional independence ("naive") assumption across tokens given the class $c$:
  $$\log P(c \mid \mathbf{x}) \propto \log P(c) + \sum_{t=1}^{|\mathcal{V}|} x_t \log P(w_t \mid c)$$
  - **Multinomial NB** *(used in notebook)* models token frequencies / TF-IDF weights with Lidstone/Laplace smoothing: $P(w_t \mid c) = \frac{N_{c,t} + \alpha}{N_c + \alpha |\mathcal{V}|}$.
  - **Bernoulli NB** models *binary presence/absence* of each word, explicitly penalizing words that are absent from the document — helpful on ultra-short texts where presence matters more than count.
  - Log-probabilities prevent floating-point underflow when multiplying small per-word probabilities.
- **Advantages:** Ultra-fast training ($O(N \cdot L)$), low memory, strong probabilistic baseline even with limited data, easily interpretable class log-likelihood ratios.
- **Disadvantages:** Ignores word order and negation (*"not working"* vs. *"working"*); miscalibrated probabilities due to violated independence assumption.
- **When to use:** Instant baseline, high-throughput CPU filtering, small labeled corpora.

### 2.2 Bidirectional LSTM (BiLSTM)

- **How it works:** Maps tokens to dense embeddings and processes the sequence both left-to-right and right-to-left using gated memory cells (forget $f_t$, input $i_t$, output $o_t$ gates) that preserve gradients via an additive cell state $c_t$:
  $$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f), \quad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$
  $$c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_c [h_{t-1}, x_t] + b_c), \quad h_t = o_t \odot \tanh(c_t)$$
  Concatenating the final forward and backward hidden states $[\overrightarrow{h}_T; \overleftarrow{h}_1]$ forms a sequence summary passed to a linear classifier over 77 intents. Packed sequences (`pack_padded_sequence`) avoid wasting computation on `<pad>` tokens.
- **Advantages:** Captures word order, local negation, and sequential phrasing; much lighter than Transformers.
- **Disadvantages:** Inherently sequential (harder to parallelize across timesteps); trains embeddings from scratch on small datasets (10K rows), limiting rare-word semantics.
- **When to use:** Medium-sized datasets with tight latency/memory budgets or streaming CPU/edge inference.

### 2.3 Fine-Tuned BERT (`bert-base-uncased`)

- **How it works:** Deeply bidirectional Transformer encoder (12 layers, 12 attention heads, $d=768$) pretrained with Masked Language Modeling (MLM) and Next Sentence Prediction (NSP). Multi-head self-attention dynamically contextualizes every token against every other token:
  $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
  For classification, the input is formatted as `[CLS] tokens [SEP]`, and the final `[CLS]` representation feeds a dropout + linear head fine-tuned end-to-end with cross-entropy loss and small learning rate ($3 \times 10^{-5}$).
- **Advantages:** Rich pretrained world & linguistic knowledge resolves polysemy and subtle intent paraphrasing even with only ~110 train examples per intent.
- **Disadvantages:** High GPU memory/compute requirement; quadratic attention $O(L^2)$; slower inference than linear/LSTM models without distillation (e.g., DistilBERT) or quantization.
- **When to use:** High-accuracy intent detection, sentiment/nuance classification, and low-shot-per-class taxonomies like Banking77.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Banking77 Official Splits<br/>(10,003 train / 3,080 test)"] --> B["EDA: Intent Balance,<br/>Lengths, Top Terms (01_eda.png)"]
    B --> C["Stratified Val Split<br/>(8,502 / 1,501 / 3,080)"]
    C --> D1["Train-Only TF-IDF<br/>(1-2 grams)"]
    C --> D2["Train-Only Vocab<br/>+ Padded IDs"]
    C --> D3["WordPiece Tokenizer<br/>(max_len=64)"]
    D1 --> E1["MultinomialNB<br/>(alpha=0.1)"]
    D2 --> E2["2-Layer BiLSTM<br/>(PyTorch)"]
    D3 --> E3["Fine-Tuned BERT<br/>(bert-base-uncased)"]
    E1 & E2 & E3 --> F["Macro-F1, Acc & Hardest Intents<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Model | Input Representation | Key Hyperparameters | Output | Loss / Primary Metric |
| :--- | :--- | :--- | :--- | :--- |
| `Naive Bayes (TF-IDF)` | Sparse TF-IDF unigrams + bigrams (`≤20K` features) | `alpha=0.1`, `sublinear_tf=True`, `min_df=2` | 77-class log-posterior | Analytical count likelihood / Macro-F1 & Acc |
| `BiLSTM` | Train-only word IDs (`max_len=64`, packed lengths) | 2 layers, `emb=128`, `hidden=128`, `dropout=0.3`, `AdamW(lr=2e-3)`, 15 epochs | 77 logits → argmax | `CrossEntropyLoss` / Val-selected best Macro-F1 |
| `BERT (bert-base-uncased)` | WordPiece IDs + attention mask (`max_len=64`) | `lr=3e-5`, `batch=32`, 4 epochs, `wd=0.01`, fp16 on CUDA | 77 logits from `[CLS]` head | `CrossEntropyLoss` / Macro-F1 & Acc |

### Key Design Choices

- **Keeping official test split untouched:** Carving validation from train guarantees strict apples-to-apples comparability with published Banking77 results.
- **Macro-F1 as primary metric:** Weights all 77 intents equally so a model cannot hide failures on rarer or harder intents behind high overall accuracy.
- **Smoothed `alpha=0.1` in MultinomialNB:** Default `alpha=1.0` over-smooths sparse TF-IDF weights on 77 fine-grained classes; `0.1` sharpens class posteriors.
- **`MAX_LEN=64`:** Banking queries are short chat messages — truncating at 64 tokens covers virtually all queries while cutting BERT memory and training time by >8× vs. 512.

## 5. Complexity & Model Assumptions

| Model | Train Time Complexity | Inference Latency (CPU/GPU) | Max Seq Len | OOV Handling | Key Inductive Bias |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MultinomialNB | $O(N \cdot L)$ | Sub-millisecond (CPU) | Unbounded | Ignored (`alpha` smoothing) | Conditional independence of words given intent |
| 2-Layer BiLSTM | $O(E \cdot N \cdot L \cdot h^2)$ | Low (CPU or GPU) | Soft (`64` padded) | Maps to `<unk>` | Sequential Markov-like gated memory |
| `bert-base-uncased` | $O(E \cdot N \cdot (L^2 d + L d^2))$ | Higher (GPU/ONNX preferred) | Hard limit `512` (cfg `64`) | WordPiece subwords | Fully connected pairwise attention + MLM pretraining |

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** Full official Banking77 splits (`8,502` train / `1,501` val / `3,080` official test, `SEED = 42`). Exact numbers pulled from `outputs/metrics.json`.

| Model | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **BERT (`bert-base-uncased`)** | **0.8841** | **0.8730** | **0.8951** | **0.8910** |
| BiLSTM (2-layer, scratch) | 0.8541 | 0.8549 | 0.8708 | 0.8707 |
| Naive Bayes (TF-IDF) | 0.8454 | 0.8238 | 0.8477 | 0.8453 |

### Why Did X Happen?

- **Why did BERT jump +4.57 Macro-F1 over Naive Bayes and +2.03 over BiLSTM?**
  Banking77 separates subtle paraphrased intents across 77 classes (*"Is it a good time to exchange?"* → `exchange_rate` vs. `exchange_charge`). Pretrained contextual self-attention resolves phrasing variations immediately, whereas MultinomialNB sees only unigram/bigram counts and scratch BiLSTM sees sparse token coverage (~110 samples/intent).
- **Why was `virtual_card_not_working` (F1 `0.049`) so much harder than every other intent (next lowest `0.667`)?**
  EDA shows 2 severely underrepresented intents with ~35–40 training examples (less than one-third of the average class count). Under unweighted cross-entropy and 4 epochs, BERT rarely predicts that tiny class, confusing it with neighboring `getting_virtual_card` / `get_disposable_virtual_card` intents.
- **Why do remaining errors look genuinely reasonable?**
  The top qualitative misclassifications (*"When will I get my card?"*, *"How long does a card delivery take?"*) are genuine annotation-boundary overlaps between `card_arrival` and `card_delivery_estimate` — textbook evidence that the model learned real semantic intent rather than spurious shortcuts.
- **Engineering catch during execution:** Removing `group_by_length=True` during `Trainer.predict(hf_te)` prevented length-based sample reordering so per-intent F1 bars and error examples align 1-to-1 with `test_df`.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Check intent count skew, query length tails (justifying `MAX_LEN=64`), and dominant banking keywords. | Most intents sit near 110–170 train rows, but 2 tiny outlier classes have ~35–40 rows; nearly all queries are under 40 words; `card`, `account`, `transfer`, `money` dominate TF-IDF. | `MAX_LEN=64` captures virtually all queries cleanly, while rare intents pose an imbalance hazard. |
| `02_eval.png` | Compare overall test Accuracy/Macro-F1 across all 3 families and spotlight the 12 lowest-F1 intents. | Clear monotonic climb from NB (`0.8453`) → BiLSTM (`0.8707`) → BERT (`0.8910`); right panel isolates `virtual_card_not_working` (`0.049`) far below every other intent (`0.667–0.827`). | **BERT leads across 77 intents**, and fixing class imbalance / sibling overlap is the #1 lever for further gain. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `alpha` (NB smoothing), `ngram_range` / `max_features` (TF-IDF); `emb_dim`, `hidden_dim`, `dropout`, `lr` (BiLSTM); `learning_rate` (`2e-5` to `5e-5`), `num_train_epochs` (`3–5`), `warmup_ratio`, `weight_decay`, and `max_length` (BERT).
- **Failure Modes & Error Costs:** Multi-intent utterances (*"I lost my card and got charged twice"*) violate single-label assumptions; misrouting fraud/stolen-card intents carries far higher business cost than routing FAQ intents; confident softmax over-confidence on out-of-scope queries.
- **Production Notes & Next Steps:** Add an **out-of-scope / fallback threshold** (or energy/temperature scaling) so unknown queries route to human agents. For low-latency serving, distill BERT → `DistilBERT` or `MiniLM` + INT8 ONNX quantization, and explore label-smoothing or `DeBERTa-v3` for top accuracy.

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why do we evaluate on Macro-F1 instead of just Accuracy?**
   Banking77 has 77 distinct intents; Macro-F1 averages F1 equally across every intent, exposing models that sacrifice hard/minority classes for slightly higher majority accuracy.
2. **Why does BERT dramatically outperform a BiLSTM trained from scratch on 10K queries?**
   With only ~110 examples per intent, a scratch BiLSTM sees sparse lexical coverage and struggles with synonyms. BERT brings billions of tokens of pretrained representations and WordPiece subwords that generalize across paraphrases immediately.
3. **Why use `pack_padded_sequence` in the PyTorch BiLSTM?**
   It prevents the recurrent cell from updating hidden states on trailing `<pad>` tokens, avoiding wasted FLOPs and polluted final states.

### General Topic Interview Questions

1. **Why is Naive Bayes called "naive", and why does it still work well for text?**
   It assumes all words are conditionally independent given the class. Even though language violates this strongly (e.g., *"New York"*), the *ranking* of class scores remains accurate enough for strong classification baselines.
2. **Why use log-probabilities in Naive Bayes?**
   Multiplying hundreds of probabilities < 1 causes floating-point underflow to `0.0`. Taking logs turns products into numerically stable sums.
3. **Compare Multinomial vs. Bernoulli Naive Bayes.**
   Multinomial NB uses word counts/TF-IDF weights (best for medium/long docs); Bernoulli NB uses binary presence/absence indicators and explicitly penalizes absent vocabulary terms (often strong on very short docs).
4. **How do LSTMs mitigate vanishing gradients in vanilla RNNs?**
   The additive cell state pathway controlled by forget/input gates creates a near-linear gradient highway across timesteps instead of repeated matrix multiplications through `tanh`.
5. **What is the role of `[CLS]` in BERT classification?**
   Self-attention aggregates sequence-wide context into the prepended `[CLS]` token's final hidden state, which is fed into a linear classification head (`nn.Linear(768, C)`).
6. **How would you choose between Naive Bayes, BiLSTM, and BERT for a high-volume real-time API?**
   Use TF-IDF + NB/LR for sub-ms CPU throughput and explainability; DistilBERT/quantized BERT on GPU/ONNX when nuanced accuracy justifies higher infra cost.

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
      <td rowspan="2">Naive Bayes</td>
      <td>Multinomial NB</td>
      <td>Models token frequency / TF-IDF counts with Lidstone/Laplace smoothing (<code>α</code>) for zero-probability handling.</td>
    </tr>
    <tr>
      <td>Bernoulli NB</td>
      <td>Models binary word presence/absence, explicitly penalizing non-occurring vocabulary terms.</td>
    </tr>
    <tr>
      <td rowspan="2">Recurrent Encoders</td>
      <td>LSTM Cell</td>
      <td>Uses forget, input, and output gates with an additive cell state to retain longer-range dependencies.</td>
    </tr>
    <tr>
      <td>BiLSTM</td>
      <td>Runs forward and backward LSTMs simultaneously, concatenating context from both directions.</td>
    </tr>
    <tr>
      <td rowspan="2">Transformer Classifier</td>
      <td>Self-Attention</td>
      <td>Computes pairwise token compatibility Softmax(QK<sup>T</sup> / √d<sub>k</sub>)V in parallel across the sequence.</td>
    </tr>
    <tr>
      <td><code>[CLS]</code> Pooling</td>
      <td>Feeds the final hidden representation of the leading <code>[CLS]</code> token into a task-specific linear head.</td>
    </tr>
    <tr>
      <td rowspan="2">Evaluation &amp; Calibration</td>
      <td>Macro-F1 vs. Accuracy</td>
      <td>Macro-F1 weights all 77 classes equally; Accuracy reflects overall fraction of exact matches.</td>
    </tr>
    <tr>
      <td>Temperature Scaling / Thresholding</td>
      <td>Post-hoc calibration to prevent overconfident wrong predictions and enable safe fallback routing.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 03-Text-Classification
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

GPU is strongly recommended (e.g., free Google Colab T4) for the BERT fine-tuning cell; Naive Bayes and BiLSTM run smoothly on CPU.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/label_map.json`.
