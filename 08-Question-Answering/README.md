# 08 — Question Answering: Abstention-Aware Extractive QA with BERT on SQuAD v2.0

A naive extractive QA model *always* extracts a span — even when a passage never answers the question — causing silent, confident hallucinations in production assistants.
On **SQuAD v2.0** (142,192 QA pairs including unanswerable adversarial questions), this module benchmarks a **TF-IDF sentence heuristic**, a SQuAD v1.1-trained **DistilBERT** baseline (exposing failure on `NoAns`), and fine-tuned **`bert-base-uncased`** with sliding-window chunking and `[CLS]` null-score abstention.
**Headline result:** *[Pending execution — run `walkthrough.ipynb` to populate exact Overall EM/F1, `HasAns` F1, and `NoAns` EM from `outputs/metrics.json`.]*

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `rajpurkar/squad_v2` |
| **Official Splits** | Train: 130,319 / Validation: 11,873 QA pairs *(article-disjoint; default reproducible cap: 15,000 train / 1,500 val; set `None` for full run)* |
| **Text Domain** | Encyclopedic Wikipedia passages paired with crowdsourced natural-language questions |
| **Target / Task** | Extractive span QA: predict exact contiguous character/token span from `context`, or empty string `""` when unanswerable |
| **Key Linguistic Challenges** | Adversarial **unanswerable questions** (~33% of train / ~50% of val) designed to resemble answerable ones, multi-sentence contexts requiring sliding-window chunking (`MAX_LEN=384, doc_stride=128`), exact span-boundary precision, and subword-to-character offset alignment |

## 2. Theoretical Foundations

### 2.0 Overview

Extractive Question Answering learns a pointer over a source context: given `(question, context)`, predict `(start_idx, end_idx)` identifying the shortest valid answer span — or abstain (`""`) when the answer is absent. Unlike abstractive QA (generative LLMs), extractive QA is strictly grounded in verbatim passage text, making citations auditable and minimizing fabricated facts.

### 2.1 TF-IDF Sentence-Selection Baseline

- **How it works:** Splits `context` into sentences, embeds `[question] + sentences` with TF-IDF, picks the highest cosine-similarity sentence, and abstains (`""`) if similarity falls below threshold `0.22`.
- **Advantages:** Zero training, instant, trivial abstention rule.
- **Disadvantages:** Returns *entire sentences* (low EM, bloated F1 denominator); fails when questions paraphrase words absent from the answer sentence.
- **When to use:** Fast lexical sanity-check floor before deploying neural readers.

### 2.2 Pretrained DistilBERT (SQuAD v1.1) — Why Abstention Training Matters

- **How it works:** `distilbert-base-cased-distilled-squad` is a 6-layer distilled Transformer fine-tuned exclusively on **SQuAD v1.1** (100% answerable questions).
- **Advantages:** Strong and fast span localization on answerable questions (`HasAns F1`).
- **Disadvantages:** Never trained to output "no answer" — therefore scores **~0% `NoAns EM`** on unanswerable SQuAD v2.0 questions, illustrating why dataset alignment is critical!
- **When to use:** Contrastive diagnostic baseline proving why v2.0 abstention supervision is essential.

### 2.3 Fine-Tuned BERT for SQuAD v2.0 (Span Heads + `[CLS]` Null-Answer Abstention)

- **How it works:** Packs `[CLS] question [SEP] context [SEP]` into `bert-base-uncased` with segment IDs separating question (`0`) from context (`1`). Two linear heads project every final hidden state $h_i$ into start and end logits ($s_i = \mathbf{w}_s^\top h_i$, $e_i = \mathbf{w}_e^\top h_i$):

$$P_{\text{start}}(i) = \frac{\exp(s_i)}{\sum_j \exp(s_j)}, \qquad P_{\text{end}}(j) = \frac{\exp(e_j)}{\sum_k \exp(e_k)}$$

  Training minimizes $\mathcal{L} = \frac{1}{2}\bigl(\text{CE}(s, y_{\text{start}}) + \text{CE}(e, y_{\text{end}})\bigr)$.
  - **Unanswerable handling:** Points both `start_positions` and `end_positions` to the **`[CLS]` token (index 0)**.
  - **Sliding-window chunking:** Long passages are split with `max_length=384` and `doc_stride=128`; chunks that don't contain the gold span also receive target `[CLS]`.
  - **Decoding & Abstention:** Compares the minimum null score across chunks ($s_0 + e_0$) against the best valid context span ($s_i + e_j, \, i \le j, \, j-i+1 \le 30$): abstain (`""`) if $\text{score}_{\text{null}} - \text{score}_{\text{span}} > \tau$.
- **Advantages:** Jointly solves exact span extraction and calibrated abstention; strictly grounded in passage text; handles long contexts without truncation loss.
- **Disadvantages:** Cannot synthesize answers spread across multiple non-contiguous sentences; requires tuning null threshold $\tau$ for precision/recall tradeoffs.
- **When to use:** Enterprise document QA, policy/contract readers, compliance assistants where unsupported answers are unacceptable.

### 2.4 Official Evaluation Metrics: Exact Match (EM) vs. Token-Level F1

Both metrics apply SQuAD string normalization (lowercase, strip punctuation, remove articles `a`/`an`/`the`, collapse whitespace):
- **Exact Match (EM):** Binary $1$ if normalized prediction equals any gold reference identically (or both are `""` on `NoAns`), else $0$.
- **Token-Level F1:** Bag-of-tokens harmonic mean between prediction and gold overlap:

$$\text{Precision} = \frac{|P \cap G|}{|P|}, \qquad \text{Recall} = \frac{|P \cap G|}{|G|}, \qquad \text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

  *(A high F1 with lower EM signals the model finds the right neighborhood but misses exact span boundaries by 1–2 words.)*

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["SQuAD v2.0<br/>(130K train / 11.9K val)"] --> B["EDA: HasAns vs NoAns<br/>& Lengths (01_eda.png)"]
    B --> C["Article-Disjoint Splits<br/>(15K train / 1.5K val)"]
    C --> D1["TF-IDF Sentence<br/>+ Threshold 0.22"]
    C --> D2["DistilBERT<br/>(SQuAD v1.1 Zero-Shot)"]
    C --> D3["Sliding Window (384, stride 128)<br/>+ Fine-Tuned BERT-base"]
    D3 --> E["CLS Null-Score Comparison<br/>(threshold = 0.0)"]
    D1 & D2 & E --> F["Overall EM/F1, HasAns F1,<br/>NoAns EM (02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Model | Input Format | Key Hyperparameters | Output | Metrics |
| :--- | :--- | :--- | :--- | :--- |
| `TF-IDF Heuristic` | Question + sentence-split context | `stop_words="english"`, cosine threshold `0.22` | Best sentence or `""` | Overall EM/F1, `HasAns F1`, `NoAns EM` |
| `DistilBERT (SQuAD v1)` | `(question, context)` via HF pipeline | Pretrained `distilbert-base-cased-distilled-squad` (no abstention) | Verbatim span (never `""`) | Overall EM/F1, `HasAns F1`, `NoAns EM` |
| `BERT-base (SQuAD v2)` | `[CLS] Q [SEP] C [SEP]` sliding windows | `max_len=384`, `doc_stride=128`, `lr=3e-5`, `batch=16`, 2 epochs, `τ=0.0` | Valid span or `""` via CLS diff | Overall EM/F1, `HasAns F1`, `NoAns EM` |

### Key Design Choices

- **Article-disjoint official validation split:** Guarantees zero Wikipedia paragraph/topic leakage between train and validation.
- **Including SQuAD v1.1 DistilBERT as Model 2:** Creates an unforgettable side-by-side demonstration of what happens when a model excels at extraction (`HasAns`) but was never taught to abstain (`NoAns ≈ 0%`).
- **Reporting `HasAns F1` and `NoAns EM` separately alongside Overall:** Prevents a model from masking weak extraction by abstaining on everything — or vice versa.
- **`offset_mapping` masked to `None` outside context segment (`seq_ids != 1`):** Guarantees decoded spans can *never* accidentally point into the question tokens!

## 5. Complexity & Model Assumptions

| Model | Train Time Complexity | Inference Complexity (per QA pair) | Max Seq Len | OOV Handling | Key Inductive Bias |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TF-IDF Heuristic | $O(1)$ per pair | $O(L)$ | Unbounded | Ignored | Exact lexical overlap identifies answer sentence |
| DistilBERT (v1.1) | Pretrained | $O(L^2 d)$ (6 layers) | `512` | WordPiece | Assumes *every* question has a span inside context |
| `bert-base-uncased` (v2.0) | $O(E \cdot N_{\text{chunks}} \cdot L^2 d)$ | $O(N_{\text{chunks}} \cdot L^2 d)$ | `384` / chunk (`stride=128`) | WordPiece | Single contiguous span or `[CLS]` null target |

## 6. Experimental Results & Diagnostic Visualizations

> **Status:** Not yet executed. Run `walkthrough.ipynb` to populate exact scores from `outputs/metrics.json` and render both diagnostic plots.

| Model | Overall EM (%) | Overall F1 (%) | HasAns F1 (%) | NoAns EM (%) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF Heuristic | *TBD* | *TBD* | *TBD* | *TBD* |
| DistilBERT (SQuAD v1) | *TBD* | *TBD* | *TBD* | *TBD* |
| BERT-base (SQuAD v2) | *TBD* | *TBD* | *TBD* | *TBD* |

### Why Did X Happen?

*Populate after running the notebook (e.g., contrast DistilBERT v1.1's `NoAns EM` collapse against BERT v2.0's balanced abstention, inspect gap between Overall F1 and Overall EM for boundary drift, and review qualitative answerable/unanswerable predictions).*

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Verify answerable vs. unanswerable split balance and passage/question/answer length distributions. | High `%` unanswerable confirms why abstention matters; passage lengths justify `doc_stride=128` sliding windows. | *TBD after execution* |
| `02_eval.png` | Compare Overall EM/F1 alongside `HasAns F1` and `NoAns EM` across all 3 models. | Look for DistilBERT's high `HasAns F1` paired with near-zero `NoAns EM`, vs. BERT v2.0 balancing both simultaneously. | *TBD after execution* |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `TRAIN_LIMIT` (set `None` for full 130K train set), `MAX_LEN=384`, `DOC_STRIDE=128`, `learning_rate` (`2e-5`–`5e-5`), `num_train_epochs` (`2–3`), `max_answer_len=30`, and **`NULL_THRESHOLD` ($\tau$)** (tune on a dev split to trade off false abstentions vs. false answers).
- **Failure Modes & Error Costs:** Unanswerable adversarial questions sharing high keyword overlap fool weak readers; in high-stakes domains (medical/legal/finance), **answering wrongly** is typically far worse than abstaining (`""`). Single-span head cannot handle multi-hop or yes/no questions without a separate head or RAG+LLM generator.
- **Production Notes & Next Steps:** Tune `NULL_THRESHOLD` via PR curve for your SLA; pair with a **Module 06 hybrid retriever** (BM25 + FAISS) to build full open-domain **Retrieve-and-Read** QA; upgrade reader backbone to `deepset/deberta-v3-base-squad2` for SOTA extractive accuracy.

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why do we use `doc_stride=128` sliding windows instead of plain truncation?**
   Plain truncation at 384 tokens silently cuts off answers located later in long Wikipedia passages; overlapping chunks guarantee every passage span appears completely inside at least one window.
2. **Why compare `min_null_score` across chunks rather than taking max null score?**
   If an answer appears in chunk 2 (low null score), chunk 1 (which doesn't contain it) will naturally have a high null score; using `min_null_score` only abstains when *no* chunk contains a confident answer span.
3. **Why mask `offset_mapping` to `None` where `seq_ids != 1`?**
   `seq_ids == 0` corresponds to the question and `None` to special tokens; masking them prevents decoding from ever extracting a span out of the question itself.

### General Topic Interview Questions

1. **What is the key difference between SQuAD v1.1 and SQuAD v2.0?**
   SQuAD v1.1 contains only answerable questions. SQuAD v2.0 adds >50,000 adversarial unanswerable questions requiring models to abstain cleanly by assigning probability to `[CLS]`.
2. **What are the output heads and loss of BERT for extractive QA?**
   Two linear projections over final hidden states predict per-token start logits and end logits. Training averages the Cross-Entropy losses for the true start and end indices.
3. **Why does SQuAD normalize strings before computing EM and F1?**
   Lowercasing, stripping punctuation/articles (`a`/`an`/`the`), and collapsing whitespace prevents penalizing trivial surface differences like `"The Eiffel Tower."` vs. `"eiffel tower"`.
4. **What does a high F1 paired with a significantly lower Exact Match indicate?**
   The model locates the right core entity/answer neighborhood but frequently drifts by 1–2 boundary tokens (e.g., predicting *"President Barack Obama"* instead of *"Barack Obama"*).
5. **How do you extend extractive QA to open-domain or multi-hop questions safely?**
   Use a **Retrieve-and-Read** pipeline (hybrid BM25 + dense retriever feeding top passages to a calibrated reader), loop iteratively for multi-hop bridge entities (capped at 2–3 hops), and enforce a calibrated confidence threshold (e.g., temperature scaling / AURC) to abstain rather than propagate errors.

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
      <td rowspan="2">QA Paradigms</td>
      <td>Extractive QA</td>
      <td>Predicts verbatim <code>(start, end)</code> span offsets from context; fast, grounded, and auditable.</td>
    </tr>
    <tr>
      <td>Abstractive QA</td>
      <td>Generates free-form answer tokens via Seq2Seq/LLM; handles multi-sentence synthesis but risks hallucination.</td>
    </tr>
    <tr>
      <td rowspan="2">Long-Context &amp; Alignment</td>
      <td>Sliding Window (<code>doc_stride</code>)</td>
      <td>Splits long contexts into overlapping 384-token chunks so answers near boundaries stay intact.</td>
    </tr>
    <tr>
      <td>Offset Mapping</td>
      <td>Maps WordPiece tokens back to exact character indices in raw text; masked outside context tokens.</td>
    </tr>
    <tr>
      <td rowspan="2">Unanswerable Handling</td>
      <td><code>[CLS]</code> Null Span</td>
      <td>Targets index 0 for both start and end positions whenever a chunk lacks the gold answer.</td>
    </tr>
    <tr>
      <td>Null Threshold (<i>τ</i>)</td>
      <td>Abstains (<code>""</code>) when <code>min_null_score − best_span_score &gt; τ</code>; tunable for SLA precision/recall.</td>
    </tr>
    <tr>
      <td rowspan="2">Evaluation Metrics</td>
      <td>Exact Match (EM)</td>
      <td>Strict binary 0/1 match after lowercase, punctuation, article, and whitespace normalization.</td>
    </tr>
    <tr>
      <td>Token-Level F1</td>
      <td>Harmonic mean of normalized bag-of-tokens overlap precision and recall; rewards partial boundary overlap.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 08-Question-Answering
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

GPU (e.g., Google Colab T4) is strongly recommended for fine-tuning `bert-base-uncased` on SQuAD v2.0. Set `TRAIN_LIMIT = None` and `EVAL_LIMIT = None` to run the full benchmark.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/qa_config.json`.
