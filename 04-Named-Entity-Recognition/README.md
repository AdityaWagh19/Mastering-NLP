# 04 — Named Entity Recognition: BiLSTM vs. BERT on OntoNotes 5.0

Extracting structured entities from messy enterprise text requires solving both **classification** (entity type) and **exact boundary segmentation** across multi-word spans.
On **OntoNotes 5.0** (76,714 sentences across 18 entity classes and 37 BIO tags), this module benchmarks a train-only memorization baseline, a PyTorch BiLSTM sequence tagger, and fine-tuned `bert-base-cased` evaluated strictly with span-level `seqeval` F1.
**Headline result:** **BERT (`bert-base-cased`)** reached **`0.8458` Test Span F1** (`P = 0.8310`, `R = 0.8611` across `2,707` held-out spans), more than doubling the **Memorization Baseline** (**`0.4174`**) and jumping **+21.7 F1 points** over a scratch **BiLSTM** (**`0.6289`**) — topping `0.92+` on `GPE` and `PERSON` while rare `LAW` (`support=11`) highlights data-scarcity limits.

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `tner/ontonotes5` *(loads `refs/convert/parquet` automatically for `datasets>=3.0`)* |
| **Official Splits** | Train: 59,924 / Validation: 8,528 / Test: 8,262 sentences *(executed working cap: 8,000 train / 2,000 val / 2,000 test, `SEED = 42`; set `None` for full run)* |
| **Text Domain** | Multi-genre enterprise corpus (newswire, broadcast conversations, web blogs, telephone transcripts, magazine text) |
| **Target / Task** | Token-level sequence labeling across 18 entity classes (`PERSON`, `ORG`, `GPE`, `LOC`, `DATE`, `TIME`, `MONEY`, `PERCENT`, `CARDINAL`, `ORDINAL`, `QUANTITY`, `LAW`, `PRODUCT`, `EVENT`, `WORK_OF_ART`, `FAC`, `NORP`, `LANGUAGE`) encoded as 37 BIO tags |
| **Key Linguistic Challenges** | Severe `O`-class dominance (~85%+ non-entity tokens), ambiguous boundaries (`WORK_OF_ART`, `ORG` vs. `PRODUCT`), nested/possessive forms, capitalization variance across web/speech genres, and WordPiece subword-to-word label alignment |

## 2. Theoretical Foundations

### 2.0 Overview

Named Entity Recognition (NER) frames span extraction as structured **token classification**: given tokens $(w_1, \dots, w_T)$, predict a coherent sequence of tags $(y_1, \dots, y_T)$ encoding both entity **boundaries** and **types**. Unlike sentence classification, decisions at neighboring positions are tightly coupled — predicting `I-ORG` right after `B-PERSON` is structurally invalid.

### 2.1 Tagging Schemes: BIO (IOB2) vs. BILOU / BIOES (Syllabus Context)

- **BIO / IOB2** *(used in OntoNotes 5.0 / this notebook)*: `B-<TYPE>` starts an entity, `I-<TYPE>` continues it, and `O` marks tokens outside any entity (e.g., *New* `B-GPE`, *York* `I-GPE`, *City* `I-GPE`).
- **BILOU / BIOES** *(Begin, Inside, Last, Outside, Unit)*: Adds explicit `L-` (end of multi-token span) and `U-` (single-token entity) tags. Creates sharper boundary supervision at the cost of expanding the tag space from $2E + 1$ to $4E + 1$ labels.

### 2.2 Memorization Lookup Baseline

- **How it works:** Records each token's most frequent BIO tag observed in the training split and returns `O` for unseen tokens.
- **Advantages:** Trivial, instantaneous, sets a realistic floor quantifying how much performance comes from pure lexical memorization (e.g., `"United"`, `"Monday"`).
- **Disadvantages:** Zero context awareness (cannot tell *Apple* the company from *apple* the fruit) and fails completely on unseen entities.
- **When to use:** Always as a sanity-check baseline before training neural taggers.

### 2.3 BiLSTM & BiLSTM-CRF (Syllabus Context)

- **How it works:** A BiLSTM maps each token to forward and backward contextual hidden states $h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]$ and projects to **emission scores** $P_{t, y}$ across all tags.
  - **Independent Softmax** *(implemented in notebook)* predicts each token independently via cross-entropy loss.
  - **CRF Extension (BiLSTM-CRF)** *(syllabus standard)* adds a trainable tag-transition matrix $A_{y_{t-1}, y_t}$ and scores the *entire* sequence jointly:

$$S(\mathbf{x}, \mathbf{y}) = \sum_{t=1}^{T} \bigl(P_{t, y_t} + A_{y_{t-1}, y_t}\bigr), \qquad P(\mathbf{y} \mid \mathbf{x}) = \frac{\exp S(\mathbf{x}, \mathbf{y})}{\sum_{\tilde{\mathbf{y}}} \exp S(\mathbf{x}, \tilde{\mathbf{y}})}$$

    Training computes the partition function via the **Forward algorithm**; inference decodes the globally optimal valid tag path via the **Viterbi algorithm** in $O(T \cdot |\mathcal{Y}|^2)$.
- **Advantages:** BiLSTM captures surrounding syntax and casing patterns; adding a CRF layer explicitly eliminates illegal transitions (e.g., `O → I-DATE`).
- **Disadvantages:** Scratch word embeddings struggle with rare names/OOV entities; slower sequential recurrence than Transformer self-attention.
- **When to use:** Resource-constrained/CPU NER or domain corpora where strict hard-transition decoding boosts boundary precision.

### 2.4 Fine-Tuned BERT Token Classifier & Subword-to-Label Alignment

- **How it works:** Passes the word-tokenized sentence through **`bert-base-cased`** (keeping capitalization cues critical for proper nouns like *Will* vs. *will* or *US* vs. *us*), producing contextual token embeddings feeding a linear token-classification head (`nn.Linear(768, 37)`).
- **Subword-to-Label Alignment:** Because WordPiece splits words (e.g., `"Washington"` → `["Washing", "##ton"]`), we use **first-subword alignment**: assign the word's BIO tag strictly to its *first* subword token and assign `-100` (PyTorch `CrossEntropyLoss` ignore index) to continuation subwords and special tokens (`[CLS]`, `[SEP]`, `[PAD]`).
- **Advantages:** Massive pretrained entity knowledge handles rare/unseen names effortlessly; self-attention resolves long-range coreference and type ambiguity without hand-crafted gazetteers.
- **Disadvantages:** Requires alignment bookkeeping so metrics never double-count subwords; heavier GPU footprint; occasional illegal BIO transitions without a CRF head or post-processing validator.
- **When to use:** Production-grade enterprise NER with rich, fine-grained entity schemas.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["OntoNotes 5.0<br/>(76,714 sentences, 18 classes)"] --> B["EDA: Lengths & 18-Entity<br/>Counts (01_eda.png)"]
    B --> C["Official Disjoint Splits<br/>(Train / Val / Test)"]
    C --> D1["Token Tag Counter<br/>(Train Only)"]
    C --> D2["Cased Word Vocab<br/>(min_freq=2)"]
    C --> D3["WordPiece Cased Tokenizer<br/>+ -100 Subword Alignment"]
    D1 --> E1["Memorization<br/>Baseline"]
    D2 --> E2["2-Layer BiLSTM<br/>Tagger"]
    D3 --> E3["Fine-Tuned BERT<br/>(bert-base-cased)"]
    E1 & E2 & E3 --> F["Strict Span seqeval F1<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Model | Input Format | Key Hyperparameters | Output | Loss / Metric |
| :--- | :--- | :--- | :--- | :--- |
| `Memorization Baseline` | Raw cased token strings | Most-frequent tag per train token, default `O` | BIO tag sequence | `seqeval` Span Precision / Recall / F1 |
| `BiLSTM` | Train-only cased word IDs (`MAX_LEN=128`) | 2 layers, `emb=128`, `hidden=192`, `dropout=0.35`, `lr=2e-3`, 8 epochs | Per-token 37 logits | `CrossEntropyLoss(ignore_index=-100)` / `seqeval` F1 |
| `BERT (bert-base-cased)` | WordPiece IDs + first-subword aligned labels | `lr=3e-5`, `batch=16`, 3 epochs, `wd=0.01`, fp16 on CUDA | Per-subword 37 logits (decoded on non-`-100`) | `CrossEntropyLoss(ignore_index=-100)` / `seqeval` F1 |

### Key Design Choices

- **`bert-base-cased` instead of `uncased`:** Case is one of the strongest signals separating proper entities (*"Apple"*, *"Brown"*, *"US"*) from ordinary words (*"apple"*, *"brown"*, *"us"*).
- **Strict span-level `seqeval` F1 instead of token accuracy:** With ~85%+ `O` tokens, predicting `O` everywhere yields high accuracy but `0.0` F1. `seqeval` counts an entity correct *only* if both exact span boundaries and type match.
- **First-subword `-100` masking:** Prevents rare multi-piece entities from receiving disproportionate gradient weight or inflating span evaluation counts.
- **Official document-separated splits:** Prevents sentences from the same news article/transcript from leaking entities across train and test.

## 5. Complexity & Model Assumptions

| Model | Train Time Complexity | Decode Complexity | Max Seq Len | OOV Handling | Key Inductive Bias |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Memorization | $O(N \cdot T)$ | $O(T)$ | Unbounded | Default `O` | Context-independent lexical tag prior |
| 2-Layer BiLSTM | $O(E \cdot N \cdot T \cdot h^2)$ | $O(T \cdot \|\mathcal{Y}\|)$ *(CRF: $O(T \cdot \|\mathcal{Y}\|^2)$)* | `128` (cfg) | `<unk>` token | Local syntactic context via gated recurrence |
| `bert-base-cased` | $O(E \cdot N \cdot (T^2 d + T d^2))$ | $O(T^2 d)$ | Hard `512` (cfg `128`) | WordPiece subwords | Deep bidirectional attention + pretrained world entities |

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** OntoNotes 5.0 (`8,000` train / `2,000` val / `2,000` test, `2,707` test entity spans, `SEED = 42`, `seqeval` strict IOB2). Exact numbers pulled from `outputs/metrics.json`.

| Model | Val F1 | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: |
| **BERT (`bert-base-cased`)** | **0.8524** | **0.8310** | **0.8611** | **0.8458** |
| BiLSTM (2-layer, scratch) | 0.6177 | 0.6622 | 0.5988 | 0.6289 |
| Memorization Baseline | 0.4482 | 0.4020 | 0.4341 | 0.4174 |

### Why Did X Happen?

- **Why did BERT jump +21.7 F1 over BiLSTM (`0.8458` vs. `0.6289`) and +42.8 over Memorization (`0.4174`)?**
  NER requires recognizing unseen proper nouns (*people, companies, geopolitical entities*) and resolving contextual type ambiguity. A scratch BiLSTM trained on 8,000 sentences hits OOV names immediately (`recall = 0.5988`), whereas `bert-base-cased` brings rich pretrained entity knowledge + WordPiece subwords + capitalization cues (`recall = 0.8611`).
- **Why do `GPE` (`0.935`), `PERSON` (`0.927`), `PERCENT` (`0.899`), and `MONEY` (`0.888`) shine while `LAW` (`0.095`), `WORK_OF_ART` (`0.370`), `FAC` (`0.467`), and `PRODUCT` (`0.467`) lag?**
  The EDA histogram explains it directly: `PERSON`/`GPE`/`ORG`/`DATE` dominate OntoNotes with 10K–15K spans each, whereas `LAW` has only ~250 spans in the full dataset (`support = 11` in our test slice!) and spans like `WORK_OF_ART` are multi-word, inconsistently capitalized titles that suffer boundary errors under strict `seqeval` matching.
- **Overall macro vs. micro F1 gap (`0.7001` vs. `0.8458`):**
  Micro-F1 weights frequent entity types cleanly; the lower macro average underscores how rare classes (`LAW`, `PRODUCT`, `FAC`, `WORK_OF_ART`) pull unweighted performance down — motivating full-dataset training or targeted augmentation for rare schemas.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Inspect sentence length distribution (validating `MAX_LEN=128`) and class frequency across all 18 entity types. | Over 95% of sentences are under 60 tokens; extreme class skew spans from `~15,400` (`PERSON`/`GPE`) down to `<300` (`LANGUAGE`/`LAW`). | `MAX_LEN=128` avoids truncation; rare entity classes drive the tail difficulty seen at evaluation. |
| `02_eval.png` | Compare overall span Precision/Recall/F1 across all 3 models and break down per-entity F1 for BERT. | Massive step-function jump: Memorization (`0.417`) → BiLSTM (`0.629`) → BERT (`0.846`); right panel maps high-support classes (`GPE`, `PERSON`, `PERCENT`, `MONEY`) near `0.89–0.93` vs. rare `LAW` (`0.095`). | **`bert-base-cased` dominates OntoNotes NER**; data volume on rare classes (`LAW`, `WORK_OF_ART`) is the primary bottleneck. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `TRAIN_LIMIT` / `EVAL_LIMIT` (set `None` for full 59.9K OntoNotes train set), `MAX_LEN` (128 covers >95% of sentences), `learning_rate` (`2e-5`–`5e-5` for BERT), `num_train_epochs` (`3–4`), `min_freq` in BiLSTM vocab.
- **Failure Modes & Error Costs:** Truncation loses entities past `MAX_LEN`; **boundary errors** (e.g., missing leading `"The"` or trailing `"Inc."`) score 0 in strict `seqeval`; domain shift to PII/medical/legal docs drops F1 without targeted fine-tuning; nested entities are unrepresentable in flat BIO tagging.
- **Production Notes & Next Steps:** Add a **CRF layer** or BIO transition validator in post-processing; use overlapping chunking for long documents; consider **RoBERTa / DeBERTa-v3** or GLiNER for zero-shot new entity types; benchmark regex/gazetteer hybrids for regulated formats (SSN, dates, IBANs).

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why did we choose `bert-base-cased` instead of `bert-base-uncased` for NER?**
   Capitalization directly disambiguates proper nouns from common words (*"Mark"* vs. *"mark"*, *"Apple"* vs. *"apple"*). Lowercasing throws away this high-precision feature.
2. **Why set continuation subword labels to `-100`?**
   PyTorch's `CrossEntropyLoss` ignores `-100` by default, keeping one loss contribution per original word and guaranteeing decoded predictions align 1-to-1 with word-level gold BIO tags during `seqeval`.
3. **Why does strict `seqeval` F1 give a much lower number than token-level accuracy?**
   Token accuracy is inflated by ~85% trivial `O` tokens, whereas `seqeval` awards credit only when the *entire multi-token span boundary and entity label* match exactly.

### General Topic Interview Questions

1. **How do BIO and BILOU tagging schemes differ?**
   BIO uses Begin, Inside, Outside ($2E+1$ tags). BILOU adds Last and Unit tags ($4E+1$ tags), giving models explicit end-of-span and single-word cues at higher label sparsity.
2. **Why add a CRF layer on top of a BiLSTM (BiLSTM-CRF)?**
   Independent softmax ignores dependencies between adjacent tags and can predict illegal transitions like `O → I-ORG`. A CRF models joint sequence likelihood via a transition matrix, using the Forward algorithm for training and Viterbi decoding at inference.
3. **Does BERT still benefit from a CRF layer for NER?**
   Self-attention already captures rich context, so BERT+Softmax is often strong, yet adding a CRF head typically adds ~0.3–1.0 F1 on small/noisy datasets or complex multi-token schemas by enforcing valid BIO paths.
4. **How do you debug suspiciously high NER validation F1 (~98%)?**
   Check for document-level split leakage (same paragraph in train/val), unintended scoring of `-100`/padding/continuation subwords, or reporting token accuracy instead of span-level `seqeval` F1.
5. **Why does flat BIO tagging fail on nested entities, and how do modern systems fix it?**
   BIO assigns exactly one label per token, so it cannot represent *"America"* (`GPE`) nested inside *"Bank of America"* (`ORG`). Span-based extractors (e.g., **GLiNER** scoring start-end pairs against entity prompts) handle overlapping/nested spans and even zero-shot entity schemas.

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
      <td rowspan="2">Tagging Schemes</td>
      <td>BIO / IOB2</td>
      <td>Uses <code>B-</code> (begin), <code>I-</code> (inside), and <code>O</code> (outside); 2E + 1 tags for E entity classes (37 in OntoNotes 5.0).</td>
    </tr>
    <tr>
      <td>BILOU / BIOES</td>
      <td>Adds <code>L-</code> (last) and <code>U-</code> (unit) tags for sharper multi-word boundaries at 4E + 1 tags.</td>
    </tr>
    <tr>
      <td rowspan="2">Subword Alignment</td>
      <td>First-Subword (<code>-100</code>)</td>
      <td>Labels only the first WordPiece token of each word; masks continuations and special tokens from loss and evaluation.</td>
    </tr>
    <tr>
      <td>All-Subword Voting</td>
      <td>Propagates labels to every subword piece and aggregates back to words via majority/first-tag voting at inference.</td>
    </tr>
    <tr>
      <td rowspan="2">Structured Decoding</td>
      <td>CRF Transition Matrix</td>
      <td>Scores valid/invalid tag-to-tag jumps jointly across the sentence rather than independently per token.</td>
    </tr>
    <tr>
      <td>Viterbi / Forward Alg.</td>
      <td>Dynamic programming: Forward computes exact partition function during training; Viterbi finds optimal path at inference.</td>
    </tr>
    <tr>
      <td rowspan="2">NER Evaluation</td>
      <td>Token-Level Accuracy</td>
      <td>Misleadingly high due to ~85% non-entity <code>O</code> tokens; ignores span integrity.</td>
    </tr>
    <tr>
      <td>Span-Level <code>seqeval</code> F1</td>
      <td>Strict IOB2 metric requiring exact match of both start/end boundaries and entity class label.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 04-Named-Entity-Recognition
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

GPU (e.g., Google Colab T4) is recommended for fine-tuning `bert-base-cased`. Adjust `TRAIN_LIMIT = None` and `EVAL_LIMIT = None` to run on the full 76.7K-sentence OntoNotes 5.0 benchmark.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/tag_map.json`.
