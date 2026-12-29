# 07 — Text Summarization: Extractive (TextRank) vs. Abstractive (T5) on SAMSum

Multi-speaker chat threads are full of turn-taking, slang, and first-person pronouns (*"I'll bring it"*), causing naive copy-based summarizers to produce fragmented, ambiguous snippets.
On **SAMSum** (16,369 messenger dialogues with human-written third-person summaries), this module contrasts a **Lead-2** heuristic, graph-based **TextRank**, and fine-tuned **`t5-small`** (Seq2Seq with beam search) evaluated with ROUGE-1, ROUGE-2, and ROUGE-L.
**Headline result:** **Fine-tuned `t5-small` (Abstractive)** dominated SAMSum dialogue summarization (**ROUGE-1 `0.4434` · ROUGE-2 `0.1967` · ROUGE-L `0.3612`**), nearly **tripling ROUGE-2** over **Lead-2** (`0.0679`) and quadrupling **TextRank** (`0.0492`) — proving why abstractive generation excels on multi-speaker chat threads.

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Source** | Hugging Face `datasets`: `knkarthick/samsum` |
| **Official Splits** | Train: 14,732 / Validation: 818 / Test: 819 dialogues *(executed working cap: 4,000 train / 250 val / 250 test, `SEED = 42`, `L=256/64`; set `None` for full run)* |
| **Text Domain** | Natural, multi-speaker English messenger-style conversations (2–30+ turns) |
| **Target / Task** | Dialogue-to-summary generation (`dialogue` → concise 3rd-person human `summary`) |
| **Key Linguistic Challenges** | Pronoun & coreference resolution (*"he"*, *"she"*, *"it"*), informal typos/emojis/laughter, speaker-name attribution, fragmented short turns, and high compression ratio (~4–6× shorter than source dialogue) |

## 2. Theoretical Foundations

### 2.0 Overview

Automatic summarization condenses a source text $X$ into a shorter summary $Y$ preserving key facts. **Extractive** methods select and concatenate existing sentences/turns directly (factually safe, often awkward on chats), whereas **abstractive** methods autoregressively *generate* fluent, paraphrased text conditioned on $X$ (human-like, but vulnerable to hallucination).

### 2.1 Lead-K Heuristic Baseline

- **How it works:** Simply copies the first $K$ turns/sentences verbatim (`Lead-2`). Strong on inverted-pyramid news articles (CNN/DailyMail), weak on dialogues where conclusions and decisions happen near the *end* of the thread.
- **Advantages:** Zero training, instant, sets an honest lower-bound floor.
- **Disadvantages:** Completely misses resolutions/plans agreed at the end of conversations.
- **When to use:** Quick baseline benchmark for any summarization task.

### 2.2 Extractive Summarization: TextRank

- **How it works:** Unsupervised graph algorithm adapted from Google's PageRank. Each turn/sentence is a node $V_i$; undirected edge weights $w_{ij}$ equal pairwise TF-IDF cosine similarity. Node importance is updated iteratively until convergence:

$$S(V_i) = (1 - d) + d \sum_{V_j \in \text{In}(V_i)} \frac{w_{ji}}{\sum_{V_k \in \text{Out}(V_j)} w_{jk}} S(V_j)$$

  with damping factor $d = 0.85$. Top-scoring turns are reordered chronologically.
- **Advantages:** Unsupervised, factually grounded (never invents facts), fast, transparent scoring.
- **Disadvantages:** On chat threads, central repeated banter (*"ok cool"*) can distort similarity; cannot convert 1st-person dialogue (*"I'm free at 7"*) into concise 3rd-person narrative (*"Anna is free at 7"*).
- **When to use:** Fact-critical summarization (legal/compliance) or unsupervised pipelines with zero labeled summaries.

### 2.3 Abstractive Seq2Seq: T5 vs. BART & Beam Search (Syllabus Context)

- **T5 (Text-to-Text Transfer Transformer)** *(used in notebook: `t5-small`)*: Unified encoder-decoder Transformer framing every NLP task as text-to-text via task prefixes (`"summarize: <dialogue>"`), pretrained with **span-corruption denoising** (masking contiguous spans with sentinel tokens).
- **BART** *(syllabus counterpart)*: Combines a BERT-like bidirectional encoder with a GPT-like autoregressive decoder, pretrained to reconstruct documents corrupted by masking, deletion, sentence permutation, and rotation — widely used in `facebook/bart-large-cnn` / `bart-large-cnn-samsum`.
- **Autoregressive Decoding & Beam Search:** At step $t$, the decoder emits $P(y_t \mid y_{<t}, X)$. Greedy decoding picks $\arg\max$ locally and can miss globally better phrasing. **Beam Search** (`num_beams=4`) tracks the top-$B$ partial hypotheses by cumulative log-probability:

$$\text{score}(Y) = \frac{1}{|Y|^\alpha} \sum_{t=1}^{|Y|} \log P(y_t \mid y_{<t}, X)$$

  where **length penalty** $\alpha$ prevents unfairly short outputs.
- **Advantages:** Rewrites pronouns into speaker names, synthesizes across turns, compresses aggressively, matches human style closely.
- **Disadvantages:** Higher compute cost; prone to **factual hallucination** (attributing an action to the wrong speaker or inventing dates/numbers); repetition loops without length/n-gram penalties.
- **When to use:** Conversational summaries, meeting recaps, ticket digests, and customer-facing executive briefs.

### 2.4 Evaluation Metrics: ROUGE vs. BERTScore (Syllabus Context)

- **ROUGE-N (Recall-Oriented Understudy for Gisting Evaluation):** Surface n-gram overlap F1/recall between candidate and reference summaries (`ROUGE-1` unigrams, `ROUGE-2` bigrams).
- **ROUGE-L:** Longest Common Subsequence (LCS) F1, rewarding fluency and word order without strict contiguity.
- **BERTScore** *(syllabus upgrade)*: Computes soft token-level cosine similarity using contextual embeddings (e.g., RoBERTa), rewarding valid paraphrases (*"canceled"* vs. *"called off"*) that exact n-gram ROUGE penalizes unfairly.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["SAMSum Dialogues<br/>(16.4K chats + summaries)"] --> B["EDA: Lengths, Turns,<br/>Compression (01_eda.png)"]
    B --> C["Official Splits<br/>(6K train / 400 val / 400 test)"]
    C --> D1["Lead-2 Heuristic<br/>(Baseline)"]
    C --> D2["TextRank Graph<br/>(TF-IDF + PageRank)"]
    C --> D3["Fine-Tuned t5-small<br/>(Seq2SeqTrainer + Beam=4)"]
    D1 & D2 & D3 --> E["ROUGE-1 / ROUGE-2 /<br/>ROUGE-L Scoring"]
    E --> F["Plots & Side-by-Side<br/>(02_eval.png, metrics.json)"]
```

## 4. Inputs & Outputs

| Model | Input Format | Key Hyperparameters | Output | Primary Metrics |
| :--- | :--- | :--- | :--- | :--- |
| `Lead-2 (Heuristic)` | Line-split dialogue turns | First 2 non-empty turns | Concatenated raw turns | `ROUGE-1`, `ROUGE-2`, `ROUGE-L` (F1) |
| `TextRank (Extractive)` | Line-split dialogue turns | TF-IDF cosine matrix + `nx.pagerank`, top 2 turns in chronological order | Extracted turns | `ROUGE-1`, `ROUGE-2`, `ROUGE-L` (F1) |
| `T5-small (Abstractive)` | `"summarize: " + dialogue` (`max_len=384`) | `lr=3e-4`, `batch=16`, 3 epochs, `num_beams=4`, `max_new_tokens=96`, fp16 on CUDA | Generated 3rd-person summary | `ROUGE-1`, `ROUGE-2`, `ROUGE-L` (F1) |

### Key Design Choices

- **SAMSum over news-only CNN/DailyMail:** News follows inverted-pyramid structure where Lead-3 artificially looks strong; multi-speaker dialogues showcase the true qualitative leap of abstractive Seq2Seq models.
- **`t5-small` fine-tuned directly:** Lightweight enough to fine-tune cleanly in minutes on a free Colab T4 while still teaching complete `Seq2SeqTrainer` + beam-search generation workflows.
- **Chronological reordering in TextRank:** Preserves conversational causality when joining the top-ranked turns.
- **Porter-stemmed ROUGE (`use_stemmer=True`):** Standardizes morphological variants during overlap evaluation so *"meeting"* matches *"meet"*.

## 5. Complexity & Model Assumptions

| Model | Train / Fit Complexity | Inference Complexity (per doc) | Max Seq Len | OOV Handling | Key Inductive Bias |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Lead-2 | $O(1)$ | $O(1)$ | Unbounded | Copies verbatim | Assumes key facts appear first (violated in chats) |
| TextRank | $O(T^2 + I \cdot T^2)$ per doc | Same (per-doc unsupervised) | Unbounded | Copies verbatim | Assumes central overlapping turns capture meaning |
| `t5-small` | $O(E \cdot N \cdot (L_x^2 + L_y^2 + L_x L_y) d)$ | $O(B \cdot L_y^2 d)$ (beam $B=4$) | `384` in / `96` out (cfg) | SentencePiece Unigram | Pretrained encoder-decoder span-denoising prior |

## 6. Experimental Results & Diagnostic Visualizations

> **Executed:** SAMSum (`4,000` train / `250` val / `250` test, `MAX_INPUT_LEN=256`, `MAX_TARGET_LEN=64`, `num_beams=4`, `SEED = 42`, `fp16=False` for T5 stability). Exact numbers pulled from `outputs/metrics.json`.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :--- | :---: | :---: | :---: |
| **T5-small (Abstractive)** | **0.4434** | **0.1967** | **0.3612** |
| Lead-2 (Heuristic) | 0.2788 | 0.0679 | 0.2234 |
| TextRank (Extractive) | 0.2375 | 0.0492 | 0.1941 |

### Why Did X Happen?

- **Why did `t5-small` jump +16.46 ROUGE-1 and nearly 3× ROUGE-2 over Lead-2 (`0.1967` vs. `0.0679`)?**
  Human SAMSum summaries rewrite first-person chat (*"I'll bring the cake"*) into concise third-person narrative (*"Lisa will bring the cake"*). Copying raw turns preserves speaker prefixes (`Anna: ...`) and pronouns, preventing multi-word bigram overlap (`ROUGE-2`).
- **Why did TextRank actually score *below* Lead-2 (`0.2375` vs. `0.2788` ROUGE-1)?**
  In multi-speaker messenger threads, turns are short, informal, and lexically sparse — so pairwise TF-IDF cosine similarity forms noisy, disconnected graphs where filler turns or echoed words outrank informative opening context. Lead-2 reliably captures who opens the conversation and what topic is introduced.
- **Why run `t5-small` with `fp16=False`?**
  Vanilla T5-v1.0 activations can overflow FP16 dynamic range and collapse to `NaN` loss; FP32 converged smoothly across 3 epochs (`eval_loss = 1.8096 → 1.7771`) with zero numerical instability.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `01_eda.png` | Verify dialogue/summary lengths, turn counts, and compression ratios to set `MAX_INPUT_LEN` and `MAX_TARGET_LEN`. | Most dialogues sit between 20–150 words (tail past 250 words is small), summaries cluster sharply at 8–30 words, turns span 3–30, and compression centers near `0.20×`. | `MAX_INPUT_LEN=256` and `MAX_TARGET_LEN=64` cover the vast majority of SAMSum conversations with minimal truncation. |
| `02_eval.png` | Compare ROUGE-1, ROUGE-2, and ROUGE-L F1 across extractive vs. abstractive systems. | `T5-small` towers above both baselines across every metric — especially `ROUGE-2` (`0.197` vs. `0.068` / `0.049`), while `TextRank` trails `Lead-2`. | **Abstractive Seq2Seq is essential for dialogue summarization**; extractive copying struggles badly with turn-taking and pronouns. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `TRAIN_LIMIT` (set `None` for all 14.7K dialogues), `MAX_INPUT_LEN` / `MAX_TARGET_LEN`, `learning_rate` (`1e-4`–`3e-4` for T5; `3e-5`–`5e-5` for BART), `num_beams` (`4–6`), `length_penalty`, and `no_repeat_ngram_size=3`.
- **Failure Modes & Error Costs:** **Hallucinated facts or swapped speaker names** (*"Alice paid Bob"* instead of *"Bob paid Alice"*) are far riskier in enterprise recaps than minor wording awkwardness; truncation past 384 tokens drops final decisions; ROUGE misses valid paraphrasing.
- **Production Notes & Next Steps:** Add **factual consistency checks** (e.g., NLI/AlignScore or LLM-as-judge), evaluate with **BERTScore** alongside ROUGE, enforce `no_repeat_ngram_size=3`, and upgrade to **`facebook/bart-base`** / **`google/flan-t5-base`** or hierarchical chunk-then-summarize for long meetings.

## 8. Interview / Viva Q&A

### Project-Specific Q&A

1. **Why is SAMSum harder for extractive summarization than news articles?**
   News places key facts in opening sentences (inverted pyramid), whereas messenger chats scatter key decisions across later turns with 1st-person pronouns that make no sense when copied verbatim.
2. **Why reorder TextRank's top turns chronologically?**
   Sorting by PageRank score alone scrambles timeline (*"Sounds good!"* before *"Wanna meet at 7?"*), destroying narrative coherence.
3. **Why use `length_penalty` in beam search?**
   Because summing negative log-probabilities penalizes longer sequences mathematically, unnormalized beam search biases toward overly terse summaries.

### General Topic Interview Questions

1. **Contrast T5 and BART architectures and pretraining.**
   Both are encoder-decoder Transformers. **T5** uses a unified text-to-text prefix interface and span-corruption denoising; **BART** pairs a bidirectional encoder with an autoregressive decoder trained on diverse text corruptions (masking, deletion, sentence permutation, rotation).
2. **Why prefer Beam Search over Greedy Decoding for summarization?**
   Greedy picks the single locally highest-probability token at each step, which can trap generation in suboptimal or repetitive phrasing. Beam search explores $k$ parallel hypotheses to find a higher global sequence likelihood.
3. **What are ROUGE's key limitations, and how does BERTScore fix them?**
   ROUGE measures exact surface n-gram overlap, unfairly penalizing valid synonyms/paraphrases. BERTScore aligns contextual embeddings via cosine similarity to capture semantic equivalence.
4. **How do you mitigate hallucinations in abstractive summarization?**
   Use grounding/constrained decoding, factuality-focused fine-tuning (DPO/RLHF or NLI-filtered training data), smaller temperature/beam penalties, or post-generation NLI verification against source spans.
5. **How would you summarize a 200-page report exceeding a model's context window?**
   Use structure-aware **overlapping chunking** (respecting headings/paragraphs) followed by **hierarchical map-reduce summarization**: summarize chunks in parallel, then synthesize intermediate summaries into a final brief — ideally with inline citations back to source chunks.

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
      <td rowspan="2">Summarization Paradigms</td>
      <td>Extractive (Lead-K / TextRank)</td>
      <td>Selects verbatim source turns/sentences via position or PageRank similarity graph; factually safe but fragmented on chats.</td>
    </tr>
    <tr>
      <td>Abstractive (Seq2Seq)</td>
      <td>Autoregressively generates new paraphrased text; handles pronouns &amp; compression but risks hallucination.</td>
    </tr>
    <tr>
      <td rowspan="2">Encoder-Decoder Models</td>
      <td>T5</td>
      <td>Frames every NLP task as text-to-text using task prefixes and SentencePiece Unigram; span-masking pretraining.</td>
    </tr>
    <tr>
      <td>BART</td>
      <td>Denoising autoencoder pairing BERT-style encoder with GPT-style autoregressive decoder; excels at generation.</td>
    </tr>
    <tr>
      <td rowspan="2">Decoding Strategies</td>
      <td>Greedy Search</td>
      <td>Picks highest-probability next token at every step; fast but prone to locally trapped/repetitive phrasing.</td>
    </tr>
    <tr>
      <td>Beam Search</td>
      <td>Maintains top-<i>B</i> cumulative log-probability hypotheses with length penalty <i>α</i> to avoid overly short outputs.</td>
    </tr>
    <tr>
      <td rowspan="3">Evaluation Metrics</td>
      <td>ROUGE-1 / ROUGE-2</td>
      <td>Exact unigram / bigram overlap F1/recall between generated and human reference summaries.</td>
    </tr>
    <tr>
      <td>ROUGE-L</td>
      <td>Longest Common Subsequence (LCS) F1 capturing non-contiguous phrase ordering.</td>
    </tr>
    <tr>
      <td>BERTScore</td>
      <td>Contextual embedding cosine-similarity metric rewarding semantic paraphrasing missed by exact ROUGE.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 07-Summarization
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

GPU (e.g., Google Colab T4) is recommended for fine-tuning `t5-small` and running batched beam-search inference. Set `TRAIN_LIMIT = None` for full 14,732-dialogue training.

**Generated Artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, and `models/summarization_config.json`.
