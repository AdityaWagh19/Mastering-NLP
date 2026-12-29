# 08-Question-Answering

Abstention-aware extractive question answering system on SQuAD v2.0 comparing a TF-IDF sentence heuristic, a SQuAD v1.1-trained DistilBERT baseline (showing failure on unanswerable questions), and fine-tuned BERT-base with no-answer detection.

## Dataset

- **Source:** Hugging Face `datasets` — `rajpurkar/squad_v2`
- **Scale:** 142,192 QA pairs (130,319 train / 11,873 validation), including unanswerable questions
- **Why it fits:** Gold-standard extractive span QA benchmark requiring both accurate span extraction and calibrated abstention (`""`) when the context does not contain the answer.

## Topics Covered

- Lexical TF-IDF sentence-selection baseline
- Zero-shot DistilBERT QA baseline (`distilbert-base-cased-distilled-squad`)
- Fine-tuned `bert-base-uncased` with sliding-window chunking (`doc_stride=128`) and null-score abstention
- Exact Match (EM) & token-level F1 split across Answerable, Unanswerable, and Overall subsets

## Structure

- `walkthrough.ipynb` — End-to-end self-contained notebook (local Jupyter & Google Colab ready)
- `requirements.txt` — Python dependencies
- `.gitignore` — Ignores datasets, virtualenvs, caches, and large model weights

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

## Outputs

- `outputs/01_eda.png` — Answerable vs. unanswerable balance, context/question/answer length distributions
- `outputs/02_eval.png` — EM & F1 broken down by Overall, HasAns, and NoAns
- `outputs/metrics.json` — Detailed evaluation scores across all three QA systems
- `models/qa_config.json` — Lightweight decoding & abstention threshold metadata
