# 03-Text-Classification

Fine-grained retail banking intent classifier benchmarking Multinomial Naive Bayes, PyTorch BiLSTM, and fine-tuned BERT across 77 distinct intents.

## Dataset

- **Source:** Hugging Face `datasets` — `PolyAI/banking77`
- **Scale:** 13,083 customer utterances (10,003 train / 3,080 test), 77 single-label intents
- **Why it fits:** Subtle semantic distinctions (e.g., *card swallowed* vs. *lost card*) highlight the progression from bag-of-words Naive Bayes → sequence-aware BiLSTM → contextual BERT.

## Topics Covered

- TF-IDF + Multinomial Naive Bayes baseline
- PyTorch BiLSTM classifier with train-only vocabulary & packed sequences
- Fine-tuned `bert-base-uncased` via Hugging Face `Trainer`
- Macro-F1 evaluation, per-intent error analysis, and qualitative failure inspection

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

- `outputs/01_eda.png` — Intent balance, utterance lengths, and top vocabulary terms
- `outputs/02_eval.png` — Model comparison (val/test accuracy & macro-F1) + hardest intents
- `outputs/metrics.json` — Detailed test metrics across all three architectures
- `models/label_map.json` — Lightweight id-to-intent label mapping
