# 04-Named-Entity-Recognition

Enterprise multi-entity extraction engine benchmarking a token-memorization baseline, a PyTorch BiLSTM tagger, and fine-tuned `bert-base-cased` across 18 OntoNotes 5.0 entity classes.

## Dataset

- **Source:** Hugging Face `datasets` — `tner/ontonotes5`
- **Scale:** 76,714 sentences (59,924 train / 8,528 val / 8,262 test), 37 BIO tags across 18 entity types
- **Why it fits:** Goes far beyond 4-class CoNLL-2003 with `PERSON`, `ORG`, `GPE`, `MONEY`, `DATE`, `LAW`, `PRODUCT`, `EVENT`, etc.

## Topics Covered

- Token-level BIO tag alignment with WordPiece subwords (`-100` loss masking)
- Memorization lookup baseline (fit strictly on train)
- PyTorch BiLSTM sequence tagger
- Fine-tuned `bert-base-cased` token classifier
- Entity-level span F1 evaluation via `seqeval`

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

- `outputs/01_eda.png` — Sentence length distribution and entity-type frequency across 18 classes
- `outputs/02_eval.png` — Entity-level F1 comparison + per-entity breakdown
- `outputs/metrics.json` — Overall and per-entity precision, recall, and F1
- `models/tag_map.json` — Exact BIO label mapping for OntoNotes 5.0
