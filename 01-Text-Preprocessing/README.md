# 01-Text-Preprocessing

Real-world social support text normalization pipeline comparing tokenization, stemming, lemmatization, and subword segmentation on noisy customer-support tweets.

## Dataset

- **Source:** Kaggle CLI — `thoughtvector/customer-support-on-twitter`
- **Scale:** 2,811,774 tweets (subsampled to 50,000 rows by default for fast iteration)
- **Why it fits:** Authentic noise (`@mentions`, URLs, emojis, contractions, slang, typos, and rich morphology) makes vocabulary reduction, token retention, and speed tradeoffs measurable.

## Topics Covered

- Regex & social-aware tokenization (`TweetTokenizer`)
- Porter & Snowball stemming (`nltk`)
- POS-aware WordNet lemmatization (`nltk`) & spaCy lemmatization
- WordPiece subword tokenization (`bert-base-uncased`)
- Leakage-free preprocessing benchmark & artifact export

## Structure

- `walkthrough.ipynb` — End-to-end self-contained notebook (local Jupyter & Google Colab ready)
- `requirements.txt` — Python dependencies
- `.gitignore` — Ignores datasets, virtualenvs, caches, and large artifacts

## Quickstart

```bash
pip install -r requirements.txt
# Ensure ~/.kaggle/access_token, KAGGLE_API_TOKEN, or ~/.kaggle/kaggle.json is configured
jupyter notebook walkthrough.ipynb
```

## Outputs

Running `walkthrough.ipynb` generates:

- `outputs/01_eda.png` — Character/token length distributions, noise-artifact rates, and top n-grams
- `outputs/02_eval.png` — Vocab reduction, latency, and downstream TF-IDF baseline comparison
- `outputs/metrics.json` — Quantitative comparison of all preprocessing strategies
- `models/vocab_stats.json` — Lightweight summary of normalized train-only vocabulary
