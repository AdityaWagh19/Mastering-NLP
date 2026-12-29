# 05-Topic-Modeling

ML research landscape and topic discovery comparing NMF (TF-IDF baseline), Latent Dirichlet Allocation (LDA), and BERTopic on machine learning paper abstracts.

## Dataset

- **Source:** Hugging Face `datasets` — `CShorten/ML-ArXiv-Papers`
- **Scale:** ~117,592 ML paper titles & abstracts (subsampled to 15,000 papers by default for fast iteration)
- **Why it fits:** Abstract-length technical text provides rich word co-occurrence for LDA coherence (`C_v`) and crisp semantic clusters for BERTopic (UMAP + HDBSCAN + c-TF-IDF).

## Topics Covered

- NMF on TF-IDF (lexical matrix-factorization baseline)
- Latent Dirichlet Allocation (`gensim` LDA) with `C_v` coherence evaluation
- BERTopic (`all-MiniLM-L6-v2` embeddings + UMAP + HDBSCAN + c-TF-IDF)
- Topic coherence (`C_v`), topic diversity, and held-out qualitative topic inspection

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

- `outputs/01_eda.png` — Abstract length distribution and top technical unigrams/bigrams
- `outputs/02_eval.png` — Coherence (`C_v`) & diversity comparison + top BERTopic clusters
- `outputs/metrics.json` — Topic modeling metrics and top keywords per topic
- `models/topic_keywords.json` — Lightweight exported topic keyword summaries
