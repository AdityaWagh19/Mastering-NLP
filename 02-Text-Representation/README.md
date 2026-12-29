# 02-Text-Representation

Multi-category news embedding and similarity explorer comparing sparse (BoW, TF-IDF) and dense (Word2Vec CBOW & Skip-gram) text representations.

## Dataset

- **Source:** Hugging Face `datasets` — `heegyu/news-category-dataset` (mirror of `rishabhmisra/news-category-dataset` / Kaggle `rmisra/news-category-dataset`)
- **Scale:** 209,527 HuffPost headlines + short descriptions across 42 categories
- **Why it fits:** Broad topical vocabulary enables rich TF-IDF class keywords, Word2Vec analogies & nearest-neighbor exploration, and a clean linear-probe benchmark across sparse vs. dense features.

## Topics Covered

- Bag-of-Words (`CountVectorizer`) & sparsity analysis
- TF-IDF (`TfidfVectorizer`) unigrams + bigrams & discriminative class keywords
- Word2Vec CBOW (`gensim`) dense word & averaged document embeddings
- Word2Vec Skip-gram (`gensim`) analogies, nearest neighbors, & 2D PCA/t-SNE visualization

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

- `outputs/01_eda.png` — Category distribution, document lengths, and top vocabulary terms
- `outputs/02_eval.png` — Representation comparison (macro-F1 & sparsity/dimension) and 2D Skip-gram semantic map
- `outputs/metrics.json` — Accuracy, macro-F1, dimensionality, and top word analogies
- `models/skipgram_metadata.json` — Lightweight vocab/top-neighbor snapshot
