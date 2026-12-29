# 06-Semantic-Search

Financial knowledge retrieval engine benchmarking lexical BM25 against dense sentence embeddings indexed with FAISS (`IndexFlatIP`, `IndexIVFFlat`, and `IndexHNSWFlat`) using true relevance judgments (`qrels`).

## Dataset

- **Source:** Hugging Face `datasets` — `BeIR/fiqa` (`corpus`, `queries`) + `BeIR/fiqa-qrels`
- **Scale:** 57,638 financial documents, 648 test queries, 1,706 relevance judgments
- **Why it fits:** Real human-labeled query–document pairs enable genuine IR evaluation (`Recall@10`, `MRR@10`, `nDCG@10`) and realistic ANN latency/accuracy tradeoffs.

## Topics Covered

- Lexical retrieval baseline (`BM25Okapi`)
- Dense bi-encoder embeddings (`sentence-transformers/all-MiniLM-L6-v2`)
- Exact cosine search via FAISS `IndexFlatIP`
- Approximate nearest neighbor search via FAISS `IndexIVFFlat` & `IndexHNSWFlat`
- IR evaluation: `Recall@10`, `MRR@10`, `nDCG@10`, and query latency (ms)

## Structure

- `walkthrough.ipynb` — End-to-end self-contained notebook (local Jupyter & Google Colab ready)
- `requirements.txt` — Python dependencies
- `.gitignore` — Ignores datasets, virtualenvs, caches, and large `.faiss` indices

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook walkthrough.ipynb
```

## Outputs

- `outputs/01_eda.png` — Document/query length distributions and relevant docs per query
- `outputs/02_eval.png` — Retrieval metrics (`Recall@10`, `MRR@10`, `nDCG@10`) vs. query latency
- `outputs/metrics.json` — Complete IR & latency benchmark results
- `models/retriever_config.json` — Lightweight index configuration & model metadata
