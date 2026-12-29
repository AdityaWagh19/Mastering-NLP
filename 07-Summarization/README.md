# 07-Summarization

Multi-speaker dialogue summarizer contrasting extractive methods (Lead-K, TextRank) against abstractive sequence-to-sequence generation (fine-tuned `t5-small`) on everyday chat threads.

## Dataset

- **Source:** Hugging Face `datasets` — `knkarthick/samsum`
- **Scale:** 16,369 dialogues + human-written abstractive summaries (14,732 train / 818 val / 819 test)
- **Why it fits:** Conversational turn-taking, pronouns, and informal phrasing starkly expose the gap between copying turns (extractive) and synthesizing third-person summaries (abstractive).

## Topics Covered

- Lead-2 turns heuristic baseline
- Graph-based extractive summarization (TF-IDF cosine TextRank + PageRank)
- Fine-tuned abstractive summarization (`t5-small` via `Seq2SeqTrainer`)
- ROUGE-1 / ROUGE-2 / ROUGE-L evaluation & qualitative side-by-side summaries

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

- `outputs/01_eda.png` — Dialogue length, summary length, compression ratio, and turn counts
- `outputs/02_eval.png` — ROUGE-1 / ROUGE-2 / ROUGE-L comparison across all approaches
- `outputs/metrics.json` — Quantitative test ROUGE metrics
- `models/summarization_config.json` — Lightweight generation hyperparameters
