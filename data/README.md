# Data

All files are built by `scripts/build_data.py` with a fixed random seed.

| File | Rows | Source | Licence |
|---|---|---|---|
| `corpus.jsonl` | 1,204 paragraphs | SQuAD 2.0 dev set | CC BY-SA 4.0 |
| `qa_300.jsonl` | 200 answerable and 100 unanswerable questions | SQuAD 2.0 dev set | CC BY-SA 4.0 |
| `retrieval_2000.jsonl` | 2,000 answerable questions, none shared with `qa_300` | SQuAD 2.0 dev set | CC BY-SA 4.0 |
| `human_labels_600.jsonl` | 600 answers marked right or wrong by annotators | EVOUNA | Apache-2.0 |

- SQuAD 2.0: Rajpurkar, Jia and Liang, "Know What You Don't Know: Unanswerable Questions for SQuAD", 2018.
- EVOUNA: Wang et al., "Evaluating Open-QA Evaluation", NeurIPS 2023 Datasets and Benchmarks.

The human labels were made by the EVOUNA authors' annotators, not by this project.
Items the authors marked as improper questions are left out.
