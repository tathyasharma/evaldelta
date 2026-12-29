"""Check automatic scorers, including an LLM judge, against human labels.

A scorer is only worth gating on if it agrees with people. The labels come from
EVOUNA (Wang et al., 2023), where annotators marked QA answers right or wrong.
"""

import re

import numpy as np

from .scoring import contains_gold, exact_match, token_f1
from .stats import cohen_kappa

JUDGE_SYSTEM = (
    "You grade answers to questions. Compare the given answer with the reference answer. "
    "Reply with one word: yes if the given answer is correct, no if it is wrong."
)


def ask_judge(model, row: dict) -> bool:
    user = (
        f"Question: {row['question']}\nReference answer: {' or '.join(row['golds'])}\n"
        f"Given answer: {row['answer'][:600]}\nIs the given answer correct? yes or no:"
    )
    words = re.findall(r"[a-z]+", model.chat(JUDGE_SYSTEM, user, max_tokens=4).lower())
    return "yes" in words


def lexical_labels(rows: list[dict]) -> dict[str, list[bool]]:
    return {
        "exact match": [exact_match(r["answer"], r["golds"]) for r in rows],
        "token F1 >= 0.5": [token_f1(r["answer"], r["golds"]) >= 0.5 for r in rows],
        "contains gold answer": [contains_gold(r["answer"], r["golds"]) for r in rows],
        "always says correct": [True] * len(rows),
    }


def agreement(labels, human, resamples: int = 2000, seed: int = 0) -> dict:
    labels, human = np.asarray(labels, dtype=bool), np.asarray(human, dtype=bool)
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(human), len(human)) for _ in range(resamples)]
    low, high = np.quantile([cohen_kappa(labels[d], human[d]) for d in draws], [0.025, 0.975])
    return {
        "n": len(human),
        "accuracy": float((labels == human).mean()),
        "kappa": cohen_kappa(labels, human),
        "kappa_low": float(low),
        "kappa_high": float(high),
        "wrong_passed": int((labels & ~human).sum()),  # human said wrong, scorer said right
        "right_failed": int((~labels & human).sum()),
    }
