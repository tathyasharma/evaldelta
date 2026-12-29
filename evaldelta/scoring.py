"""Per-case scores. Retrieval and generation are scored separately."""

import re
import string
from collections import Counter

ABSTAIN = "NOT FOUND"


def normalize(text: str) -> list[str]:
    """SQuAD normalisation: lower case, no punctuation, no articles."""
    text = "".join(c if c not in string.punctuation else " " for c in text.lower())
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def exact_match(answer: str, golds) -> bool:
    return any(normalize(answer) == normalize(g) for g in golds)


def contains_gold(answer: str, golds) -> bool:
    """True when a whole gold answer appears in the reply as consecutive words."""
    padded = f" {' '.join(normalize(answer))} "
    return any(normalize(g) and f" {' '.join(normalize(g))} " in padded for g in golds)


def token_f1(answer: str, golds) -> float:
    best, said = 0.0, normalize(answer)
    for gold in map(normalize, golds):
        shared = sum((Counter(said) & Counter(gold)).values())
        if shared:
            best = max(best, 2 * shared / (len(said) + len(gold)))
    return best


def abstained(answer: str) -> bool:
    return not answer.strip() or " ".join(normalize(ABSTAIN)) in " ".join(normalize(answer))


def score_retrieval(retrieved: list[str], gold_doc: str) -> dict[str, float]:
    rank = retrieved.index(gold_doc) + 1 if gold_doc in retrieved else None
    return {"retrieval_hit": float(rank is not None), "retrieval_rr": 1 / rank if rank else 0.0}


def score_answer(answer: str, golds) -> dict[str, float]:
    """One pass/fail score for every case, plus a detail score for its kind.

    Answerable question: pass when the gold answer is in the reply.
    Unanswerable question: pass when the model declines to answer.
    """
    if golds:
        correct = contains_gold(answer, golds) and not abstained(answer)
        return {
            "correct": float(correct),
            "answered_right": float(correct),
            "answer_f1": token_f1(answer, golds),
        }
    return {"correct": float(abstained(answer)), "declined_right": float(abstained(answer))}
