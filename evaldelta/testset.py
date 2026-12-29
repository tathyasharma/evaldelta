"""Versioned test sets.

A test set is a JSONL file. Its version is a hash of its content, so two runs can
only be compared when they were scored on exactly the same cases.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    answers: tuple[str, ...]  # empty when the corpus does not answer the question
    gold_doc: str

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


@dataclass(frozen=True)
class TestSet:
    __test__ = False  # stop pytest from collecting this class

    name: str
    version: str
    cases: tuple[Case, ...]


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def content_hash(rows: list[dict]) -> str:
    canonical = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_testset(path) -> TestSet:
    rows = read_jsonl(path)
    cases = tuple(Case(r["id"], r["question"], tuple(r["answers"]), r["gold_doc"]) for r in rows)
    if len({c.id for c in cases}) != len(cases):
        raise ValueError(f"duplicate case ids in {path}")
    return TestSet(Path(path).stem, content_hash(rows), cases)


def load_corpus(path) -> tuple[dict[str, str], str]:
    rows = read_jsonl(path)
    return {r["id"]: r["text"] for r in rows}, content_hash(rows)
