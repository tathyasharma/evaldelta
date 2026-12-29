"""Run one configuration over a test set and save every per-case result."""

import json
import time
import tomllib
from pathlib import Path

from .models import load_model
from .retrieval import RETRIEVERS
from .scoring import score_answer, score_retrieval
from .testset import load_corpus, load_testset


def load_config(path) -> dict:
    with open(path, "rb") as f:
        config = tomllib.load(f)
    config.setdefault("name", Path(path).stem)
    return config


def build_prompt(question: str, passages: list[str]) -> str:
    blocks = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))
    return f"Passages:\n{blocks}\n\nQuestion: {question}\nAnswer:"


def run(config: dict, threads: int = 4, limit: int | None = None) -> dict:
    corpus, corpus_version = load_corpus(config["corpus"])
    testset = load_testset(config["testset"])

    options = dict(config["retrieval"])
    k = options.pop("k")
    retriever = RETRIEVERS[options.pop("kind")](corpus, **options)
    generation = config.get("generation")
    model = load_model(generation["model"], threads) if generation else None

    started, results = time.time(), []
    for case in testset.cases[:limit]:
        retrieved = retriever.search(case.question, k)
        row = {"id": case.id, "retrieved": retrieved, "scores": {}}
        if case.answerable:  # an unanswerable question has no passage that should be found
            row["scores"] |= score_retrieval(retrieved, case.gold_doc)
        if model:
            prompt = build_prompt(case.question, [corpus[d] for d in retrieved])
            row["answer"] = model.chat(generation["system"], prompt, generation["max_tokens"])
            row["scores"] |= score_answer(row["answer"], case.answers)
        results.append(row)

    return {
        "config": config,
        "testset": {"name": testset.name, "version": testset.version, "cases": len(results)},
        "corpus_version": corpus_version,
        "seconds": round(time.time() - started, 1),
        "results": results,
    }


def save_run(result: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_run(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metric(run_result: dict, name: str) -> dict[str, float]:
    """Scores for one metric, keyed by case id, for the cases where it applies."""
    return {r["id"]: r["scores"][name] for r in run_result["results"] if name in r["scores"]}
