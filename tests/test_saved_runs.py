"""The committed runs must still match the committed data and the current scorer."""

from pathlib import Path

import pytest

from evaldelta.runner import load_run
from evaldelta.scoring import score_answer, score_retrieval
from evaldelta.testset import load_corpus, load_testset

RUNS = [p for p in sorted(Path("runs").glob("*.json")) if not p.name.startswith("judge")]


@pytest.mark.parametrize("path", RUNS, ids=lambda p: p.stem)
def test_saved_scores_can_be_recomputed(path):
    saved = load_run(path)
    testset = load_testset(saved["config"]["testset"])
    assert saved["testset"]["version"] == testset.version
    assert saved["corpus_version"] == load_corpus(saved["config"]["corpus"])[1]
    assert [r["id"] for r in saved["results"]] == [c.id for c in testset.cases]
    for row, case in zip(saved["results"], testset.cases, strict=True):
        expected = score_retrieval(row["retrieved"], case.gold_doc) if case.answerable else {}
        if "answer" in row:
            expected |= score_answer(row["answer"], case.answers)
        assert row["scores"] == expected
