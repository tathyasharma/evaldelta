import pytest

from evaldelta.retrieval import BM25
from evaldelta.scoring import abstained, contains_gold, score_answer, score_retrieval, token_f1
from evaldelta.testset import content_hash, load_testset


@pytest.mark.parametrize("answer, golds, expected", [
    ("It was the Eiffel Tower.", ["eiffel tower"], True),
    ("In 1763", ["176"], False),  # whole words only
    ("The Tower, Eiffel", ["Eiffel Tower"], False),
    ("Beyoncé", ["Beyoncé"], True),
    ("anything", ["the"], False),  # a gold answer that normalises to nothing never matches
])
def test_contains_gold(answer, golds, expected):
    assert contains_gold(answer, golds) is expected


def test_token_f1_uses_the_best_gold_answer():
    assert token_f1("red car", ["blue", "red bus"]) == pytest.approx(0.5)


def test_abstaining_is_right_only_when_there_is_no_answer():
    assert abstained("NOT FOUND.") and abstained("") and not abstained("Paris")
    assert not abstained("It was not founded in 1763")
    assert score_answer("not found", [])["correct"] == 1
    assert score_answer("Paris", [])["correct"] == 0
    assert score_answer("not found", ["Paris"])["correct"] == 0


def test_retrieval_scores():
    assert score_retrieval(["a", "b"], "b") == {"retrieval_hit": 1.0, "retrieval_rr": 0.5}
    assert score_retrieval(["a", "b"], "c") == {"retrieval_hit": 0.0, "retrieval_rr": 0.0}


def test_bm25_prefers_rare_words_and_short_documents():
    docs = {"a": "the cat sat", "b": "the dog sat", "c": "the cat " + "filler " * 50}
    index = BM25(docs)
    assert index.search("the cat", 3) == ["a", "c", "b"]
    assert index.search("dog", 1) == ["b"]


def test_testset_version_follows_content(tmp_path):
    rows = [{"id": "1", "question": "q", "answers": ["x"], "gold_doc": "d"}]
    assert content_hash(rows) != content_hash([rows[0] | {"answers": ["y"]}])
    path = tmp_path / "dup.jsonl"
    path.write_text('{"id":"1","question":"q","answers":[],"gold_doc":"d"}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_testset(path)
