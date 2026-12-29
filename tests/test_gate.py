import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from evaldelta import cli
from evaldelta.compare import compare_runs, failure_breakdown
from evaldelta.models import HttpModel
from evaldelta.report import html
from evaldelta.simulate import simulate


def make_run(hits, name="r", version="v1"):
    return {
        "config": {"name": name, "testset": "unused"},
        "testset": {"name": "t", "version": version, "cases": len(hits)},
        "corpus_version": "c",
        "results": [{"id": str(i), "retrieved": ["d"],
                     "scores": {"retrieval_hit": float(h), "retrieval_rr": float(h)}}
                    for i, h in enumerate(hits)],
    }


def verdict(base, cand):
    return compare_runs(make_run(base), make_run(cand)).verdict


def test_three_verdicts():
    assert verdict([1] * 500, [1] * 500) == "PASS"
    assert verdict([1] * 500, [1] * 400 + [0] * 100) == "FAIL"
    # The same 100% score on 20 cases is not enough evidence to pass.
    assert verdict([1] * 20, [1] * 20) == "INCONCLUSIVE"


def test_a_real_but_tolerable_loss_passes():
    result = compare_runs(make_run([1] * 5000), make_run([1] * 4950 + [0] * 50))
    assert result.findings[0].result.high < 0
    assert result.verdict == "PASS"


def test_inconclusive_says_how_many_cases_are_needed():
    finding = compare_runs(make_run([1] * 20), make_run([1] * 18 + [0] * 2)).findings[0]
    assert finding.cases_needed > 100


def test_runs_on_different_test_sets_are_refused():
    with pytest.raises(ValueError, match="testset differs"):
        compare_runs(make_run([1, 0]), make_run([1, 0], version="v2"))


def test_the_gated_metrics_can_be_chosen():
    base, cand = make_run([1] * 500), make_run([1] * 500)
    for i, row in enumerate(base["results"]):
        row["scores"]["declined_right"] = float(i % 2)
    for row in cand["results"]:
        row["scores"]["declined_right"] = 0.0
    assert compare_runs(base, cand).verdict == "PASS"
    assert compare_runs(base, cand, gate=("declined_right",)).verdict == "FAIL"


def test_changed_cases_list_regressions_first():
    changed = compare_runs(make_run([0, 1, 1]), make_run([1, 0, 1])).changed
    assert [(r["id"], r["worse"]) for r in changed] == [("1", True), ("0", False)]


@pytest.mark.parametrize("cand, code", [([1] * 500, 0), ([0] * 500, 1), ([1] * 20, 2)])
def test_cli_exit_codes(tmp_path, capsys, cand, code):
    base = tmp_path / "base.json"
    other = tmp_path / "cand.json"
    base.write_text(json.dumps(make_run([1] * len(cand))))
    other.write_text(json.dumps(make_run(cand)))
    assert cli.main(["compare", str(base), str(other)]) == code
    allowed = cli.main(["compare", str(base), str(other), "--allow-inconclusive"])
    assert allowed == (0 if code == 2 else code)


def test_report_escapes_model_output():
    base, cand = make_run([1, 1]), make_run([1, 0])
    for r in base["results"] + cand["results"]:
        r["answer"] = "<script>alert(1)</script>"
    questions = {str(i): {"question": "q", "answers": ["x"], "gold_doc": "d"} for i in range(2)}
    page = html(compare_runs(base, cand), questions)
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_failures_are_blamed_on_the_right_stage():
    scores = [{"retrieval_hit": 1.0, "correct": 1.0}, {"retrieval_hit": 1.0, "correct": 0.0},
              {"retrieval_hit": 0.0, "correct": 0.0}, {"correct": 0.0}]
    counts = failure_breakdown({"results": [{"scores": s} for s in scores]})
    assert list(counts.values()) == [1, 1, 1, 1]


def test_gate_rarely_fails_a_version_that_is_no_worse():
    base, cand = [1] * 90 + [0] * 10, [1] * 80 + [0] * 10 + [1] * 10
    result = simulate(base, cand, n=100, trials=600, no_difference=True)
    assert result["FAIL"] < 0.05 < result["naive_reject"]


def test_http_model_speaks_the_openai_chat_format():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = json.dumps({"choices": [{"message": {"content": " Paris "}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    model = HttpModel(f"http://127.0.0.1:{server.server_port}/v1", "m")
    assert model.chat("sys", "user", 8) == "Paris"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["temperature"] == 0 and seen["body"]["max_tokens"] == 8
