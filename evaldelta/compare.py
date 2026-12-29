"""Compare two runs and decide whether the candidate may ship.

Three verdicts, because "no significant difference" is not evidence of "no
difference":

FAIL          the interval is entirely below zero, and the loss could exceed the margin
PASS          the interval rules out a loss larger than the margin
INCONCLUSIVE  the test set is too small to tell; the report says how many cases would do
"""

from dataclasses import dataclass

from .runner import metric
from .stats import PairedResult, cases_needed, compare_paired

GATED = ("retrieval_hit", "correct")
DETAIL = ("retrieval_rr", "answered_right", "declined_right", "answer_f1")


@dataclass(frozen=True)
class Finding:
    metric: str
    result: PairedResult
    verdict: str  # PASS, FAIL, INCONCLUSIVE, or INFO for metrics that are not gated
    cases_needed: int | None = None


@dataclass(frozen=True)
class Comparison:
    baseline: dict
    candidate: dict
    margin: float
    confidence: float
    findings: list[Finding]
    changed: list[dict]

    @property
    def verdict(self) -> str:
        verdicts = {f.verdict for f in self.findings}
        return next(v for v in ("FAIL", "INCONCLUSIVE", "PASS") if v in verdicts)


def decide(result: PairedResult, margin: float) -> str:
    if result.low > -margin:
        return "PASS"
    return "FAIL" if result.high < 0 else "INCONCLUSIVE"


def compare_runs(baseline: dict, candidate: dict, margin: float = 0.05,
                 confidence: float = 0.95, gate: tuple[str, ...] = GATED) -> Comparison:
    for key in ("testset", "corpus_version"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"runs are not comparable: {key} differs")

    def shared(name):
        base, cand = metric(baseline, name), metric(candidate, name)
        ids = [i for i in base if i in cand]
        return [base[i] for i in ids], [cand[i] for i in ids]

    # Several gated metrics give several chances of a false alarm (Bonferroni).
    gated = [m for m in gate if shared(m)[0]]
    if not gated:
        raise ValueError("the runs share no gated metric")
    per_metric = 1 - (1 - confidence) / len(gated)

    findings = []
    for name in gated:
        result = compare_paired(*shared(name), confidence=per_metric)
        verdict = decide(result, margin)
        needed = None
        if verdict == "INCONCLUSIVE":
            # Smallest set that would detect a loss the size of the margin, given
            # how often these two versions disagree (at least one case assumed).
            disagreement = max(result.wins + result.losses, 1) / result.n
            needed = cases_needed(margin, max(disagreement, margin), alpha=1 - per_metric)
        findings.append(Finding(name, result, verdict, needed))
    for name in GATED + DETAIL:
        scores = shared(name)
        if scores[0] and name not in gated:
            findings.append(Finding(name, compare_paired(*scores, confidence=confidence), "INFO"))

    headline = "correct" if shared("correct")[0] else gated[0]
    return Comparison(baseline, candidate, margin, confidence, findings,
                      changed_cases(baseline, candidate, headline))


def changed_cases(baseline: dict, candidate: dict, name: str) -> list[dict]:
    """Cases whose pass/fail result flipped, regressions first."""
    base = {r["id"]: r for r in baseline["results"]}
    rows = []
    for after in candidate["results"]:
        before = base.get(after["id"])
        if before and before["scores"].get(name) != after["scores"].get(name):
            rows.append({"id": after["id"], "before": before, "after": after,
                         "worse": after["scores"][name] < before["scores"][name]})
    return sorted(rows, key=lambda r: not r["worse"])


def failure_breakdown(run_result: dict) -> dict[str, int]:
    """Say which stage lost each failed case, so the right part gets fixed."""
    counts = {"correct": 0, "passage not retrieved": 0, "passage found, answer wrong": 0,
              "should have declined": 0}
    for row in run_result["results"]:
        scores = row["scores"]
        if scores.get("correct", 0) == 1:
            counts["correct"] += 1
        elif "retrieval_hit" not in scores:
            counts["should have declined"] += 1
        elif scores["retrieval_hit"] == 0:
            counts["passage not retrieved"] += 1
        else:
            counts["passage found, answer wrong"] += 1
    return counts
