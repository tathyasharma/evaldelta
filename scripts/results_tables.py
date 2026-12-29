"""Print the README result tables from the saved runs."""

from evaldelta.compare import compare_runs
from evaldelta.runner import load_run, metric

VERSIONS = {
    "smollm2": "Swap in SmolLM2 360M",
    "no_abstain": "Remove the instruction to decline",
    "k1": "Send 1 passage instead of 3",
    "hybrid": "Hybrid retrieval instead of BM25",
}


def share(run, name):
    values = metric(run, name).values()
    return f"{100 * sum(values) / len(values):.1f}%"


def scores(run):
    names = ("retrieval_hit", "answered_right", "declined_right", "correct")
    return " | ".join(share(run, n) for n in names)


def change(finding):
    r = finding.result
    return f"{100 * r.diff:+.1f} ({100 * r.low:+.1f} to {100 * r.high:+.1f})"


def generation():
    base = load_run("runs/baseline.json")
    print("| Version | Passage found | Answered right | Declined right | Correct overall | "
          "Change in correct (interval) | Verdict |\n|---|---|---|---|---|---|---|")
    print(f"| Baseline: Qwen2.5 0.5B, BM25, 3 passages | {scores(base)} | | |")
    for name, label in VERSIONS.items():
        run = load_run(f"runs/{name}.json")
        result = compare_runs(base, run)
        correct = next(f for f in result.findings if f.metric == "correct")
        print(f"| {label} | {scores(run)} | {change(correct)} | {result.verdict} |")


def retrieval():
    base = load_run("runs/retrieval_bm25.json")
    print("| Retriever | Passage found | Change (interval) | Verdict |\n|---|---|---|---|")
    print(f"| BM25 | {share(base, 'retrieval_hit')} | | |")
    for name, label in {"bm25_stop": "BM25 without stopwords", "dense": "Dense (MiniLM)",
                        "hybrid": "Hybrid of BM25 and dense"}.items():
        run = load_run(f"runs/retrieval_{name}.json")
        result = compare_runs(base, run)
        print(f"| {label} | {share(run, 'retrieval_hit')} | {change(result.findings[0])} | "
              f"{result.verdict} |")


if __name__ == "__main__":
    generation()
    print()
    retrieval()
