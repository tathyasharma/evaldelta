"""Command line: run, compare, power, check-judge."""

import argparse
import json
import sys
from pathlib import Path

from .compare import DETAIL, GATED, compare_runs
from .judge import agreement, ask_judge, lexical_labels
from .report import html, markdown
from .runner import load_config, load_run, run, save_run
from .stats import cases_needed
from .testset import read_jsonl

EXIT = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}


def cmd_run(args) -> int:
    result = run(load_config(args.config), threads=args.threads, limit=args.limit)
    save_run(result, args.out)
    print(f"{args.out}: {result['testset']['cases']} cases in {result['seconds']}s")
    return 0


def cmd_compare(args) -> int:
    baseline = load_run(args.baseline)
    comparison = compare_runs(baseline, load_run(args.candidate), args.margin, args.confidence,
                              tuple(args.gate))
    print(markdown(comparison))
    if args.html:
        questions = {r["id"]: r for r in read_jsonl(baseline["config"]["testset"])}
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(html(comparison, questions), encoding="utf-8")
    code = EXIT[comparison.verdict]
    return 0 if code == 2 and args.allow_inconclusive else code


def cmd_power(args) -> int:
    n = cases_needed(args.effect, args.disagreement)
    print(f"{n} cases to detect a {100 * args.effect:g} point change with 80% power "
          f"when {100 * args.disagreement:g}% of cases differ")
    return 0


def cmd_check_judge(args) -> int:
    rows = read_jsonl(args.labels)
    human = [r["human"] for r in rows]
    scorers = lexical_labels(rows)
    if args.model:
        from .models import LocalModel

        model = LocalModel(args.model, args.threads)
        verdicts = {r["id"]: ask_judge(model, r) for r in rows}
        saved = {"judge": Path(args.model).stem, "labels": verdicts}
        Path(args.save).write_text(json.dumps(saved, indent=1) + "\n")
    for path in args.saved + ([args.save] if args.model else []):
        saved = json.loads(Path(path).read_text())
        scorers[f"LLM judge: {saved['judge']}"] = [saved["labels"][r["id"]] for r in rows]

    print("| Scorer | Agreement | Kappa (95% interval) | Wrong passed | Right failed |")
    print("|---|---|---|---|---|")
    for name, labels in scorers.items():
        a = agreement(labels, human)
        print(f"| {name} | {100 * a['accuracy']:.1f}% | {a['kappa']:.2f} "
              f"({a['kappa_low']:.2f} to {a['kappa_high']:.2f}) | "
              f"{a['wrong_passed']} | {a['right_failed']} |")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="evaldelta", description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("run", help="run one configuration over its test set")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, help="only the first N cases, for a smoke test")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("compare", help="gate a candidate run against a baseline run")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--margin", type=float, default=0.05, help="largest acceptable loss")
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--gate", nargs="+", default=GATED, choices=GATED + DETAIL, metavar="METRIC",
                   help=f"metrics that decide the verdict (default: {' '.join(GATED)})")
    p.add_argument("--html", help="also write an HTML report here")
    p.add_argument("--allow-inconclusive", action="store_true",
                   help="exit 0 when the test set is too small to decide")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("power", help="how many test cases a change needs")
    p.add_argument("--effect", type=float, required=True)
    p.add_argument("--disagreement", type=float, required=True)
    p.set_defaults(func=cmd_power)

    p = sub.add_parser("check-judge", help="score the scorers against human labels")
    p.add_argument("--labels", default="data/human_labels_600.jsonl")
    p.add_argument("--model", help="GGUF file to use as an LLM judge")
    p.add_argument("--save", default="runs/judge.json", help="where to save its labels")
    p.add_argument("--saved", nargs="*", default=[], help="saved judge labels to include")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=cmd_check_judge)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
