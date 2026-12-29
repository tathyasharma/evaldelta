"""Render a comparison as Markdown (for CI logs) and as one self-contained HTML page."""

from html import escape

from .compare import Comparison, failure_breakdown

LABELS = {
    "retrieval_hit": "Right passage retrieved",
    "retrieval_rr": "Reciprocal rank of the passage",
    "correct": "Correct overall",
    "answered_right": "Answerable questions answered correctly",
    "declined_right": "Unanswerable questions declined",
    "answer_f1": "Answer token F1",
}
ICONS = {"PASS": "✓", "FAIL": "✕", "INCONCLUSIVE": "?", "INFO": "·"}


def percent(x: float) -> str:
    return f"{100 * x:.1f}%"


def points(x: float) -> str:
    return f"{100 * x:+.1f}"


def summary(c: Comparison) -> str:
    margin = f"{100 * c.margin:g} points"
    return {
        "PASS": f"Any loss on the gated metrics is smaller than {margin}.",
        "FAIL": "At least one gated metric dropped by more than chance explains.",
        "INCONCLUSIVE": f"The test set is too small to rule out a loss of {margin} or more.",
    }[c.verdict]


def rows(c: Comparison) -> list[list[str]]:
    out = []
    for f in c.findings:
        r = f.result
        note = f"{f.verdict}, needs about {f.cases_needed} cases" if f.cases_needed else f.verdict
        out.append([
            LABELS[f.metric], str(r.n), percent(r.baseline), percent(r.candidate),
            points(r.diff), f"{points(r.low)} to {points(r.high)}", f"{r.p_value:.3g}",
            f"{r.wins} / {r.losses}", note,
        ])
    return out


HEAD = ["Metric", "Cases", "Baseline", "Candidate", "Change (points)", "Interval",
        "p", "Better / worse", "Verdict"]


def markdown(c: Comparison) -> str:
    lines = [
        f"## {c.verdict}: {c.candidate['config']['name']} vs {c.baseline['config']['name']}",
        "", summary(c), "",
        "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD),
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows(c)]
    return "\n".join(lines) + "\n"


def forest_plot(c: Comparison) -> str:
    """One interval per metric around the no-change line, with the margin shaded."""
    left, width, row_height = 290, 430, 38
    ends = [abs(v) for f in c.findings for v in (f.result.low, f.result.high)]
    reach = 1.08 * max([c.margin * 1.5, *ends])
    height = row_height * len(c.findings) + 44

    def x(value: float) -> float:
        return left + width / 2 + value / reach * width / 2

    bottom = height - 40
    step = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if reach / s <= 5)
    ticks = [i * step for i in range(-int(reach / step), int(reach / step) + 1)]
    parts = [f'<rect class="margin" x="{x(-c.margin):.1f}" y="0" '
             f'width="{x(0) - x(-c.margin):.1f}" height="{bottom}"/>']
    for t in ticks:
        kind, label = ("grid", f"{100 * t:+.0f}") if t else ("zero", "0")
        parts.append(f'<line class="{kind}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="0" y2="{bottom}"/>'
                     f'<text class="tick" x="{x(t):.1f}" y="{bottom + 16}">{label}</text>')
    for i, f in enumerate(c.findings):
        r, y = f.result, row_height * i + row_height / 2
        tip = f"{LABELS[f.metric]}: {points(r.diff)} points, {points(r.low)} to {points(r.high)}"
        parts.append(
            f'<g class="{f.verdict}"><title>{escape(tip)}</title>'
            f'<rect class="hit" x="0" y="{y - row_height / 2}" width="{left + width}" '
            f'height="{row_height}"/>'
            f'<text class="name" x="{left - 14}" y="{y + 4}">{escape(LABELS[f.metric])}</text>'
            f'<line class="bar" x1="{x(r.low):.1f}" x2="{x(r.high):.1f}" y1="{y}" y2="{y}"/>'
            f'<circle cx="{x(r.diff):.1f}" cy="{y}" r="5"/></g>'
        )
    parts.append(f'<text class="tick" x="{x(0):.1f}" y="{bottom + 34}">'
                 "change in points (candidate minus baseline)</text>")
    return (f'<svg viewBox="0 0 {left + width + 20} {height}" role="img" '
            f'aria-label="Change per metric with intervals">{"".join(parts)}</svg>')


CSS = """
:root{--bg:#fff;--ink:#191919;--soft:#666;--line:#e7e7e7;--shade:#f3f3f3;--dot:#257de0;
--good:#0aac23;--warn:#fbb315;--bad:#dc3c3d}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;
--line:#303030;--shade:#262626;--dot:#338ced}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:960px;
margin:40px auto;padding:0 20px}
h1{font-size:24px;margin:0}h2{font-size:17px;margin:36px 0 8px}p{margin:6px 0;color:var(--soft)}
.verdict{border-left:6px solid;padding:4px 16px}.verdict b{font-size:20px}
.verdict.PASS{border-color:var(--good)}.verdict.FAIL{border-color:var(--bad)}
.verdict.INCONCLUSIVE{border-color:var(--warn)}
.scroll{overflow-x:auto}.cases td:nth-child(2){min-width:180px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line);
vertical-align:top;font-variant-numeric:tabular-nums}th{color:var(--soft);font-weight:500}
svg{width:100%;min-width:560px;font:13px system-ui,sans-serif}svg text{fill:var(--ink)}
.tick{fill:var(--soft)!important;text-anchor:middle;font-size:11px}.name{text-anchor:end}
.grid{stroke:var(--line)}.zero{stroke:var(--soft)}.margin{fill:var(--shade)}
.bar{stroke-width:2;stroke:var(--dot)}circle{fill:var(--dot);stroke:var(--bg);stroke-width:2}
.hit{fill:transparent}g:hover .hit{fill:var(--shade)}g:hover .bar{stroke-width:4}
.INFO .bar{stroke:var(--soft)}.INFO circle{fill:var(--soft)}
"""


def table(head: list[str], body: list[list[str]], kind: str = "num") -> str:
    cells = "".join(f"<th>{escape(h)}</th>" for h in head)
    lines = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in r) + "</tr>" for r in body)
    return f'<div class="scroll"><table class="{kind}"><tr>{cells}</tr>{lines}</table></div>'


def html(c: Comparison, questions: dict[str, dict], max_changed: int = 40) -> str:
    base, cand = c.baseline["config"]["name"], c.candidate["config"]["name"]
    has_answers = "answer" in c.candidate["results"][0]
    sections = [
        f"<h1>{escape(cand)} compared with {escape(base)}</h1>",
        f"<p>Test set {c.baseline['testset']['name']}, version {c.baseline['testset']['version']}, "
        f"{c.baseline['testset']['cases']} cases. Allowed loss {100 * c.margin:g} points, "
        f"{100 * c.confidence:g}% confidence.</p>",
        f'<div class="verdict {c.verdict}"><b>{ICONS[c.verdict]} {c.verdict}</b>'
        f"<p>{summary(c)}</p></div>",
        "<h2>Change per metric</h2><p>Blue metrics decide the verdict, grey ones explain it. "
        "The shaded band is the allowed loss. A gated metric passes when its whole interval "
        "stays to the right of the band's left edge.</p>",
        f'<div class="scroll">{forest_plot(c)}</div>',
        table(HEAD, rows(c)),
    ]
    if has_answers:
        before, after = failure_breakdown(c.baseline), failure_breakdown(c.candidate)
        sections += ["<h2>Where cases were lost</h2>",
                     table(["Outcome", base, cand],
                           [[k, str(before[k]), str(after[k])] for k in before])]

    worse = sum(r["worse"] for r in c.changed)
    sections.append(f"<h2>Cases that flipped</h2><p>{worse} got worse, "
                    f"{len(c.changed) - worse} got better. Showing up to {max_changed}, "
                    "regressions first.</p>")
    body = []
    for r in c.changed[:max_changed]:
        q = questions[r["id"]]
        shown = [r[side].get("answer") or ", ".join(r[side]["retrieved"])
                 for side in ("before", "after")]
        expected = " / ".join(q["answers"]) or "(should decline)"
        body.append(["worse" if r["worse"] else "better", q["question"],
                     expected if has_answers else q["gold_doc"], *shown])
    sections.append(table(["", "Question", "Expected", base, cand], body, kind="cases"))
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width">'
            f"<title>{escape(cand)} vs {escape(base)}</title><style>{CSS}</style>"
            + "".join(sections) + "</html>\n")
