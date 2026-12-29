"""How far can a small test set be trusted? Prints the README table.

Uses the 2,000-case retrieval runs: BM25 against dense retrieval, where the full
set shows a clear loss, and the same pair with that difference removed.
"""

from evaldelta.runner import load_run, metric
from evaldelta.simulate import simulate

base = metric(load_run("runs/retrieval_bm25.json"), "retrieval_hit")
cand = metric(load_run("runs/retrieval_dense.json"), "retrieval_hit")
pair = list(base.values()), [cand[i] for i in base]

print("| Cases | Real loss: score comparison ships it | Real loss: gate passes it | "
      "Real loss: gate fails it | No difference: score comparison blocks it | "
      "No difference: gate fails it |")
print("|---|---|---|---|---|---|")
for n in (20, 50, 100, 200, 500, 1000, 2000):
    real = simulate(*pair, n)
    null = simulate(*pair, n, no_difference=True)
    shown = (1 - real["naive_reject"], real["PASS"], real["FAIL"],
             null["naive_reject"], null["FAIL"])
    print(f"| {n} | " + " | ".join(f"{100 * v:.1f}%" for v in shown) + " |")
