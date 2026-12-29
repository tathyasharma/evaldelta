"""How often does a small test set mislead? Resample real paired results to find out.

The full run is treated as the truth. Drawing n cases from it many times shows what
a team would have concluded from a test set of size n, under two decision rules:

naive  ship when the candidate's score is not lower than the baseline's
gate   the three-way verdict from compare.py
"""

import numpy as np

from .compare import decide
from .stats import compare_paired


def simulate(baseline, candidate, n: int, trials: int = 2000, margin: float = 0.05,
             no_difference: bool = False, seed: int = 0) -> dict[str, float]:
    """Share of trials ending in each decision when only n cases are available.

    With `no_difference`, each drawn case has its two scores swapped with
    probability one half. That keeps how often the versions disagree but makes
    them equally good, so every rejection is a false alarm.
    """
    base, cand = np.asarray(baseline, float), np.asarray(candidate, float)
    rng = np.random.default_rng(seed)
    tally = {"naive_reject": 0, "FAIL": 0, "PASS": 0, "INCONCLUSIVE": 0}
    for _ in range(trials):
        pick = rng.integers(0, len(base), n)
        b, c = base[pick], cand[pick]
        if no_difference:
            swap = rng.random(n) < 0.5
            b, c = np.where(swap, c, b), np.where(swap, b, c)
        tally["naive_reject"] += c.mean() < b.mean()
        tally[decide(compare_paired(b, c), margin)] += 1
    return {name: count / trials for name, count in tally.items()}
