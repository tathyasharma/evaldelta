"""Paired statistics for comparing two versions on the same test cases.

Every function takes per-case scores in the same case order. Pairing matters:
both versions saw the same questions, so most of the case-to-case noise cancels
and only the cases where the two versions disagree carry information.
"""

from dataclasses import dataclass
from math import ceil, comb, sqrt
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class PairedResult:
    n: int
    baseline: float
    candidate: float
    diff: float
    low: float  # confidence interval for diff
    high: float
    p_value: float
    wins: int  # cases where the candidate scored higher
    losses: int  # cases where the candidate scored lower
    method: str


def mcnemar_exact(wins: int, losses: int) -> float:
    """Two-sided exact McNemar p-value.

    If the versions were equally good, each disagreement would be a coin flip,
    so the number of wins follows Binomial(wins + losses, 0.5).
    """
    flips = wins + losses
    if flips == 0:
        return 1.0
    tail = sum(comb(flips, i) for i in range(min(wins, losses) + 1)) / 2**flips
    return min(1.0, 2 * tail)


def agresti_min_interval(wins: int, losses: int, n: int, confidence: float) -> tuple[float, float]:
    """Interval for a difference of paired proportions (Agresti and Min, 2005).

    A Wald interval after adding 0.5 to each cell of the 2x2 table. Unlike the
    bootstrap, it does not collapse to zero width when the versions never
    disagree. Twenty identical results do not prove that two versions are equal.
    """
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    total = n + 2
    diff = (wins - losses) / total
    se = sqrt((wins + losses + 1) - (wins - losses) ** 2 / total) / total
    return max(-1.0, diff - z * se), min(1.0, diff + z * se)


def bootstrap_interval(
    delta: np.ndarray, confidence: float, resamples: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-case differences."""
    rng = np.random.default_rng(seed)
    means = np.array(
        [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(resamples)]
    )
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def sign_flip_p_value(delta: np.ndarray, resamples: int = 5000, seed: int = 0) -> float:
    """Permutation test: under no difference, the sign of each delta is arbitrary."""
    rng = np.random.default_rng(seed)
    observed = abs(delta.sum())
    hits = 0
    for _ in range(resamples):
        signs = rng.choice((-1, 1), len(delta))
        hits += abs((signs * delta).sum()) >= observed - 1e-12
    return (hits + 1) / (resamples + 1)


def compare_paired(baseline, candidate, confidence: float = 0.95) -> PairedResult:
    base = np.asarray(baseline, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if base.shape != cand.shape or base.ndim != 1 or len(base) == 0:
        raise ValueError("need two non-empty score lists of equal length")

    delta = cand - base
    n, wins, losses = len(delta), int((delta > 0).sum()), int((delta < 0).sum())
    if np.isin(np.concatenate([base, cand]), (0.0, 1.0)).all():
        low, high = agresti_min_interval(wins, losses, n, confidence)
        p_value, method = mcnemar_exact(wins, losses), "Agresti-Min CI, exact McNemar"
    else:
        low, high = bootstrap_interval(delta, confidence)
        p_value, method = sign_flip_p_value(delta), "bootstrap CI, sign-flip test"
    return PairedResult(
        n, float(base.mean()), float(cand.mean()), float(delta.mean()),
        low, high, p_value, wins, losses, method,
    )


def cases_needed(
    effect: float, disagreement: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Test cases needed to detect a change of `effect` in a pass rate.

    `disagreement` is the share of cases where the two versions give different
    results. This is the usual normal approximation for McNemar's test.
    """
    effect = abs(effect)
    if not 0 < effect <= disagreement <= 1:
        raise ValueError("need 0 < effect <= disagreement <= 1")
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    root = z_alpha * sqrt(disagreement) + z_power * sqrt(disagreement - effect**2)
    return ceil((root / effect) ** 2)


def cohen_kappa(a, b) -> float:
    """Agreement between two sets of yes/no labels, corrected for chance."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = (a == b).mean()
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return 1.0 if expected == 1 else float((observed - expected) / (1 - expected))
