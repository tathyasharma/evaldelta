import numpy as np
import pytest

from evaldelta.stats import (
    agresti_min_interval,
    bootstrap_interval,
    cases_needed,
    cohen_kappa,
    compare_paired,
    mcnemar_exact,
)


@pytest.mark.parametrize("wins, losses, expected", [
    (0, 0, 1.0),
    (2, 0, 0.5),  # two extra passes out of twenty prove nothing
    (5, 0, 0.0625),  # 2 / 2**5
    (6, 0, 0.03125),
    (1, 9, 22 / 1024),  # 2 * (1 + 10) / 2**10
    (4, 4, 1.0),
])
def test_mcnemar_matches_hand_computed_values(wins, losses, expected):
    assert mcnemar_exact(wins, losses) == pytest.approx(expected)
    assert mcnemar_exact(losses, wins) == pytest.approx(expected)


def test_identical_results_still_leave_uncertainty():
    low, high = agresti_min_interval(0, 0, 20, 0.95)
    assert low < -0.05 and high > 0.05
    low, high = agresti_min_interval(0, 0, 2000, 0.95)
    assert -0.002 < low < 0 < high < 0.002


def test_interval_covers_the_true_difference_about_95_percent_of_the_time():
    rng = np.random.default_rng(1)
    p_win, p_loss, n, trials = 0.05, 0.12, 200, 4000
    draws = rng.multinomial(n, [p_win, p_loss, 1 - p_win - p_loss], size=trials)
    intervals = [agresti_min_interval(int(w), int(x), n, 0.95) for w, x, _ in draws]
    covered = np.mean([low <= p_win - p_loss <= high for low, high in intervals])
    assert 0.94 <= covered <= 0.97


def test_cases_needed_gives_the_promised_power():
    n = cases_needed(0.05, 0.2)
    rng = np.random.default_rng(2)
    draws = rng.multinomial(n, [0.075, 0.125, 0.8], size=1500)
    power = np.mean([mcnemar_exact(int(w), int(x)) < 0.05 for w, x, _ in draws])
    assert 0.75 <= power <= 0.85


def test_cases_needed_rejects_impossible_input():
    with pytest.raises(ValueError):
        cases_needed(0.3, 0.1)


def test_bootstrap_matches_normal_theory():
    delta = np.random.default_rng(3).normal(0.1, 1.0, 400)
    low, high = bootstrap_interval(delta, 0.95)
    half = 1.96 * delta.std() / 20
    assert low == pytest.approx(delta.mean() - half, abs=0.02)
    assert high == pytest.approx(delta.mean() + half, abs=0.02)


def test_compare_paired_picks_the_method_from_the_scores():
    assert "McNemar" in compare_paired([0, 1, 1], [1, 1, 0]).method
    assert "bootstrap" in compare_paired([0.2, 0.5, 1], [0.3, 0.5, 1]).method
    with pytest.raises(ValueError):
        compare_paired([1, 0], [1])


def test_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert cohen_kappa([1, 1, 1, 1], [1, 1, 0, 0]) == 0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
