"""Statistical thresholds and uncertainty estimates for dashboard comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

BATTER_MIN_BALLS = {"t20i": 120, "odi": 300, "test": 600}
BOWLER_MIN_OVERS = {"t20i": 20, "odi": 30, "test": 50}
VENUE_MIN_MATCHES = 30
PRESSURE_MIN_SITUATIONS = 20


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    n: int


def minimum_batter_balls(format_name: str) -> int:
    return BATTER_MIN_BALLS.get(format_name, 120)


def minimum_bowler_overs(format_name: str) -> int:
    return BOWLER_MIN_OVERS.get(format_name, 20)


def proportion_interval(successes: int, trials: int, alpha: float = 0.05) -> Interval:
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("Require 0 <= successes <= trials and trials > 0.")
    lower, upper = proportion_confint(successes, trials, alpha=alpha, method="wilson")
    return Interval(successes / trials, float(lower), float(upper), trials)


def mean_interval(values: Any, alpha: float = 0.05) -> Interval:
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("At least one finite observation is required.")
    estimate = float(np.mean(sample))
    if sample.size == 1:
        return Interval(estimate, estimate, estimate, 1)
    margin = float(stats.t.ppf(1 - alpha / 2, sample.size - 1) * stats.sem(sample))
    return Interval(estimate, estimate - margin, estimate + margin, int(sample.size))


def compare_proportions(
    successes: tuple[int, int],
    trials: tuple[int, int],
) -> float:
    if any(n <= 0 for n in trials):
        raise ValueError("Both groups need at least one observation.")
    if any(k < 0 or k > n for k, n in zip(successes, trials)):
        raise ValueError("Each success count must be between zero and its group size.")
    if successes[0] == 0 and successes[1] == 0:
        return 1.0
    if successes == trials:
        return 1.0
    _, p_value = proportions_ztest(np.asarray(successes), np.asarray(trials))
    return float(p_value)


def compare_paired(first: Any, second: Any) -> float:
    first_values = np.asarray(first, dtype=float)
    second_values = np.asarray(second, dtype=float)
    if first_values.shape != second_values.shape or first_values.size < 2:
        raise ValueError("Paired comparisons require at least two aligned observations.")
    if not np.isfinite(first_values).all() or not np.isfinite(second_values).all():
        raise ValueError("Paired observations must be finite.")
    return float(
        stats.wilcoxon(first_values, second_values, alternative="two-sided", zero_method="zsplit").pvalue
    )


def adjust_pvalues(pvalues: Any, alpha: float = 0.05) -> np.ndarray:
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("At least one p-value is required.")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be finite and between zero and one.")
    _, adjusted, _, _ = multipletests(values, alpha=alpha, method="fdr_bh")
    return adjusted


def apply_player_threshold(
    frame: pd.DataFrame,
    format_column: str,
    sample_column: str,
    role: str = "batter",
) -> pd.DataFrame:
    """Keep only format/role groups meeting the proposal's minimum sample sizes."""
    if role not in {"batter", "bowler"}:
        raise ValueError("role must be 'batter' or 'bowler'.")
    minima = BATTER_MIN_BALLS if role == "batter" else BOWLER_MIN_OVERS
    required = frame[format_column].map(minima).fillna(minima["t20i"])
    return frame.loc[frame[sample_column] >= required].copy()
