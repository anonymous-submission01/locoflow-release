"""Seed averages, bootstrap intervals, paired Wilcoxon tests and the Holm correction.

Subjects are the unit of analysis. Errors are computed for each seed first,
and a subject's value is the mean over seeds. A table value is the mean over
subjects. Its spread is the standard deviation (ddof = 1) over seeds of the
mean of each seed.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import stats


def seed_mean_and_sd(per_seed: np.ndarray) -> tuple[float, float]:
    """Summarise a [seeds, subjects] array.

    Returns the mean over subjects of the seed averages, and the standard
    deviation over seeds of the subject mean of each seed.
    """
    per_seed = np.asarray(per_seed, dtype=np.float64)
    mean = float(per_seed.mean(axis=0).mean())
    if per_seed.shape[0] > 1:
        sd = float(np.std(per_seed.mean(axis=1), ddof=1))
    else:
        sd = 0.0
    return mean, sd


def bootstrap_mean_ci(
    values: Iterable[float], draws: int = 2000, seed: int = 12345
) -> tuple[float, float, float]:
    """Return the mean and the 2.5% and 97.5% quantiles of bootstrap means.

    Non-finite values are dropped first.
    """
    v = np.asarray(list(values), dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) < 2 or draws <= 0:
        return float(v.mean()), float("nan"), float("nan")

    resampled = np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))
    means = v[resampled].mean(axis=1)
    low, high = np.quantile(means, 0.025), np.quantile(means, 0.975)
    return float(v.mean()), float(low), float(high)


def wilcoxon_p(a: Iterable[float], b: Iterable[float]) -> float:
    """Return the two-sided p-value of the paired Wilcoxon signed-rank test of a - b.

    a and b hold the values of the same subjects in the same order. Zero
    differences are dropped.
    """
    a = np.asarray(list(a), np.float64)
    b = np.asarray(list(b), np.float64)
    if a.shape != b.shape:
        raise ValueError("paired values must align subject by subject")
    if len(a) < 2 or np.allclose(a - b, 0.0):
        return 1.0
    result = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(result.pvalue)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Return Holm-adjusted p-values over the given family of comparisons.

    The adjusted values never decrease with rank and are capped at 1.
    """
    order = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def paired_comparisons(
    reference: dict[str, float], others: dict[str, dict[str, float]]
) -> list[dict[str, float]]:
    """Compare a reference method with each other method on their shared subjects.

    Each argument maps subjects to values. Returns one row per method with
    the number of shared subjects, both means, the difference as a percentage
    of the other method's mean, the Wilcoxon p-value and the Holm-adjusted
    p-value over all methods given.
    """
    rows, raw = [], {}
    for name, values in others.items():
        shared = sorted(set(reference) & set(values))
        a = np.asarray([reference[k] for k in shared])
        b = np.asarray([values[k] for k in shared])
        raw[name] = wilcoxon_p(a, b)
        rows.append(
            {
                "method": name,
                "n": len(shared),
                "reference_mean": float(a.mean()),
                "method_mean": float(b.mean()),
                "difference_percent": float(100.0 * (a.mean() - b.mean()) / b.mean()),
                "p": raw[name],
            }
        )

    adjusted = holm(raw)
    for row in rows:
        row["p_holm"] = adjusted[row["method"]]
    return rows
