"""Enclosed volume and annual volume change.

The annual rate in percent per year is

    rate = 100 log(V_t / V_s) / (t - s)

where V_s is the volume of the observed first mesh and V_t the volume of the
predicted or observed last mesh. rate_summary gives the group mean of the
predicted and observed rates, the mean absolute error per subject, and the
recovered fraction, which is the predicted group mean over the observed one.
"""

from __future__ import annotations

import numpy as np


def signed_volume(meshes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the signed enclosed volume of closed triangle meshes [..., V, 3].

    It uses the divergence theorem: the sum over faces of a . (b x c) / 6.
    """
    x = np.asarray(meshes, dtype=np.float64)
    a = x[..., faces[:, 0], :]
    b = x[..., faces[:, 1], :]
    c = x[..., faces[:, 2], :]
    return np.einsum("...fi,...fi->...", a, np.cross(b, c)) / 6.0


def volume(meshes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the enclosed volume. It does not depend on the face orientation."""
    return np.abs(signed_volume(meshes, faces))


def annual_rate(
    source_volume: np.ndarray, target_volume: np.ndarray, years: np.ndarray
) -> np.ndarray:
    """Return 100 log(V_t / V_s) / years, in percent per year."""
    years = np.asarray(years, dtype=np.float64)
    if np.any(years <= 0):
        raise ValueError("the time between the two scans must be positive")
    log_target = np.log(np.asarray(target_volume, np.float64))
    log_source = np.log(np.asarray(source_volume, np.float64))
    return 100.0 * (log_target - log_source) / years


def rate_summary(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    """Summarise the rates of one group.

    Returns the group rate (mean predicted rate), the observed group rate,
    the mean absolute error per subject and the recovered fraction.
    """
    predicted = np.asarray(predicted, np.float64)
    observed = np.asarray(observed, np.float64)
    rate, truth = float(predicted.mean()), float(observed.mean())
    recovered = rate / truth if abs(truth) > 1e-12 else float("nan")
    return {
        "rate": rate,
        "observed_rate": truth,
        "error": float(np.abs(predicted - observed).mean()),
        "recovered": recovered,
        "n": int(len(predicted)),
    }
