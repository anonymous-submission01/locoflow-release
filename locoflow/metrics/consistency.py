"""Composition and inverse defects of the codes, relative to the predicted change.

These are the Comp. and Inverse columns of Table 3. Take every pair of scans
i < j of a subject, with code z_i at age s, the age t of scan j and the
subject's diagnosis input d. Then

    change      = ||Phi(z_i, s, t) - z_i||
    composition = ||Phi(Phi(z_i, s, u), u, t) - Phi(z_i, s, t)||,   u = (s + t) / 2
    inverse     = ||Phi(Phi(z_i, s, t), t, s) - z_i||

Each defect is summed over all scan pairs of the evaluated subjects and
divided by the summed change. Multiplied by 100 it is the defect as a
percentage of the predicted change. The norms are taken in the standardised
code space.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from locoflow.model import CocycleNetwork


def scan_pairs(offsets: np.ndarray) -> np.ndarray:
    """Return every pair (i, j), i < j, of scans of one subject, as positions [P, 2]."""
    found = []
    for begin, end in zip(offsets[:-1], offsets[1:]):
        found.extend(itertools.combinations(range(int(begin), int(end)), 2))
    return np.asarray(found, dtype=np.int64).reshape(-1, 2)


def _summed_norm(difference: torch.Tensor) -> float:
    """Sum of the Euclidean norms of the rows, in float64."""
    return float(torch.linalg.vector_norm(difference, dim=1).double().sum())


@torch.no_grad()
def defects(
    model: CocycleNetwork,
    z: np.ndarray,
    ages: np.ndarray,
    labels: np.ndarray,
    offsets: np.ndarray,
    batch: int = 4096,
    dtype: torch.dtype = torch.float32,
) -> dict[str, float]:
    """Return the composition and inverse defects of one network on a set of subjects.

    The defects are fractions of the predicted change. z [N, m] holds the
    standardised codes, ages [N] the ages in years and labels [N] the
    diagnosis input of each scan. offsets [S + 1] marks the subject
    boundaries, with the scans of each subject sorted by age. Note that the
    network itself is cast to dtype.
    """
    model = model.to(dtype).eval()
    codes = torch.as_tensor(np.asarray(z), dtype=dtype)
    age = torch.as_tensor(np.asarray(ages, dtype=np.float64))
    label = torch.as_tensor(np.asarray(labels, dtype=np.float64), dtype=dtype)

    sums = {"change": 0.0, "composition": 0.0, "inverse": 0.0}
    pairs = scan_pairs(offsets)
    for start in range(0, len(pairs), batch):
        i = torch.as_tensor(pairs[start : start + batch, 0])
        j = torch.as_tensor(pairs[start : start + batch, 1])
        s, t, d = age[i], age[j], label[i]
        u = 0.5 * (s + t)

        direct = model(codes[i], s, t, d)
        composed = model(model(codes[i], s, u, d), u, t, d)
        returned = model(direct, t, s, d)

        sums["change"] += _summed_norm(direct - codes[i])
        sums["composition"] += _summed_norm(composed - direct)
        sums["inverse"] += _summed_norm(returned - codes[i])

    if sums["change"] <= 0.0:
        raise ValueError(
            "the network predicts no change on these pairs, "
            "so the relative defects are undefined"
        )
    return {
        "composition": sums["composition"] / sums["change"],
        "inverse": sums["inverse"] / sums["change"],
        "pairs": int(len(pairs)),
    }
