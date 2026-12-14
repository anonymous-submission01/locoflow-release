"""Vertex errors between meshes in correspondence."""

from __future__ import annotations

import numpy as np


def vertex_error(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return e_2, the mean distance between corresponding vertices, in mm.

    The inputs have shape [..., V, 3] and the result has shape [...].
    """
    delta = np.asarray(predicted, dtype=np.float64) - np.asarray(
        target, dtype=np.float64
    )
    return np.linalg.norm(delta, axis=-1).mean(axis=-1)


def vertex_l1_error(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return e_1, the mean L1 norm of the vertex differences, in mm."""
    delta = np.asarray(predicted, dtype=np.float64) - np.asarray(
        target, dtype=np.float64
    )
    return np.abs(delta).sum(axis=-1).mean(axis=-1)
