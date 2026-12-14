"""Predict codes and meshes at other ages.

A prediction takes one encoding, one evaluation of Phi and one decoding.
predict_codes moves codes between ages and predict_meshes does the same for
meshes. history_predictions predicts the last scan of a subject from several
earlier scans and averages the decoded meshes vertex by vertex. Every
prediction uses the subject's own diagnosis input d, 0 for a control and 1
for a patient.
"""

from __future__ import annotations

import numpy as np
import torch

from locoflow.data import Dataset, Sequences
from locoflow.model import CocycleNetwork
from locoflow.pca import PCAShapeModel


def _per_row(value: np.ndarray | float, rows: int) -> np.ndarray:
    """Return value as a float64 array with one entry per row."""
    return np.broadcast_to(np.asarray(value, dtype=np.float64), (rows,)).copy()


@torch.no_grad()
def predict_codes(
    model: CocycleNetwork,
    z: np.ndarray,
    source_age: np.ndarray,
    target_age: np.ndarray,
    d: np.ndarray | float,
    dtype: torch.dtype = torch.float32,
    batch: int = 1024,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Apply Phi to codes [N, m] from the source ages to the target ages.

    Ages are in years, with one value per code or a single value. The result
    is a float64 array [N, m]. Note that the network itself is cast to dtype
    and moved to device.
    """
    model = model.to(device=device, dtype=dtype).eval()
    z = np.asarray(z)
    s = _per_row(source_age, len(z))
    t = _per_row(target_age, len(z))
    d = _per_row(d, len(z))

    out = []
    for start in range(0, len(z), batch):
        part = slice(start, start + batch)
        z_part = torch.as_tensor(z[part], dtype=dtype, device=device)
        s_part = torch.as_tensor(s[part], device=device)
        t_part = torch.as_tensor(t[part], device=device)
        d_part = torch.as_tensor(d[part], dtype=dtype, device=device)
        predicted = model(z_part, s_part, t_part, d_part)
        out.append(predicted.double().cpu().numpy())

    if not out:
        return np.zeros_like(z, dtype=np.float64)
    return np.concatenate(out)


def predict_meshes(
    model: CocycleNetwork,
    shape_model: PCAShapeModel,
    meshes: np.ndarray,
    source_age: np.ndarray,
    target_age: np.ndarray,
    d: np.ndarray | float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Predict meshes at the target ages from meshes [N, V, 3] at the source ages."""
    z = shape_model.encode(meshes)
    codes = predict_codes(model, z, source_age, target_age, d, dtype, device=device)
    return shape_model.decode(codes)


def history_prefix(n_scans: int, max_scans: int = 4) -> list[int]:
    """Return the positions of the earlier scans used to predict the last scan.

    These are the most recent earlier scans, at most max_scans of them.
    """
    k = min(n_scans - 1, max_scans)
    return list(range(n_scans - 1 - k, n_scans - 1))


def first_last_predictions(
    model: CocycleNetwork,
    shape_model: PCAShapeModel,
    dataset: Dataset,
    sequences: Sequences,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Predict each subject's last mesh from its first scan. Returns [S, V, 3]."""
    first, last = sequences.first, sequences.last
    d = sequences.subject_labels.astype(np.float64)
    z = shape_model.encode(sequences.meshes(dataset, first))
    codes = predict_codes(
        model, z, sequences.ages[first], sequences.ages[last], d, dtype, device=device
    )
    return shape_model.decode(codes)


def history_predictions(
    model: CocycleNetwork,
    shape_model: PCAShapeModel,
    dataset: Dataset,
    sequences: Sequences,
    max_scans: int = 4,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Predict each subject's last mesh from several earlier scans. Returns [S, V, 3].

    The last scan is predicted from each of the most recent earlier scans, at
    most max_scans of them, and the decoded meshes are averaged.
    """
    # List every (earlier scan, subject) pair to predict from.
    sources, owners = [], []
    bounds = zip(sequences.offsets[:-1], sequences.offsets[1:])
    for position, (begin, end) in enumerate(bounds):
        for local in history_prefix(int(end - begin), max_scans):
            sources.append(int(begin) + local)
            owners.append(position)
    sources_array = np.asarray(sources, dtype=np.int64)
    owners_array = np.asarray(owners, dtype=np.int64)

    # Predict the last scan of the owner from every source scan.
    last = sequences.last[owners_array]
    z = shape_model.encode(sequences.meshes(dataset, sources_array))
    d = sequences.subject_labels[owners_array].astype(np.float64)
    codes = predict_codes(
        model,
        z,
        sequences.ages[sources_array],
        sequences.ages[last],
        d,
        dtype,
        device=device,
    )
    decoded = shape_model.decode(codes)

    # Average the decoded predictions of each subject.
    total = np.zeros((sequences.n_subjects,) + decoded.shape[1:])
    np.add.at(total, owners_array, decoded)
    counts = np.bincount(owners_array, minlength=sequences.n_subjects)
    return total / counts[:, None, None]
