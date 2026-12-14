"""Surface velocity of the model and of the scans.

Model velocity. The diagonal phi(z, a, a, d) is the code velocity of the flow
at age a, per year. The PCA decoder is linear, so the vertex velocity is
(b sigma) C with no approximation. The disease velocity is the velocity with
d = 1 minus the velocity with d = 0.

Scan velocity. The scans of a subject are rigidly aligned to each other with
generalised Procrustes. The least-squares slope of the aligned vertex
positions against age is then rotated back into the frame of each scan.

Every vertex velocity field has its best-fitting rigid motion
u + w x (x - centre) removed and is projected on the outward vertex normals
of the scan. A group map is the mean over subjects of each subject's mean
over its scans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from locoflow.data import Dataset, Sequences
from locoflow.metrics.stats import bootstrap_mean_ci
from locoflow.model import CocycleNetwork
from locoflow.pca import PCAShapeModel

EPS = 1e-12

# Generalised Procrustes stops when the template moves less than this (mm RMS).
PROCRUSTES_TOLERANCE = 1e-9


# Geometry.


def _incidence(faces: np.ndarray, vertices: int):
    """Return a sparse [V, F] matrix with a one where a vertex is a corner of a face."""
    from scipy import sparse

    rows = np.asarray(faces, dtype=np.int64).T.reshape(-1)
    cols = np.tile(np.arange(len(faces)), 3)
    ones = np.ones(len(rows))
    return sparse.csr_matrix((ones, (rows, cols)), shape=(vertices, len(faces)))


def normals_and_areas(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return outward unit vertex normals and vertex areas.

    The normal of a vertex is the sum of the area vectors of its faces. The
    area of a vertex is a third of the area of its faces. The input is one
    mesh [V, 3] or a batch [N, V, 3]. The normals have the shape of the input
    and the areas drop the last axis.
    """
    x = np.asarray(vertices, dtype=np.float64)
    single = x.ndim == 2
    x = x[None] if single else x
    n, v = x.shape[:2]

    tri = x[:, faces]  # [N, F, 3 corners, 3]
    cross = np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])
    signed = np.einsum("bfi,bfi->b", tri[:, :, 0], np.cross(tri[:, :, 1], tri[:, :, 2]))
    incidence = _incidence(faces, v)

    # Sum the face area vectors around each vertex.
    face_vectors = cross.transpose(1, 0, 2).reshape(len(faces), -1)  # [F, N * 3]
    normals = (
        (incidence @ face_vectors).reshape(v, n, 3).transpose(1, 0, 2)
    )  # [N, V, 3]
    face_areas = 0.5 * np.linalg.norm(cross, axis=-1)  # [N, F]
    area = (incidence @ face_areas.T).T / 3.0  # [N, V]

    # Flip the normals of meshes with negative signed volume, so they point outward.
    normals = normals * np.where(signed >= 0.0, 1.0, -1.0)[:, None, None]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), EPS)
    return (normals[0], area[0]) if single else (normals, area)


def remove_rigid(field: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Subtract the best-fitting rigid velocity u + w x (x - mean x) from a field."""
    field = np.asarray(field, dtype=np.float64)
    x = np.asarray(positions, dtype=np.float64)
    x = x - x.mean(axis=-2, keepdims=True)
    translation = field.mean(axis=-2, keepdims=True)

    # Solve inertia w = torque for the angular velocity w, with the inertia
    # tensor sum(|x|^2 I - x x^T) and the torque sum(x cross v).
    squared_norm = np.sum(x * x, axis=(-1, -2))[..., None, None]
    inertia = squared_norm * np.eye(3) - np.einsum("...vi,...vj->...ij", x, x)
    torque = np.cross(x, field).sum(axis=-2)
    omega = np.linalg.solve(inertia, torque[..., None])[..., 0]

    return field - translation - np.cross(omega[..., None, :], x)


def kabsch(moving: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigidly align moving to target, without scaling or reflection.

    Points are rows, so aligned = (moving - c_m) R + c_t. Returns the aligned
    points and R.
    """
    moving = np.asarray(moving, np.float64)
    target = np.asarray(target, np.float64)
    moving_centre = moving.mean(axis=0)
    target_centre = target.mean(axis=0)

    covariance = (moving - moving_centre).T @ (target - target_centre)
    left, _, right_t = np.linalg.svd(covariance)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0.0:  # a reflection: flip the last axis
        left[:, -1] *= -1.0
        rotation = left @ right_t
    return (moving - moving_centre) @ rotation + target_centre, rotation


def procrustes(
    meshes: np.ndarray, iterations: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Rigidly align one subject's meshes to their common mean (generalised Procrustes).

    Returns the aligned meshes and the rotation of each mesh.
    """
    template = np.asarray(meshes, np.float64).mean(axis=0)
    for _ in range(iterations):
        aligned = np.stack([kabsch(mesh, template)[0] for mesh in meshes])
        updated = aligned.mean(axis=0)
        converged = np.sqrt(np.mean((updated - template) ** 2)) < PROCRUSTES_TOLERANCE
        template = updated
        if converged:
            break

    results = [kabsch(mesh, template) for mesh in meshes]
    aligned = np.stack([result[0] for result in results])
    rotations = np.stack([result[1] for result in results])
    return aligned, rotations


def normal_component(
    field: np.ndarray,
    meshes: np.ndarray,
    faces: np.ndarray,
    remove_rigid_motion: bool = True,
) -> np.ndarray:
    """Return the outward normal component [N, V] of vertex fields [N, V, 3].

    Each field is taken on the mesh it acts on. By default its rigid motion
    is removed first.
    """
    normals = normals_and_areas(meshes, faces)[0]
    if remove_rigid_motion:
        moved = remove_rigid(field, meshes)
    else:
        moved = np.asarray(field, np.float64)
    return np.einsum("...vi,...vi->...v", moved, normals)


def mean_normal_speed(
    field: np.ndarray, meshes: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Return the area-weighted mean outward normal speed [N] of vertex fields.

    Rigid motions contribute zero to this mean.
    """
    normals, area = normals_and_areas(meshes, faces)
    speed = np.einsum("...vi,...vi->...v", np.asarray(field, np.float64), normals)
    return np.sum(area * speed, axis=-1) / area.sum(axis=-1)


def group_map(values: np.ndarray, subjects: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average, at each vertex, the subject means over their chosen scans."""
    chosen = np.flatnonzero(mask)
    if len(chosen) == 0:
        return np.full(values.shape[1], np.nan)
    subject_means = [
        values[chosen[subjects[chosen] == subject]].mean(axis=0)
        for subject in np.unique(subjects[chosen])
    ]
    return np.mean(subject_means, axis=0)


# Model velocity.


@torch.no_grad()
def model_vertex_velocity(
    models: Sequence[CocycleNetwork],
    shape_model: PCAShapeModel,
    z: np.ndarray,
    ages: np.ndarray,
    d: np.ndarray | float,
    dtype: torch.dtype = torch.float64,
) -> np.ndarray:
    """Return the vertex velocity [N, V, 3] in mm/year, averaged over the models.

    The code velocity is the diagonal phi(z, a, a, d), mapped through the
    linear decoder. Note that the networks themselves are cast to dtype.
    """
    decoder = shape_model.decoder(dtype)
    codes = torch.as_tensor(np.asarray(z), dtype=dtype)
    age = torch.as_tensor(np.asarray(ages, dtype=np.float64))
    diagnosis = np.broadcast_to(np.asarray(d, np.float64), (len(codes),)).copy()
    diagnosis = torch.as_tensor(diagnosis, dtype=dtype)

    total = torch.zeros(len(codes), shape_model.vertices, 3, dtype=dtype)
    for model in models:
        code_velocity = model.to(dtype).eval().velocity(codes, age, diagnosis)
        total += decoder.velocity(code_velocity) / len(models)
    return total.numpy()


def eligible_subjects(
    sequences: Sequences, min_scans: int = 3, min_span: float = 1.0
) -> np.ndarray:
    """Flag the subjects with at least min_scans scans over at least min_span years."""
    counts = np.diff(sequences.offsets)
    bounds = zip(sequences.offsets[:-1], sequences.offsets[1:])
    spans = np.asarray([np.ptp(sequences.ages[begin:end]) for begin, end in bounds])
    return (counts >= min_scans) & (spans >= min_span)


def scan_velocity(
    meshes: np.ndarray, ages: np.ndarray, iterations: int = 8
) -> np.ndarray:
    """Return the vertex velocity (mm/year) at each scan of one subject.

    It is the least-squares slope of the Procrustes-aligned scans against age,
    rotated into the frame of each scan.
    """
    aligned, rotations = procrustes(meshes, iterations)
    t = np.asarray(ages, np.float64) - np.mean(ages)
    centred = aligned - aligned.mean(axis=0)
    slope = np.tensordot(t, centred, axes=(0, 0)) / np.sum(t * t)
    return np.stack([slope @ rotation.T for rotation in rotations])


@dataclass
class VelocityMaps:
    """Group velocity maps, in mm/year at each template vertex, and subject counts."""

    maps: dict[str, np.ndarray]
    counts: dict[str, int]
    template: np.ndarray


def disease_velocity_maps(
    models: Sequence[CocycleNetwork],
    shape_model: PCAShapeModel,
    dataset: Dataset,
    sequences: Sequences,
    min_scans: int = 3,
    min_span: float = 1.0,
    iterations: int = 8,
) -> VelocityMaps:
    """Compute the disease velocity maps of Fig. 2 on the eligible subjects.

    The model map is the velocity at d = 1 minus the velocity at d = 0, at the
    scans of the AD subjects. The scan maps are the group means of the slopes
    fitted to each subject's scans, and the AD map minus the CN map is the
    disease map of the scans. All maps are normal velocities with rigid motion removed.

    The map keys are model_ad_minus_cn, scans_cn, scans_ad and
    scans_ad_minus_cn.
    """
    faces = dataset.faces
    keep_subject = eligible_subjects(sequences, min_scans, min_span)
    scan_subject = sequences.subject_index
    positions = np.flatnonzero(keep_subject[scan_subject])

    raw = sequences.meshes(dataset, positions).astype(np.float64)
    z = shape_model.encode(raw)
    ages = sequences.ages[positions]
    subjects = scan_subject[positions]
    labels = sequences.labels[positions]

    # Model: velocity as AD minus velocity as CN.
    velocity_ad = model_vertex_velocity(models, shape_model, z, ages, 1.0)
    velocity_cn = model_vertex_velocity(models, shape_model, z, ages, 0.0)
    model_normal = normal_component(velocity_ad - velocity_cn, raw, faces)

    # Scans: the fitted slope of each subject.
    measured = np.zeros_like(raw)
    for subject in np.unique(subjects):
        local = np.flatnonzero(subjects == subject)
        measured[local] = scan_velocity(raw[local], ages[local], iterations)
    measured_normal = normal_component(measured, raw, faces)

    maps = {
        "model_ad_minus_cn": group_map(model_normal, subjects, labels == 1),
        "scans_cn": group_map(measured_normal, subjects, labels == 0),
        "scans_ad": group_map(measured_normal, subjects, labels == 1),
    }
    maps["scans_ad_minus_cn"] = maps["scans_ad"] - maps["scans_cn"]
    counts = {
        "CN": int(len(np.unique(subjects[labels == 0]))),
        "AD": int(len(np.unique(subjects[labels == 1]))),
    }
    return VelocityMaps(maps, counts, raw.mean(axis=0))


# Velocity along a prediction.


@torch.no_grad()
def trajectory_normal_speed(
    models: Sequence[CocycleNetwork],
    shape_model: PCAShapeModel,
    z0: np.ndarray,
    start_age: np.ndarray,
    d: np.ndarray,
    years: np.ndarray,
    faces: np.ndarray,
    age_limit: float = 95.0,
    dtype: torch.dtype = torch.float64,
    chunk: int = 128,
) -> np.ndarray:
    """Return the mean outward normal speed (mm/year) along each subject's prediction.

    The result has shape [S, Y] and is averaged over the models. At year y the
    predicted code is z_y = Phi(z0, s, s + y, d) and its velocity is
    phi(z_y, s + y, s + y, d). The speed is taken on the normals of the
    decoded mesh D(z_y). Years that pass age_limit give NaN. Note that the
    networks themselves are cast to dtype.
    """
    decoder = shape_model.decoder(dtype)
    networks = [model.to(dtype).eval() for model in models]
    z0 = np.asarray(z0)
    start_age = np.asarray(start_age, np.float64)
    d = np.asarray(d, np.float64)

    out = np.full((len(z0), len(years)), np.nan)
    for column, year in enumerate(years):
        valid = np.flatnonzero(start_age + year <= age_limit)
        for begin in range(0, len(valid), chunk):
            rows = valid[begin : begin + chunk]
            z = torch.as_tensor(z0[rows], dtype=dtype)
            s = torch.as_tensor(start_age[rows], dtype=torch.float64)
            diagnosis = torch.as_tensor(d[rows], dtype=dtype)
            age = s + float(year)

            speed = np.zeros(len(rows))
            for model in networks:
                state = model(z, s, age, diagnosis)
                field = decoder.velocity(model.velocity(state, age, diagnosis)).numpy()
                mesh = decoder(state).numpy()
                speed += mean_normal_speed(field, mesh, faces) / len(networks)
            out[rows, column] = speed
    return out


def accumulate(values: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Integrate yearly velocities [S, Y] into the change since year 0 (trapezoids)."""
    steps = 0.5 * (values[:, 1:] + values[:, :-1]) * np.diff(years)
    start = np.zeros((len(values), 1))
    return np.concatenate([start, np.cumsum(steps, axis=1)], axis=1)


# Measured velocity.


def window_pairs(ages: np.ndarray, minimum: float) -> list[tuple[int, int]]:
    """Return consecutive windows over one subject's scans, sorted by age.

    A window runs from scan i to the first later scan at least minimum years
    after it. The next window starts where the previous one ended.
    """
    out, i = [], 0
    while i < len(ages):
        later = (k for k in range(i + 1, len(ages)) if ages[k] - ages[i] >= minimum)
        j = next(later, None)
        if j is None:
            break
        out.append((i, j))
        i = j
    return out


def measured_windows(
    meshes: np.ndarray, ages: np.ndarray, faces: np.ndarray, minimum: float = 1.0
) -> list[dict[str, float]]:
    """Measure the mean normal speed (mm/year) of one subject's consecutive windows.

    The later scan is rigidly aligned to the earlier one and the rigid part of
    the difference is removed. The speed is the area-weighted normal
    component on the earlier scan, divided by the window length.
    """
    rows = []
    for i, j in window_pairs(ages, minimum):
        years = float(ages[j] - ages[i])
        aligned = kabsch(meshes[j], meshes[i])[0]
        moved = remove_rigid(aligned - meshes[i], meshes[i])
        shift = float(mean_normal_speed(moved, meshes[i], faces))
        rows.append(
            {
                "years": years,
                "mid_years_since_first": float(0.5 * (ages[i] + ages[j]) - ages[0]),
                "normal_speed": shift / years,
            }
        )
    return rows


def measured_changes(
    meshes: np.ndarray, ages: np.ndarray, faces: np.ndarray
) -> list[dict[str, float]]:
    """Measure the mean normal shift (mm) of every later scan against the first scan.

    Each later scan is rigidly aligned to the first and the rigid part of the
    difference is removed.
    """
    rows = []
    for k in range(1, len(meshes)):
        aligned = kabsch(meshes[k], meshes[0])[0]
        shift = remove_rigid(aligned - meshes[0], meshes[0])
        rows.append(
            {
                "years_since_first": float(ages[k] - ages[0]),
                "normal_shift": float(mean_normal_speed(shift, meshes[0], faces)),
            }
        )
    return rows


def binned_means(
    keys: np.ndarray,
    x: np.ndarray,
    values: np.ndarray,
    bins: Sequence[float],
    horizon: float,
    min_subjects: int = 4,
    draws: int = 2000,
    seed: int = 12345,
) -> list[dict[str, float]]:
    """Average values in bins of x, up to horizon.

    In each bin every subject (key) is first averaged, then the subject means
    are averaged with a bootstrap 95% interval. Bins with fewer than
    min_subjects subjects get NaN.
    """
    cells = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo >= horizon:
            break
        inside = (x >= lo) & (x < hi)
        subject_means = [
            values[inside & (keys == key)].mean() for key in np.unique(keys[inside])
        ]
        if len(subject_means) >= min_subjects:
            mean, low, high = bootstrap_mean_ci(subject_means, draws, seed)
        else:
            mean, low, high = float("nan"), float("nan"), float("nan")
        cells.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "x": float(x[inside].mean()) if inside.any() else float("nan"),
                "mean": mean,
                "low": low,
                "high": high,
                "n": len(subject_means),
            }
        )
    return cells
