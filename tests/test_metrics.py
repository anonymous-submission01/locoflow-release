"""Volume, rates, ASSD, consistency defects, statistics and velocity helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from helpers import icosphere
from locoflow.evaluation import Settings, summarize
from locoflow.metrics.consistency import defects
from locoflow.metrics.stats import (
    bootstrap_mean_ci,
    holm,
    paired_comparisons,
    seed_mean_and_sd,
    wilcoxon_p,
)
from locoflow.metrics.surface import (
    assd,
    point_surface_distance,
    point_surface_distance_pruned,
    surface_distances,
)
from locoflow.metrics.velocity import (
    kabsch,
    mean_normal_speed,
    normals_and_areas,
    procrustes,
    remove_rigid,
    scan_velocity,
    window_pairs,
)
from locoflow.metrics.vertex import vertex_error, vertex_l1_error
from locoflow.metrics.volume import annual_rate, rate_summary, volume
from locoflow.model import CocycleNetwork

CUBE_VERTICES = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=float,
)
# fmt: off
CUBE_FACES = np.array(
    [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
)
# fmt: on


def test_vertex_errors():
    a = np.zeros((2, 3))
    b = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
    assert vertex_error(b, a) == pytest.approx(3.0)
    assert vertex_l1_error(b, a) == pytest.approx(4.0)


def test_volume_and_annual_rate():
    assert volume(CUBE_VERTICES, CUBE_FACES) == pytest.approx(1.0)
    # The volume does not depend on the face orientation.
    assert volume(2.0 * CUBE_VERTICES, CUBE_FACES[:, ::-1]) == pytest.approx(8.0)
    assert annual_rate(100.0, 90.0, 2.0) == pytest.approx(100 * np.log(0.9) / 2)
    with pytest.raises(ValueError):
        annual_rate(1.0, 1.0, 0.0)


def test_rate_summary():
    summary = rate_summary(np.array([-2.0, -4.0]), np.array([-3.0, -5.0]))
    assert summary["rate"] == -3.0
    assert summary["error"] == 1.0
    assert summary["recovered"] == pytest.approx(0.75)


def test_assd_of_parallel_squares_and_identical_meshes():
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    assd_value, hd95 = surface_distances(square + [0, 0, 0.1], square, faces)
    assert assd_value == pytest.approx(0.1)
    assert hd95 == pytest.approx(0.1)

    sphere, sphere_faces = icosphere(2)
    assert surface_distances(sphere, sphere, sphere_faces)[0] == pytest.approx(
        0.0, abs=1e-12
    )


def test_assd_of_a_batch_matches_single_pairs():
    sphere, faces = icosphere(1)
    predicted = np.stack([sphere * 1.1, sphere * 0.9])
    target = np.stack([sphere, sphere])
    batch = assd(predicted, target, faces)
    singles = [surface_distances(p, t, faces)[0] for p, t in zip(predicted, target)]
    assert np.allclose(batch, singles)


def test_pruned_search_equals_full_search():
    sphere, faces = icosphere(2)
    rng = np.random.default_rng(0)
    moved = torch.as_tensor(sphere * 1.05 + rng.normal(0, 0.02, sphere.shape))
    target = torch.as_tensor(sphere)
    triangles = target[torch.as_tensor(faces)]
    full = point_surface_distance(moved, triangles)
    pruned = point_surface_distance_pruned(moved, triangles, target)
    assert torch.allclose(full, pruned, atol=1e-12)


def test_holm_and_wilcoxon():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})

    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 30), rng.normal(0.4, 1, 30)
    assert wilcoxon_p(a, b) == pytest.approx(stats.wilcoxon(a, b).pvalue)


def test_paired_comparisons_use_the_shared_subjects():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, 30), rng.normal(0.4, 1, 30)
    reference = {str(i): v for i, v in enumerate(a)}
    others = {
        "m1": {str(i): v for i, v in enumerate(b)},
        "m2": {str(i): v for i, v in enumerate(b[:20])},
    }
    rows = paired_comparisons(reference, others)
    assert rows[1]["n"] == 20
    assert all(row["p_holm"] >= row["p"] for row in rows)


def test_seed_mean_and_sd():
    per_seed = np.array(
        [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
    )  # seeds, subjects
    mean, sd = seed_mean_and_sd(per_seed)
    assert mean == pytest.approx(3.0)
    assert sd == pytest.approx(1.0)


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    values = np.random.default_rng(0).normal(5.0, 1.0, 40)
    mean, low, high = bootstrap_mean_ci(values, draws=500, seed=1)
    assert low < mean < high
    assert bootstrap_mean_ci(values, draws=500, seed=1) == (mean, low, high)


def test_consistency_defects_vanish_for_an_exact_flow():
    model = CocycleNetwork(
        latent_dim=4, width=8, residual_blocks=1, dropout=0.0, age_min=0.0, age_span=1.0
    ).eval()
    with torch.no_grad():
        model.control_head.bias.copy_(torch.tensor([0.3, -0.2, 0.1, 0.0]))
    z = np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32)
    offsets = np.array([0, 3, 6])
    ages = np.array([0.0, 1.0, 2.5, 0.0, 0.7, 3.0])

    result = defects(model, z, ages, np.zeros(6), offsets, dtype=torch.float64)
    assert result["composition"] == pytest.approx(0.0, abs=1e-12)
    assert result["inverse"] == pytest.approx(0.0, abs=1e-12)
    assert result["pairs"] == 6


def test_consistency_defects_of_a_non_flow():
    """A velocity that depends on t - s is not a flow, so both defects are positive."""
    torch.manual_seed(0)
    model = CocycleNetwork(
        latent_dim=4,
        width=16,
        residual_blocks=1,
        dropout=0.0,
        age_min=0.0,
        age_span=1.0,
    ).eval()
    with torch.no_grad():
        model.control_head.weight.normal_(std=0.5)
    z = np.random.default_rng(1).normal(size=(4, 4))
    ages = np.array([0.0, 1.0, 2.0, 4.0])

    result = defects(model, z, ages, np.zeros(4), np.array([0, 4]), dtype=torch.float64)
    assert result["pairs"] == 6
    assert result["composition"] > 0.0
    assert result["inverse"] > 0.0


def test_rigid_motion_is_removed():
    sphere, _ = icosphere(2)
    rng = np.random.default_rng(0)
    omega, u = rng.normal(size=3), rng.normal(size=3)
    rigid = u + np.cross(omega, sphere - sphere.mean(axis=0))
    assert np.abs(remove_rigid(rigid, sphere)).max() < 1e-10


def test_normals_areas_and_normal_speed_on_a_sphere():
    sphere, faces = icosphere(2)
    normals, area = normals_and_areas(sphere, faces)
    assert np.all(np.sum(normals * sphere, axis=1) > 0.9)  # outward on the unit sphere
    assert area.sum() == pytest.approx(4 * np.pi, rel=0.05)

    # A uniform expansion at 0.3 per unit length moves the unit sphere out at 0.3.
    assert mean_normal_speed(0.3 * sphere, sphere, faces) == pytest.approx(
        0.3, rel=1e-2
    )

    batch_normals, _ = normals_and_areas(np.stack([sphere, 2 * sphere]), faces)
    assert np.allclose(batch_normals[0], normals)
    assert np.allclose(batch_normals[1], normals)


def test_kabsch_recovers_a_rotation():
    sphere, _ = icosphere(1)
    ellipsoid = sphere * [2, 1, 0.5]
    angle = 0.3
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    moved = (ellipsoid @ rotation) + [1, 2, 3]
    aligned, _ = kabsch(moved, ellipsoid)
    assert np.allclose(aligned, ellipsoid, atol=1e-10)


def test_scan_velocity_recovers_a_steady_expansion_despite_rotation():
    """Scans that grow by 2% a year, each in a different pose, give the growth back."""
    sphere, _ = icosphere(1)
    ellipsoid = sphere * [2, 1, 0.5]
    ages = np.array([70.0, 71.0, 72.5, 74.0])
    scans = []
    for k, age in enumerate(ages):
        angle = 0.1 * k
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        scans.append((ellipsoid * (1.0 + 0.02 * (age - 70.0))) @ rotation)
    scans = np.stack(scans)

    aligned, _ = procrustes(scans)
    sizes = np.linalg.norm(aligned - aligned.mean(axis=1, keepdims=True), axis=2).mean(
        axis=1
    )
    assert np.all(np.diff(sizes) > 0)

    velocity = scan_velocity(scans, ages)
    # At each scan the velocity points outward: 0.02 times the scan's own
    # shape, give or take the Procrustes rotation.
    for scan, field in zip(scans, velocity):
        outward = np.sum(field * (scan - scan.mean(axis=0)), axis=1)
        assert np.all(outward > 0)


def test_window_pairs_rule():
    assert window_pairs(np.array([0.0, 0.5, 1.2, 1.6, 3.0]), 1.0) == [(0, 2), (2, 4)]
    assert window_pairs(np.array([0.0, 0.4]), 1.0) == []


def test_observed_group_rate_uses_the_subjects_every_seed_has():
    """Subject b is missing from seed 1, so it enters neither group rate."""
    rows = pd.DataFrame(
        {
            "seed": [0, 0, 1],
            "subject_id": ["a", "b", "a"],
            "group": "AD",
            "follow_up_years": 1.0,
            "observed_rate": [-2.0, -6.0, -2.0],
            "vertex": [0.1, 0.2, 0.3],
            "predicted_rate": [-1.0, -3.0, -1.5],
            "rate_error": [1.0, 3.0, 0.5],
        }
    )
    cells = summarize(rows, Settings())
    assert cells["AD"]["n"] == 1
    assert cells["vertex"]["n"] == 1
    assert cells["AD"]["observed_rate"] == pytest.approx(-2.0)
    assert cells["AD"]["rate"] == pytest.approx(-1.25)
    assert cells["AD"]["recovered"] == pytest.approx(0.625)
