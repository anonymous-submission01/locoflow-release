"""The five losses on cases worked out by hand, the loss scales and the ramp."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from locoflow.data import Pairs
from locoflow.losses import (
    TrainingTensors,
    compute_scales,
    consistency_ramp,
    loss_terms,
    total_loss,
    training_tensors,
)
from locoflow.model import CocycleNetwork
from locoflow.pca import PCAShapeModel


def tiny_problem(bias=(0.5, -0.25)):
    """One subject with three scans and a network that is an exact flow.

    The scans are at ages 0, 1 and 3 with codes (0, 0), (1, 0) and (1, 1).
    Each mesh has one vertex, x = (z, 0). The network's velocity is the
    constant bias, so its predictions compose exactly.
    """
    z = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    meshes = torch.cat([z, torch.zeros(3, 1)], dim=1).reshape(3, 1, 3)
    pairs = Pairs(
        source=np.array([0, 0, 1]),
        target=np.array([1, 2, 2]),
        middle=np.array([-1, 1, -1]),
        subject=np.zeros(3, int),
        label=np.zeros(3, int),
    )
    tensors = TrainingTensors(
        z=z,
        tau=torch.tensor([0.0, 1.0, 3.0]),
        label=torch.zeros(3),
        meshes=meshes,
        source=torch.as_tensor(pairs.source),
        target=torch.as_tensor(pairs.target),
        middle=torch.as_tensor(pairs.middle),
    )
    shape = PCAShapeModel(
        mean=np.zeros(3),
        components=np.array([[1.0, 0, 0], [0, 1.0, 0]]),
        code_mean=np.zeros(2),
        code_std=np.ones(2),
    )
    model = CocycleNetwork(
        latent_dim=2, width=8, residual_blocks=1, dropout=0.0, age_min=0.0, age_span=1.0
    ).eval()
    with torch.no_grad():
        model.control_head.bias.copy_(torch.tensor(bias))
    return model, shape.decoder(), tensors


def test_scales_are_medians_of_the_observed_change():
    _, _, tensors = tiny_problem()
    scales = compute_scales(tensors)
    assert scales.code == pytest.approx(
        0.5
    )  # squared change per dimension: 0.5, 1, 0.5
    assert scales.l1 == pytest.approx(1.0)  # L1 change: 1, 2, 1
    assert scales.l2 == pytest.approx(1.0)  # Euclidean change: 1, sqrt 2, 1


def test_endpoint_losses_by_hand_and_zero_defects_for_an_exact_flow():
    model, decoder, tensors = tiny_problem()
    scales = compute_scales(tensors)
    terms = loss_terms(model, decoder, tensors, torch.arange(3), scales)

    # Forward residuals z_s + (t - s) b - z_t are (-0.5, -0.25), (0.5, -1.75)
    # and (1, -1.5). The backward residuals mirror them.
    squared = [0.3125, 3.3125, 3.25]
    assert float(terms["code"]) == pytest.approx(sum(squared) / 6 / 0.5, rel=1e-6)

    e1 = (0.75 + 2.25 + 2.5) / 3
    e2 = sum(math.sqrt(v) for v in squared) / 3
    assert float(terms["mesh"]) == pytest.approx(0.5 * (e1 / 1.0 + e2 / 1.0), rel=1e-6)

    for name in ("visit", "rand", "inv"):
        assert float(terms[name]) == pytest.approx(0.0, abs=1e-12)


def test_visit_and_inverse_terms_match_their_formulas():
    torch.manual_seed(0)
    model, decoder, tensors = tiny_problem()
    with torch.no_grad():
        model.control_head.weight.normal_(std=0.5)
    scales = compute_scales(tensors)

    # Pairs 0 and 2 are adjacent, so L_visit is zero. L_rand is not.
    adjacent_only = loss_terms(model, decoder, tensors, torch.tensor([0, 2]), scales)
    assert float(adjacent_only["visit"]) == 0.0
    assert float(adjacent_only["rand"]) > 0.0

    # Pair 1 goes from age 0 to age 3 through the middle scan at age 1.
    terms = loss_terms(model, decoder, tensors, torch.tensor([1]), scales)
    z, d = tensors.z, torch.zeros(1)
    flow = model.flow_tau
    s, u, t = torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([3.0])
    forward = flow(z[:1], s, t, d)
    backward = flow(z[2:], t, s, d)

    forward_gap = (flow(flow(z[:1], s, u, d), u, t, d) - forward).square().mean()
    backward_gap = (flow(flow(z[2:], t, u, d), u, s, d) - backward).square().mean()
    expected_visit = 0.5 * (forward_gap + backward_gap) / scales.code
    assert float(terms["visit"]) == pytest.approx(float(expected_visit), rel=1e-6)

    forward_return = (flow(forward, t, s, d) - z[:1]).square().mean()
    backward_return = (flow(backward, s, t, d) - z[2:]).square().mean()
    expected_inverse = 0.5 * (forward_return + backward_return) / scales.code
    assert float(terms["inv"]) == pytest.approx(float(expected_inverse), rel=1e-6)


def test_rand_term_uses_an_age_between_the_two_scans():
    """With rand_low = rand_high = 0.5, L_rand composes through the midpoint age."""
    torch.manual_seed(0)
    model, decoder, tensors = tiny_problem()
    with torch.no_grad():
        model.control_head.weight.normal_(std=0.5)
    scales = compute_scales(tensors)

    terms = loss_terms(
        model, decoder, tensors, torch.tensor([1]), scales, rand_low=0.5, rand_high=0.5
    )
    z, d = tensors.z, torch.zeros(1)
    flow = model.flow_tau
    s, u, t = torch.tensor([0.0]), torch.tensor([1.5]), torch.tensor([3.0])
    forward = flow(z[:1], s, t, d)
    backward = flow(z[2:], t, s, d)
    forward_gap = (flow(flow(z[:1], s, u, d), u, t, d) - forward).square().mean()
    backward_gap = (flow(flow(z[2:], t, u, d), u, s, d) - backward).square().mean()
    expected = 0.5 * (forward_gap + backward_gap) / scales.code
    assert float(terms["rand"]) == pytest.approx(float(expected), rel=1e-6)


def test_total_loss_weights_and_ramp():
    values = {"code": 1.0, "mesh": 2.0, "visit": 0.01, "rand": 0.02, "inv": 0.03}
    terms = {name: torch.tensor(value) for name, value in values.items()}
    weights = {"code": 0.25, "mesh": 1.0, "visit": 100.0, "rand": 100.0, "inv": 50.0}

    assert consistency_ramp(1, 10) == pytest.approx(0.1)
    assert consistency_ramp(10, 10) == 1.0
    assert consistency_ramp(30, 10) == 1.0

    ramp = consistency_ramp(5, 10)
    expected = 0.25 * 1.0 + 2.0 + 0.5 * (100 * 0.01 + 100 * 0.02 + 50 * 0.03)
    assert float(total_loss(terms, weights, ramp)) == pytest.approx(expected)


def test_training_tensors_have_the_right_types():
    pairs = Pairs(
        source=np.array([0]),
        target=np.array([1]),
        middle=np.array([-1]),
        subject=np.array([0]),
        label=np.array([1]),
    )
    tensors = training_tensors(
        z=np.zeros((2, 3)),
        tau=np.array([0.0, 1.0]),
        labels=np.array([1, 1]),
        meshes=np.zeros((2, 4, 3)),
        pairs=pairs,
    )
    assert tensors.z.dtype == torch.float32
    assert tensors.meshes.shape == (2, 4, 3)
    assert tensors.source.dtype == torch.int64
    assert tensors.middle.tolist() == [-1]
