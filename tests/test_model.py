"""The cocycle network: identity, zero start, disease gate, velocity and storage."""

from __future__ import annotations

import pytest
import torch

from locoflow.config import load_config
from locoflow.model import CocycleNetwork, build_model


def trained_like(seed: int = 0, disease_head: bool = True) -> CocycleNetwork:
    """Return a network with random, non-zero heads, in evaluation mode."""
    torch.manual_seed(seed)
    model = CocycleNetwork(
        latent_dim=8,
        width=32,
        residual_blocks=2,
        dropout=0.3,
        disease_head=disease_head,
        age_min=50.0,
        age_span=40.0,
    )
    for head in (model.control_head, model.disease_head):
        if head is not None:
            torch.nn.init.normal_(head.weight, std=0.1)
            torch.nn.init.normal_(head.bias, std=0.1)
    return model.eval()


def test_identity_holds_by_construction():
    model = trained_like()
    z = torch.randn(5, 8)
    s = torch.tensor([60.0, 65.0, 70.0, 75.0, 80.0])
    for d in (0.0, 1.0):
        assert torch.equal(model(z, s, s, torch.full((5,), d)), z)


def test_zero_initialised_heads_predict_no_change():
    model = CocycleNetwork(
        latent_dim=8,
        width=32,
        residual_blocks=2,
        dropout=0.3,
        age_min=50.0,
        age_span=40.0,
    ).eval()
    z = torch.randn(4, 8)
    s, t = torch.full((4,), 60.0), torch.full((4,), 75.0)
    out = model(z, s, t, torch.tensor([0.0, 1.0, 0.0, 1.0]))
    assert torch.equal(out, z)


def test_disease_gate_and_variant_without_head():
    model = trained_like()
    z = torch.randn(3, 8)
    s, t = torch.full((3,), 60.0), torch.full((3,), 70.0)
    control = model(z, s, t, torch.zeros(3))
    disease = model(z, s, t, torch.ones(3))

    # The two predictions differ by (t - s) phi_D, in network time.
    _, phi_d = model.heads(z, model.scale_age(s, z), model.scale_age(t, z))
    gap = (t - s).reshape(-1, 1) / model.age_span * phi_d
    assert torch.allclose(disease - control, gap, atol=1e-6)

    # Without the disease head the diagnosis input has no effect.
    no_head = trained_like(disease_head=False)
    assert torch.equal(
        no_head(z, s, t, torch.zeros(3)), no_head(z, s, t, torch.ones(3))
    )


def test_velocity_is_the_time_derivative_at_the_start():
    model = trained_like().double()
    z = torch.randn(4, 8, dtype=torch.float64)
    s = torch.tensor([61.0, 66.0, 72.0, 79.0], dtype=torch.float64)
    d = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)

    h = 1e-5
    central = (model(z, s, s + h, d) - model(z, s, s - h, d)) / (2 * h)
    assert torch.allclose(model.velocity(z, s, d), central, rtol=1e-5, atol=1e-8)

    as_ad = model.velocity(z, s, torch.ones(4, dtype=torch.float64))
    as_cn = model.velocity(z, s, torch.zeros(4, dtype=torch.float64))
    assert torch.allclose(model.disease_velocity(z, s), as_ad - as_cn, atol=1e-10)


def test_save_and_load_round_trip(tmp_path):
    model = trained_like()
    model.save(tmp_path / "net.pt", epoch=3)
    loaded = CocycleNetwork.load(tmp_path / "net.pt")

    z = torch.randn(2, 8)
    args = (
        z,
        torch.tensor([60.0, 70.0]),
        torch.tensor([66.0, 61.0]),
        torch.tensor([1.0, 0.0]),
    )
    assert torch.equal(model(*args), loaded(*args))
    assert loaded.age_min == 50.0
    assert loaded.age_span == 40.0


def test_build_model_follows_the_configuration():
    config = load_config()
    model = build_model(config, latent_dim=8, age_min=55.0, age_max=95.0)
    assert model.width == config["model"]["width"]
    assert model.residual_blocks == config["model"]["residual_blocks"]
    assert model.age_span == pytest.approx(40.0)
    assert build_model(config, 8, 55.0, 95.0, disease_head=False).disease_head is None


def test_a_single_age_is_used_for_every_code_and_a_wrong_count_fails():
    model = trained_like()
    z = torch.randn(3, 8)
    same = model(z, 60.0, 70.0, 1.0)
    spelled_out = model(
        z, torch.full((3,), 60.0), torch.full((3,), 70.0), torch.ones(3)
    )
    assert torch.allclose(same, spelled_out)
    with pytest.raises(ValueError):
        model(z, torch.tensor([60.0, 61.0]), 70.0, 1.0)


def test_age_span_must_be_positive():
    with pytest.raises(ValueError):
        CocycleNetwork(latent_dim=4, age_span=0.0)
