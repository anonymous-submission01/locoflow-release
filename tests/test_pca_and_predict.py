"""The PCA shape model, its torch decoder, and prediction from one or several scans."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from helpers import make_tiny_dataset
from locoflow.data import load_dataset, select
from locoflow.model import CocycleNetwork
from locoflow.pca import PCAShapeModel
from locoflow.predict import (
    first_last_predictions,
    history_predictions,
    history_prefix,
    predict_codes,
)


@pytest.fixture()
def dataset(tmp_path):
    return load_dataset(make_tiny_dataset(tmp_path / "toy"))


@pytest.fixture()
def shape_model(dataset):
    training = select(dataset, split="train")
    return PCAShapeModel.fit(
        training.meshes(dataset), components=8, faces=dataset.faces
    )


def test_training_codes_are_standardised(dataset, shape_model):
    z = shape_model.encode(select(dataset, split="train").meshes(dataset))
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(z.std(axis=0), 1.0, atol=1e-3)


def test_decoding_the_codes_reconstructs_the_meshes(dataset, shape_model):
    meshes = select(dataset, split="train").meshes(dataset)
    rebuilt = shape_model.decode(shape_model.encode(meshes))
    assert rebuilt.shape == meshes.shape
    assert shape_model.reconstruction_rmse(meshes).max() < 0.02


def test_the_torch_decoder_matches_decode_and_is_linear(dataset, shape_model):
    z = shape_model.encode(select(dataset, split="test").meshes(dataset)).astype(
        np.float64
    )
    decoder = shape_model.decoder(torch.float64)
    codes = torch.as_tensor(z)
    assert np.allclose(decoder(codes).numpy(), shape_model.decode(z), atol=1e-6)

    step = torch.randn_like(codes)
    difference = decoder(codes + step) - decoder(codes)
    assert torch.allclose(decoder.velocity(step), difference, atol=1e-8)


def test_save_and_load_keep_every_array(tmp_path, shape_model):
    shape_model.save(tmp_path / "shape_model.npz")
    loaded = PCAShapeModel.load(tmp_path / "shape_model.npz")
    for name in (
        "mean",
        "components",
        "code_mean",
        "code_std",
        "faces",
        "explained_variance_ratio",
    ):
        assert np.array_equal(getattr(loaded, name), getattr(shape_model, name))


def test_too_many_components_is_an_error(dataset):
    meshes = select(dataset, split="train").meshes(dataset)
    with pytest.raises(ValueError):
        PCAShapeModel.fit(meshes, components=8, fit_components=len(meshes) + 1)


def test_history_prefix_takes_the_most_recent_earlier_scans():
    assert history_prefix(2) == [0]
    assert history_prefix(4) == [0, 1, 2]
    assert history_prefix(7, max_scans=4) == [2, 3, 4, 5]


def test_untrained_network_predicts_the_first_scan(dataset, shape_model):
    """Zero heads predict no change: the prediction is the encoded first scan."""
    sequences = select(dataset, split="test")
    model = CocycleNetwork(
        latent_dim=8, width=16, residual_blocks=1, age_min=60.0, age_span=20.0
    )
    predicted = first_last_predictions(model, shape_model, dataset, sequences)
    first = sequences.meshes(dataset, sequences.first)
    assert np.allclose(
        predicted, shape_model.decode(shape_model.encode(first)), atol=1e-5
    )


def test_history_prediction_averages_the_single_scan_predictions(dataset, shape_model):
    torch.manual_seed(0)
    model = CocycleNetwork(
        latent_dim=8, width=16, residual_blocks=1, age_min=60.0, age_span=20.0
    )
    with torch.no_grad():
        model.control_head.weight.normal_(std=0.1)
    model.eval()
    sequences = select(dataset, split="test")
    history = history_predictions(model, shape_model, dataset, sequences, max_scans=4)

    # Rebuild subject 0 by hand from its earlier scans.
    begin, end = int(sequences.offsets[0]), int(sequences.offsets[1])
    sources = np.arange(begin, end - 1)
    z = shape_model.encode(sequences.meshes(dataset, sources))
    d = float(sequences.subject_labels[0])
    codes = predict_codes(model, z, sequences.ages[sources], sequences.ages[end - 1], d)
    expected = shape_model.decode(codes).mean(axis=0)
    assert np.allclose(history[0], expected, atol=1e-10)
