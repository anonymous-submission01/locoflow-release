"""Scoring predictions, and a short training run on the tiny dataset."""

from __future__ import annotations

import json

import numpy as np
import pytest

from helpers import make_tiny_dataset
from locoflow.config import load_config, parse_override
from locoflow.data import load_dataset, select
from locoflow.evaluation import (
    Settings,
    load_checkpoints,
    load_prediction_files,
    model_predictions,
    save_prediction_files,
    score,
)
from locoflow.pca import PCAShapeModel
from locoflow.train import train


@pytest.fixture()
def dataset(tmp_path):
    return load_dataset(make_tiny_dataset(tmp_path / "toy"))


@pytest.fixture()
def shape_model(dataset):
    training = select(dataset, split="train")
    return PCAShapeModel.fit(
        training.meshes(dataset), components=8, faces=dataset.faces
    )


def small_config(**changes: str):
    """The default configuration with a small network and short epochs."""
    items = [
        "model.width=16",
        "model.residual_blocks=1",
        "training.pairs_per_epoch=64",
        "training.batch_size=16",
        "training.threads=null",
        *[f"{key}={value}" for key, value in changes.items()],
    ]
    return load_config(overrides=parse_override(items))


def test_perfect_predictions_score_zero_error(dataset):
    sequences = select(dataset, split="test")
    observed_last = sequences.meshes(dataset, sequences.last)
    perfect = {"subject_id": sequences.subject_ids, "first_last": observed_last}

    rows, cells = score(
        [perfect, perfect], dataset, sequences, Settings(), seeds=[1, 2]
    )
    assert len(rows) == 2 * sequences.n_subjects
    assert cells["vertex"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert cells["vertex"]["sd"] == pytest.approx(0.0, abs=1e-12)
    for group in ("CN", "AD"):
        assert cells[group]["error"] == pytest.approx(0.0, abs=1e-3)
        assert cells[group]["recovered"] == pytest.approx(1.0, abs=1e-3)


def test_subjects_outside_the_split_are_ignored_and_missing_ones_not_scored(dataset):
    sequences = select(dataset, split="test")
    observed_last = sequences.meshes(dataset, sequences.last)
    partial = {
        "subject_id": np.append(sequences.subject_ids[1:], "not_a_subject"),
        "first_last": np.concatenate([observed_last[1:], observed_last[:1]]),
    }
    rows, cells = score([partial], dataset, sequences, Settings())
    assert len(rows) == sequences.n_subjects - 1
    assert cells["vertex"]["n"] == sequences.n_subjects - 1


def test_training_writes_the_run_folder_and_falls_back_to_last_epoch(
    dataset, shape_model, tmp_path
):
    """Two epochs end before epoch 10, where checkpoint selection starts."""
    out = tmp_path / "run"
    summary = train(
        dataset, shape_model, small_config(), out, seed=1, epochs=2, log=lambda _: None
    )

    for name in ("best.pt", "last.pt", "history.jsonl", "summary.json"):
        assert (out / name).is_file()
    assert summary["epochs_run"] == 2
    assert summary["selected_epoch"] == 2
    assert (out / "best.pt").read_bytes() == (out / "last.pt").read_bytes()
    history = [
        json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()
    ]
    assert [row["epoch"] for row in history] == [1, 2]


def test_training_selects_an_epoch_after_the_ramp(dataset, shape_model, tmp_path):
    config = small_config(**{"training.consistency_ramp_epochs": "1"})
    out = tmp_path / "run"
    summary = train(
        dataset, shape_model, config, out, seed=1, epochs=3, log=lambda _: None
    )

    history = [
        json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()
    ]
    criteria = [row["val_criterion"] for row in history]
    selected = summary["selected_epoch"]
    assert 1 <= selected <= 3
    assert summary["selected_validation"] == criteria[selected - 1]
    # An epoch replaces the selection only if it improves by more than min_delta.
    assert summary["selected_validation"] <= min(criteria) + 1e-5


def test_trained_predictions_round_trip_through_prediction_files(
    dataset, shape_model, tmp_path
):
    train(
        dataset,
        shape_model,
        small_config(),
        tmp_path / "run",
        seed=1,
        epochs=1,
        log=lambda _: None,
    )
    models = load_checkpoints([tmp_path / "run" / "best.pt"])
    sequences = select(dataset, split="test")
    settings = Settings(assd=True)

    predictions = model_predictions(models, shape_model, dataset, sequences, settings)
    paths = save_prediction_files(predictions, tmp_path, seeds=[7])
    assert paths[0].name == "predictions_seed7.npz"

    direct_rows, direct = score(predictions, dataset, sequences, settings, seeds=[7])
    loaded_rows, loaded = score(
        load_prediction_files(paths), dataset, sequences, settings, seeds=[7]
    )
    assert loaded["vertex"]["mean"] == pytest.approx(direct["vertex"]["mean"], rel=1e-5)
    assert loaded["history"]["mean"] == pytest.approx(
        direct["history"]["mean"], rel=1e-5
    )
    assert np.all(direct_rows["assd"] >= 0.0)
