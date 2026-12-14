"""Reading a dataset folder, selecting subjects, building pairs and sampling them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import TINY_LAYOUT, make_tiny_dataset
from locoflow.data import forward_pairs, load_dataset, select
from locoflow.sampler import pair_weights, sample_epoch


@pytest.fixture()
def dataset(tmp_path):
    return load_dataset(make_tiny_dataset(tmp_path / "toy"))


def test_select_groups_scans_by_subject_and_sorts_them_by_age(dataset):
    sequences = select(dataset, split="train")
    assert sequences.n_subjects == 2 * TINY_LAYOUT["train"]
    for begin, end in zip(sequences.offsets[:-1], sequences.offsets[1:]):
        assert np.all(np.diff(sequences.ages[begin:end]) > 0)
    assert np.array_equal(sequences.first, sequences.offsets[:-1])
    assert np.array_equal(sequences.last, sequences.offsets[1:] - 1)
    assert set(sequences.groups) == {"CN", "AD"}


def test_select_keeps_only_subjects_with_enough_scans(dataset):
    every = select(dataset, split="train")
    four_or_more = select(dataset, split="train", min_scans=4)
    assert four_or_more.n_subjects < every.n_subjects
    assert np.all(np.diff(four_or_more.offsets) >= 4)
    with pytest.raises(ValueError):
        select(dataset, split="train", min_scans=10)


def test_meshes_follow_the_selected_rows(dataset):
    sequences = select(dataset, split="val")
    first_meshes = sequences.meshes(dataset, sequences.first)
    assert first_meshes.dtype == np.float32
    assert np.array_equal(first_meshes, dataset.meshes[sequences.rows[sequences.first]])


def test_a_subject_with_two_labels_is_rejected(tmp_path):
    folder = make_tiny_dataset(tmp_path / "toy")
    scans = pd.read_csv(folder / "scans.csv")
    scans.loc[0, "label"] = 1 - scans.loc[0, "label"]
    scans.to_csv(folder / "scans.csv", index=False)
    with pytest.raises(ValueError, match="one label"):
        load_dataset(folder)


def test_forward_pairs_and_their_middle_scans():
    class FourScans:
        offsets = np.array([0, 4])
        subject_labels = np.array([1])

    pairs = forward_pairs(FourScans())
    found = list(
        zip(pairs.source.tolist(), pairs.target.tolist(), pairs.middle.tolist())
    )
    assert found == [
        (0, 1, -1),
        (0, 2, 1),
        (0, 3, 1),
        (1, 2, -1),
        (1, 3, 2),
        (2, 3, -1),
    ]
    assert pairs.adjacent.tolist() == [True, False, False, True, False, True]
    assert pairs.label.tolist() == [1] * 6


def test_each_cell_gets_a_quarter_and_each_subject_an_equal_share(dataset):
    pairs = forward_pairs(select(dataset, split="train"))
    weights = pair_weights(pairs)
    assert weights.sum() == pytest.approx(1.0)

    for label in (0, 1):
        for adjacent in (True, False):
            cell = (pairs.label == label) & (pairs.adjacent == adjacent)
            assert weights[cell].sum() == pytest.approx(0.25)
            shares = [
                weights[cell & (pairs.subject == s)].sum()
                for s in np.unique(pairs.subject[cell])
            ]
            assert np.allclose(shares, shares[0])


def test_epoch_draws_are_reproducible_and_differ_between_epochs(dataset):
    weights = pair_weights(forward_pairs(select(dataset, split="train")))
    first = sample_epoch(weights, seed=42, epoch=1, samples=200)
    assert np.array_equal(first, sample_epoch(weights, seed=42, epoch=1, samples=200))
    assert not np.array_equal(
        first, sample_epoch(weights, seed=42, epoch=2, samples=200)
    )
