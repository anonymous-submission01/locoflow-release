"""Read a dataset folder and arrange its scans by subject.

A dataset folder (docs/DATA_FORMAT.md) holds three files. meshes.npy has shape
[N, V, 3] and holds the vertices in mm, with all meshes in correspondence.
faces.npy has shape [F, 3]. scans.csv has one row per mesh, in the same order.

The function select() takes the rows of one split, and optionally one cohort,
and returns them as Sequences. Subjects keep the order of their first row and
the scans of each subject are sorted by age.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("scan_id", "subject_id", "cohort", "split", "age", "label")
SPLITS = ("train", "val", "test")

# Outputs call label 0 "CN" and label 1 "AD".
GROUP_NAMES = {0: "CN", 1: "AD"}


@dataclass
class Dataset:
    """The meshes, the shared faces and the scan table of one dataset folder."""

    root: Path
    scans: pd.DataFrame
    meshes: np.ndarray
    faces: np.ndarray

    @property
    def vertices(self) -> int:
        """Number of vertices of every mesh."""
        return int(self.meshes.shape[1])


def _subjects_with_several(scans: pd.DataFrame, column: str) -> list[str]:
    """Return the subjects that have more than one value in a column."""
    counts = scans.groupby("subject_id")[column].nunique()
    return sorted(counts.index[counts > 1].astype(str))


def load_dataset(root: str | Path, mmap: bool = True) -> Dataset:
    """Read a dataset folder and check that its three files agree."""
    root = Path(root)
    text_columns = {"scan_id": str, "subject_id": str, "cohort": str, "split": str}
    scans = pd.read_csv(root / "scans.csv", dtype=text_columns)

    missing = [name for name in REQUIRED_COLUMNS if name not in scans]
    if missing:
        raise KeyError(f"{root / 'scans.csv'} lacks the columns {missing}")

    meshes = np.load(root / "meshes.npy", mmap_mode="r" if mmap else None)
    faces = np.load(root / "faces.npy").astype(np.int64)

    if meshes.ndim != 3 or meshes.shape[2] != 3 or len(meshes) != len(scans):
        raise ValueError(
            f"meshes.npy has shape {meshes.shape}, which does not match "
            f"the {len(scans)} rows of scans.csv"
        )
    faces_in_range = faces.min() >= 0 and faces.max() < meshes.shape[1]
    if faces.ndim != 2 or faces.shape[1] != 3 or not faces_in_range:
        raise ValueError("faces.npy must hold [F, 3] vertex indices")
    if scans["scan_id"].duplicated().any():
        raise ValueError("every scan_id must be unique")
    if not set(scans["split"]).issubset(SPLITS):
        raise ValueError(f"split must be one of {SPLITS}")
    if not set(scans["label"].astype(int)).issubset({0, 1}):
        raise ValueError("label must be 0 (control) or 1 (disease)")

    mixed_labels = _subjects_with_several(scans, "label")
    if mixed_labels:
        raise ValueError(
            f"each subject needs one label, but these have two: {mixed_labels[:5]}"
        )
    mixed_splits = _subjects_with_several(scans, "split")
    if mixed_splits:
        raise ValueError(
            f"each subject needs one split, but these have two: {mixed_splits[:5]}"
        )

    return Dataset(root=root, scans=scans, meshes=meshes, faces=faces)


@dataclass
class Sequences:
    """The scans of a set of subjects, grouped by subject and sorted by age.

    Attributes:
        rows: row of each scan in meshes.npy, shape [n].
        offsets: subject boundaries, shape [S + 1]. The scans of subject k are
            the positions offsets[k] to offsets[k + 1] - 1.
        subject_ids, subject_labels, subject_cohorts: one entry per subject.
        ages: age of each scan in years, shape [n].
        scan_ids: identifier of each scan, shape [n].
    """

    rows: np.ndarray
    offsets: np.ndarray
    subject_ids: np.ndarray
    subject_labels: np.ndarray
    subject_cohorts: np.ndarray
    ages: np.ndarray
    scan_ids: np.ndarray

    @property
    def n_subjects(self) -> int:
        """Number of subjects."""
        return len(self.offsets) - 1

    @property
    def n_scans(self) -> int:
        """Number of scans."""
        return len(self.rows)

    @property
    def labels(self) -> np.ndarray:
        """Label of each scan, which is the label of its subject."""
        return np.repeat(self.subject_labels, np.diff(self.offsets))

    @property
    def subject_index(self) -> np.ndarray:
        """Position of the subject of each scan."""
        return np.repeat(np.arange(self.n_subjects), np.diff(self.offsets))

    @property
    def first(self) -> np.ndarray:
        """Position of each subject's first scan, shape [S]."""
        return self.offsets[:-1].copy()

    @property
    def last(self) -> np.ndarray:
        """Position of each subject's last scan, shape [S]."""
        return self.offsets[1:] - 1

    @property
    def groups(self) -> np.ndarray:
        """Group name of each subject: CN for label 0 and AD for label 1."""
        return np.asarray([GROUP_NAMES[int(label)] for label in self.subject_labels])

    def meshes(
        self, dataset: Dataset, positions: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the observed meshes [n, V, 3] in float32.

        By default all scans are returned. Pass positions to return a subset.
        """
        if positions is None:
            rows = self.rows
        else:
            rows = self.rows[np.asarray(positions)]
        return np.asarray(dataset.meshes[rows], dtype=np.float32)


def select(
    dataset: Dataset,
    split: str | None = None,
    cohort: str | None = None,
    min_scans: int = 2,
) -> Sequences:
    """Select the subjects of one split, and optionally one cohort.

    Only subjects with at least min_scans scans are kept.
    """
    table = dataset.scans.copy()
    table["_row"] = np.arange(len(table))  # the row of each scan in meshes.npy
    if split is not None:
        table = table.loc[table["split"] == split]
    if cohort is not None:
        table = table.loc[table["cohort"] == cohort]

    # Subjects keep the order of their first row. Scans are sorted by age.
    first_seen = dict.fromkeys(table["subject_id"])
    order = {subject: position for position, subject in enumerate(first_seen)}
    table = table.assign(_subject=table["subject_id"].map(order))
    table = table.sort_values(["_subject", "age"], kind="stable")

    counts = table.groupby("_subject", sort=True).size()
    table = table.loc[table["_subject"].isin(counts.index[counts >= min_scans])]
    if table.empty:
        raise ValueError(
            f"no subject has at least {min_scans} scans "
            f"in split={split!r}, cohort={cohort!r}"
        )

    age_steps = table.groupby("_subject")["age"].diff().dropna()
    if (age_steps <= 0).any():
        raise ValueError("two scans of one subject have the same age")

    counts = table.groupby("_subject", sort=True).size().to_numpy()
    firsts = table.drop_duplicates("_subject")
    return Sequences(
        rows=table["_row"].to_numpy(np.int64),
        offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        subject_ids=firsts["subject_id"].to_numpy(str),
        subject_labels=firsts["label"].to_numpy(np.int64),
        subject_cohorts=firsts["cohort"].to_numpy(str),
        ages=table["age"].to_numpy(np.float64),
        scan_ids=table["scan_id"].to_numpy(str),
    )


@dataclass
class Pairs:
    """Every pair of scans (i, j) of one subject with i < j.

    The entries are positions in a Sequences object. middle is the position of
    the middle scan, i + (j - i) // 2, when the pair skips at least one scan,
    and -1 when the two scans are adjacent.
    """

    source: np.ndarray
    target: np.ndarray
    middle: np.ndarray
    subject: np.ndarray
    label: np.ndarray

    def __len__(self) -> int:
        return len(self.source)

    @property
    def adjacent(self) -> np.ndarray:
        """True for pairs of consecutive scans."""
        return self.middle < 0


def forward_pairs(sequences: Sequences) -> Pairs:
    """Return all forward pairs, subject by subject, in increasing order."""
    source, target, middle, subject = [], [], [], []
    bounds = zip(sequences.offsets[:-1], sequences.offsets[1:])

    for position, (begin, end) in enumerate(bounds):
        for i in range(int(begin), int(end) - 1):
            for j in range(i + 1, int(end)):
                source.append(i)
                target.append(j)
                middle.append(i + (j - i) // 2 if j - i > 1 else -1)
                subject.append(position)

    subject_array = np.asarray(subject, dtype=np.int64)
    return Pairs(
        source=np.asarray(source, dtype=np.int64),
        target=np.asarray(target, dtype=np.int64),
        middle=np.asarray(middle, dtype=np.int64),
        subject=subject_array,
        label=sequences.subject_labels[subject_array],
    )
