"""Small shapes and a tiny dataset folder for the tests.

Nothing here is real data. The dataset is a set of spheres that shrink
slowly with age, faster for label 1 than for label 0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def icosphere(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return a unit icosphere as vertices [V, 3] and outward-wound faces [F, 3]."""
    t = (1.0 + 5.0**0.5) / 2.0
    # fmt: off
    vertices = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    # fmt: on
    points = [np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for v in vertices]

    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def middle(a: int, b: int) -> int:
            """Index of the midpoint of edge (a, b), pushed out to the sphere."""
            key = (min(a, b), max(a, b))
            if key not in cache:
                point = points[a] + points[b]
                points.append(point / np.linalg.norm(point))
                cache[key] = len(points) - 1
            return cache[key]

        refined = []
        for a, b, c in faces:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = refined

    return np.asarray(points), np.asarray(faces, dtype=np.int64)


# Subjects per label in each split of the tiny dataset.
TINY_LAYOUT = {"train": 6, "val": 2, "test": 2}


def make_tiny_dataset(folder: Path, seed: int = 0) -> Path:
    """Write a tiny dataset folder (meshes.npy, faces.npy, scans.csv) and return it.

    Every subject has three or four scans, 1.5 years apart. Each subject has
    its own ellipsoid shape, which shrinks by 1% a year for label 0 and by 3%
    a year for label 1, plus a little noise.
    """
    sphere, faces = icosphere(1)
    rng = np.random.default_rng(seed)
    rows, meshes = [], []

    for split, per_label in TINY_LAYOUT.items():
        for label in (0, 1):
            for k in range(per_label):
                subject = f"{split}_{label}_{k}"
                shape = sphere * (1.0 + 0.1 * rng.normal(size=3))
                start = 60.0 + 3.0 * k + rng.uniform(0.0, 1.0)
                for j in range(3 + k % 2):
                    age = start + 1.5 * j
                    shrink = 1.0 - (0.01 + 0.02 * label) * (age - 60.0)
                    noise = 0.005 * rng.normal(size=shape.shape)
                    meshes.append(shape * shrink + noise)
                    rows.append(
                        {
                            "scan_id": f"{subject}_{j}",
                            "subject_id": subject,
                            "cohort": "TOY",
                            "split": split,
                            "age": age,
                            "label": label,
                        }
                    )

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "meshes.npy", np.asarray(meshes, dtype=np.float32))
    np.save(folder / "faces.npy", faces)
    pd.DataFrame(rows).to_csv(folder / "scans.csv", index=False)
    return folder
