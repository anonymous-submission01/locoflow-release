#!/usr/bin/env python3
"""Write one LoCoFlow dataset folder for one structure, from one or more cohorts.

Each --cohort NAME=SELECTION_DIR names an output folder of qc.py select, which
also holds the splits.csv of split.py. For every kept scan, the mesh in
correspondence in mm (final_ply_mm) is read. All meshes must share one face
array, which they do when every cohort used the same template.

The script writes:

  meshes.npy  float32 [N, V, 3]   vertices in mm, rows in the order of scans.csv
  faces.npy   int64   [F, 3]
  scans.csv   scan_id, subject_id, cohort, split, age, label, diagnosis

scan_id and subject_id are prefixed with the cohort name (ADNI:...), because
identifiers of different cohorts can be the same. Rows are ordered by cohort, in
the order given, then by split (train, val, test), subject and age. Subjects with
a scan without an age are left out and reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def read_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the vertices and faces of a mesh file, without any processing."""
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(
        mesh.faces, dtype=np.int64
    )


def cohort_rows(name: str, selection_dir: Path, structure: str) -> pd.DataFrame:
    """Return the scans.csv rows of one cohort, with the path of each mesh."""
    keep = pd.read_csv(
        selection_dir / f"{structure}_keep.csv",
        dtype={"scan_id": str, "subject_id": str},
    )
    splits = pd.read_csv(selection_dir / "splits.csv", dtype={"subject_id": str})
    frame = keep.merge(
        splits[["subject_id", "split"]],
        on="subject_id",
        how="left",
        validate="many_to_one",
    )

    missing = sorted(frame.loc[frame["split"].isna(), "subject_id"].unique())
    if missing:
        raise ValueError(
            f"{name}: {len(missing)} subjects have no split, for example {missing[:5]}"
        )

    incomplete = frame[["age_years", "visit_month"]].isna().any(axis=1)
    if incomplete.any():
        dropped = sorted(frame.loc[incomplete, "subject_id"].astype(str).unique())
        print(
            f"[{name}] left out {len(dropped)} subject(s) "
            "with a scan without age or visit time",
            flush=True,
        )
        frame = frame.loc[~frame["subject_id"].astype(str).isin(dropped)].copy()

    if not set(frame["label"].astype(int)).issubset({0, 1}):
        raise ValueError(
            f"{name}: labels must be 0 or 1. "
            "Set them with qc.py select --negative-diagnosis and --positive-diagnosis"
        )

    frame["order"] = frame["split"].map(SPLIT_ORDER)
    frame = frame.sort_values(
        ["order", "subject_id", "age_years", "scan_id"], kind="stable"
    )
    return pd.DataFrame(
        {
            "scan_id": [f"{name}:{value}" for value in frame["scan_id"]],
            "subject_id": [f"{name}:{value}" for value in frame["subject_id"]],
            "cohort": name,
            "split": frame["split"].to_numpy(),
            "age": frame["age_years"].astype(float).to_numpy(),
            "label": frame["label"].astype(int).to_numpy(),
            "diagnosis": frame["diagnosis"].astype(str).to_numpy(),
            "mesh_path": frame["mesh_path_mm"].astype(str).to_numpy(),
        }
    )


def read_meshes(paths: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Read every mesh and check that they all share the faces of the first one."""
    faces = None
    meshes = None
    for index, path in enumerate(paths):
        vertices, mesh_faces = read_mesh(path)
        if faces is None:
            faces = mesh_faces
            meshes = np.empty((len(paths), len(vertices), 3), dtype=np.float32)
        elif not np.array_equal(mesh_faces, faces) or len(vertices) != meshes.shape[1]:
            raise ValueError(
                f"{path}: the faces differ from the first mesh. "
                "All cohorts must share one template"
            )
        meshes[index] = vertices
        if (index + 1) % 500 == 0 or index + 1 == len(paths):
            print(f"  read {index + 1:,} of {len(paths):,} meshes", flush=True)
    return meshes, faces


def split_counts(scans: pd.DataFrame) -> dict[str, dict[str, dict[str, int]]]:
    """Count the subjects and scans of each split of each cohort."""
    counts = {}
    for cohort, group in scans.groupby("cohort", sort=False):
        counts[cohort] = {}
        for split in SPLIT_ORDER:
            in_split = group["split"] == split
            if in_split.any():
                counts[cohort][split] = {
                    "subjects": int(group.loc[in_split, "subject_id"].nunique()),
                    "scans": int(in_split.sum()),
                }
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--structure", required=True, help="left_hippocampus or left_lateral_ventricle"
    )
    parser.add_argument(
        "--cohort",
        required=True,
        action="append",
        metavar="NAME=SELECTION_DIR",
        help="repeat for each cohort, training cohort first, "
        "for example ADNI=/path/to/selection/ADNI",
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="dataset folder to write"
    )
    args = parser.parse_args()

    tables = []
    for item in args.cohort:
        name, _, folder = item.partition("=")
        if not name or not folder:
            raise ValueError(f"--cohort expects NAME=SELECTION_DIR, got {item!r}")
        tables.append(cohort_rows(name, Path(folder).expanduser(), args.structure))
    scans = pd.concat(tables, ignore_index=True)

    if scans["scan_id"].duplicated().any():
        raise ValueError("two scans have the same scan_id")
    same_age = scans.groupby("subject_id")["age"].apply(
        lambda ages: ages.duplicated().any()
    )
    if same_age.any():
        raise ValueError("two scans of one subject have the same age")

    meshes, faces = read_meshes(scans["mesh_path"])

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "meshes.npy", meshes)
    np.save(args.out / "faces.npy", faces.astype(np.int64))
    scans.drop(columns="mesh_path").to_csv(args.out / "scans.csv", index=False)

    summary = {
        "structure": args.structure,
        "scans": int(len(scans)),
        "vertices": int(meshes.shape[1]),
        "faces": int(len(faces)),
        "counts": split_counts(scans),
    }
    summary_path = args.out / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
