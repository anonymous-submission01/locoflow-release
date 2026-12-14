#!/usr/bin/env python3
"""Split the subjects of one cohort, using the master cohort of qc.py select.

Two modes are available.

stratified, for the training cohort. Within each baseline diagnosis the subject
identifiers are sorted as strings, shuffled with random.Random(f"{seed}:{diagnosis}")
and cut into train, val and test. The sizes are
n_val = max(1, round(n * val_ratio)), n_test = max(1, round(n * test_ratio)), and
n_train is the rest.

all-test, for the external cohorts. Every subject is a test subject.

The split is drawn before the mesh exclusions of each structure, so both
structures share one subject split. The cohort of a structure is the subset of its
kept subjects. The script writes splits.csv (subject_id, diagnosis, split) and
split_summary.json into the selection folder.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")


def split_sizes(total: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Return the number of training, validation and test subjects."""
    _train_ratio, val_ratio, test_ratio = ratios
    if total < 3 or min(ratios) <= 0 or abs(sum(ratios) - 1.0) > 1.0e-8:
        raise ValueError(
            "need at least three subjects per diagnosis, "
            "and positive split ratios that sum to one"
        )
    n_val = max(1, int(round(total * val_ratio)))
    n_test = max(1, int(round(total * test_ratio)))
    n_train = total - n_val - n_test
    if n_train < 1:
        raise ValueError(f"cannot leave any training subject out of {total} subjects")
    return n_train, n_val, n_test


def stratified_assignment(
    subjects: pd.DataFrame, seed: int, ratios: tuple[float, float, float]
) -> dict[str, str]:
    """Assign each subject to a split, separately within each diagnosis."""
    assignment: dict[str, str] = {}
    for diagnosis in sorted(subjects["diagnosis"].dropna().astype(str).unique()):
        in_group = subjects["diagnosis"] == diagnosis
        ids = sorted(subjects.loc[in_group, "subject_id"].astype(str))
        random.Random(f"{seed}:{diagnosis}").shuffle(ids)

        n_train, n_val, _n_test = split_sizes(len(ids), ratios)
        for subject in ids[:n_train]:
            assignment[subject] = "train"
        for subject in ids[n_train : n_train + n_val]:
            assignment[subject] = "val"
        for subject in ids[n_train + n_val :]:
            assignment[subject] = "test"

    if len(assignment) != len(subjects):
        raise RuntimeError("some subjects have no diagnosis, so they got no split")
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--selection-dir",
        required=True,
        type=Path,
        help="the --output-dir of qc.py select, which holds master.csv",
    )
    parser.add_argument(
        "--mode",
        choices=("stratified", "all-test"),
        default="stratified",
        help="stratified for the training cohort, all-test for external cohorts",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="shuffle seed (default: 42)"
    )
    parser.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        default=(0.8, 0.1, 0.1),
        metavar=("TRAIN", "VAL", "TEST"),
        help="split ratios (default: 0.8 0.1 0.1)",
    )
    args = parser.parse_args()

    master = pd.read_csv(
        args.selection_dir / "master.csv", dtype={"subject_id": str, "scan_id": str}
    )
    subjects = master.drop_duplicates("subject_id")[["subject_id", "diagnosis"]].copy()
    if args.mode == "all-test":
        assignment = {subject: "test" for subject in subjects["subject_id"].astype(str)}
    else:
        assignment = stratified_assignment(subjects, int(args.seed), tuple(args.ratios))

    subjects["split"] = subjects["subject_id"].astype(str).map(assignment)
    subjects = subjects.sort_values(["split", "diagnosis", "subject_id"], kind="stable")
    subjects.to_csv(args.selection_dir / "splits.csv", index=False)

    counts = {}
    for split in SPLITS:
        diagnoses = subjects.loc[subjects["split"] == split, "diagnosis"]
        counts[split] = diagnoses.value_counts().sort_index().astype(int).to_dict()
    summary = {
        "mode": args.mode,
        "seed": int(args.seed),
        "ratios": list(args.ratios),
        "subjects_by_split_diagnosis": counts,
    }
    summary_path = args.selection_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
