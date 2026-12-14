"""Measure the composition and inverse defects of the codes (Table 3).

Example:

    python scripts/consistency.py --data $D --pca $O/shape_model.npz \\
        --checkpoints $O/runs/s42/best.pt $O/runs/s43/best.pt $O/runs/s44/best.pt \\
        --split test --cohort ADNI --out $O/consistency/LoCoFlow.json

Every pair of scans (s, t) of a subject is used. The composition defect goes
through the midpoint age u = (s + t) / 2 and the inverse defect goes from s to
t and back. Each defect is summed over all pairs and divided by the summed
predicted change, and reported as a percentage. Values are the mean over the
checkpoints (seeds) with their standard deviation. The result is printed, and
also written to --out when given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from locoflow.data import load_dataset, select
from locoflow.evaluation import load_checkpoints
from locoflow.metrics.consistency import defects
from locoflow.metrics.stats import seed_mean_and_sd
from locoflow.paths import data_dir
from locoflow.pca import PCAShapeModel


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", default=None, help="dataset folder (default: $LOCOFLOW_DATA)"
    )
    parser.add_argument(
        "--pca", type=Path, required=True, help="shape model from fit_pca.py"
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        required=True,
        help="one checkpoint per seed",
    )
    parser.add_argument(
        "--split", default="test", help="split to measure (default: test)"
    )
    parser.add_argument(
        "--cohort",
        default=None,
        help="cohort to measure (default: every cohort of the split)",
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="evaluate the network in double precision",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="output .json file (optional)"
    )
    args = parser.parse_args()

    dataset = load_dataset(data_dir(args.data))
    sequences = select(dataset, split=args.split, cohort=args.cohort)
    z = PCAShapeModel.load(args.pca).encode(sequences.meshes(dataset))
    dtype = torch.float64 if args.float64 else torch.float32

    per_checkpoint = [
        defects(
            model, z, sequences.ages, sequences.labels, sequences.offsets, dtype=dtype
        )
        for model in load_checkpoints(args.checkpoints)
    ]
    result: dict[str, object] = {
        "split": args.split,
        "cohort": args.cohort,
        "subjects": sequences.n_subjects,
        "per_checkpoint": per_checkpoint,
    }
    for key in ("composition", "inverse"):
        values = 100.0 * np.asarray([item[key] for item in per_checkpoint])
        # One value per seed, as a [seeds, 1] array: mean and SD over seeds.
        mean, sd = seed_mean_and_sd(values[:, None])
        result[f"{key}_percent"] = {"mean": mean, "sd": sd}

    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
