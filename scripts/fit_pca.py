"""Fit the PCA shape model (first stage) on the training meshes of a dataset.

Example:

    python scripts/fit_pca.py --data $D --cohort ADNI --out $O/shape_model.npz

The settings come from the shape_model section of configs/locoflow.json.
The output .npz file holds the PCA mean and components, the mean and standard
deviation of the training codes, the explained variance ratios and the faces.
The script also prints the explained variance and the reconstruction error of
every split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from locoflow.config import load_config
from locoflow.data import load_dataset, select
from locoflow.paths import data_dir, output_dir
from locoflow.pca import PCAShapeModel


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", default=None, help="dataset folder (default: $LOCOFLOW_DATA)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output .npz file (default: $LOCOFLOW_OUTPUT/shape_model.npz)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="configuration file (default: configs/locoflow.json)",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=None,
        help="number of kept components (default: from the configuration)",
    )
    parser.add_argument(
        "--cohort", default=None, help="fit on the training scans of this cohort only"
    )
    args = parser.parse_args()

    settings = load_config(args.config)["shape_model"]
    dataset = load_dataset(data_dir(args.data))
    components = int(args.components or settings["components"])
    # At least as many components are fitted as are kept.
    fit_components = max(components, int(settings["fit_components"]))

    training = select(dataset, split="train", cohort=args.cohort)
    model = PCAShapeModel.fit(
        training.meshes(dataset),
        components,
        dataset.faces,
        float(settings["code_std_floor"]),
        fit_components=fit_components,
        iterated_power=int(settings["iterated_power"]),
        random_state=int(settings["random_state"]),
    )
    out = args.out or output_dir(None) / "shape_model.npz"
    model.save(out)

    report = {
        "training_scans": training.n_scans,
        "components": components,
        "explained_variance": float(np.sum(model.explained_variance_ratio)),
    }
    for split in ("train", "val", "test"):
        in_split = dataset.scans["split"] == split
        if args.cohort is not None:
            in_split &= dataset.scans["cohort"] == args.cohort
        if not in_split.any():
            continue  # this split is not in the dataset
        sequences = select(dataset, split=split, cohort=args.cohort)
        rmse = model.reconstruction_rmse(sequences.meshes(dataset))
        report[f"rmse_mm_{split}"] = float(rmse.mean())

    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
