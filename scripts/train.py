"""Train the cocycle network (second stage) on the frozen PCA codes.

Example:

    python scripts/train.py --data $D --pca $O/shape_model.npz \\
        --structure hippocampus --seed 42 --out $O/runs/s42

All hyperparameters are read from configs/locoflow.json. --override changes
one of them, for example --override loss.inv=0. --no-disease-head trains the
variant without the diagnosis input, Phi = z + (t - s) phi_C. Its pair
sampling and checkpoint selection are the same as for the full model.

The run folder receives best.pt (the selected epoch), last.pt, history.jsonl,
summary.json and config.json. Without --out the folder is
$LOCOFLOW_OUTPUT/runs/s<seed>, or $LOCOFLOW_OUTPUT/runs/no_head_s<seed> with
--no-disease-head. A run with --override must name its folder with --out, so
it cannot overwrite the main run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from locoflow.config import load_config, parse_override
from locoflow.data import load_dataset
from locoflow.paths import data_dir, output_dir
from locoflow.pca import PCAShapeModel
from locoflow.train import train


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
        "--config",
        default=None,
        help="configuration file (default: configs/locoflow.json)",
    )
    parser.add_argument(
        "--structure",
        default=None,
        help="entry of the structures section of the configuration",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="random seed (default: 42)"
    )
    parser.add_argument("--out", type=Path, default=None, help="run folder (see above)")
    parser.add_argument(
        "--no-disease-head", action="store_true", help="train without phi_D"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="number of epochs (default: from the configuration)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device, for example cpu or cuda:0 (default: cpu)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="change one setting, as section.key=value with a JSON value "
        "(can be repeated)",
    )
    args = parser.parse_args()

    if args.override and args.out is None:
        parser.error(
            "give --out together with --override, so the main run is not overwritten"
        )
    try:
        overrides = parse_override(args.override)
        config = load_config(args.config, args.structure, overrides)
    except (KeyError, ValueError) as error:
        parser.error(str(error))

    run_name = f"no_head_s{args.seed}" if args.no_disease_head else f"s{args.seed}"
    out = output_dir(args.out, "runs", run_name)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    summary = train(
        load_dataset(data_dir(args.data)),
        PCAShapeModel.load(args.pca),
        config,
        out,
        seed=args.seed,
        disease_head=False if args.no_disease_head else None,
        epochs=args.epochs,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
