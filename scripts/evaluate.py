"""Score predictions of each subject's last scan (Tables 1 and 2).

LoCoFlow checkpoints, one per seed:

    python scripts/evaluate.py --data $D --pca $O/shape_model.npz \\
        --checkpoints $O/runs/s42/best.pt $O/runs/s43/best.pt $O/runs/s44/best.pt \\
        --seeds 42 43 44 --split test --cohort ADNI --out $O/eval/LoCoFlow/ADNI

Any other method, from prediction files, one per seed. The file format is
described in docs/DATA_FORMAT.md under "Prediction files".

    python scripts/evaluate.py --data $D \\
        --predictions rnn_s42.npz rnn_s43.npz rnn_s44.npz --seeds 42 43 44 \\
        --split test --cohort ADNI --out $O/eval/RNN/ADNI

The output folder receives subjects.csv, with one row per subject and seed,
and summary.json, with the table cells. --save-predictions also writes
LoCoFlow's predictions as prediction files, predictions_seed<k>.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from locoflow.config import load_config
from locoflow.data import load_dataset, select
from locoflow.evaluation import (
    Settings,
    load_checkpoints,
    load_prediction_files,
    model_predictions,
    save_prediction_files,
    score,
)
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
        "--pca",
        type=Path,
        default=None,
        help="shape model from fit_pca.py, needed with --checkpoints",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoints", nargs="+", type=Path, help="LoCoFlow checkpoints, one per seed"
    )
    source.add_argument(
        "--predictions",
        nargs="+",
        type=Path,
        help="prediction files of any method, one per seed",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="seed label of each file (default: 0, 1, 2 and so on)",
    )
    parser.add_argument(
        "--split", default="test", help="split to score (default: test)"
    )
    parser.add_argument(
        "--cohort",
        default=None,
        help="cohort to score (default: every cohort of the split)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="configuration file (default: configs/locoflow.json)",
    )
    parser.add_argument(
        "--assd", action="store_true", help="also compute the ASSD of every prediction"
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="evaluate the network in double precision",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device, for example cpu or cuda:0 (default: cpu)",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="also write LoCoFlow's predictions as prediction files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output folder (default: $LOCOFLOW_OUTPUT/evaluation/<cohort>_<split>, "
        "with all as the cohort when --cohort is not given)",
    )
    args = parser.parse_args()

    files = args.checkpoints or args.predictions
    if args.seeds is not None and len(args.seeds) != len(files):
        parser.error("--seeds needs one label per checkpoint or prediction file")
    if args.checkpoints and args.pca is None:
        parser.error("--checkpoints needs --pca")

    evaluation = load_config(args.config)["evaluation"]
    settings = Settings(
        history_max_scans=int(evaluation["history_max_scans"]),
        long_years=float(evaluation["long_follow_up_years"]),
        assd=args.assd,
    )
    dataset = load_dataset(data_dir(args.data))
    sequences = select(dataset, split=args.split, cohort=args.cohort)
    out = output_dir(args.out, "evaluation", f"{args.cohort or 'all'}_{args.split}")
    seeds = args.seeds or list(range(len(files)))

    if args.checkpoints:
        dtype = torch.float64 if args.float64 else torch.float32
        predictions = model_predictions(
            load_checkpoints(args.checkpoints),
            PCAShapeModel.load(args.pca),
            dataset,
            sequences,
            settings,
            dtype,
            device=args.device,
        )
        if args.save_predictions:
            save_prediction_files(predictions, out, seeds)
    else:
        predictions = load_prediction_files(args.predictions)

    rows, summary = score(predictions, dataset, sequences, settings, seeds)
    summary.update(
        {"split": args.split, "cohort": args.cohort, "subjects": sequences.n_subjects}
    )
    rows.to_csv(out / "subjects.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    shown = {
        key: summary[key]
        for key in ("vertex", "history", "vertex_long", "CN", "AD")
        if key in summary
    }
    print(json.dumps(shown, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
