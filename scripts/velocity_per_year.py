"""Velocity and accumulated surface change along each subject's prediction (Fig. 5).

Example:

    python scripts/velocity_per_year.py --data $D --pca $O/shape_model.npz \\
        --checkpoints $O/runs/s42/best.pt $O/runs/s43/best.pt $O/runs/s44/best.pt \\
        --checkpoints-no-disease $O/runs/no_head_s42/best.pt \\
            $O/runs/no_head_s43/best.pt $O/runs/no_head_s44/best.pt \\
        --split test --cohorts ADNI AIBL OASIS-3 --out $O/velocity_per_year

The lines show the model. Each subject's first scan is predicted forward year
by year. At each year the script records the mean outward normal speed of the
decoded mesh, in mm/year, and the change accumulated since the first scan.
Only subjects who stay below age_limit for the whole horizon are used. Values
are averaged over seeds, then over the subjects of each group, with a
bootstrap 95% confidence interval.

The circles show the scans. Each later scan is rigidly aligned to an earlier
one and the rigid part is removed. Speeds come from consecutive windows at
least rate_window_min_years long, and shifts are measured against the first
scan. Both are averaged for each subject within two-year bins, then over
subjects, with a bootstrap 95% confidence interval. The settings are in the
velocity section of configs/locoflow.json.

The output folder receives trajectories.npz (the speed and change of every
subject), velocity_per_year.json (the plotted values) and
velocity_per_year.png (the figure).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from locoflow.config import load_config
from locoflow.data import Dataset, load_dataset, select
from locoflow.evaluation import load_checkpoints
from locoflow.metrics.stats import bootstrap_mean_ci
from locoflow.metrics.velocity import (
    accumulate,
    binned_means,
    measured_changes,
    measured_windows,
    trajectory_normal_speed,
)
from locoflow.paths import data_dir, output_dir
from locoflow.pca import PCAShapeModel

COLOURS = {"CN": "#1f77b4", "AD": "#d62728"}


@dataclass
class FirstScans:
    """The first scan of every subject, over all cohorts."""

    z0: np.ndarray  # standardised code of the first scan, [S, m]
    start: np.ndarray  # age at the first scan, [S]
    label: np.ndarray  # diagnosis input d, [S]
    group: np.ndarray  # CN or AD, [S]
    keys: np.ndarray  # "<cohort>|<subject_id>", [S]

    def subset(self, keep: np.ndarray) -> "FirstScans":
        """Return the subjects where keep is True."""
        return FirstScans(**{f.name: getattr(self, f.name)[keep] for f in fields(self)})


def first_scans(
    dataset: Dataset, shape_model: PCAShapeModel, split: str, cohorts: list[str]
) -> FirstScans:
    """Encode the first scan of every subject of the given cohorts."""
    parts: dict[str, list[np.ndarray]] = {f.name: [] for f in fields(FirstScans)}
    for cohort in cohorts:
        sequences = select(dataset, split=split, cohort=cohort)
        firsts = sequences.first
        parts["z0"].append(shape_model.encode(sequences.meshes(dataset, firsts)))
        parts["start"].append(sequences.ages[firsts])
        parts["label"].append(sequences.subject_labels.astype(np.float64))
        parts["group"].append(sequences.groups)
        parts["keys"].append(
            np.asarray([f"{cohort}|{s}" for s in sequences.subject_ids])
        )
    return FirstScans(
        **{name: np.concatenate(arrays) for name, arrays in parts.items()}
    )


def measured_rows(
    dataset: Dataset,
    split: str,
    cohorts: list[str],
    horizon: int,
    age_limit: float,
    window_min_years: float,
) -> tuple[list[dict], list[dict]]:
    """Measure speeds and shifts from the scans of the subjects used for the lines."""
    windows: list[dict] = []
    changes: list[dict] = []
    for cohort in cohorts:
        sequences = select(dataset, split=split, cohort=cohort)
        bounds = zip(sequences.offsets[:-1], sequences.offsets[1:])
        for position, (begin, end) in enumerate(bounds):
            if sequences.ages[begin] + horizon > age_limit:
                continue
            meshes = sequences.meshes(dataset, np.arange(begin, end)).astype(np.float64)
            ages = sequences.ages[begin:end]
            tags = {
                "key": f"{cohort}|{sequences.subject_ids[position]}",
                "group": sequences.groups[position],
            }
            for row in measured_windows(meshes, ages, dataset.faces, window_min_years):
                windows.append({**row, **tags})
            for row in measured_changes(meshes, ages, dataset.faces):
                changes.append({**row, **tags})
    return windows, changes


def lines(
    values: np.ndarray, groups: np.ndarray, draws: int, seed: int
) -> dict[str, list[dict]]:
    """Return the subject mean of each group and year, with a bootstrap 95% CI."""
    output = {}
    for group in ("CN", "AD"):
        part = values[groups == group]
        cells = []
        for year in range(values.shape[1]):
            mean, low, high = bootstrap_mean_ci(part[:, year], draws, seed)
            cells.append({"mean": mean, "low": low, "high": high, "n": int(len(part))})
        output[group] = cells
    return output


def draw(result: dict, path: Path) -> None:
    """Draw velocity and accumulated change against years since the first scan."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    years = np.asarray(result["years"])
    panels = (
        ("velocity", "measured_velocity", "Velocity (mm/year)"),
        ("change", "measured_change", "Change since first scan (mm)"),
    )
    for ax, (kind, measured, title) in zip(axes, panels):
        # Model lines: solid with the diagnosis, dashed without it.
        for condition, style in (("with_diagnosis", "-"), ("without_diagnosis", "--")):
            if condition not in result:
                continue
            for group in ("CN", "AD"):
                cells = result[condition][kind][group]
                ax.plot(
                    years,
                    [cell["mean"] for cell in cells],
                    style,
                    color=COLOURS[group],
                    lw=1.4,
                    label=f"{group}, {condition.replace('_', ' ')}",
                )

        # Measured values: open circles with their intervals.
        for group in ("CN", "AD"):
            cells = [
                cell for cell in result[measured][group] if np.isfinite(cell["mean"])
            ]
            if not cells:
                continue
            below = [cell["mean"] - cell["low"] for cell in cells]
            above = [cell["high"] - cell["mean"] for cell in cells]
            ax.errorbar(
                [cell["x"] for cell in cells],
                [cell["mean"] for cell in cells],
                yerr=[below, above],
                fmt="o",
                mfc="white",
                color=COLOURS[group],
                ms=3.5,
                capsize=1.5,
                lw=0.8,
            )

        ax.axhline(0.0, color="#999999", lw=0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Years since first scan", fontsize=8)

    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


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
        help="checkpoints of the full model, one per seed",
    )
    parser.add_argument(
        "--checkpoints-no-disease",
        nargs="+",
        type=Path,
        default=None,
        help="checkpoints trained with --no-disease-head, one per seed (optional)",
    )
    parser.add_argument("--split", default="test", help="split to use (default: test)")
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=None,
        help="cohorts to pool (default: every cohort of the split)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=None,
        help="horizon in years (default: from the configuration)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="configuration file (default: configs/locoflow.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output folder (default: $LOCOFLOW_OUTPUT/velocity_per_year)",
    )
    args = parser.parse_args()

    velocity = load_config(args.config)["velocity"]
    horizon = int(args.years or velocity["trajectory_years"])
    age_limit = float(velocity["age_limit"])
    draws = int(velocity["bootstrap_draws"])
    seed = int(velocity["bootstrap_seed"])

    dataset = load_dataset(data_dir(args.data))
    shape_model = PCAShapeModel.load(args.pca)
    if args.cohorts:
        cohorts = args.cohorts
    else:
        in_split = dataset.scans["split"] == args.split
        cohorts = sorted(dataset.scans.loc[in_split, "cohort"].unique())

    # Subjects whose whole horizon stays below the age limit.
    subjects = first_scans(dataset, shape_model, args.split, cohorts)
    subjects = subjects.subset(subjects.start + horizon <= age_limit)
    windows, changes = measured_rows(
        dataset,
        args.split,
        cohorts,
        horizon,
        age_limit,
        float(velocity["window_min_years"]),
    )

    years = np.arange(horizon + 1, dtype=np.float64)
    result: dict = {
        "years": years.tolist(),
        "cohorts": cohorts,
        "subjects": {g: int(np.sum(subjects.group == g)) for g in ("CN", "AD")},
    }

    # Model lines, with the diagnosis and, if given, without it.
    conditions = [("with_diagnosis", args.checkpoints, subjects.label)]
    if args.checkpoints_no_disease:
        no_diagnosis = np.zeros_like(subjects.label)
        conditions.append(
            ("without_diagnosis", args.checkpoints_no_disease, no_diagnosis)
        )
    arrays = {}
    for name, paths, d in conditions:
        speed = trajectory_normal_speed(
            load_checkpoints(paths),
            shape_model,
            subjects.z0,
            subjects.start,
            d,
            years,
            dataset.faces,
            age_limit,
        )
        change = accumulate(speed, years)
        arrays[f"{name}__velocity"] = speed
        arrays[f"{name}__change"] = change
        result[name] = {
            "velocity": lines(speed, subjects.group, draws, seed),
            "change": lines(change, subjects.group, draws, seed),
        }

    # Measured values in bins of years since the first scan.
    bins = velocity["bins"]
    min_subjects = int(velocity["bin_min_subjects"])
    rate_min = float(velocity["rate_window_min_years"])
    long_windows = [row for row in windows if row["years"] >= rate_min]
    measured = (
        ("measured_velocity", long_windows, "mid_years_since_first", "normal_speed"),
        ("measured_change", changes, "years_since_first", "normal_shift"),
    )
    for name, rows, x_key, value_key in measured:
        result[name] = {}
        for group in ("CN", "AD"):
            part = [row for row in rows if row["group"] == group]
            result[name][group] = binned_means(
                np.asarray([row["key"] for row in part]),
                np.asarray([row[x_key] for row in part], dtype=float),
                np.asarray([row[value_key] for row in part], dtype=float),
                bins,
                horizon,
                min_subjects,
                draws,
                seed,
            )

    out = output_dir(args.out, "velocity_per_year")
    np.savez(
        out / "trajectories.npz",
        keys=subjects.keys,
        group=subjects.group,
        start_age=subjects.start,
        years=years,
        **arrays,
    )
    (out / "velocity_per_year.json").write_text(json.dumps(result, indent=2) + "\n")
    draw(result, out / "velocity_per_year.png")

    for name, _paths, _d in conditions:
        first = {g: float(result[name]["velocity"][g][0]["mean"]) for g in ("CN", "AD")}
        ratio = first["AD"] / first["CN"] if first["CN"] != 0.0 else float("nan")
        print(
            f"{name}: velocity at the first scan (mm/year) "
            f"CN {first['CN']:.4f}, AD {first['AD']:.4f}, AD over CN {ratio:.2f}"
        )
    print(f"subjects {result['subjects']}. wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
