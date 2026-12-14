"""Score predictions of each subject's last scan.

Every test subject is predicted from its first scan to its last scan. For
each subject and seed the following are measured:

* Vertex error e_2: the mean distance between corresponding vertices of the
  predicted and the observed last mesh, in mm.
* History error: the last scan is predicted from each of the most recent
  earlier scans, at most four of them, and the decoded meshes are averaged
  vertex by vertex. Every subject is scored. A subject with two scans has a
  single earlier scan, so its history prediction is its normal prediction.
* Annual volume change: 100 log(V_t / V_s) / (t - s), where V_s is the volume
  of the observed first mesh, V_t the volume of the predicted or observed
  last mesh, and t - s the age difference in years.
* Optionally the ASSD against the observed last mesh.

A table value is the mean over subjects of each subject's seed average. Its
spread is the standard deviation over seeds of the per seed means. Other
methods are scored in the same way from prediction files, see
load_prediction_files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from locoflow.data import Dataset, Sequences
from locoflow.metrics.stats import seed_mean_and_sd
from locoflow.metrics.surface import assd as assd_metric
from locoflow.metrics.vertex import vertex_error
from locoflow.metrics.volume import annual_rate, volume
from locoflow.model import CocycleNetwork
from locoflow.pca import PCAShapeModel
from locoflow.predict import first_last_predictions, history_predictions


@dataclass
class Settings:
    """Evaluation settings.

    Attributes:
        history_max_scans: how many earlier scans the history prediction uses.
        long_years: subjects followed for more than this many years enter the
            long follow-up vertex error, vertex_long.
        assd: whether to compute the ASSD as well.
    """

    history_max_scans: int = 4
    long_years: float = 6.0
    assd: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a dictionary, for summary.json."""
        return asdict(self)


def load_checkpoints(paths: Sequence[str | Path]) -> list[CocycleNetwork]:
    """Load one network per checkpoint file, usually one per seed."""
    return [CocycleNetwork.load(path) for path in paths]


def model_predictions(
    models: Sequence[CocycleNetwork],
    shape_model: PCAShapeModel,
    dataset: Dataset,
    sequences: Sequences,
    settings: Settings,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> list[dict[str, np.ndarray]]:
    """Predict the last scans with every model, each subject with its own diagnosis.

    Returns one dictionary per model with the keys subject_id, first_last and
    history, in the format of the prediction files.
    """
    output = []
    for model in models:
        first_last = first_last_predictions(
            model, shape_model, dataset, sequences, dtype, device=device
        )
        history = history_predictions(
            model,
            shape_model,
            dataset,
            sequences,
            settings.history_max_scans,
            dtype,
            device=device,
        )
        output.append(
            {
                "subject_id": sequences.subject_ids,
                "first_last": first_last,
                "history": history,
            }
        )
    return output


def save_prediction_files(
    predictions: Sequence[dict[str, np.ndarray]],
    out_dir: str | Path,
    seeds: Sequence[int],
) -> list[Path]:
    """Write one predictions_seed<k>.npz per seed, in the prediction-file format."""
    paths = []
    for seed, item in zip(seeds, predictions):
        path = Path(out_dir) / f"predictions_seed{seed}.npz"
        arrays = {
            "subject_id": np.asarray(item["subject_id"], dtype=str),
            "first_last": np.asarray(item["first_last"], np.float32),
        }
        if "history" in item:
            arrays["history"] = np.asarray(item["history"], np.float32)
        np.savez(path, **arrays)
        paths.append(path)
    return paths


def load_prediction_files(paths: Sequence[str | Path]) -> list[dict[str, np.ndarray]]:
    """Read the predictions of any method, one file per seed.

    Each file holds subject_id [S] as strings, first_last [S, V, 3] in mm and,
    optionally, history [S, V, 3]. A subject missing from a file is not
    scored for that method.
    """
    output = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            item = {
                "subject_id": data["subject_id"].astype(str),
                "first_last": np.asarray(data["first_last"]),
            }
            if "history" in data.files:
                item["history"] = np.asarray(data["history"])

        first_last = item["first_last"]
        if first_last.ndim != 3 or len(first_last) != len(item["subject_id"]):
            raise ValueError(
                f"{path}: first_last must be [S, V, 3] with one row per subject_id"
            )
        if "history" in item and item["history"].shape != first_last.shape:
            raise ValueError(f"{path}: history must have the shape of first_last")
        output.append(item)
    return output


def score(
    predictions: Sequence[dict[str, np.ndarray]],
    dataset: Dataset,
    sequences: Sequences,
    settings: Settings,
    seeds: Sequence[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score predictions against the observed scans.

    predictions holds one dictionary per seed, as returned by
    model_predictions or load_prediction_files. sequences gives the subjects
    to score. seeds labels the prediction sets and defaults to 0, 1, 2 and so
    on. Returns one row per subject and seed, and the table cells.
    """
    seeds = list(seeds) if seeds is not None else list(range(len(predictions)))
    if len(seeds) != len(predictions):
        raise ValueError("one seed label per prediction set is needed")

    # Observed meshes, volumes and rates of every subject.
    first, last = sequences.first, sequences.last
    observed_first = sequences.meshes(dataset, first).astype(np.float64)
    observed_last = sequences.meshes(dataset, last).astype(np.float64)
    source_volume = volume(observed_first, dataset.faces)
    target_volume = volume(observed_last, dataset.faces)
    years = sequences.ages[last] - sequences.ages[first]
    observed_rate = annual_rate(source_volume, target_volume, years)
    base = pd.DataFrame(
        {
            "subject_id": sequences.subject_ids,
            "cohort": sequences.subject_cohorts,
            "group": sequences.groups,
            "n_scans": np.diff(sequences.offsets),
            "first_age": sequences.ages[first],
            "last_age": sequences.ages[last],
            "follow_up_years": years,
            "observed_rate": observed_rate,
        }
    )

    # One frame per seed. Predicted subjects are matched to the subjects of
    # the split, and subjects outside the split are ignored.
    position_of = {subject: k for k, subject in enumerate(sequences.subject_ids)}
    frames = []
    for seed, item in zip(seeds, predictions):
        ids = np.asarray(item["subject_id"]).astype(str)
        keep = np.asarray([s in position_of for s in ids], dtype=bool)
        positions = np.asarray([position_of[s] for s in ids[keep]], dtype=np.int64)
        if len(positions) == 0:
            raise ValueError(
                f"seed {seed}: no predicted subject belongs to the evaluated subjects"
            )

        predicted = np.asarray(item["first_last"], np.float64)[keep]
        if predicted.shape[1:] != observed_last.shape[1:]:
            raise ValueError(
                f"seed {seed}: the predicted meshes have shape {predicted.shape[1:]}, "
                f"but the dataset meshes have shape {observed_last.shape[1:]}"
            )

        frame = base.iloc[positions].copy()
        frame.insert(0, "seed", seed)
        frame["vertex"] = vertex_error(predicted, observed_last[positions])
        predicted_volume = volume(predicted, dataset.faces)
        frame["predicted_rate"] = annual_rate(
            source_volume[positions], predicted_volume, years[positions]
        )
        frame["rate_error"] = np.abs(frame["predicted_rate"] - frame["observed_rate"])
        if "history" in item:
            history = np.asarray(item["history"], np.float64)[keep]
            frame["history"] = vertex_error(history, observed_last[positions])
        if settings.assd:
            frame["assd"] = assd_metric(
                predicted, observed_last[positions], dataset.faces
            )
        frames.append(frame)

    rows = pd.concat(frames, ignore_index=True)
    return rows, summarize(rows, settings)


def _cell(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    """Return the mean over subjects of the seed averages and the SD over seeds.

    Only the subjects that every seed has are used.
    """
    part = frame.dropna(subset=[column])
    if part.empty:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    table = part.pivot_table(index="subject_id", columns="seed", values=column).dropna()
    mean, sd = seed_mean_and_sd(table.to_numpy().T)
    return {"mean": mean, "sd": sd, "n": int(len(table))}


def summarize(rows: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    """Compute the table cells from the per subject rows.

    The cells are vertex, history, vertex_long (subjects followed for more
    than long_years) and assd. For each group, CN and AD, they also include
    the predicted rate, the observed rate, the mean absolute rate error and
    the recovered fraction, which is the predicted rate over the observed rate.
    """
    seeds = sorted(int(s) for s in rows["seed"].unique())
    cells: dict[str, Any] = {"settings": settings.to_dict(), "seeds": seeds}
    cells["vertex"] = _cell(rows, "vertex")
    if "history" in rows:
        cells["history"] = _cell(rows, "history")
    long_follow_up = rows.loc[rows["follow_up_years"] > settings.long_years]
    cells["vertex_long"] = _cell(long_follow_up, "vertex")
    if "assd" in rows:
        cells["assd"] = _cell(rows, "assd")

    for group in ("CN", "AD"):
        part = rows.loc[rows["group"] == group]
        if part.empty:
            continue
        rate = _cell(part, "predicted_rate")
        error = _cell(part, "rate_error")

        # The observed group rate uses the same subjects as the predicted
        # group rate, which are the subjects that every seed has.
        predicted_table = part.pivot_table(
            index="subject_id", columns="seed", values="predicted_rate"
        )
        scored = predicted_table.dropna().index
        per_subject = part.drop_duplicates("subject_id").set_index("subject_id")
        observed = float(per_subject.loc[scored, "observed_rate"].mean())
        if abs(observed) > 1e-12:
            recovered = rate["mean"] / observed
        else:
            recovered = float("nan")

        cells[group] = {
            "rate": rate["mean"],
            "rate_sd": rate["sd"],
            "observed_rate": observed,
            "error": error["mean"],
            "error_sd": error["sd"],
            "recovered": recovered,
            "n": rate["n"],
        }
    return cells


def subject_means(
    rows: pd.DataFrame, column: str, group: str | None = None
) -> dict[str, float]:
    """Map each subject to its mean value of column over seeds, for paired tests.

    Returns an empty dictionary when the column was not scored.
    """
    if column not in rows:
        return {}
    part = rows if group is None else rows.loc[rows["group"] == group]
    part = part.dropna(subset=[column])
    table = part.pivot_table(index="subject_id", columns="seed", values=column).dropna()
    return {str(k): float(v) for k, v in table.mean(axis=1).items()}
