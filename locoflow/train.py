"""Train the cocycle network on frozen PCA codes (the second stage).

Each epoch draws pairs_per_epoch training pairs, balanced by diagnosis and
pair type, in batches of batch_size. The optimiser is AdamW with gradient
clipping and a cosine learning rate that steps once per epoch. The weights of
the consistency losses ramp up as min(1, epoch / consistency_ramp_epochs).

After every epoch each validation subject's last scan is predicted from its
first scan, and the vertex error against the observed last mesh is measured.
The selection criterion is the mean of the CN group mean and the AD group
mean. best.pt holds the epoch with the lowest criterion from epoch
consistency_ramp_epochs onward, the first epoch at full consistency weight.

Training stops early when the criterion has not improved for
early_stopping_patience epochs. The untrained network counts as a starting
value, so a run that never beats "no change" stops early too.

The variant without the disease head uses the same pair sampling and the same
criterion.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from locoflow.data import GROUP_NAMES, Dataset, Sequences, forward_pairs, select
from locoflow.losses import (
    Scales,
    TrainingTensors,
    compute_scales,
    consistency_ramp,
    loss_terms,
    total_loss,
    training_tensors,
)
from locoflow.model import CocycleNetwork, build_model
from locoflow.pca import PCAShapeModel
from locoflow.sampler import batches, pair_weights, sample_epoch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class SplitData:
    """The codes, network times and observed meshes of one split."""

    sequences: Sequences
    z: np.ndarray
    tau: np.ndarray
    meshes: np.ndarray


def split_data(
    dataset: Dataset,
    shape_model: PCAShapeModel,
    split: str,
    age_min: float,
    age_span: float,
) -> SplitData:
    """Encode the scans of one split and convert their ages to network time."""
    sequences = select(dataset, split=split)
    meshes = sequences.meshes(dataset)
    tau = ((sequences.ages - age_min) / age_span).astype(np.float32)
    return SplitData(sequences, shape_model.encode(meshes), tau, meshes)


@torch.no_grad()
def first_last_errors(
    model: CocycleNetwork,
    decoder: torch.nn.Module,
    data: SplitData,
    batch: int = 512,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Return each subject's vertex error (mm), last scan predicted from the first."""
    sequences = data.sequences
    first, last = sequences.first, sequences.last
    errors = []
    for start in range(0, len(first), batch):
        i = first[start : start + batch]
        j = last[start : start + batch]
        z = torch.as_tensor(data.z[i], device=device)
        tau_s = torch.as_tensor(data.tau[i], device=device)
        tau_t = torch.as_tensor(data.tau[j], device=device)
        labels = sequences.subject_labels[start : start + batch]
        d = torch.as_tensor(labels, dtype=torch.float32, device=device)

        predicted = decoder(model.flow_tau(z, tau_s, tau_t, d))
        observed = torch.as_tensor(data.meshes[j], dtype=predicted.dtype, device=device)
        distance = torch.linalg.vector_norm(predicted - observed, dim=2)
        errors.append(distance.mean(dim=1).double().cpu().numpy())
    return np.concatenate(errors)


def validation_criterion(errors: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Return the CN and AD mean errors and their average, the selection criterion."""
    groups = {
        name: float(errors[labels == label].mean())
        for label, name in GROUP_NAMES.items()
        if np.any(labels == label)
    }
    result = {f"vertex_{name}": value for name, value in groups.items()}
    result["criterion"] = float(np.mean(list(groups.values())))
    return result


def _train_one_epoch(
    model: CocycleNetwork,
    decoder: torch.nn.Module,
    tensors: TrainingTensors,
    scales: Scales,
    optimizer: torch.optim.Optimizer,
    pair_indices: np.ndarray,
    loss_config: dict[str, Any],
    training: dict[str, Any],
    ramp: float,
    epoch: int,
    device: torch.device,
) -> dict[str, float]:
    """Run the optimiser over one epoch of pairs and return the mean loss terms."""
    model.train()
    sums: dict[str, float] = {}
    steps = 0
    for batch in batches(pair_indices, int(training["batch_size"])):
        optimizer.zero_grad(set_to_none=True)
        terms = loss_terms(
            model,
            decoder,
            tensors,
            torch.as_tensor(batch, device=device),
            scales,
            rand_low=float(loss_config["rand_low"]),
            rand_high=float(loss_config["rand_high"]),
        )
        loss = total_loss(terms, loss_config, ramp)
        if not torch.isfinite(loss):
            raise RuntimeError(f"the loss is not finite at epoch {epoch}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(training["grad_clip_norm"])
        )
        optimizer.step()

        steps += 1
        for name, value in {**terms, "total": loss}.items():
            sums[name] = sums.get(name, 0.0) + float(value.detach())
    return {name: total / max(steps, 1) for name, total in sums.items()}


def train(
    dataset: Dataset,
    shape_model: PCAShapeModel,
    config: dict[str, Any],
    out_dir: str | Path,
    seed: int = 42,
    disease_head: bool | None = None,
    epochs: int | None = None,
    log: Callable[[str], None] = print,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train one network and write its run folder.

    The run folder receives best.pt, last.pt, history.jsonl and summary.json.
    With disease_head=None the configuration decides whether phi_D is used,
    and with epochs=None the configuration sets the number of epochs. device
    holds the network, the decoder and the training tensors, for example
    "cuda:0".

    Returns the summary that is also written to summary.json: the selected
    epoch and its criterion, the criterion of the untrained network, the
    epochs run, the training age range, the loss scales and the run settings.
    """
    device = torch.device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    training, loss_config = config["training"], config["loss"]
    if training.get("threads"):
        torch.set_num_threads(int(training["threads"]))
    epochs = int(epochs if epochs is not None else training["epochs"])
    if epochs < 1:
        raise ValueError("at least one epoch is needed")
    set_seed(seed)

    # Data, pairs and loss scales. Ages are scaled with the training age range.
    train_sequences = select(dataset, split="train")
    age_min = float(train_sequences.ages.min())
    age_max = float(train_sequences.ages.max())
    age_span = age_max - age_min
    train_data = split_data(dataset, shape_model, "train", age_min, age_span)
    val_data = split_data(dataset, shape_model, "val", age_min, age_span)

    pairs = forward_pairs(train_data.sequences)
    weights = pair_weights(pairs)
    tensors = training_tensors(
        train_data.z,
        train_data.tau,
        train_data.sequences.labels,
        train_data.meshes,
        pairs,
        device=device,
    )
    scales = compute_scales(tensors, float(loss_config["scale_floor"]))

    # Network, decoder, optimiser and learning-rate schedule.
    decoder = shape_model.decoder().to(device).eval()
    model = build_model(config, shape_model.latent_dim, age_min, age_max, disease_head)
    model = model.to(device)
    log(
        f"train: {train_data.sequences.n_subjects} subjects, "
        f"{train_data.sequences.n_scans} scans, {len(pairs)} pairs. "
        f"val: {val_data.sequences.n_subjects} subjects. "
        f"device {device}. scales {scales.to_dict()}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(training["min_learning_rate"])
    )

    patience = int(training["early_stopping_patience"])
    min_delta = float(training["early_stopping_min_delta"])
    pairs_per_epoch = int(training["pairs_per_epoch"])
    ramp_epochs = int(training["consistency_ramp_epochs"])
    min_epoch = max(1, ramp_epochs)  # the first epoch at full consistency weight
    val_labels = val_data.sequences.subject_labels
    extra = {"scales": scales.to_dict(), "seed": int(seed), "config": config}

    # Score the untrained network. It predicts no change and is the starting
    # value for early stopping.
    model.eval()
    errors = first_last_errors(model, decoder, val_data, device=device)
    baseline = validation_criterion(errors, val_labels)

    # best_for_stopping includes the untrained network and drives early
    # stopping. best_for_selection starts at min_epoch and decides best.pt.
    best_for_stopping = baseline["criterion"]
    best_for_selection = math.inf
    selected_epoch = -1
    stale = 0
    last_criterion = baseline["criterion"]

    history_path = out / "history.jsonl"
    history_path.write_text("")
    started = time.time()
    completed = 0

    for epoch in range(1, epochs + 1):
        ramp = consistency_ramp(epoch, ramp_epochs)
        pair_indices = sample_epoch(weights, seed, epoch, pairs_per_epoch)
        train_means = _train_one_epoch(
            model,
            decoder,
            tensors,
            scales,
            optimizer,
            pair_indices,
            loss_config,
            training,
            ramp,
            epoch,
            device,
        )
        # The rate used in this epoch, read before the scheduler steps.
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # Validation, checkpoint selection and early stopping.
        model.eval()
        errors = first_last_errors(model, decoder, val_data, device=device)
        validation = validation_criterion(errors, val_labels)
        criterion = validation["criterion"]
        last_criterion = criterion

        if criterion < best_for_stopping - min_delta:
            best_for_stopping = criterion
            stale = 0
        else:
            stale += 1

        if epoch >= min_epoch and criterion < best_for_selection - min_delta:
            best_for_selection = criterion
            selected_epoch = epoch
            model.save(out / "best.pt", epoch=epoch, validation=validation, **extra)
        model.save(out / "last.pt", epoch=epoch, validation=validation, **extra)

        # One line of history per epoch.
        row = {
            "epoch": epoch,
            "minutes": (time.time() - started) / 60.0,
            "learning_rate": learning_rate,
            "ramp": ramp,
            **{f"train_{name}": value for name, value in train_means.items()},
            **{f"val_{name}": value for name, value in validation.items()},
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        completed = epoch

        log(
            f"epoch {epoch:03d}  loss {row['train_total']:.5f}  "
            f"val {criterion:.5f}  selected epoch {selected_epoch}  "
            f"epochs without improvement {stale}"
        )
        if stale >= patience:
            log(f"early stopping at epoch {epoch}")
            break

    # A short test run can end before min_epoch. Then best.pt is the last epoch.
    if selected_epoch < 0:
        log(
            f"training stopped before epoch {min_epoch}, "
            "so best.pt is a copy of last.pt"
        )
        (out / "best.pt").write_bytes((out / "last.pt").read_bytes())
        selected_epoch = completed
        best_for_selection = last_criterion

    summary = {
        "selected_epoch": selected_epoch,
        "selected_validation": best_for_selection,
        "baseline_validation": baseline,
        "epochs_run": completed,
        "minutes": (time.time() - started) / 60.0,
        "age_min": age_min,
        "age_max": age_max,
        "scales": scales.to_dict(),
        "seed": int(seed),
        "disease_head": model.has_disease_head,
        "device": str(device),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
