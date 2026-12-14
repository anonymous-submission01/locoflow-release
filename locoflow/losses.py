"""The five training losses of LoCoFlow and their scales.

Take a training pair of codes z_s and z_t at ages s < t, with diagnosis d.
The forward prediction is z_hat_t = Phi(z_s, s, t, d) and the backward
prediction is z_hat_s = Phi(z_t, t, s, d). With m code dimensions and V
vertices the losses are:

    L_code  = ||z_hat_t - z_t||^2 / (m sigma_z)

    L_mesh  = (e_1 / sigma_1 + e_2 / sigma_2) / 2
              e_p = (1/V) sum_k ||x_hat_k - x_k||_p, the decoded prediction
              against the observed mesh

    c(z, s, u, t) = ||Phi(Phi(z, s, u), u, t) - Phi(z, s, t)||^2 / (m sigma_z)

    L_visit = c(z_s, s, u, t) and c(z_t, t, u, s), with u the age of the
              middle scan. Only pairs that skip a scan have one.

    L_rand  = the same with u = s + rho (t - s) and rho drawn uniformly from
              [rand_low, rand_high], for every pair

    L_inv   = ||Phi(z_hat_t, t, s) - z_s||^2 / (m sigma_z), and the same
              backward

Each term is averaged over both directions and over the pairs of the batch.
Each sigma is the median, over all training pairs, of the same quantity
measured between the two observed scans. The total loss is

    lambda_code L_code + lambda_mesh L_mesh
        + r(epoch) (lambda_visit L_visit + lambda_rand L_rand + lambda_inv L_inv)

with the consistency ramp r(epoch) = min(1, epoch / ramp_epochs).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from locoflow.data import Pairs
from locoflow.model import CocycleNetwork


@dataclass
class Scales:
    """The loss scales.

    Attributes:
        code: sigma_z, the median squared code change per dimension.
        l1: sigma_1, the median mean L1 vertex change in mm.
        l2: sigma_2, the median mean Euclidean vertex change in mm.
    """

    code: float
    l1: float
    l2: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class TrainingTensors:
    """The training scans and pairs as tensors on the training device.

    Attributes:
        z: standardised codes of the scans, [n, m].
        tau: network time of each scan, [n].
        label: diagnosis input of each scan, [n].
        meshes: observed meshes, [n, V, 3].
        source, target: scan positions of each pair, [P].
        middle: position of the middle scan of each pair, or -1, [P].
    """

    z: torch.Tensor
    tau: torch.Tensor
    label: torch.Tensor
    meshes: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    middle: torch.Tensor


def mesh_errors(
    predicted: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return e_1 and e_2 of each mesh.

    e_1 is the mean over vertices of the L1 norm of the vertex differences,
    and e_2 the mean of their Euclidean norm.
    """
    delta = predicted - target
    e1 = delta.abs().sum(dim=2).mean(dim=1)
    e2 = torch.linalg.vector_norm(delta, dim=2).mean(dim=1)
    return e1, e2


@torch.no_grad()
def compute_scales(
    tensors: TrainingTensors, floor: float = 1e-6, batch: int = 512
) -> Scales:
    """Measure the loss scales on all training pairs.

    Each scale is the median over pairs of the change between the two observed
    scans, and at least floor.
    """
    code, l1, l2 = [], [], []
    for start in range(0, len(tensors.source), batch):
        i = tensors.source[start : start + batch]
        j = tensors.target[start : start + batch]
        code.append(torch.mean((tensors.z[j] - tensors.z[i]).square(), dim=1))
        e1, e2 = mesh_errors(tensors.meshes[j], tensors.meshes[i])
        l1.append(e1)
        l2.append(e2)

    def median(values: list[torch.Tensor]) -> float:
        merged = torch.cat(values).double().cpu().numpy()
        merged = merged[np.isfinite(merged)]
        if not merged.size:
            return float(floor)
        return float(max(np.median(merged), floor))

    return Scales(code=median(code), l1=median(l1), l2=median(l2))


def _scaled_mse(left: torch.Tensor, right: torch.Tensor, scale: float) -> torch.Tensor:
    """Mean squared difference divided by a scale."""
    return torch.mean((left - right).square()) / float(scale)


def loss_terms(
    model: CocycleNetwork,
    decoder: torch.nn.Module,
    tensors: TrainingTensors,
    batch: torch.Tensor,
    scales: Scales,
    rand_low: float = 0.2,
    rand_high: float = 0.8,
) -> dict[str, torch.Tensor]:
    """Compute the five loss terms of one batch.

    batch is a LongTensor of pair indices. Ages are network times. The random
    ages of L_rand are drawn from torch's global random generator. Returns a
    dictionary with the keys code, mesh, visit, rand and inv.
    """
    i = tensors.source[batch]
    j = tensors.target[batch]
    k = tensors.middle[batch]
    z_s, z_t = tensors.z[i], tensors.z[j]
    s, t = tensors.tau[i], tensors.tau[j]
    d = tensors.label[i]
    flow = model.flow_tau

    forward = flow(z_s, s, t, d)
    backward = flow(z_t, t, s, d)

    # L_code: predicted codes against the observed codes.
    code = 0.5 * (
        _scaled_mse(forward, z_t, scales.code) + _scaled_mse(backward, z_s, scales.code)
    )

    # L_mesh: decode both predictions and compare them with the observed meshes.
    mesh_terms = []
    for predicted, observed in (
        (forward, tensors.meshes[j]),
        (backward, tensors.meshes[i]),
    ):
        e1, e2 = mesh_errors(decoder(predicted), observed)
        mesh_terms.append(0.5 * (e1.mean() / scales.l1 + e2.mean() / scales.l2))
    mesh = 0.5 * (mesh_terms[0] + mesh_terms[1])

    # L_visit: compose through the age of the middle scan. Only pairs that skip
    # a scan have one. The zero below stays on the autograd graph when the
    # batch has no such pair.
    has_middle = k >= 0
    visit = forward.sum() * 0.0
    if bool(has_middle.any()):
        u = tensors.tau[k[has_middle]]
        dv = d[has_middle]
        step = flow(z_s[has_middle], s[has_middle], u, dv)
        forward_composed = flow(step, u, t[has_middle], dv)
        step = flow(z_t[has_middle], t[has_middle], u, dv)
        backward_composed = flow(step, u, s[has_middle], dv)
        visit = 0.5 * (
            _scaled_mse(forward[has_middle], forward_composed, scales.code)
            + _scaled_mse(backward[has_middle], backward_composed, scales.code)
        )

    # L_rand: compose through a random age between s and t.
    rho = torch.empty_like(s).uniform_(rand_low, rand_high)
    u = s + rho * (t - s)
    forward_composed = flow(flow(z_s, s, u, d), u, t, d)
    backward_composed = flow(flow(z_t, t, u, d), u, s, d)
    rand = 0.5 * (
        _scaled_mse(forward, forward_composed, scales.code)
        + _scaled_mse(backward, backward_composed, scales.code)
    )

    # L_inv: go back to the starting age.
    forward_back = flow(forward, t, s, d)
    backward_back = flow(backward, s, t, d)
    inverse = 0.5 * (
        _scaled_mse(forward_back, z_s, scales.code)
        + _scaled_mse(backward_back, z_t, scales.code)
    )

    return {"code": code, "mesh": mesh, "visit": visit, "rand": rand, "inv": inverse}


def consistency_ramp(epoch: int, ramp_epochs: int) -> float:
    """Return the factor of the consistency weights, min(1, epoch / ramp_epochs).

    Epochs count from 1.
    """
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch) / float(ramp_epochs))


def total_loss(
    terms: dict[str, torch.Tensor], weights: dict[str, Any], ramp: float
) -> torch.Tensor:
    """Combine the five terms with their weights and the ramp factor."""
    endpoint = (
        float(weights["code"]) * terms["code"] + float(weights["mesh"]) * terms["mesh"]
    )
    consistency = (
        float(weights["visit"]) * terms["visit"]
        + float(weights["rand"]) * terms["rand"]
        + float(weights["inv"]) * terms["inv"]
    )
    return endpoint + ramp * consistency


def _float_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)


def _long_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.int64), device=device)


def training_tensors(
    z: np.ndarray,
    tau: np.ndarray,
    labels: np.ndarray,
    meshes: np.ndarray,
    pairs: Pairs,
    device: torch.device | str = "cpu",
) -> TrainingTensors:
    """Move the training arrays (float32) and pair indices (int64) to the device."""
    return TrainingTensors(
        z=_float_tensor(z, device),
        tau=_float_tensor(tau, device),
        label=_float_tensor(labels, device),
        meshes=_float_tensor(meshes, device),
        source=_long_tensor(pairs.source, device),
        target=_long_tensor(pairs.target, device),
        middle=_long_tensor(pairs.middle, device),
    )
