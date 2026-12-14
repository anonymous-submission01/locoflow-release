"""The cocycle network.

The network predicts the code at age t from a code z at age s:

    Phi(z, s, t, d) = z + (t - s) phi(z, s, t, d)
    phi(z, s, t, d) = phi_C(z, s, t) + d phi_D(z, s, t)

Here d is the diagnosis input, 0 for a control and 1 for a patient. phi_C is
the velocity shared by all subjects and phi_D is the extra disease velocity.

Ages are given in years. Inside the network they are scaled to network time
tau = (age - age_min) / age_span, where age_min and age_span come from the
training scans. The step is therefore (tau_t - tau_s) phi, and phi is a
velocity per unit of tau. velocity() divides by age_span to give a velocity
per year.

Architecture. The code and five age features enter a linear layer followed by
SiLU. Residual blocks follow, each with layer normalisation, two linear
layers with SiLU and dropout. Two linear heads give phi_C and phi_D. The
heads start at zero, so an untrained network predicts no change. The layer
sizes are set in the model section of configs/locoflow.json.

Phi(z, s, s, d) = z holds exactly, because the step is multiplied by t - s.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

# The age features are s, t, t - s, |t - s| and (s + t) / 2, all in network time.
AGE_FEATURES = 5


def _column(value: torch.Tensor | float, reference: torch.Tensor) -> torch.Tensor:
    """Return value as a [B, 1] column with the dtype and device of reference.

    A single number is repeated for every row of reference.
    """
    output = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    output = output.reshape(-1, 1)
    if output.shape[0] == 1 and reference.shape[0] != 1:
        output = output.expand(reference.shape[0], 1)
    if output.shape[0] != reference.shape[0]:
        raise ValueError(
            "ages and diagnosis need one value per code, or a single value"
        )
    return output


class ResidualBlock(nn.Module):
    """Pre-norm residual block: SiLU(x + Dropout(W2 SiLU(W1 LayerNorm(x))))."""

    def __init__(self, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.fc1(self.norm(value)))
        hidden = self.dropout(self.fc2(hidden))
        return F.silu(value + hidden)


class CocycleNetwork(nn.Module):
    """The flow map Phi of LoCoFlow, acting on standardised codes.

    With disease_head=False the network has no phi_D, so the prediction is
    Phi = z + (t - s) phi_C and the diagnosis input is ignored.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        width: int = 256,
        residual_blocks: int = 2,
        dropout: float = 0.3,
        disease_head: bool = True,
        age_min: float = 0.0,
        age_span: float = 1.0,
    ) -> None:
        super().__init__()
        if age_span <= 0:
            raise ValueError("age_span must be positive")

        self.latent_dim = int(latent_dim)
        self.width = int(width)
        self.residual_blocks = int(residual_blocks)
        self.dropout_rate = float(dropout)
        self.has_disease_head = bool(disease_head)

        # Layers are created in a fixed order, so a seed gives the same weights.
        self.input = nn.Linear(self.latent_dim + AGE_FEATURES, self.width)
        self.blocks = nn.ModuleList(
            ResidualBlock(self.width, self.dropout_rate)
            for _ in range(self.residual_blocks)
        )
        self.control_head = nn.Linear(self.width, self.latent_dim)
        if self.has_disease_head:
            self.disease_head = nn.Linear(self.width, self.latent_dim)
        else:
            self.disease_head = None

        # Zero heads: an untrained network predicts no change.
        for head in (self.control_head, self.disease_head):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        # Stored as Python floats, so model.half() or model.double() cannot round them.
        self.age_min = float(age_min)
        self.age_span = float(age_span)

    def scale_age(self, age: torch.Tensor | float, like: torch.Tensor) -> torch.Tensor:
        """Convert ages in years to network time tau.

        The division runs in float64. The result takes the dtype of like.
        """
        age64 = torch.as_tensor(age, dtype=torch.float64, device=like.device)
        return ((age64 - self.age_min) / self.age_span).to(like.dtype)

    def heads(
        self, z: torch.Tensor, tau_s: torch.Tensor, tau_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return phi_C and phi_D at network times. phi_D is None without its head."""
        source = _column(tau_s, z)
        target = _column(tau_t, z)
        delta = target - source
        midpoint = 0.5 * (source + target)

        features = torch.cat(
            (z, source, target, delta, torch.abs(delta), midpoint), dim=1
        )
        hidden = F.silu(self.input(features))
        for block in self.blocks:
            hidden = block(hidden)

        control = self.control_head(hidden)
        if self.disease_head is None:
            return control, None
        return control, self.disease_head(hidden)

    def phi_tau(
        self,
        z: torch.Tensor,
        tau_s: torch.Tensor,
        tau_t: torch.Tensor,
        d: torch.Tensor | float,
    ) -> torch.Tensor:
        """Return the average velocity phi(z, s, t, d) per unit of network time."""
        control, disease = self.heads(z, tau_s, tau_t)
        if disease is None:
            return control
        return control + _column(d, z) * disease

    def flow_tau(
        self,
        z: torch.Tensor,
        tau_s: torch.Tensor,
        tau_t: torch.Tensor,
        d: torch.Tensor | float,
    ) -> torch.Tensor:
        """Return Phi at network times: z + (tau_t - tau_s) phi."""
        source = _column(tau_s, z)
        target = _column(tau_t, z)
        return z + (target - source) * self.phi_tau(z, source, target, d)

    def forward(
        self,
        z: torch.Tensor,
        s: torch.Tensor | float,
        t: torch.Tensor | float,
        d: torch.Tensor | float,
    ) -> torch.Tensor:
        """Return Phi(z, s, t, d), the code at age t of a code z at age s.

        Ages are in years. d is 0 for a control and 1 for a patient.
        """
        return self.flow_tau(z, self.scale_age(s, z), self.scale_age(t, z), d)

    def velocity(
        self, z: torch.Tensor, age: torch.Tensor | float, d: torch.Tensor | float
    ) -> torch.Tensor:
        """Return the code velocity per year at one age.

        This is the diagonal phi(z, a, a, d) divided by age_span. It takes one
        network evaluation.
        """
        tau = self.scale_age(age, z)
        return self.phi_tau(z, tau, tau, d) / self.age_span

    def disease_velocity(
        self, z: torch.Tensor, age: torch.Tensor | float
    ) -> torch.Tensor:
        """Return the disease part phi_D(z, a, a) per year.

        It equals the velocity with d = 1 minus the velocity with d = 0.
        """
        tau = self.scale_age(age, z)
        _, disease = self.heads(z, tau, tau)
        if disease is None:
            return torch.zeros_like(z)
        return disease / self.age_span

    def hyperparameters(self) -> dict[str, Any]:
        """Return the constructor arguments. They are stored in every checkpoint."""
        return {
            "latent_dim": self.latent_dim,
            "width": self.width,
            "residual_blocks": self.residual_blocks,
            "dropout": self.dropout_rate,
            "disease_head": self.has_disease_head,
            "age_min": self.age_min,
            "age_span": self.age_span,
        }

    def save(self, path: str | Path, **extra: Any) -> None:
        """Write a checkpoint.

        The file is a dictionary with the keys hyperparameters and state_dict,
        plus any extra keys given, such as epoch or validation.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hyperparameters": self.hyperparameters(),
            "state_dict": self.state_dict(),
            **extra,
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> "CocycleNetwork":
        """Read a checkpoint written by save() and return the network in eval mode."""
        payload = torch.load(path, map_location=map_location)
        model = cls(**payload["hyperparameters"])
        model.load_state_dict(payload["state_dict"], strict=True)
        return model.eval()


def build_model(
    config: dict[str, Any],
    latent_dim: int,
    age_min: float,
    age_max: float,
    disease_head: bool | None = None,
) -> CocycleNetwork:
    """Build a network from the model section of a configuration.

    age_min and age_max are the youngest and oldest training ages. With
    disease_head=None the configuration decides whether phi_D is used.
    """
    section = config["model"]
    if disease_head is None:
        disease_head = section.get("disease_head", True)
    return CocycleNetwork(
        latent_dim=latent_dim,
        width=int(section["width"]),
        residual_blocks=int(section["residual_blocks"]),
        dropout=float(section["dropout"]),
        disease_head=bool(disease_head),
        age_min=age_min,
        age_span=age_max - age_min,
    )
