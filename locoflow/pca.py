"""The frozen shape model: PCA of meshes in correspondence, with standardised codes.

Fitting uses scikit-learn's randomized PCA on the training meshes in float32.
More components can be fitted than are kept. The settings are in the
shape_model section of configs/locoflow.json.

Encoding a mesh x, flattened to 3V numbers, takes two steps. First the raw
code is c = (x - mean) C^T, with C the kept principal components. Then the
code is standardised, z = (c - mu) / sigma, with the mean and standard
deviation of the training codes. Decoding inverts both steps:
x = (z sigma + mu) C + mean.

The decoder is linear, so a code velocity b gives the vertex velocity
(b sigma) C with no approximation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class PCAShapeModel:
    """A fitted PCA shape model.

    Attributes:
        mean: mean shape, shape [3V].
        components: principal directions, shape [m, 3V], with orthonormal rows.
        code_mean, code_std: mean and standard deviation of the training
            codes, shape [m].
        faces: the template triangles, shape [F, 3], or None.
        explained_variance_ratio: variance explained by each kept component.
    """

    def __init__(
        self,
        mean: np.ndarray,
        components: np.ndarray,
        code_mean: np.ndarray,
        code_std: np.ndarray,
        faces: np.ndarray | None = None,
        explained_variance_ratio: np.ndarray | None = None,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.components = np.asarray(components, dtype=np.float32)
        self.code_mean = np.asarray(code_mean, dtype=np.float32).reshape(-1)
        self.code_std = np.asarray(code_std, dtype=np.float32).reshape(-1)
        self.faces = None if faces is None else np.asarray(faces, dtype=np.int64)
        if explained_variance_ratio is None:
            self.explained_variance_ratio = None
        else:
            self.explained_variance_ratio = np.asarray(explained_variance_ratio)

        same_size = self.components.shape[1] == self.mean.size
        same_rank = self.code_mean.size == self.components.shape[0]
        if not (same_size and same_rank):
            raise ValueError("the PCA arrays have inconsistent shapes")

    @property
    def latent_dim(self) -> int:
        """Number of kept components, m."""
        return int(self.components.shape[0])

    @property
    def vertices(self) -> int:
        """Number of mesh vertices, V."""
        return self.mean.size // 3

    @classmethod
    def fit(
        cls,
        meshes: np.ndarray,
        components: int = 128,
        faces: np.ndarray | None = None,
        std_floor: float = 1e-8,
        fit_components: int | None = None,
        iterated_power: int = 5,
        random_state: int = 42,
    ) -> "PCAShapeModel":
        """Fit a randomized PCA to training meshes [N, V, 3] and standardise the codes.

        fit_components components are fitted, by default as many as are kept,
        and the first components of them are kept. std_floor is the smallest
        allowed code standard deviation.
        """
        from sklearn.decomposition import PCA

        matrix = np.asarray(meshes, dtype=np.float32).reshape(len(meshes), -1)
        fitted = components if fit_components is None else int(fit_components)
        largest = min(matrix.shape)  # at most one component per scan or coordinate
        if not components <= fitted <= largest:
            raise ValueError(
                "fit_components must be at least components and at most "
                f"min(number of scans, 3V) = {largest}. "
                f"Got components={components}, fit_components={fitted}"
            )

        pca = PCA(
            n_components=fitted,
            svd_solver="randomized",
            iterated_power=iterated_power,
            random_state=random_state,
        )
        pca.fit(matrix)

        # Build the model with a neutral standardisation first, because the
        # code statistics need the fitted mean and components.
        model = cls(
            mean=pca.mean_.astype(np.float32),
            components=pca.components_[:components].astype(np.float32),
            code_mean=np.zeros(components),
            code_std=np.ones(components),
            faces=faces,
            explained_variance_ratio=pca.explained_variance_ratio_[:components],
        )
        raw = model.raw_codes(meshes)
        model.code_mean = raw.mean(axis=0).astype(np.float32)
        model.code_std = np.maximum(raw.std(axis=0), np.float32(std_floor)).astype(
            np.float32
        )
        return model

    def raw_codes(self, meshes: np.ndarray, batch: int = 512) -> np.ndarray:
        """Return the principal component scores of meshes [N, V, 3] in float32."""
        mean = self.mean.astype(np.float64)
        components = self.components.astype(np.float64)
        out = []
        for start in range(0, len(meshes), batch):
            chunk = np.asarray(meshes[start : start + batch], dtype=np.float64)
            flat = chunk.reshape(-1, mean.size)
            out.append(((flat - mean) @ components.T).astype(np.float32))
        if not out:
            return np.zeros((0, self.latent_dim), np.float32)
        return np.concatenate(out)

    def encode(self, meshes: np.ndarray) -> np.ndarray:
        """Return the standardised codes [N, m] of meshes [N, V, 3] in float32."""
        standardised = (self.raw_codes(meshes) - self.code_mean) / self.code_std
        return standardised.astype(np.float32)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Return the meshes [N, V, 3] of standardised codes [N, m] in float64."""
        raw = np.asarray(codes, dtype=np.float64) * self.code_std + self.code_mean
        flat = raw @ self.components.astype(np.float64) + self.mean
        return flat.reshape(len(raw), -1, 3)

    def reconstruction_rmse(self, meshes: np.ndarray) -> np.ndarray:
        """Return the RMS coordinate error (mm) of decode(encode(x)) for each mesh."""
        rebuilt = self.decode(self.encode(meshes))
        squared = (rebuilt - np.asarray(meshes, np.float64)) ** 2
        return np.sqrt(np.mean(squared, axis=(1, 2)))

    def decoder(self, dtype: torch.dtype = torch.float32) -> "LinearDecoder":
        """Return the decoder as a torch module, for training and velocity maps."""
        return LinearDecoder(self, dtype)

    def save(self, path: str | Path) -> None:
        """Write the model to an .npz file with the attribute names as keys."""
        arrays = {
            "mean": self.mean,
            "components": self.components,
            "code_mean": self.code_mean,
            "code_std": self.code_std,
        }
        if self.faces is not None:
            arrays["faces"] = self.faces
        if self.explained_variance_ratio is not None:
            arrays["explained_variance_ratio"] = self.explained_variance_ratio
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "PCAShapeModel":
        """Read a model written by save()."""
        with np.load(path, allow_pickle=False) as data:
            optional = {
                key: data[key]
                for key in ("faces", "explained_variance_ratio")
                if key in data
            }
            return cls(
                data["mean"],
                data["components"],
                data["code_mean"],
                data["code_std"],
                **optional,
            )


class LinearDecoder(nn.Module):
    """The frozen decoder as a torch module: codes [B, m] to meshes [B, V, 3]."""

    def __init__(
        self, shape_model: PCAShapeModel, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()

        def buffer(array: np.ndarray, row: bool = True) -> torch.Tensor:
            tensor = torch.as_tensor(array, dtype=dtype)
            return tensor.view(1, -1) if row else tensor

        self.register_buffer("mean", buffer(shape_model.mean))
        self.register_buffer("components", buffer(shape_model.components, row=False))
        self.register_buffer("code_mean", buffer(shape_model.code_mean))
        self.register_buffer("code_std", buffer(shape_model.code_std))

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode standardised codes [B, m] to meshes [B, V, 3]."""
        flat = (codes * self.code_std + self.code_mean) @ self.components + self.mean
        return flat.reshape(codes.shape[0], -1, 3)

    def velocity(self, code_velocity: torch.Tensor) -> torch.Tensor:
        """Map a code velocity [B, m] to a vertex velocity [B, V, 3].

        This is exact because the decoder is linear.
        """
        flat = (code_velocity * self.code_std) @ self.components
        return flat.reshape(code_velocity.shape[0], -1, 3)
