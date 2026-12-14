"""LoCoFlow: a learned cocycle flow in the latent space of a frozen shape model.

LoCoFlow works in two stages. The module locoflow.pca holds the first stage, a
frozen PCA shape model of meshes in vertex correspondence. The module
locoflow.model holds the second stage, the cocycle network

    Phi(z, s, t, d) = z + (t - s) (phi_C(z, s, t) + d phi_D(z, s, t)).

The training losses are in locoflow.losses and the training loop is in
locoflow.train. Prediction helpers are in locoflow.predict and the evaluation
metrics are in locoflow.metrics.
"""

from locoflow.model import CocycleNetwork
from locoflow.pca import PCAShapeModel

__all__ = ["CocycleNetwork", "PCAShapeModel"]
__version__ = "1.0.0"
