"""Draw training pairs balanced by diagnosis and pair type.

There are four cells: control or disease, crossed with adjacent or
non-adjacent pairs. Each cell gets a quarter of the draws. Inside a cell every
subject gets the same weight, and that weight is shared equally by the
subject's pairs in the cell.

Each epoch draws with its own random generator, so a run can be repeated
epoch by epoch.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from locoflow.data import Pairs

# The generator of an epoch is seeded with seed + EPOCH_STRIDE * epoch. The
# stride is much larger than the gaps between the run seeds (42, 43, 44), so
# two runs never give an epoch's generator the same seed.
EPOCH_STRIDE = 100_003


def pair_weights(pairs: Pairs) -> np.ndarray:
    """Return the sampling probability of each pair. The weights sum to one."""
    # Group the pairs by (label, adjacent, subject).
    buckets: dict[tuple[int, bool, int], list[int]] = defaultdict(list)
    for index in range(len(pairs)):
        key = (
            int(pairs.label[index]),
            bool(pairs.adjacent[index]),
            int(pairs.subject[index]),
        )
        buckets[key].append(index)

    # The subjects present in each (label, adjacent) cell.
    cells: dict[tuple[int, bool], list[int]] = defaultdict(list)
    for label, adjacent, subject in buckets:
        cells[(label, adjacent)].append(subject)

    expected = {(label, adjacent) for label in (0, 1) for adjacent in (True, False)}
    if set(cells) != expected:
        raise ValueError(
            "the training pairs must include adjacent and non-adjacent pairs "
            f"of both labels. Found only {sorted(cells)}"
        )

    weights = np.zeros(len(pairs), dtype=np.float64)
    for (label, adjacent), subjects in cells.items():
        for subject in subjects:
            members = buckets[(label, adjacent, subject)]
            share = 1.0 / len(cells) / len(subjects) / len(members)
            weights[np.asarray(members)] = share
    return weights


def sample_epoch(
    weights: np.ndarray, seed: int, epoch: int, samples: int
) -> np.ndarray:
    """Draw the pair indices of one epoch, with replacement."""
    generator = torch.Generator().manual_seed(int(seed) + EPOCH_STRIDE * int(epoch))
    probabilities = torch.as_tensor(weights, dtype=torch.double)
    drawn = torch.multinomial(
        probabilities, int(samples), replacement=True, generator=generator
    )
    return drawn.numpy()


def batches(indices: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Cut indices into consecutive batches. The last batch may be smaller."""
    starts = range(0, len(indices), batch_size)
    return [indices[start : start + batch_size] for start in starts]
