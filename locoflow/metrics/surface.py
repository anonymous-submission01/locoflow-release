"""Average symmetric surface distance (ASSD) between two triangle meshes.

    ASSD = (mean over x in A of d(x, B) + mean over y in B of d(y, A)) / 2

Here d is the distance from a vertex to the closest point of the other
triangulated surface. The closest point on a triangle follows Ericson,
Real-Time Collision Detection, section 5.1.5. For large templates only the
triangles that can hold the closest point are examined. The result is the
same with less work.
"""

from __future__ import annotations

import numpy as np
import torch

# Templates with more faces than this use the pruned search. The ventricle
# template (16,688 faces) does and the hippocampus template (5,488) does not.
PRUNE_ABOVE_FACES = 10_000


def _squared_distance(
    p: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    ab: torch.Tensor,
    ac: torch.Tensor,
    bc: torch.Tensor,
) -> torch.Tensor:
    """Return the squared distance from points p to triangles (a, b, c).

    ab, ac and bc are the triangle edges. All arguments broadcast.
    """

    def safe(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        # Divide, but leave the numerator unchanged where the denominator is zero.
        usable = denominator.abs() > 1e-12
        return numerator / torch.where(
            usable, denominator, torch.ones_like(denominator)
        )

    # Dot products of Ericson's algorithm.
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)

    # Barycentric weights. The default closest point lies inside the triangle.
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denominator = va + vb + vc
    v = safe(vb, denominator)[..., None]
    w = safe(vc, denominator)[..., None]
    closest = a + ab * v + ac * w

    # The six regions outside the triangle: three edges and three corners.
    # Ericson tests them in a fixed order and stops at the first match. Here
    # each later entry overwrites the earlier ones, so the list runs in the
    # reverse of Ericson's order and his first match wins.
    on_bc = b + bc * safe(d4 - d3, (d4 - d3) + (d5 - d6))[..., None]
    on_ac = a + ac * safe(d2, d2 - d6)[..., None]
    on_ab = a + ab * safe(d1, d1 - d3)[..., None]
    regions = (
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), on_bc),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), on_ac),
        ((d6 >= 0) & (d5 <= d6), c.expand_as(ap)),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), on_ab),
        ((d3 >= 0) & (d4 <= d3), b.expand_as(ap)),
        ((d1 <= 0) & (d2 <= 0), a.expand_as(ap)),
    )
    for condition, point in regions:
        closest = torch.where(condition[..., None], point, closest)
    return (p - closest).square().sum(-1)


def point_surface_distance(
    points: torch.Tensor, triangles: torch.Tensor, chunk: int = 384
) -> torch.Tensor:
    """Return the distance from each point [P, 3] to the closest triangle of [F, 3, 3].

    Every point is compared with every triangle. chunk points are handled at
    a time to bound the memory.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, bc = b - a, c - a, c - b
    out = []
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk, None, :]
        squared = _squared_distance(p, a, b, c, ab, ac, bc)
        out.append(squared.min(dim=1).values.sqrt())
    return torch.cat(out)


def point_surface_distance_pruned(
    points: torch.Tensor,
    triangles: torch.Tensor,
    on_surface: torch.Tensor,
    chunk: int = 1024,
    max_pairs: int = 6_000_000,
) -> torch.Tensor:
    """Same result as point_surface_distance, with less work.

    on_surface[i] is a point of the surface, so the answer for points[i] is
    at most the distance to it. Only triangles whose bounding sphere comes
    within that distance are examined. chunk and max_pairs bound the memory.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, bc = b - a, c - a, c - b
    centre = triangles.mean(dim=1)
    radius = (
        torch.linalg.vector_norm(triangles - centre[:, None, :], dim=2)
        .max(dim=1)
        .values
    )
    reach = torch.linalg.vector_norm(points - on_surface, dim=1)

    out = []
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]

        # Candidate triangles. The small relative and absolute slack keeps
        # rounding from dropping the triangle that holds the closest point.
        limit = (reach[start : start + chunk, None] + radius[None, :]) * (
            1.0 + 1e-4
        ) + 1e-3
        squared_gap = (p[:, None, :] - centre[None, :, :]).square().sum(-1)
        near = squared_gap <= limit.square()
        row, tri = near.nonzero(as_tuple=True)

        best = torch.full(
            (len(p),), float("inf"), dtype=points.dtype, device=points.device
        )
        for first in range(0, len(row), max_pairs):
            r = row[first : first + max_pairs]
            t = tri[first : first + max_pairs]
            squared = _squared_distance(p[r], a[t], b[t], c[t], ab[t], ac[t], bc[t])
            best = best.scatter_reduce(0, r, squared, "amin")
        out.append(best.sqrt())
    return torch.cat(out)


def surface_distances(
    predicted: np.ndarray,
    target: np.ndarray,
    faces: np.ndarray,
    dtype: torch.dtype = torch.float64,
) -> tuple[float, float]:
    """Return the ASSD and the 95th percentile distance (HD95) of two meshes [V, 3].

    Both meshes share one topology, given by faces.
    """
    x = torch.as_tensor(np.asarray(predicted), dtype=dtype)
    y = torch.as_tensor(np.asarray(target), dtype=dtype)
    f = torch.as_tensor(np.asarray(faces, dtype=np.int64))
    if len(f) > PRUNE_ABOVE_FACES:
        forward = point_surface_distance_pruned(x, y[f], y)
        backward = point_surface_distance_pruned(y, x[f], x)
    else:
        forward = point_surface_distance(x, y[f])
        backward = point_surface_distance(y, x[f])
    pooled = torch.cat((forward, backward))
    assd_value = 0.5 * (forward.mean() + backward.mean())
    return float(assd_value), float(torch.quantile(pooled, 0.95))


def assd(predicted: np.ndarray, target: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the ASSD (mm) of each pair of meshes of two [N, V, 3] arrays."""
    predicted, target = np.asarray(predicted), np.asarray(target)
    if predicted.ndim == 2:
        return np.asarray(surface_distances(predicted, target, faces)[0])
    return np.asarray(
        [surface_distances(p, t, faces)[0] for p, t in zip(predicted, target)]
    )
