"""Convex polygon operations for the two-input QP and capability support LP.

Segments and singleton boxes are intentional: exact zero-speed capture must not
be replaced by a solver tolerance or an artificial minimum box width.
"""

from __future__ import annotations

import numpy as np

from python_sim import acceleration

from ._constraint_rows import row_arrays
from .types import AffineConstraint, InputBox


def clip_polygon(polygon: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Intersect a convex polygon/segment/point with normal @ u + offset >= 0."""
    if acceleration.ENABLED:
        from ._jit_polytope import clip

        return clip(polygon, normal, offset)
    if len(polygon) == 0:
        return polygon
    values = polygon @ normal + offset
    # This tolerance only removes floating-point noise on a clipping boundary.
    tol = 2e-13 * (1 + abs(offset) + np.linalg.norm(normal) * abs(polygon).max())
    values[np.abs(values) <= tol] = 0.0
    if values.min() >= 0:
        return polygon.copy()
    if values.max() < 0:
        return np.empty((0, 2))
    result = []
    for k, start in enumerate(polygon):
        end = polygon[(k + 1) % len(polygon)]
        vs, ve = values[k], values[(k + 1) % len(polygon)]
        if vs >= 0:
            result.append(start)
        if (vs < 0 <= ve) or (ve < 0 <= vs):
            result.append(start + (vs / (vs - ve)) * (end - start))
    unique = []
    for point in result:
        if not unique or max(abs(point[0] - unique[-1][0]), abs(point[1] - unique[-1][1])) > 1e-14:
            unique.append(point)
    if (
        len(unique) > 1
        and max(abs(unique[0][0] - unique[-1][0]), abs(unique[0][1] - unique[-1][1])) < 1e-14
    ):
        unique.pop()
    return np.array(unique, dtype=float).reshape(-1, 2)


def feasible_polygon(box: InputBox, constraints: list[AffineConstraint]) -> np.ndarray:
    polygon = box.vertices()
    if acceleration.ENABLED and constraints:
        from ._jit_polytope import feasible

        normals, offsets = row_arrays(constraints)
        return feasible(polygon, normals, offsets)
    for row in constraints:
        polygon = clip_polygon(polygon, row.normal, row.offset)
        if not len(polygon):
            break
    return polygon


def _inside_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    if len(polygon) < 3:
        return False
    edges = np.roll(polygon, -1, axis=0) - polygon
    relative = point - polygon
    cross = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
    return bool(np.all(cross >= -1e-13))


def minimize_quadratic(polygon: np.ndarray, hessian: np.ndarray, linear: np.ndarray) -> np.ndarray:
    """Minimize .5 u.T H u + f.T u over a nonempty convex polygon, H > 0."""
    if acceleration.ENABLED:
        from ._jit_polytope import minimize

        return minimize(polygon, hessian, linear)
    if len(polygon) == 0:
        raise ValueError("Cannot optimize over an empty polygon")
    candidates = list(polygon)
    if len(polygon) >= 3:
        stationary = np.linalg.solve(hessian, -linear)
        if _inside_polygon(stationary, polygon):
            candidates.append(stationary)
    for k, start in enumerate(polygon):
        direction = polygon[(k + 1) % len(polygon)] - start
        denominator = float(direction @ hessian @ direction)
        if denominator > 0:
            fraction = np.clip(-direction @ (hessian @ start + linear) / denominator, 0, 1)
            candidates.append(start + fraction * direction)
    candidates = np.asarray(candidates)
    costs = 0.5 * np.einsum("ni,ij,nj->n", candidates, hessian, candidates) + candidates @ linear
    return candidates[int(np.argmin(costs))].copy()
