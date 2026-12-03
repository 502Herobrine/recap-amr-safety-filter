"""Batch the same polygon clipping used by the responsibility support LP.

Point/segment boxes, boundary roundoff, vertex order and duplicate tolerances
match _polytope.clip_polygon. No physical box is widened for the batch kernel.
"""

from __future__ import annotations

import numpy as np


def box_support(gain, lower, upper, rows):
    """Support of box intersect active rows; use pure box iff intersection empty.

    Each row is (normals[sample, 2], offsets[sample], active[sample]).
    """
    pure = np.sum(gain * np.where(gain >= 0, upper, lower), axis=-1)
    if not rows:
        return pure, np.zeros(len(lower), dtype=bool)
    length = len(lower)
    capacity = 4 + len(rows)
    polygon = np.zeros((length, capacity, 2))
    single = np.all(lower == upper, axis=1)
    segment = np.any(lower == upper, axis=1)
    counts = np.where(single, 1, np.where(segment, 2, 4))
    polygon[:, 0], polygon[:, 2] = lower, upper
    polygon[:, 1] = np.where(segment[:, None], upper, np.column_stack((upper[:, 0], lower[:, 1])))
    polygon[:, 3] = np.column_stack((lower[:, 0], upper[:, 1]))
    for normal, offset, active in rows:
        width = int(counts.max())
        if width == 0:
            break
        vertices = polygon[:, :width]
        valid = np.arange(width)[None, :] < counts[:, None]
        values = np.sum(vertices * normal[:, None], axis=-1) + offset[:, None]
        magnitude = np.max(np.where(valid[:, :, None], abs(vertices), 0), axis=(1, 2))
        tolerance = 2e-13 * (1 + abs(offset) + np.linalg.norm(normal, axis=1) * magnitude)
        values[abs(values) <= tolerance[:, None]] = 0
        inside = (values >= 0) & valid
        all_inside = np.all(inside | ~valid, axis=1)
        all_outside = ~np.any(inside, axis=1)
        partial = active & ~all_inside & ~all_outside
        counts[active & all_outside] = 0
        if not np.any(partial):
            continue
        indices = np.flatnonzero(partial)
        points, starts = vertices[indices], values[indices]
        n = counts[indices]
        mask = np.arange(width)[None, :] < n[:, None]
        following = (np.arange(width)[None, :] + 1) % n[:, None]
        ends = np.take_along_axis(starts, following, axis=1)
        crossings = ((starts < 0) != (ends < 0)) & mask
        fractions = np.divide(starts, starts - ends, out=np.zeros_like(starts), where=crossings)
        end_points = np.take_along_axis(points, following[:, :, None], axis=1)
        intersections = points + fractions[:, :, None] * (end_points - points)
        # Sutherland-Hodgman emits each inside start, then its crossing.
        candidates = np.stack((points, intersections), axis=2).reshape(len(indices), -1, 2)
        emit = np.stack(((starts >= 0) & mask, crossings), axis=2).reshape(len(indices), -1)
        result = np.zeros((len(indices), capacity, 2))
        size = np.zeros(len(indices), dtype=int)
        last = np.zeros((len(indices), 2))
        local = np.arange(len(indices))
        for j in range(2 * width):
            point = candidates[:, j]
            keep = emit[:, j] & ((size == 0) | (np.max(abs(point - last), axis=1) > 1e-14))
            result[local[keep], size[keep]] = point[keep]
            last[keep] = point[keep]
            size[keep] += 1
        closing_duplicate = (size > 1) & (np.max(abs(result[:, 0] - last), axis=1) < 1e-14)
        size[closing_duplicate] -= 1
        polygon[indices], counts[indices] = result, size
    valid = np.arange(capacity)[None, :] < counts[:, None]
    values = np.sum(polygon * gain[:, None], axis=-1)
    support = np.max(np.where(valid, values, -np.inf), axis=1)
    fallback = counts == 0
    return np.where(fallback, pure, support), fallback
