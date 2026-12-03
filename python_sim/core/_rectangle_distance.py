"""Full rectangle distance in relative body coordinates.

The same four SAT axes and all eight vertex/rectangle distances are evaluated.
Working in the two body frames avoids repeated world vertices, rotation arrays
and einsum temporaries at every dense stopping sample. The world-coordinate
implementation in benchmarks.world remains an independent numerical reference.
"""

from __future__ import annotations

import numpy as np

from python_sim import acceleration

_SIGNS_X = np.array([-1.0, 1.0, 1.0, -1.0])
_SIGNS_Y = np.array([-1.0, -1.0, 1.0, 1.0])
_SIGNS_X.setflags(write=False)
_SIGNS_Y.setflags(write=False)


def rectangle_distance_relative(poses_i, poses_j, shape_i, shape_j):
    qi, qj = np.asarray(poses_i, dtype=float), np.asarray(poses_j, dtype=float)
    if acceleration.ENABLED:
        from ._jit_geometry import distances

        qi, qj = np.broadcast_arrays(qi, qj)
        values = distances(
            np.ascontiguousarray(qi).reshape(-1, 3),
            np.ascontiguousarray(qj).reshape(-1, 3),
            shape_i.half_length,
            shape_i.half_width,
            shape_j.half_length,
            shape_j.half_width,
            False,
        )
        return values.reshape(qi.shape[:-1])
    ci, si, cj, sj = np.cos(qi[..., 2]), np.sin(qi[..., 2]), np.cos(qj[..., 2]), np.sin(qj[..., 2])
    dx, dy = qj[..., 0] - qi[..., 0], qj[..., 1] - qi[..., 1]
    ix, iy = dx * ci + dy * si, -dx * si + dy * ci
    jx, jy = dx * cj + dy * sj, -dx * sj + dy * cj
    cosine, sine = ci * cj + si * sj, ci * sj - si * cj
    ac, az = abs(cosine), abs(sine)
    li, wi, lj, wj = (
        shape_i.half_length,
        shape_i.half_width,
        shape_j.half_length,
        shape_j.half_width,
    )
    # Retain the actual floating norms of the axes, as in the reference SAT.
    ni, nj = ci * ci + si * si, cj * cj + sj * sj
    sat = np.maximum.reduce(
        (
            abs(ix) - li * ni - lj * ac - wj * az,
            abs(iy) - wi * ni - lj * az - wj * ac,
            abs(jx) - li * ac - wi * az - lj * nj,
            abs(jy) - li * az - wi * ac - wj * nj,
        )
    )
    if np.all(sat <= 0):
        return sat
    c, s = cosine[..., None], sine[..., None]
    # All vertices of j in i's coordinates, and all vertices of i in j's.
    xj = ix[..., None] + lj * _SIGNS_X * c - wj * _SIGNS_Y * s
    yj = iy[..., None] + lj * _SIGNS_X * s + wj * _SIGNS_Y * c
    xi = -jx[..., None] + li * _SIGNS_X * c + wi * _SIGNS_Y * s
    yi = -jy[..., None] - li * _SIGNS_X * s + wi * _SIGNS_Y * c
    exj, eyj = np.maximum(abs(xj) - li, 0), np.maximum(abs(yj) - wi, 0)
    exi, eyi = np.maximum(abs(xi) - lj, 0), np.maximum(abs(yi) - wj, 0)
    squared = np.minimum(
        np.min(exj * exj + eyj * eyj, axis=-1),
        np.min(exi * exi + eyi * eyi, axis=-1),
    )
    return np.where(sat > 0, np.sqrt(squared), sat)
