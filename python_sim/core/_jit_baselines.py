"""Compiled baseline geometry; the reference face/vertex and disk equations are unchanged."""

import math

import numpy as np
from numba import njit

from ._jit_math import rounded_exp


@njit(cache=False, nogil=True)
def soft_extreme(values, gradients, hessians, scale):
    count, dimension = gradients.shape
    top = np.max(scale * values)
    weights = np.empty(count)
    for k in range(count):
        weights[k] = rounded_exp(scale * values[k] - top)
    total = np.sum(weights)
    value = (top + math.log(total)) / scale
    weights /= total
    gradient, hessian = np.zeros(dimension), np.zeros((dimension, dimension))
    for r in range(dimension):
        for k in range(count):
            gradient[r] += weights[k] * gradients[k, r]
    for r in range(dimension):
        for s in range(dimension):
            mean = covariance = 0.0
            for k in range(count):
                mean += weights[k] * hessians[k, r, s]
                covariance += weights[k] * gradients[k, r] * gradients[k, s]
            hessian[r, s] = mean + scale * (covariance - gradient[r] * gradient[s])
    return value, gradient, hessian


@njit(cache=False, nogil=True)
def polygon_pair(qi, qj, hi, hj, kappa):
    values, gradients, hessians = np.empty(8), np.empty((8, 6)), np.empty((8, 6, 6))
    local_normals = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
    for owner in range(2):
        qf, qv, hf, hv = (qi, qj, hi, hj) if owner == 0 else (qj, qi, hj, hi)
        cf, sf, cv, sv = math.cos(qf[2]), math.sin(qf[2]), math.cos(qv[2]), math.sin(qv[2])
        mapping = (0, 1, 2, 3, 4, 5) if owner == 0 else (3, 4, 5, 0, 1, 2)
        for face in range(4):
            normal = local_normals[face]
            nx, ny = cf * normal[0] - sf * normal[1], sf * normal[0] + cf * normal[1]
            dx, dy = -ny, nx
            v, g, h = np.empty(4), np.zeros((4, 6)), np.zeros((4, 6, 6))
            for corner in range(4):
                sx, sy = signs[corner][0] * hv[0], signs[corner][1] * hv[1]
                wx, wy = cv * sx - sv * sy, sv * sx + cv * sy
                dwx, dwy = -wy, wx
                px, py = (qv[0] + wx) - qf[0], (qv[1] + wy) - qf[1]
                projection = nx * px + ny * py
                v[corner] = projection - hf[0 if face < 2 else 1]
                g[corner, mapping[0]], g[corner, mapping[1]] = -nx, -ny
                g[corner, mapping[2]] = dx * px + dy * py
                g[corner, mapping[3]], g[corner, mapping[4]] = nx, ny
                g[corner, mapping[5]] = nx * dwx + ny * dwy
                for r, value in ((0, -dx), (1, -dy), (3, dx), (4, dy)):
                    h[corner, mapping[r], mapping[2]] = value
                    h[corner, mapping[2], mapping[r]] = value
                h[corner, mapping[2], mapping[2]] = -projection
                h[corner, mapping[2], mapping[5]] = dx * dwx + dy * dwy
                h[corner, mapping[5], mapping[2]] = dx * dwx + dy * dwy
                h[corner, mapping[5], mapping[5]] = -(nx * wx + ny * wy)
            index = 4 * owner + face
            values[index], gradients[index], hessians[index] = soft_extreme(v, g, h, -kappa)
    value, gradient, hessian = soft_extreme(values, gradients, hessians, kappa)
    return value - math.log(8) / kappa, gradient, hessian


@njit(cache=False, nogil=True)
def polygon_batch(qi, hi, qj, hj, kappa):
    values, gradients, hessians = (
        np.empty(len(qi)),
        np.empty((len(qi), 6)),
        np.empty((len(qi), 6, 6)),
    )
    for k in range(len(qi)):
        values[k], gradients[k], hessians[k] = polygon_pair(qi[k], qj[k], hi[k], hj[k], kappa)
    return values, gradients, hessians


@njit(cache=False, nogil=True)
def polygon_wall(q, normal, offset, half, kappa, clearance):
    c, s = math.cos(q[2]), math.sin(q[2])
    values, gradients, hessians = np.empty(4), np.zeros((4, 3)), np.zeros((4, 3, 3))
    signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
    for k in range(4):
        x, y = signs[k][0] * half[0], signs[k][1] * half[1]
        wx, wy = c * x - s * y, s * x + c * y
        values[k] = offset - ((q[0] + wx) * normal[0] + (q[1] + wy) * normal[1])
        gradients[k, 0], gradients[k, 1] = -normal[0], -normal[1]
        gradients[k, 2] = -((-wy) * normal[0] + wx * normal[1])
        hessians[k, 2, 2] = wx * normal[0] + wy * normal[1]
    value, gradient, hessian = soft_extreme(values, gradients, hessians, -kappa)
    return value - clearance, gradient, hessian


@njit(cache=False, nogil=True)
def disk_box(q, obstacle, half, robot_half, clearance):
    c, s = math.cos(obstacle[2]), math.sin(obstacle[2])
    dx, dy = q[0] - obstacle[0], q[1] - obstacle[1]
    x, y = c * dx + s * dy, -s * dx + c * dy
    ex, ey = x - min(max(x, -half[0]), half[0]), y - min(max(y, -half[1]), half[1])
    bx, by = 1.0 if abs(x) > half[0] else 0.0, 1.0 if abs(y) > half[1] else 0.0
    gradient, hessian = np.zeros(3), np.zeros((3, 3))
    gradient[0], gradient[1] = 2 * c * ex - 2 * s * ey, 2 * s * ex + 2 * c * ey
    hessian[0, 0], hessian[1, 1] = 2 * c * c * bx + 2 * s * s * by, 2 * s * s * bx + 2 * c * c * by
    hessian[0, 1] = hessian[1, 0] = 2 * c * s * bx - 2 * s * c * by
    radius = math.hypot(robot_half[0], robot_half[1]) + clearance
    return ex * ex + ey * ey - radius**2, gradient, hessian
