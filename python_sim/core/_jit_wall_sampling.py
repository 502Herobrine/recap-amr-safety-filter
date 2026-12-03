"""Per-vertex Taylor lower bounds and wall-normal acceleration envelopes."""

import math

import numpy as np
from numba import njit


@njit(cache=False, nogil=True)
def wall_interval_bounds(q, nu, normal, offset, half, clearance, sample):
    # sample = dt,dt_sub,reserve,A,B,V,Omega,d_v,d_w
    dt, A, B, V, W = sample[0], sample[3], sample[4], sample[5], sample[6]
    c, s = math.cos(q[2]), math.sin(q[2])
    nx, ny = normal[0], normal[1]
    R = math.hypot(half[0], half[1])
    angle_span = abs(nu[1]) * dt + 0.5 * B * dt * dt
    e1 = min(1.0, abs(nx * c + ny * s) + angle_span)
    e2 = min(1.0, abs(-nx * s + ny * c) + angle_span)
    norm_bound = math.hypot(A, V * W) + R * math.hypot(B, W * W)
    values, derivatives = np.empty(4), np.empty(4)
    curvatures, lower = np.empty(4), np.empty(4)
    for k in range(4):
        x, y = half[0] * (1 if k & 1 else -1), half[1] * (1 if k & 2 else -1)
        rx, ry = c * x - s * y, s * x + c * y
        radial, angular = nx * rx + ny * ry, -nx * ry + ny * rx
        values[k] = offset - nx * q[0] - ny * q[1] - radial - clearance
        derivatives[k] = -(nx * c + ny * s) * nu[0] - angular * nu[1]
        projection_bound = (
            A * e1
            + V * W * e2
            + B * min(R, abs(angular) + R * angle_span)
            + W * W * min(R, abs(radial) + R * angle_span)
        )
        curvatures[k] = min(norm_bound, projection_bound)
        lower[k] = min(values[k], values[k] + dt * derivatives[k] - 0.5 * curvatures[k] * dt * dt)
    return values, derivatives, curvatures, lower
