"""Optional strict-float numeric kernels for frozen-axis hold certificates.

These kernels have no controller dispatch of their own.  The public wrapper
selects them only through AMR_SAMPLED_NUMBA=1 and retains its validated row
objects, diagnostics, clearance and row order.
"""

import math

import numpy as np
from numba import njit


@njit(cache=False, nogil=True)
def vertex_jets(poses, halves, damping, input_gains, axis):
    """Keep the reference coordinate-expression tree before each dot product."""
    result = np.empty((len(poses), 4, 5))
    for body in range(len(poses)):
        x0, y0, theta, v, omega = poses[body]
        c, s = math.cos(theta), math.sin(theta)
        e, Je = np.array([c, s]), np.array([-s, c])
        fv, fw = damping[body]
        bv, bw = input_gains[body]
        r, Jr = np.empty(2), np.empty(2)
        position, velocity, drift = np.empty(2), np.empty(2), np.empty(2)
        for corner in range(4):
            x = halves[body, 0] * (1 if corner & 1 else -1)
            y = halves[body, 1] * (1 if corner & 2 else -1)
            r[0], r[1] = c * x - s * y, s * x + c * y
            Jr[0], Jr[1] = -r[1], r[0]
            position[0], position[1] = x0 + r[0], y0 + r[1]
            velocity[0] = v * e[0] + omega * Jr[0]
            velocity[1] = v * e[1] + omega * Jr[1]
            drift[0] = fv * e[0] + v * omega * Je[0] + fw * Jr[0] - omega**2 * r[0]
            drift[1] = fv * e[1] + v * omega * Je[1] + fw * Jr[1] - omega**2 * r[1]
            result[body, corner, 0] = np.dot(axis, position)
            result[body, corner, 1] = np.dot(axis, velocity)
            result[body, corner, 2] = np.dot(axis, drift)
            result[body, corner, 3] = bv * np.dot(axis, e)
            result[body, corner, 4] = bw * np.dot(axis, Jr)
    return result




@njit(cache=False, nogil=True)
def cycle_rows(
    poses,
    halves,
    damping,
    input_gains,
    axis,
    clearance,
    dt,
    acceleration_error,
    remainder_rate,
    static_second,
):
    """Pack all cycle rows, corner identifiers and inadmissibility codes.

    Numeric columns are h, hdot, lf2, drift, required acceleration and the four
    raw-input gains.  Nonfinite requirements remain diagnostics in this
    private batch; the public wrapper never creates a hard row from them.
    """
    jets = vertex_jets(poses, halves, damping, input_gains, axis)
    static_corner = 0
    for corner in range(1, 4):
        if jets[1, corner, 0] < jets[1, static_corner, 0]:
            static_corner = corner
    count = 4 if static_second else 16
    rows = np.empty((count, 9))
    corners = np.empty((count, 2), dtype=np.int64)
    diagnostic_codes = np.zeros(count, dtype=np.int64)
    minimum_h = math.inf
    for index in range(count):
        first = index if static_second else index // 4
        second = static_corner if static_second else index % 4
        h = jets[1, second, 0] - jets[0, first, 0] - clearance
        hdot = jets[1, second, 1] - jets[0, first, 1]
        lf2 = -jets[0, first, 2] if static_second else jets[1, second, 2] - jets[0, first, 2]
        minimum_h = min(minimum_h, h)
        if not math.isfinite(h) or not math.isfinite(hdot) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Gap, gap derivative and positive hold time must be finite")
        if h < 0.0 or (h == 0.0 and hdot < 0.0):
            requirement = math.inf
        elif h > 0.0 and hdot < 0.0 and -hdot * dt > 2.0 * h:
            requirement = hdot * hdot / (2.0 * h)
        else:
            requirement = -2.0 * (h + hdot * dt) / dt**2
        if not math.isfinite(requirement):
            diagnostic_codes[index] = 1 if h < 0.0 else (3 if h > 0.0 else 2)
        rows[index, 0] = h
        rows[index, 1] = hdot
        rows[index, 2] = lf2
        rows[index, 3] = lf2 - acceleration_error - remainder_rate * dt / 3.0 - requirement
        rows[index, 4] = requirement
        rows[index, 5] = -jets[0, first, 3]
        rows[index, 6] = -jets[0, first, 4]
        rows[index, 7] = 0.0 if static_second else jets[1, second, 3]
        rows[index, 8] = 0.0 if static_second else jets[1, second, 4]
        corners[index, 0] = first
        corners[index, 1] = second
    return rows, corners, diagnostic_codes, minimum_h


@njit(cache=False, nogil=True)
def wall_rows(
    poses,
    halves,
    damping,
    input_gains,
    normal,
    offset,
    clearance,
    dt,
    acceleration_error,
    remainder_rate,
):
    """Four moving vertices against a genuine infinite supporting plane."""
    jets = vertex_jets(poses, halves, damping, input_gains, normal)
    rows = np.empty((4, 9))
    corners = np.empty((4, 2), dtype=np.int64)
    diagnostic_codes = np.zeros(4, dtype=np.int64)
    minimum_h = math.inf
    for corner in range(4):
        h = offset - jets[0, corner, 0] - clearance
        hdot = -jets[0, corner, 1]
        lf2 = -jets[0, corner, 2]
        minimum_h = min(minimum_h, h)
        if not math.isfinite(h) or not math.isfinite(hdot) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Gap, gap derivative and positive hold time must be finite")
        if h < 0.0 or (h == 0.0 and hdot < 0.0):
            requirement = math.inf
        elif h > 0.0 and hdot < 0.0 and -hdot * dt > 2.0 * h:
            requirement = hdot * hdot / (2.0 * h)
        else:
            requirement = -2.0 * (h + hdot * dt) / dt**2
        if not math.isfinite(requirement):
            diagnostic_codes[corner] = 1 if h < 0.0 else (3 if h > 0.0 else 2)
        rows[corner, 0] = h
        rows[corner, 1] = hdot
        rows[corner, 2] = lf2
        rows[corner, 3] = lf2 - acceleration_error[corner] - remainder_rate * dt / 3.0 - requirement
        rows[corner, 4] = requirement
        rows[corner, 5] = -jets[0, corner, 3]
        rows[corner, 6] = -jets[0, corner, 4]
        rows[corner, 7] = 0.0
        rows[corner, 8] = 0.0
        corners[corner, 0] = corner
        corners[corner, 1] = -1
    return rows, corners, diagnostic_codes, minimum_h
