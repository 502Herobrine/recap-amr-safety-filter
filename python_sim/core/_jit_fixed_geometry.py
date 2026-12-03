"""Three-variable SAT jets with reusable support frames for static rectangle families.

Only centres differ between equal-shape, equal-heading racks. Their four support
frames depend on the robot heading, so those trigonometric terms are evaluated
once per robot/sample/family. Every rack still contributes its own exact row.
"""

import math

import numpy as np
from numba import njit

from ._jit_geometry import radius
from ._jit_math import rounded_exp


@njit(cache=False, nogil=True)
def fixed_frames(theta, other_theta, li, wi, lj, wj, epsilon):
    frames = np.empty((4, 6))
    for axis in range(4):
        owner = axis // 2
        phi = (theta if owner == 0 else other_theta) + (axis % 2) * (math.pi / 2)
        ri, pi, ppi = radius(theta - phi, li, wi, epsilon)
        rj, pj, ppj = radius(other_theta - phi, lj, wj, epsilon)
        frames[axis, 0], frames[axis, 1] = math.cos(phi), math.sin(phi)
        frames[axis, 2], frames[axis, 3] = ri, rj
        frames[axis, 4], frames[axis, 5] = (pj, -ppj) if owner == 0 else (-pi, -ppi)
    return frames


@njit(cache=False, nogil=True, inline="always")
def axis_jet(dx, dy, frame, epsilon, clearance, moving_axis):
    nx, ny = frame[0], frame[1]
    z = nx * dx + ny * dy
    az = math.hypot(z, epsilon)
    a, b = z / az, epsilon**2 / az**3
    za = -ny * dx + nx * dy if moving_axis else 0.0
    g = az - epsilon - clearance - frame[2] - frame[3]
    gx, gy, gt = -nx * a, -ny * a, a * za + frame[4]
    xx, xy, yy = b * nx * nx, b * nx * ny, b * ny * ny
    xt = b * (-nx) * za + (a * ny if moving_axis else 0.0)
    yt = b * (-ny) * za - (a * nx if moving_axis else 0.0)
    tt = b * za * za - (a * z if moving_axis else 0.0) + frame[5]
    return g, gx, gy, gt, xx, xy, xt, yy, yt, tt


@njit(cache=False, nogil=True)
def fixed_jet(dx, dy, frames, epsilon, kappa, clearance):
    axes = (
        axis_jet(dx, dy, frames[0], epsilon, clearance, True),
        axis_jet(dx, dy, frames[1], epsilon, clearance, True),
        axis_jet(dx, dy, frames[2], epsilon, clearance, False),
        axis_jet(dx, dy, frames[3], epsilon, clearance, False),
    )
    top = max(axes[0][0], axes[1][0], axes[2][0], axes[3][0])
    e = (
        rounded_exp(kappa * (axes[0][0] - top)),
        rounded_exp(kappa * (axes[1][0] - top)),
        rounded_exp(kappa * (axes[2][0] - top)),
        rounded_exp(kappa * (axes[3][0] - top)),
    )
    total = e[0] + e[1] + e[2] + e[3]
    gx = gy = gt = xx = xy = xt = yy = yt = tt = 0.0
    cxx = cxy = cxt = cyy = cyt = ctt = 0.0
    for k in range(4):
        w = e[k] / total
        a = axes[k]
        gx += w * a[1]
        gy += w * a[2]
        gt += w * a[3]
        xx += w * a[4]
        xy += w * a[5]
        xt += w * a[6]
        yy += w * a[7]
        yt += w * a[8]
        tt += w * a[9]
        cxx += w * a[1] * a[1]
        cxy += w * a[1] * a[2]
        cxt += w * a[1] * a[3]
        cyy += w * a[2] * a[2]
        cyt += w * a[2] * a[3]
        ctt += w * a[3] * a[3]
    return (
        top + math.log(total / 4) / kappa,
        gx,
        gy,
        gt,
        xx + kappa * (cxx - gx * gx),
        xy + kappa * (cxy - gx * gy),
        xt + kappa * (cxt - gx * gt),
        yy + kappa * (cyy - gy * gy),
        yt + kappa * (cyt - gy * gt),
        tt + kappa * (ctt - gt * gt),
    )


@njit(cache=False, nogil=True, inline="always")
def fixed_axis_directional(dx, dy, frame, epsilon, clearance, vx, vy, omega, moving):
    nx, ny = frame[0], frame[1]
    z = nx * dx + ny * dy
    az = math.hypot(z, epsilon)
    a, b = z / az, epsilon**2 / az**3
    za = -ny * dx + nx * dy if moving else 0.0
    gx, gy, gt = -nx * a, -ny * a, a * za + frame[4]
    projected_rate = -nx * vx - ny * vy + za * omega
    projected_second = (2 * omega * (ny * vx - nx * vy) - omega**2 * z) if moving else 0.0
    curvature = b * projected_rate**2 + a * projected_second + frame[5] * omega**2
    return (
        az - epsilon - clearance - frame[2] - frame[3],
        gx,
        gy,
        gt,
        curvature,
        gx * vx + gy * vy + gt * omega,
    )


@njit(cache=False, nogil=True, inline="always")
def fixed_directional(dx, dy, frames, epsilon, kappa, clearance, vx, vy, omega):
    """Value, gradient and qdot.T @ Hessian @ qdot, using the same four SAT axes."""
    axes = (
        fixed_axis_directional(dx, dy, frames[0], epsilon, clearance, vx, vy, omega, True),
        fixed_axis_directional(dx, dy, frames[1], epsilon, clearance, vx, vy, omega, True),
        fixed_axis_directional(dx, dy, frames[2], epsilon, clearance, vx, vy, omega, False),
        fixed_axis_directional(dx, dy, frames[3], epsilon, clearance, vx, vy, omega, False),
    )
    top = max(axes[0][0], axes[1][0], axes[2][0], axes[3][0])
    e = (
        rounded_exp(kappa * (axes[0][0] - top)),
        rounded_exp(kappa * (axes[1][0] - top)),
        rounded_exp(kappa * (axes[2][0] - top)),
        rounded_exp(kappa * (axes[3][0] - top)),
    )
    total = e[0] + e[1] + e[2] + e[3]
    gx = gy = gt = curvature = variance = 0.0
    for k in range(4):
        w = e[k] / total
        gx += w * axes[k][1]
        gy += w * axes[k][2]
        gt += w * axes[k][3]
        curvature += w * axes[k][4]
        variance += w * axes[k][5] ** 2
    rate = gx * vx + gy * vy + gt * omega
    return top + math.log(total / 4) / kappa, gx, gy, gt, curvature + kappa * (variance - rate**2)


@njit(cache=False, nogil=True)
def fixed_value(dx, dy, frames, epsilon, kappa, clearance):
    gaps = np.empty(4)
    for axis in range(4):
        f = frames[axis]
        z = dx * f[0] + dy * f[1]
        gaps[axis] = math.hypot(z, epsilon) - epsilon - clearance - f[2] - f[3]
    top = np.max(gaps)
    total = 0.0
    for axis in range(4):
        total += rounded_exp(kappa * (gaps[axis] - top))
    return top + math.log(total / 4) / kappa


@njit(cache=False, nogil=True)
def planner_values(poses, halves, walls, obstacles, kinds, indices, geometry):
    count = len(poses)
    pairs = np.empty(count * (count - 1) // 2)
    static = np.full(count, np.inf)
    pair = 0
    for i in range(count):
        q, li, wi = poses[i], halves[i, 0], halves[i, 1]
        for j in range(i + 1, count):
            frames = fixed_frames(
                q[2], poses[j, 2], li, wi, halves[j, 0], halves[j, 1], geometry[1]
            )
            pairs[pair] = fixed_value(
                poses[j, 0] - q[0],
                poses[j, 1] - q[1],
                frames,
                geometry[0],
                geometry[2],
                geometry[3],
            )
            pair += 1
        frames = np.empty((len(kinds), 4, 6))
        for k in range(len(kinds)):
            frames[k] = fixed_frames(
                q[2], kinds[k, 0], li, wi, kinds[k, 1], kinds[k, 2], geometry[1]
            )
        for j in range(len(obstacles)):
            value = fixed_value(
                obstacles[j, 0] - q[0],
                obstacles[j, 1] - q[1],
                frames[indices[j]],
                geometry[0],
                geometry[2],
                geometry[4],
            )
            static[i] = min(static[i], value)
        for j in range(len(walls)):
            w = walls[j]
            support = radius(q[2] - math.atan2(w[1], w[0]), li, wi, geometry[1])[0]
            value = w[2] - (q[0] * w[0] + q[1] * w[1]) - support - geometry[4]
            static[i] = min(static[i], value)
    return pairs, static
