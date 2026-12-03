"""Primitive-array kernels; independent reference equations live in the public modules."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from ._jit_math import rounded_exp
from ._jit_wall_sampling import wall_interval_bounds


@njit(cache=False, nogil=True, inline="always")
def radius(angle, length, width, epsilon):
    c, s = math.cos(angle), math.sin(angle)
    fc, fs = math.hypot(c, epsilon), math.hypot(s, epsilon)
    first_c, first_s = c / fc, s / fs
    second_c, second_s = epsilon**2 / fc**3, epsilon**2 / fs**3
    return (
        length * fc + width * fs,
        -length * first_c * s + width * first_s * c,
        length * (second_c * s**2 - first_c * c) + width * (second_s * c**2 - first_s * s),
    )


@njit(cache=False, nogil=True)
def sat_pair(qi, qj, li, wi, lj, wj, ed, es, kappa, clearance, fixed):
    dimension = 3 if fixed else 6
    gaps = np.empty(4)
    gradients = np.empty((4, dimension))
    hessians = np.empty((4, dimension, dimension))
    dx, dy = qj[0] - qi[0], qj[1] - qi[1]
    for axis in range(4):
        owner = axis // 2
        angle_index = 3 * owner + 2
        phi = (qi[2] if owner == 0 else qj[2]) + (axis % 2) * (math.pi / 2)
        nx, ny = math.cos(phi), math.sin(phi)
        px, py = -ny, nx
        z = nx * dx + ny * dy
        dz, hz = np.zeros(dimension), np.zeros((dimension, dimension))
        dz[0], dz[1] = -nx, -ny
        if not fixed:
            dz[3], dz[4] = nx, ny
        if not (fixed and owner == 1):
            dz[angle_index] = px * dx + py * dy
            hz[0, angle_index] = hz[angle_index, 0] = -px
            hz[1, angle_index] = hz[angle_index, 1] = -py
            if not fixed:
                hz[3, angle_index] = hz[angle_index, 3] = px
                hz[4, angle_index] = hz[angle_index, 4] = py
            hz[angle_index, angle_index] = -z
        az = math.hypot(z, ed)
        gap, a, b = az - ed - clearance, z / az, ed**2 / az**3
        for r in range(dimension):
            gradients[axis, r] = a * dz[r]
            for t in range(dimension):
                hessians[axis, r, t] = b * dz[r] * dz[t] + a * hz[r, t]
        for body in range(2):
            angle = (qi[2] if body == 0 else qj[2]) - phi
            length, width = (li, wi) if body == 0 else (lj, wj)
            support, prime, second = radius(angle, length, width, es)
            gap -= support
            if body == owner:
                continue
            direction = np.zeros(dimension)
            if body == 0 or not fixed:
                direction[3 * body + 2] += 1.0
            if owner == 0 or not fixed:
                direction[angle_index] -= 1.0
            for r in range(dimension):
                gradients[axis, r] -= prime * direction[r]
                for t in range(dimension):
                    hessians[axis, r, t] -= second * direction[r] * direction[t]
        gaps[axis] = gap
    top = np.max(gaps)
    weights = np.empty(4)
    for axis in range(4):
        weights[axis] = rounded_exp(kappa * (gaps[axis] - top))
    total = np.sum(weights)
    value = top + math.log(total / 4) / kappa
    weights /= total
    gradient, hessian = np.zeros(dimension), np.zeros((dimension, dimension))
    for r in range(dimension):
        for axis in range(4):
            gradient[r] += weights[axis] * gradients[axis, r]
    for r in range(dimension):
        for t in range(dimension):
            mean, covariance = 0.0, 0.0
            for axis in range(4):
                mean += weights[axis] * hessians[axis, r, t]
                covariance += weights[axis] * gradients[axis, r] * gradients[axis, t]
            hessian[r, t] = mean + kappa * (covariance - gradient[r] * gradient[t])
    return value, gradient, (hessian + hessian.T) / 2


@njit(cache=False, nogil=True)
def sat_batch(qi, qj, li, wi, lj, wj, ed, es, kappa, clearance, fixed):
    n, dimension = len(qi), 3 if fixed else 6
    values, gradients = np.empty(n), np.empty((n, dimension))
    hessians = np.empty((n, dimension, dimension))
    for i in range(n):
        values[i], gradients[i], hessians[i] = sat_pair(
            qi[i], qj[i], li[i], wi[i], lj[i], wj[i], ed, es, kappa, clearance, fixed
        )
    return values, gradients, hessians


@njit(cache=False, nogil=True, inline="always")
def directional_axis(qi, qj, li, wi, lj, wj, ed, es, clearance, velocity, fixed, axis):
    dx, dy = qj[0] - qi[0], qj[1] - qi[1]
    vx, vy = -velocity[0], -velocity[1]
    relative_omega = -velocity[2]
    if not fixed:
        vx += velocity[3]
        vy += velocity[4]
        relative_omega += velocity[5]
    owner = axis // 2
    phi = (qi[2] if owner == 0 else qj[2]) + (axis % 2) * (math.pi / 2)
    nx, ny = math.cos(phi), math.sin(phi)
    px, py = -ny, nx
    z, za = nx * dx + ny * dy, px * dx + py * dy
    omega = velocity[2] if owner == 0 else (0.0 if fixed else velocity[5])
    az = math.hypot(z, ed)
    gap, a = az - ed - clearance, z / az
    gx, gy = a * (-nx), a * (-ny)
    gi, gj = (a * za, 0.0) if owner == 0 else (0.0, a * za)
    zr = (-nx) * velocity[0] + (-ny) * velocity[1]
    if owner == 0:
        zr += za * velocity[2]
    if not fixed:
        zr += nx * velocity[3]
        zr += ny * velocity[4]
        if owner == 1:
            zr += za * velocity[5]
    second = (ed**2 / az**3) * zr**2 + a * (2 * omega * (px * vx + py * vy) - omega**2 * z)
    ri, pi, ppi = radius(qi[2] - phi, li, wi, es)
    rj, pj, ppj = radius(qj[2] - phi, lj, wj, es)
    gap -= ri
    gap -= rj
    if owner == 0:
        gi += pj
        gj -= pj
        second -= ppj * relative_omega**2
    else:
        gi -= pi
        gj += pi
        second -= ppi * relative_omega**2
    rate = gx * velocity[0] + gy * velocity[1] + gi * velocity[2]
    if not fixed:
        rate += (-gx) * velocity[3]
        rate += (-gy) * velocity[4]
        rate += gj * velocity[5]
    return gap, gx, gy, gi, gj, second, rate


@njit(cache=False, nogil=True)
def directional_values(qi, qj, li, wi, lj, wj, ed, es, kappa, clearance, velocity, fixed):
    """Four scalar axis jets: no per-axis temporary arrays or heap-allocated Hessians."""
    axes = (
        directional_axis(qi, qj, li, wi, lj, wj, ed, es, clearance, velocity, fixed, 0),
        directional_axis(qi, qj, li, wi, lj, wj, ed, es, clearance, velocity, fixed, 1),
        directional_axis(qi, qj, li, wi, lj, wj, ed, es, clearance, velocity, fixed, 2),
        directional_axis(qi, qj, li, wi, lj, wj, ed, es, clearance, velocity, fixed, 3),
    )
    top = max(axes[0][0], axes[1][0], axes[2][0], axes[3][0])
    e = (
        rounded_exp(kappa * (axes[0][0] - top)),
        rounded_exp(kappa * (axes[1][0] - top)),
        rounded_exp(kappa * (axes[2][0] - top)),
        rounded_exp(kappa * (axes[3][0] - top)),
    )
    total = e[0] + e[1] + e[2] + e[3]
    value = top + math.log(total / 4) / kappa
    gx = gy = gi = gj = second = variance = 0.0
    for k in range(4):
        weight = e[k] / total
        gx += weight * axes[k][1]
        gy += weight * axes[k][2]
        gi += weight * axes[k][3]
        gj += weight * axes[k][4]
        second += weight * axes[k][5]
        variance += weight * axes[k][6] ** 2
    mean_rate = gx * velocity[0] + gy * velocity[1] + gi * velocity[2]
    if not fixed:
        mean_rate += (-gx) * velocity[3]
        mean_rate += (-gy) * velocity[4]
        mean_rate += gj * velocity[5]
    return value, gx, gy, gi, gj, second + kappa * (variance - mean_rate**2)


@njit(cache=False, nogil=True)
def directional_pair(qi, qj, li, wi, lj, wj, ed, es, kappa, clearance, velocity, fixed):
    value, gx, gy, gi, gj, curvature = directional_values(
        qi, qj, li, wi, lj, wj, ed, es, kappa, clearance, velocity, fixed
    )
    gradient = np.empty(len(velocity))
    gradient[0], gradient[1], gradient[2] = gx, gy, gi
    if not fixed:
        gradient[3], gradient[4], gradient[5] = -gx, -gy, gj
    return value, gradient, curvature


@njit(cache=False, nogil=True)
def directional_batch(qi, qj, li, wi, lj, wj, ed, es, kappa, clearance, qdot, fixed, indices):
    n, dimension = qdot.shape
    values, gradients, curvature = np.empty(n), np.empty((n, dimension)), np.empty(n)
    for k in range(n):
        i = indices[k]
        values[k], gradients[k], curvature[k] = directional_pair(
            qi[i], qj[i], li[i], wi[i], lj[i], wj[i], ed, es, kappa, clearance, qdot[k], fixed
        )
    return values, gradients, curvature


@njit(cache=False, nogil=True)
def relative_distance(qi, qj, li, wi, lj, wj):
    ci, si, cj, sj = math.cos(qi[2]), math.sin(qi[2]), math.cos(qj[2]), math.sin(qj[2])
    dx, dy = qj[0] - qi[0], qj[1] - qi[1]
    ix, iy = dx * ci + dy * si, -dx * si + dy * ci
    jx, jy = dx * cj + dy * sj, -dx * sj + dy * cj
    c, s = ci * cj + si * sj, ci * sj - si * cj
    ac, az = abs(c), abs(s)
    ni, nj = ci * ci + si * si, cj * cj + sj * sj
    sat = max(
        abs(ix) - li * ni - lj * ac - wj * az,
        abs(iy) - wi * ni - lj * az - wj * ac,
        abs(jx) - li * ac - wi * az - lj * nj,
        abs(jy) - li * az - wi * ac - wj * nj,
    )
    if sat <= 0:
        return sat
    squared = math.inf
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            xj = ix + lj * sx * c - wj * sy * s
            yj = iy + lj * sx * s + wj * sy * c
            xi = -jx + li * sx * c + wi * sy * s
            yi = -jy - li * sx * s + wi * sy * c
            exj, eyj = max(abs(xj) - li, 0), max(abs(yj) - wi, 0)
            exi, eyi = max(abs(xi) - lj, 0), max(abs(yi) - wj, 0)
            squared = min(squared, exj * exj + eyj * eyj, exi * exi + eyi * eyi)
    return math.sqrt(squared)


@njit(cache=False, nogil=True)
def vertex_distance(qi, qj, li, wi, lj, wj):
    """Independent oracle: world vertices, four world SAT axes, eight vertex/box distances."""
    ci, si, cj, sj = math.cos(qi[2]), math.sin(qi[2]), math.cos(qj[2]), math.sin(qj[2])
    dx, dy = qj[0] - qi[0], qj[1] - qi[1]
    axes = ((ci, si), (-si, ci), (cj, sj), (-sj, cj))
    sat = -math.inf
    for nx, ny in axes:
        gap = abs(nx * dx + ny * dy)
        gap -= li * abs(nx * ci + ny * si)
        gap -= wi * abs(nx * (-si) + ny * ci)
        gap -= lj * abs(nx * cj + ny * sj)
        gap -= wj * abs(nx * (-sj) + ny * cj)
        sat = max(sat, gap)
    distance = math.inf
    for body in range(2):
        if body == 0:
            q, other, c, s, co, so, length, width, lo, wo = qi, qj, ci, si, cj, sj, li, wi, lj, wj
        else:
            q, other, c, s, co, so, length, width, lo, wo = qj, qi, cj, sj, ci, si, lj, wj, li, wi
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                x = (c * (sx * length) + (-s) * (sy * width)) + q[0]
                y = (s * (sx * length) + c * (sy * width)) + q[1]
                ddx, ddy = x - other[0], y - other[1]
                ex = max(abs(ddx * co + ddy * so) - lo, 0)
                ey = max(abs(-ddx * so + ddy * co) - wo, 0)
                distance = min(distance, math.sqrt(ex * ex + ey * ey))
    return distance if sat > 0 else sat


@njit(cache=False, nogil=True)
def distances(qi, qj, li, wi, lj, wj, oracle):
    values = np.empty(len(qi))
    for k in range(len(qi)):
        if (
            k > 0
            and qi[k, 0] == qi[k - 1, 0]
            and qi[k, 1] == qi[k - 1, 1]
            and qi[k, 2] == qi[k - 1, 2]
            and qj[k, 0] == qj[k - 1, 0]
            and qj[k, 1] == qj[k - 1, 1]
            and qj[k, 2] == qj[k - 1, 2]
        ):
            values[k] = values[k - 1]
            continue
        values[k] = (
            vertex_distance(qi[k], qj[k], li, wi, lj, wj)
            if oracle
            else relative_distance(qi[k], qj[k], li, wi, lj, wj)
        )
    return values


@njit(cache=False, nogil=True)
def fleet_pair_minima(poses, halves, oracle):
    """All pairs over (robot, interval, sample, pose), without pairwise copies."""
    count, intervals, samples = poses.shape[:3]
    result = np.empty((count * (count - 1) // 2, intervals))
    pair = 0
    for i in range(count):
        for j in range(i + 1, count):
            qi = poses[i].reshape((-1, 3))
            qj = poses[j].reshape((-1, 3))
            previous = math.inf
            for interval in range(intervals):
                minimum = math.inf
                for sample in range(samples):
                    k = interval * samples + sample
                    same = k > 0
                    for axis in range(3):
                        if (
                            k == 0
                            or qi[k, axis] != qi[k - 1, axis]
                            or qj[k, axis] != qj[k - 1, axis]
                        ):
                            same = False
                    if not same:
                        previous = (
                            vertex_distance(
                                qi[k], qj[k], halves[i, 0], halves[i, 1], halves[j, 0], halves[j, 1]
                            )
                            if oracle
                            else relative_distance(
                                qi[k], qj[k], halves[i, 0], halves[i, 1], halves[j, 0], halves[j, 1]
                            )
                        )
                    minimum = np.minimum(minimum, previous)
                result[pair, interval] = minimum
            pair += 1
    return result


@njit(cache=False, nogil=True)
def wall_distances(poses, normal, offset, length, width):
    result = np.empty(len(poses))
    for k in range(len(poses)):
        q = poses[k]
        c, s = math.cos(q[2]), math.sin(q[2])
        maximum = -math.inf
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                x = (c * (sx * length) + (-s) * (sy * width)) + q[0]
                y = (s * (sx * length) + c * (sy * width)) + q[1]
                maximum = max(maximum, x * normal[0] + y * normal[1])
        result[k] = offset - maximum
    return result


@njit(cache=False, nogil=True)
def map_distances(poses, normals, offsets, obstacles, halves, length, width, oracle):
    """Same full map minimum, evaluating constant-pose runs only once."""
    result = np.empty(len(poses))
    body_radius = math.hypot(length, width)
    obstacle_radii = np.empty(len(obstacles))
    for j in range(len(obstacles)):
        obstacle_radii[j] = math.hypot(halves[j, 0], halves[j, 1])
    nearest = -1
    for k in range(len(poses)):
        q = poses[k]
        if (
            k > 0
            and q[0] == poses[k - 1, 0]
            and q[1] == poses[k - 1, 1]
            and q[2] == poses[k - 1, 2]
        ):
            result[k] = result[k - 1]
            continue
        c, s = math.cos(q[2]), math.sin(q[2])
        clearance = math.inf
        for j in range(len(normals)):
            maximum = -math.inf
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    x = (c * (sx * length) + (-s) * (sy * width)) + q[0]
                    y = (s * (sx * length) + c * (sy * width)) + q[1]
                    maximum = max(maximum, x * normals[j, 0] + y * normals[j, 1])
            clearance = min(clearance, offsets[j] - maximum)
        # Test the previous interval's closest rack first. Every other rack is
        # still tested or excluded by the same conservative distance bound.
        previous = nearest
        nearest = -1
        if previous >= 0:
            distance = (
                vertex_distance(
                    q, obstacles[previous], length, width, halves[previous, 0], halves[previous, 1]
                )
                if oracle
                else relative_distance(
                    q, obstacles[previous], length, width, halves[previous, 0], halves[previous, 1]
                )
            )
            if distance < clearance:
                clearance, nearest = distance, previous
        for j in range(len(obstacles)):
            if j == previous:
                continue
            # A disjoint circumcircle lower bound can only discard a rack
            # that cannot attain the minimum. Keep a conservative roundoff
            # buffer, and always evaluate every rack after a penetration.
            dx, dy = q[0] - obstacles[j, 0], q[1] - obstacles[j, 1]
            bound = math.hypot(dx, dy) - body_radius - obstacle_radii[j]
            roundoff = 1e-12 * (
                1 + abs(dx) + abs(dy) + length + width + halves[j, 0] + halves[j, 1]
            )
            if clearance >= 0 and bound > clearance + roundoff:
                continue
            distance = (
                vertex_distance(q, obstacles[j], length, width, halves[j, 0], halves[j, 1])
                if oracle
                else relative_distance(q, obstacles[j], length, width, halves[j, 0], halves[j, 1])
            )
            if distance < clearance:
                clearance, nearest = distance, j
        result[k] = clearance
    return result


@njit(cache=False, nogil=True)
def fast_corner_wall_rows(
    q,
    nu,
    d,
    h_rect,
    walls,
    clearance,
    brk_p,
    margin,
    sample_reserve,
    sample,
    state_assertions_in_qp=False,
):
    """Four vertex rows, full-period certificate and two-end audit speed budget."""
    wcount = len(walls)
    max_rows = wcount * 10
    normals = np.zeros((max_rows, 2))
    offsets = np.zeros(max_rows)
    idx = 0
    c, s = math.cos(q[2]), math.sin(q[2])
    v, w = nu[0], nu[1]
    fv = -d[2] * math.tanh(d[4] * v / (d[2] if d[2] > 0 else 1.0))
    fw = -d[3] * math.tanh(d[5] * w / (d[3] if d[3] > 0 else 1.0))
    qdot0, qdot1 = v * c, v * s
    drift0 = fv * c - v * w * s
    drift1 = fv * s + v * w * c
    a_eff, eta, eps_h, k2 = brk_p[0], brk_p[1], brk_p[2], brk_p[3]
    slope0 = math.sqrt(eta * a_eff / (2.0 * eps_h))
    coef = math.sqrt(2.0 * eta * a_eff)
    min_h, min_psi, min_drift = 1e300, 1e300, 1e300
    R_rad = math.hypot(h_rect[0], h_rect[1])

    for j in range(wcount):
        nx, ny, w_off = walls[j, 0], walls[j, 1], walls[j, 2]
        wall_min_h = 1e300
        _, _, _, lower = wall_interval_bounds(q, nu, walls[j, :2], w_off, h_rect, clearance, sample)
        cycle_lower = np.min(lower)
        for sy in (-1.0, 1.0):
            y = sy * h_rect[1]
            for sx in (-1.0, 1.0):
                x = sx * h_rect[0]
                rvx = c * x - s * y
                rvy = s * x + c * y
                jrvx = -rvy
                jrvy = rvx
                h = w_off - (nx * (q[0] + rvx) + ny * (q[1] + rvy)) - clearance
                g_theta = -(nx * jrvx + ny * jrvy)
                hdot = -nx * qdot0 - ny * qdot1 + g_theta * w
                linear_k1 = brk_p[4] if len(brk_p) > 4 else -1.0
                alpha = (
                    linear_k1 * h
                    if linear_k1 > 0.0
                    else slope0 * h
                    if h < 0.0
                    else coef * h / (math.sqrt(h + eps_h) + math.sqrt(eps_h))
                )
                psi1 = hdot + alpha
                prime = (
                    linear_k1
                    if linear_k1 > 0.0
                    else slope0
                    if h < 0.0
                    else math.sqrt(eta * a_eff / (2.0 * (h + eps_h)))
                )
                lf2 = (nx * rvx + ny * rvy) * w * w - nx * drift0 - ny * drift1 + g_theta * fw
                drift = lf2 + prime * hdot + k2 * psi1
                normals[idx, 0] = -(nx * c + ny * s) * d[0]
                normals[idx, 1] = g_theta * d[1]
                offsets[idx] = (
                    drift - margin - abs(nx * c + ny * s) * sample[7] - abs(g_theta) * sample[8]
                )
                idx += 1
                if h < min_h:
                    min_h = h
                if psi1 < min_psi:
                    min_psi = psi1
                if drift < min_drift:
                    min_drift = drift
                if h < wall_min_h:
                    wall_min_h = h
        dt, dt_sub, reserve = sample[0], sample[1], sample[2]
        A, B, V, W = sample[3], sample[4], sample[5], sample[6]
        activation = (V + R_rad * W) * dt + 0.5 * dt * dt * (
            math.hypot(A, V * W) + R_rad * math.hypot(B, W * W)
        )
        if sample_reserve and wall_min_h <= activation:
            v_max_rem = 2.0 * (reserve + cycle_lower) / dt_sub
            if state_assertions_in_qp:
                offsets[idx] = (cycle_lower + reserve) / (dt * dt)
                idx += 1
                offsets[idx] = (v_max_rem - abs(v) - R_rad * abs(w)) / dt
                idx += 1
            for sv in (1.0, -1.0):
                for sw in (1.0, -1.0):
                    rem_val = (
                        v_max_rem - (sample[7] + R_rad * sample[8]) * dt - (sv * v + R_rad * sw * w)
                    )
                    normals[idx, 0] = -sv * d[0]
                    normals[idx, 1] = -R_rad * sw * d[1]
                    offsets[idx] = -(sv * fv + R_rad * sw * fw) + rem_val / dt
                    idx += 1
    return normals[:idx], offsets[:idx], min_h, min_psi, min_drift


@njit(cache=False, nogil=True)
def fast_fixed_axis_vertex_candidates(q0, nu0, d0, h0, q1, nu1, d1, h1, clearance, brk_p):
    """16-vertex non-rotating world-axis separation candidates along x and y."""
    out = np.zeros((2, 10))
    c0, s0 = math.cos(q0[2]), math.sin(q0[2])
    c1, s1 = math.cos(q1[2]), math.sin(q1[2])
    v0, w0 = nu0[0], nu0[1]
    v1, w1 = nu1[0], nu1[1]
    fv0 = -d0[2] * math.tanh(d0[4] * v0 / (d0[2] if d0[2] > 0 else 1.0))
    fw0 = -d0[3] * math.tanh(d0[5] * w0 / (d0[3] if d0[3] > 0 else 1.0))
    fv1 = -d1[2] * math.tanh(d1[4] * v1 / (d1[2] if d1[2] > 0 else 1.0))
    fw1 = -d1[3] * math.tanh(d1[5] * w1 / (d1[3] if d1[3] > 0 else 1.0))
    qdot0 = np.array([v0 * c0, v0 * s0, w0])
    qdot1 = np.array([v1 * c1, v1 * s1, w1])
    drift0 = np.array([fv0 * c0 - v0 * w0 * s0, fv0 * s0 + v0 * w0 * c0, fw0])
    drift1 = np.array([fv1 * c1 - v1 * w1 * s1, fv1 * s1 + v1 * w1 * c1, fw1])
    a_eff, eta, eps_h, k2 = brk_p[0], brk_p[1], brk_p[2], brk_p[3]
    slope0 = math.sqrt(eta * a_eff / (2.0 * eps_h))
    coef = math.sqrt(2.0 * eta * a_eff)

    for axis in range(2):
        sign = 1.0 if q1[axis] >= q0[axis] else -1.0
        all_ok = True
        min_drift = 1e300
        best_row = np.zeros(10)
        for sx0 in (-1.0, 1.0):
            x0 = sx0 * h0[0]
            for sy0 in (-1.0, 1.0):
                y0 = sy0 * h0[1]
                rv0x = c0 * x0 - s0 * y0
                rv0y = s0 * x0 + c0 * y0
                r0_ax = rv0x if axis == 0 else rv0y
                jr0_ax = -rv0y if axis == 0 else rv0x
                for sx1 in (-1.0, 1.0):
                    x1 = sx1 * h1[0]
                    for sy1 in (-1.0, 1.0):
                        y1 = sy1 * h1[1]
                        rv1x = c1 * x1 - s1 * y1
                        rv1y = s1 * x1 + c1 * y1
                        r1_ax = rv1x if axis == 0 else rv1y
                        jr1_ax = -rv1y if axis == 0 else rv1x
                        h = sign * ((q1[axis] + r1_ax) - (q0[axis] + r0_ax)) - clearance
                        if h < 0.0:
                            all_ok = False
                            break
                        g0_theta = -sign * jr0_ax
                        g1_theta = sign * jr1_ax
                        hdot = (
                            -sign * qdot0[axis] + g0_theta * w0 + sign * qdot1[axis] + g1_theta * w1
                        )
                        alpha = (
                            slope0 * h
                            if h < 0.0
                            else coef * h / (math.sqrt(h + eps_h) + math.sqrt(eps_h))
                        )
                        psi1 = hdot + alpha
                        if psi1 < 0.0:
                            all_ok = False
                            break
                        prime = slope0 if h < 0.0 else math.sqrt(eta * a_eff / (2.0 * (h + eps_h)))
                        lf2 = (
                            sign * r0_ax * w0 * w0
                            - sign * r1_ax * w1 * w1
                            - sign * drift0[axis]
                            + g0_theta * drift0[2]
                            + sign * drift1[axis]
                            + g1_theta * drift1[2]
                        )
                        drift = lf2 + prime * hdot + k2 * psi1
                        if drift < min_drift:
                            min_drift = drift
                            c_ax0 = c0 if axis == 0 else s0
                            c_ax1 = c1 if axis == 0 else s1
                            best_row[0] = 1.0
                            best_row[1] = h
                            best_row[2] = hdot
                            best_row[3] = lf2
                            best_row[4] = psi1
                            best_row[5] = drift
                            best_row[6] = -sign * c_ax0 * d0[0]
                            best_row[7] = g0_theta * d0[1]
                            best_row[8] = sign * c_ax1 * d1[0]
                            best_row[9] = g1_theta * d1[1]
                    if not all_ok:
                        break
                if not all_ok:
                    break
            if not all_ok:
                break
        if all_ok:
            out[axis] = best_row
    return out
