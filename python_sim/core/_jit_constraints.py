"""All-sample constraint assembly: fixed-gain margins, full-sign allocation, exact rows.

The caller supplies already validated raw input boxes. All walls, obstacle
rectangles, moving SAT axes and finite parallel faces remain in the calculation.
"""

import math
from functools import lru_cache

import numpy as np
from numba import literally, njit

from ._jit_baselines import disk_box, polygon_pair, polygon_wall
from ._jit_fixed_geometry import fixed_directional, fixed_frames
from ._jit_geometry import directional_pair, radius
from ._jit_polytope import clip
from ._jit_responsibility import interval_endpoints


@njit(cache=False, nogil=True)
def braking(h, parameters):
    a, eta, epsilon, _, k1 = parameters
    if k1 > 0:
        return k1 * h, k1
    if h < 0:
        slope = math.sqrt(eta * a / (2 * epsilon))
        return slope * h, slope
    return (
        math.sqrt(2 * eta * a) * h / (math.sqrt(h + epsilon) + math.sqrt(epsilon)),
        math.sqrt(eta * a / (2 * (h + epsilon))),
    )


@njit(cache=False, nogil=True)
def wall_geometry(q, normal, offset, half, smoothing):
    angle = q[2] - math.atan2(normal[1], normal[0])
    support, prime, second = radius(angle, half[0], half[1], smoothing[1])
    h = offset - (normal[0] * q[0] + normal[1] * q[1]) - support - smoothing[4]
    return h, np.array([-normal[0], -normal[1], -prime]), -second


@njit(cache=False, nogil=True)
def hocbf(h, gradient, curvature, qdot, drift, gains, parameters):
    dimension = len(gradient)
    hdot, lf2 = 0.0, curvature
    for r in range(dimension):
        hdot += gradient[r] * qdot[r]
    contraction = 0.0
    for r in range(dimension):
        contraction += gradient[r] * drift[r]
    lf2 += contraction
    alpha, prime = braking(h, parameters)
    psi = hdot + alpha
    gain = np.zeros((dimension // 3, 2))
    for i in range(dimension // 3):
        for j in range(2):
            for r in range(3):
                gain[i, j] += gradient[3 * i + r] * gains[i, r, j]
    return np.array([h, hdot, lf2, psi, lf2 + prime * hdot + parameters[3] * psi]), gain


@njit(cache=False, nogil=True)
def parallel(state, h, gradient, normal, half, smoothing, braking_p, activation, kin, drive):
    rows, offsets = np.zeros((2, 2)), np.zeros(2)
    c, s = math.cos(state[2]), math.sin(state[2])
    active = abs(c * normal[0] + s * normal[1]) <= math.sin(activation[0]) and h <= activation[1]
    if not active:
        return False, rows, offsets
    length, width = half
    epsilon = smoothing[1]
    if length <= width or not 0 < epsilon < width / math.sqrt(length * length - width * width):
        raise ValueError("Lemma 1 requires l > w and epsilon_s < w / sqrt(l^2-w^2)")
    curvature = length / epsilon - width / math.sqrt(1 + epsilon**2)
    orientation = 1.0 if c * normal[1] - s * normal[0] >= 0 else -1.0
    v = orientation * state[3]
    alpha, prime = braking(h, braking_p)
    root = math.sqrt(v * v + 4 * curvature * braking_p[3] * max(0, alpha))
    ratio = v / root if root > 0 else 0.0
    upper_h = braking_p[3] * prime / root if h > 0 else 0.0
    lower, upper = (-v - root) / (2 * curvature), (-v + root) / (2 * curvature)
    upper_v, lower_v = (-1 + ratio) / (2 * curvature), (-1 - ratio) / (2 * curvature)
    hdot = gradient @ kin
    fv = -drive[2] * math.tanh(drive[4] * state[3] / (drive[2] if drive[2] > 0 else 1.0))
    fw = -drive[3] * math.tanh(drive[5] * state[4] / (drive[3] if drive[3] > 0 else 1.0))
    rows[0, 0], rows[0, 1] = upper_v * orientation * drive[0], -drive[1]
    rows[1, 0], rows[1, 1] = -lower_v * orientation * drive[0], drive[1]
    offsets[0] = (
        upper_v * orientation * fv + upper_h * hdot - fw + activation[2] * (upper - state[4])
    )
    offsets[1] = (
        fw - lower_v * orientation * fv + upper_h * hdot + activation[2] * (state[4] - lower)
    )
    return True, rows, offsets


@njit(cache=False, nogil=True)
def box_vertices(lower, upper):
    if lower[0] == upper[0] and lower[1] == upper[1]:
        return lower.reshape((1, 2)).copy()
    if lower[0] == upper[0] or lower[1] == upper[1]:
        return np.vstack((lower, upper))
    return np.array(
        [[lower[0], lower[1]], [upper[0], lower[1]], [upper[0], upper[1]], [lower[0], upper[1]]]
    )


@njit(cache=False, nogil=True)
def assemble(
    states,
    lower,
    upper,
    halves,
    drives,
    walls,
    obstacles,
    obstacle_halves,
    faces,
    smoothing,
    braking_p,
    activation,
    robustness,
    priorities,
    project,
    enforce,
    geometry_kind,
    kinds,
    kind_indices,
    cache,
):
    geometry_kind = literally(geometry_kind)
    (
        previous,
        previous_box,
        old_normals,
        old_offsets,
        old_active,
        old_minima,
        old_eval,
        old_gains,
    ) = cache
    length, count = states.shape[:2]
    wcount, ocount, fcount = len(walls), len(obstacles), len(faces)
    static_count = wcount + ocount
    parallel_end = static_count + 2 * (wcount + fcount)
    width = parallel_end + count - 1
    pair_count = count * (count - 1) // 2
    normals = np.zeros((length, count, width, 2))
    offsets = np.zeros((length, count, width))
    active = np.zeros((length, count, width), dtype=np.bool_)
    minima = np.full((length, count, 3), np.inf)
    evaluations = np.empty((length, pair_count, 5))
    pair_gains = np.empty((length, pair_count, 2, 2))
    allocations = np.empty((length, pair_count, 9))
    for k in range(length):
        qdot, drift, gains = np.zeros((count, 3)), np.zeros((count, 3)), np.zeros((count, 3, 2))
        margins = np.empty(count)
        polygons = [np.empty((0, 2)) for _ in range(count)]
        fallback = np.zeros(count, dtype=np.bool_)
        same_state = np.zeros(count, dtype=np.bool_)
        for i in range(count):
            state, drive = states[k, i], drives[i]
            same_state[i] = np.all(state == (states[k - 1, i] if k > 0 else previous[i]))
            c, s, v, omega = math.cos(state[2]), math.sin(state[2]), state[3], state[4]
            fv = -drive[2] * math.tanh(drive[4] * v / (drive[2] if drive[2] > 0 else 1.0))
            fw = -drive[3] * math.tanh(drive[5] * omega / (drive[3] if drive[3] > 0 else 1.0))
            qdot[i, 0], qdot[i, 1], qdot[i, 2] = v * c, v * s, omega
            drift[i, 0], drift[i, 1], drift[i, 2] = (
                fv * c - v * omega * s,
                fv * s + v * omega * c,
                fw,
            )
            gains[i, 0, 0], gains[i, 1, 0], gains[i, 2, 1] = drive[0] * c, drive[0] * s, drive[1]
            margins[i] = (
                max(abs(lower[k, i, 0]), abs(upper[k, i, 0])) * robustness[0]
                + max(abs(lower[k, i, 1]), abs(upper[k, i, 1])) * robustness[1]
            )
            wall_margin = margins[i] + robustness[2] + robustness[3]
            same = (
                same_state[i]
                and np.all(lower[k, i] == (lower[k - 1, i] if k > 0 else previous_box[i, :2]))
                and np.all(upper[k, i] == (upper[k - 1, i] if k > 0 else previous_box[i, 2:]))
            )
            if same:
                if k > 0:
                    normals[k, i, :parallel_end] = normals[k - 1, i, :parallel_end]
                    offsets[k, i, :parallel_end] = offsets[k - 1, i, :parallel_end]
                    active[k, i, :parallel_end] = active[k - 1, i, :parallel_end]
                    minima[k, i] = minima[k - 1, i]
                else:
                    normals[k, i, :parallel_end] = old_normals[i]
                    offsets[k, i, :parallel_end] = old_offsets[i]
                    active[k, i, :parallel_end] = old_active[i]
                    minima[k, i] = old_minima[i]
            frames = np.empty((0, 4, 6))
            if not same and geometry_kind == 0:
                frames = np.empty((len(kinds), 4, 6))
                for group in range(len(kinds)):
                    frames[group] = fixed_frames(
                        state[2],
                        kinds[group, 0],
                        halves[i, 0],
                        halves[i, 1],
                        kinds[group, 1],
                        kinds[group, 2],
                        smoothing[1],
                    )
            gradient = np.empty(3)
            for j in range(0 if same else wcount + ocount):
                if j < wcount:
                    if geometry_kind == 1:
                        h = (
                            walls[j, 2]
                            - (walls[j, 0] * state[0] + walls[j, 1] * state[1])
                            - math.hypot(halves[i, 0], halves[i, 1])
                            - smoothing[4]
                        )
                        gradient = np.array([-walls[j, 0], -walls[j, 1], 0.0])
                        curvature = 0.0
                    elif geometry_kind == 2:
                        h, gradient, hessian = polygon_wall(
                            state[:3],
                            walls[j, :2],
                            walls[j, 2],
                            halves[i],
                            smoothing[2],
                            smoothing[4],
                        )
                        curvature = qdot[i] @ hessian @ qdot[i]
                    else:
                        h, gradient, second = wall_geometry(
                            state[:3], walls[j, :2], walls[j, 2], halves[i], smoothing
                        )
                        curvature = second * omega**2
                else:
                    o = j - wcount
                    if geometry_kind == 1:
                        h, gradient, hessian = disk_box(
                            state[:3], obstacles[o], obstacle_halves[o], halves[i], smoothing[4]
                        )
                        curvature = qdot[i] @ hessian @ qdot[i]
                    elif geometry_kind == 2:
                        value, full_gradient, hessian = polygon_pair(
                            state[:3], obstacles[o], halves[i], obstacle_halves[o], smoothing[2]
                        )
                        h, gradient = value - smoothing[4], full_gradient[:3].copy()
                        curvature = qdot[i] @ hessian[:3, :3].copy() @ qdot[i]
                    else:
                        h, gx, gy, gt, curvature = fixed_directional(
                            obstacles[o, 0] - state[0],
                            obstacles[o, 1] - state[1],
                            frames[kind_indices[o]],
                            smoothing[0],
                            smoothing[2],
                            smoothing[4],
                            qdot[i, 0],
                            qdot[i, 1],
                            omega,
                        )
                        gradient[0], gradient[1], gradient[2] = gx, gy, gt
                hdot = (
                    gradient[0] * qdot[i, 0] + gradient[1] * qdot[i, 1] + gradient[2] * qdot[i, 2]
                )
                contraction = (
                    gradient[0] * drift[i, 0]
                    + gradient[1] * drift[i, 1]
                    + gradient[2] * drift[i, 2]
                )
                alpha, prime = braking(h, braking_p)
                psi = hdot + alpha
                constant = (curvature + contraction) + prime * hdot + braking_p[3] * psi
                normals[k, i, j, 0] = gradient[0] * gains[i, 0, 0] + gradient[1] * gains[i, 1, 0]
                normals[k, i, j, 1] = gradient[2] * gains[i, 2, 1]
                offsets[k, i, j], active[k, i, j] = constant - wall_margin, True
                minima[k, i, 0] = min(minima[k, i, 0], h)
                minima[k, i, 1] = min(minima[k, i, 1], psi)
                minima[k, i, 2] = min(minima[k, i, 2], constant)
                if enforce and j < wcount:
                    flag, rows, constants = parallel(
                        state,
                        h,
                        gradient,
                        walls[j, :2],
                        halves[i],
                        smoothing,
                        braking_p,
                        activation,
                        qdot[i],
                        drive,
                    )
                    p = static_count + 2 * j
                    normals[k, i, p : p + 2], offsets[k, i, p : p + 2], active[k, i, p : p + 2] = (
                        rows,
                        constants,
                        flag,
                    )
            if enforce and not same:
                for j in range(fcount):
                    face = faces[j]
                    along, across = int(face[3]), int(face[6])
                    mask = (
                        abs(state[along] - face[4]) <= face[5]
                        and face[8] * state[across] >= face[8] * face[7]
                    )
                    if not mask:
                        continue
                    h, gradient, _ = wall_geometry(
                        state[:3], face[:2], face[2], halves[i], smoothing
                    )
                    flag, rows, constants = parallel(
                        state,
                        h,
                        gradient,
                        face[:2],
                        halves[i],
                        smoothing,
                        braking_p,
                        activation,
                        qdot[i],
                        drive,
                    )
                    p = static_count + 2 * (wcount + j)
                    normals[k, i, p : p + 2], offsets[k, i, p : p + 2], active[k, i, p : p + 2] = (
                        rows,
                        constants,
                        flag,
                    )
            polygon = box_vertices(lower[k, i], upper[k, i])
            for j in range(static_count, parallel_end):
                if active[k, i, j]:
                    polygon = clip(polygon, normals[k, i, j], offsets[k, i, j])
                if len(polygon) == 0:
                    break
            fallback[i] = len(polygon) == 0
            polygons[i] = box_vertices(lower[k, i], upper[k, i]) if fallback[i] else polygon
        pair = 0
        for i in range(count):
            for j in range(i + 1, count):
                if same_state[i] and same_state[j]:
                    evaluation = evaluations[k - 1, pair] if k > 0 else old_eval[pair]
                    gain = pair_gains[k - 1, pair] if k > 0 else old_gains[pair]
                else:
                    qv = np.concatenate((qdot[i], qdot[j]))
                    dv = np.concatenate((drift[i], drift[j]))
                    gv = np.empty((2, 3, 2))
                    gv[0], gv[1] = gains[i], gains[j]
                    if geometry_kind == 1:
                        dx = states[k, j, 0] - states[k, i, 0]
                        dy = states[k, j, 1] - states[k, i, 1]
                        radius = (
                            math.hypot(halves[i, 0], halves[i, 1])
                            + math.hypot(halves[j, 0], halves[j, 1])
                            + smoothing[3]
                        )
                        h = dx * dx + dy * dy - radius**2
                        gradient = np.array([-2 * dx, -2 * dy, 0.0, 2 * dx, 2 * dy, 0.0])
                        curvature = 2 * ((qv[3] - qv[0]) ** 2 + (qv[4] - qv[1]) ** 2)
                    elif geometry_kind == 2:
                        value, gradient, hessian = polygon_pair(
                            states[k, i, :3], states[k, j, :3], halves[i], halves[j], smoothing[2]
                        )
                        h, curvature = value - smoothing[3], qv @ hessian @ qv
                    else:
                        h, gradient, curvature = directional_pair(
                            states[k, i, :3],
                            states[k, j, :3],
                            halves[i, 0],
                            halves[i, 1],
                            halves[j, 0],
                            halves[j, 1],
                            smoothing[0],
                            smoothing[1],
                            smoothing[2],
                            smoothing[3],
                            qv,
                            False,
                        )
                    evaluation, gain = hocbf(h, gradient, curvature, qv, dv, gv, braking_p)
                capacities = np.empty(2)
                pair_margins = np.empty(2)
                for side in range(2):
                    robot = i if side == 0 else j
                    support = -math.inf
                    for vertex in polygons[robot]:
                        support = max(
                            support, vertex[0] * gain[side, 0] + vertex[1] * gain[side, 1]
                        )
                    pair_margins[side] = margins[robot] + 0.5 * robustness[2] + 0.5 * robustness[3]
                    capacities[side] = support - pair_margins[side]
                ci, cj, psi = capacities[0], capacities[1], evaluation[4]
                lo, hi = interval_endpoints(ci, cj, psi)
                if fallback[i] or fallback[j]:
                    lo, hi = 1.0, -1.0
                gamma = (
                    min(max(priorities[pair], lo), hi) if project and lo <= hi else priorities[pair]
                )
                allocations[k, pair] = np.array(
                    [
                        gamma,
                        lo,
                        hi,
                        ci,
                        cj,
                        pair_margins[0],
                        pair_margins[1],
                        1.0 if fallback[i] else 0.0,
                        1.0 if fallback[j] else 0.0,
                    ]
                )
                evaluations[k, pair], pair_gains[k, pair] = evaluation, gain
                ri, rj = parallel_end + j - 1, parallel_end + i
                normals[k, i, ri], offsets[k, i, ri], active[k, i, ri] = (
                    gain[0],
                    gamma * psi - pair_margins[0],
                    True,
                )
                normals[k, j, rj], offsets[k, j, rj], active[k, j, rj] = (
                    gain[1],
                    (1 - gamma) * psi - pair_margins[1],
                    True,
                )
                pair += 1
    previous[:] = states[-1]
    previous_box[:, :2], previous_box[:, 2:] = lower[-1], upper[-1]
    old_normals[:], old_offsets[:], old_active[:] = (
        normals[-1, :, :parallel_end],
        offsets[-1, :, :parallel_end],
        active[-1, :, :parallel_end],
    )
    old_minima[:], old_eval[:], old_gains[:] = minima[-1], evaluations[-1], pair_gains[-1]
    return normals, offsets, active, minima, evaluations, pair_gains, allocations


@lru_cache(maxsize=3)
def kernel_for(geometry_kind):
    """Freeze the kind before entering the hot loop, with one dispatcher per kind.

    Calling a literal-specialized dispatcher directly from Python would repeat
    Numba's literal-argument discovery. Here the compiled caller knows the kind.
    """
    if geometry_kind not in (0, 1, 2):
        raise ValueError("Unknown compiled geometry kind")

    @njit(cache=False, nogil=True)
    def run(
        states,
        lower,
        upper,
        halves,
        drives,
        walls,
        obstacles,
        obstacle_halves,
        faces,
        smoothing,
        braking_p,
        activation,
        robustness,
        priorities,
        project,
        enforce,
        kinds,
        kind_indices,
        cache,
    ):
        return assemble(
            states,
            lower,
            upper,
            halves,
            drives,
            walls,
            obstacles,
            obstacle_halves,
            faces,
            smoothing,
            braking_p,
            activation,
            robustness,
            priorities,
            project,
            enforce,
            geometry_kind,
            kinds,
            kind_indices,
            cache,
        )

    return run
