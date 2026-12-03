"""Exact local first/second derivatives for the existing multiple-shooting DMPC.

The IPOPT problem, ranges, horizon, tolerances and warm start are unchanged.
Local seven-variable jets avoid expanding the same quadrature/SAT derivatives
into hundreds of thousands of scalar CasADi instructions for every solve.
"""

import math

import numpy as np
from numba import njit

from python_sim.core._jit_fixed_geometry import fixed_frames, fixed_jet
from python_sim.core._jit_geometry import radius


@njit(cache=False, nogil=True)
def integration_jet(state, control, tau, nodes, weights):
    """State, Jacobian and the two nonlinear component Hessians wrt [x(5),u(2)]."""
    value = state.copy()
    jac = np.zeros((5, 7))
    hess = np.zeros((2, 7, 7))
    for r in range(5):
        jac[r, r] = 1.0
    dx = dy = 0.0
    for k in range(len(nodes)):
        t = 0.5 * tau * (nodes[k] + 1)
        heading = state[2] + state[4] * t + 0.5 * control[1] * t * t
        speed = state[3] + control[0] * t
        c, s = math.cos(heading), math.sin(heading)
        dx += weights[k] * speed * c
        dy += weights[k] * speed * s
        phase = (0.0, 0.0, 1.0, 0.0, t, 0.0, 0.5 * t * t)
        rate = (0.0, 0.0, 0.0, 1.0, 0.0, t, 0.0)
        factor = 0.5 * tau * weights[k]
        for r in range(2, 7):
            jac[0, r] += factor * (rate[r] * c - speed * s * phase[r])
            jac[1, r] += factor * (rate[r] * s + speed * c * phase[r])
            for q in range(r, 7):
                cross = rate[r] * phase[q] + phase[r] * rate[q]
                phases = phase[r] * phase[q]
                hx = factor * (-speed * c * phases - s * cross)
                hy = factor * (-speed * s * phases + c * cross)
                hess[0, r, q] += hx
                hess[1, r, q] += hy
                if r != q:
                    hess[0, q, r] += hx
                    hess[1, q, r] += hy
    value[0] += 0.5 * tau * dx
    value[1] += 0.5 * tau * dy
    value[2] += state[4] * tau + 0.5 * control[1] * tau * tau
    value[3] += control[0] * tau
    value[4] += control[1] * tau
    jac[2, 4], jac[2, 6] = tau, 0.5 * tau * tau
    jac[3, 5], jac[4, 6] = tau, tau
    return value, jac, hess


@njit(cache=False, nogil=True)
def constraint_jets(
    x,
    p,
    steps,
    step,
    half,
    geometry,
    neighbors,
    obstacles,
    walls,
    nodes,
    weights,
    cost_weights,
    jac_lookup,
    hess_lookup,
    jac_count,
    hess_count,
):
    """Sparse Jacobian plus local constraint Hessians, reused at exactly equal iterates."""
    controls_start = 5 * (steps + 1)
    state = x[:controls_start].reshape((steps + 1, 5))
    controls = x[controls_start:].reshape((steps, 2))
    count = 5 * steps + 2 * steps * (neighbors + obstacles + walls)
    g = np.zeros(count)
    jacobian = np.zeros(jac_count)
    local_hessians = np.zeros((count, 28))
    objective = np.zeros(hess_count)
    for k in range(steps):
        ids = np.array(
            [
                5 * k,
                5 * k + 1,
                5 * k + 2,
                5 * k + 3,
                5 * k + 4,
                controls_start + 2 * k,
                controls_start + 2 * k + 1,
            ]
        )
        end, full_jac, full_hess = integration_jet(state[k], controls[k], step, nodes, weights)
        middle, mid_jac, mid_hess = integration_jet(state[k], controls[k], step / 2, nodes, weights)
        for r in range(5):
            row = 5 * k + r
            g[row] = state[k + 1, r] - end[r]
            for q in range(7):
                index = jac_lookup[row, ids[q]]
                if index >= 0:
                    jacobian[index] = -full_jac[r, q]
            jacobian[jac_lookup[row, 5 * (k + 1) + r]] = 1.0
            if r < 2:
                entry = 0
                for a in range(7):
                    for b in range(a, 7):
                        local_hessians[row, entry] = -full_hess[r, a, b]
                        entry += 1
        # Hessian of the unchanged position/heading/speed/input objective.
        pos_weight = cost_weights[0] + (cost_weights[3] if k == steps - 1 else 0.0)
        for axis in range(2):
            j = 5 * (k + 1) + axis
            objective[hess_lookup[j, j]] += 2 * pos_weight
        j = 5 * (k + 1) + 2
        objective[hess_lookup[j, j]] += cost_weights[1] * math.cos(state[k + 1, 2] - p[4 * k + 2])
        j = 5 * (k + 1) + 3
        objective[hess_lookup[j, j]] += 2 * cost_weights[2]
        for axis in range(2):
            j = controls_start + 2 * k + axis
            objective[hess_lookup[j, j]] += 2 * cost_weights[4 + axis]
        for time_index in range(2):
            pose = middle[:3] if time_index == 0 else state[k + 1, :3]
            t = 2 * k + time_index
            for group in range(neighbors + obstacles + walls):
                row = 5 * steps + 2 * steps * group + t
                if group < neighbors + obstacles:
                    if group < neighbors:
                        start = 4 * steps + group * 6 * steps + 3 * t
                        other = p[start : start + 3]
                        lj, wj, clearance = half[0], half[1], geometry[3]
                    else:
                        start = 4 * steps + neighbors * 6 * steps + 5 * (group - neighbors)
                        other = p[start : start + 3]
                        lj, wj, clearance = p[start + 3], p[start + 4], geometry[4]
                    frames = fixed_frames(pose[2], other[2], half[0], half[1], lj, wj, geometry[1])
                    value, gx, gy, gt, xx, xy, xt, yy, yt, tt = fixed_jet(
                        other[0] - pose[0],
                        other[1] - pose[1],
                        frames,
                        geometry[0],
                        geometry[2],
                        clearance,
                    )
                else:
                    start = (
                        4 * steps
                        + neighbors * 6 * steps
                        + 5 * obstacles
                        + 3 * (group - neighbors - obstacles)
                    )
                    nx, ny, offset = p[start], p[start + 1], p[start + 2]
                    support, prime, second = radius(
                        pose[2] - math.atan2(ny, nx), half[0], half[1], geometry[1]
                    )
                    value = offset - nx * pose[0] - ny * pose[1] - support - geometry[4]
                    gx, gy, gt = -nx, -ny, -prime
                    xx = xy = xt = yy = yt = 0.0
                    tt = -second
                g[row] = value
                grad = (gx, gy, gt)
                if time_index == 0:
                    for a in range(7):
                        index = jac_lookup[row, ids[a]]
                        if index >= 0:
                            jacobian[index] = (
                                gx * mid_jac[0, a] + gy * mid_jac[1, a] + gt * mid_jac[2, a]
                            )
                    entry = 0
                    for a in range(7):
                        ax, ay, at = mid_jac[0, a], mid_jac[1, a], mid_jac[2, a]
                        for b in range(a, 7):
                            bx, by, bt = mid_jac[0, b], mid_jac[1, b], mid_jac[2, b]
                            h = (
                                ax * (xx * bx + xy * by + xt * bt)
                                + ay * (xy * bx + yy * by + yt * bt)
                                + at * (xt * bx + yt * by + tt * bt)
                            )
                            local_hessians[row, entry] = (
                                h + gx * mid_hess[0, a, b] + gy * mid_hess[1, a, b]
                            )
                            entry += 1
                else:
                    for a in range(3):
                        index = jac_lookup[row, 5 * (k + 1) + a]
                        if index >= 0:
                            jacobian[index] = grad[a]
                    local_hessians[row, :6] = np.array([xx, xy, xt, yy, yt, tt])
    return g, jacobian, local_hessians, objective


@njit(cache=False, nogil=True)
def lagrangian_hessian(local_hessians, objective, indices, objective_weight, multipliers):
    hessian = objective * objective_weight
    for row in range(len(multipliers)):
        for k in range(28):
            index = indices[row, k]
            if index >= 0:
                hessian[index] += multipliers[row] * local_hessians[row, k]
    return hessian
