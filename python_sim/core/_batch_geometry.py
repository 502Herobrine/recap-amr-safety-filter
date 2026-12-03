"""Array evaluation of the same analytic geometry/CBF equations.

The leading dimension enumerates independent prediction samples. All four
moving SAT axes and the full Hessian are retained. Scalar implementations in
smooth_sat_cbf remain the reference used by ordinary control and regression.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from python_sim import acceleration

from .smooth_sat_cbf import LinearBarrierParameters, parallel_curvature


def _radius(angle, shape, epsilon):
    c, s = np.cos(angle), np.sin(angle)
    fc, fs = np.hypot(c, epsilon), np.hypot(s, epsilon)
    first_c, first_s = c / fc, s / fs
    second_c, second_s = epsilon**2 / fc**3, epsilon**2 / fs**3
    length, width = shape.half_length, shape.half_width
    return (
        length * fc + width * fs,
        -length * first_c * s + width * first_s * c,
        length * (second_c * s**2 - first_c * c) + width * (second_s * c**2 - first_s * s),
    )


def pair_geometry(qi, qj, shape_i, shape_j, p, *, fixed_second=False):
    """For a static second body, restrict derivatives to the moving pose."""
    if acceleration.ENABLED:
        from ._jit_geometry import sat_batch

        halves = [
            np.broadcast_to(np.asarray(v, dtype=float), (len(qi),))
            for v in (
                shape_i.half_length,
                shape_i.half_width,
                shape_j.half_length,
                shape_j.half_width,
            )
        ]
        return sat_batch(
            qi, qj, *halves, p.epsilon_d, p.epsilon_s, p.kappa, p.pair_clearance, fixed_second
        )
    poses, shapes = (qi, qj), (shape_i, shape_j)
    d, count = qj[:, :2] - qi[:, :2], len(qi)
    dimension = 3 if fixed_second else 6
    gaps = np.empty((count, 4))
    gradients = np.empty((count, 4, dimension))
    hessians = np.empty((count, 4, dimension, dimension))
    for owner in range(2):
        angle_index = None if fixed_second and owner == 1 else 3 * owner + 2
        for axis, phase in enumerate((0.0, math.pi / 2)):
            phi = poses[owner][:, 2] + phase
            normal = np.column_stack((np.cos(phi), np.sin(phi)))
            prime = np.column_stack((-normal[:, 1], normal[:, 0]))
            z = np.sum(normal * d, axis=-1)
            dz, hz = np.zeros((count, dimension)), np.zeros((count, dimension, dimension))
            dz[:, :2] = -normal
            if not fixed_second:
                dz[:, 3:5] = normal
            if angle_index is not None:
                dz[:, angle_index] = np.sum(prime * d, axis=-1)
                hz[:, :2, angle_index] = hz[:, angle_index, :2] = -prime
                if not fixed_second:
                    hz[:, 3:5, angle_index] = hz[:, angle_index, 3:5] = prime
                hz[:, angle_index, angle_index] = -z
            az = np.hypot(z, p.epsilon_d)
            gap = az - p.epsilon_d - p.pair_clearance
            gradient = (z / az)[:, None] * dz
            hessian = (p.epsilon_d**2 / az**3)[:, None, None] * dz[:, :, None] * dz[:, None, :] + (
                z / az
            )[:, None, None] * hz
            for body in range(2):
                angle = poses[body][:, 2] - phi
                if body == owner:
                    # Its support angle is constant; both derivatives cancel.
                    gap -= shapes[body].half_length * np.hypot(np.cos(angle), p.epsilon_s) + shapes[
                        body
                    ].half_width * np.hypot(np.sin(angle), p.epsilon_s)
                    continue
                radius, rp, rpp = _radius(angle, shapes[body], p.epsilon_s)
                direction = np.zeros(dimension)
                if body == 0 or not fixed_second:
                    direction[3 * body + 2] += 1
                if angle_index is not None:
                    direction[angle_index] -= 1
                gap -= radius
                gradient -= rp[:, None] * direction
                hessian -= rpp[:, None, None] * np.outer(direction, direction)
            index = 2 * owner + axis
            gaps[:, index], gradients[:, index], hessians[:, index] = gap, gradient, hessian
    maximum = np.max(gaps, axis=-1)
    weights = np.exp(p.kappa * (gaps - maximum[:, None]))
    total = weights.sum(axis=-1)
    value = maximum + np.log(total / 4) / p.kappa
    weights /= total[:, None]
    gradient = (weights[:, None, :] @ gradients)[:, 0, :]
    hessian = np.einsum("bn,bnij->bij", weights, hessians) + p.kappa * (
        np.einsum("bn,bni,bnj->bij", weights, gradients, gradients)
        - gradient[:, :, None] * gradient[:, None, :]
    )
    return value, gradient, (hessian + hessian.swapaxes(-1, -2)) / 2


def obstacle_geometries(poses, shapes, obstacles, parameters, *, obstacles_by_robot=None):
    """Pack all robot/obstacle pairs into one four-axis derivative evaluation.

    Pose sequences may have different lengths, including a single constant
    pose. Dimensions vary by pair; static-body derivative columns are exactly
    zero in the HOCBF contraction and are not allocated. Moving-axis derivatives
    of both bodies' separating axes remain in the three-dimensional Hessian.
    """
    if obstacles_by_robot is None:
        obstacles_by_robot = [obstacles] * len(poses)
    if len(obstacles_by_robot) != len(poses):
        raise ValueError("One static obstacle selection is required per robot")
    if not any(obstacles_by_robot):
        return [[] for _ in poses]
    qi, qj, lengths_i, widths_i, lengths_j, widths_j, sizes = ([] for _ in range(7))
    owners = []
    for owner, (q, shape, selected) in enumerate(
        zip(poses, shapes, obstacles_by_robot, strict=True)
    ):
        for obstacle in selected:
            n = len(q)
            qi.append(q)
            qj.append(np.broadcast_to(obstacle.pose, (n, 3)))
            lengths_i.extend([shape.half_length] * n)
            widths_i.extend([shape.half_width] * n)
            lengths_j.extend([obstacle.shape.half_length] * n)
            widths_j.extend([obstacle.shape.half_width] * n)
            sizes.append(n)
            owners.append(owner)
    values = pair_geometry(
        np.concatenate(qi),
        np.concatenate(qj),
        SimpleNamespace(half_length=np.asarray(lengths_i), half_width=np.asarray(widths_i)),
        SimpleNamespace(half_length=np.asarray(lengths_j), half_width=np.asarray(widths_j)),
        parameters,
        fixed_second=True,
    )
    result, begin = [[] for _ in poses], 0
    for owner, size in zip(owners, sizes, strict=True):
        result[owner].append(tuple(v[begin : begin + size] for v in values))
        begin += size
    return result


def wall_geometry(q, wall, shape, p):
    radius, rp, rpp = _radius(
        q[:, 2] - math.atan2(wall.normal[1], wall.normal[0]), shape, p.epsilon_s
    )
    value = wall.offset - q[:, :2] @ wall.normal - radius - p.wall_clearance
    gradient, hessian = np.empty((len(q), 3)), np.zeros((len(q), 3, 3))
    gradient[:, :2], gradient[:, 2], hessian[:, 2, 2] = -wall.normal, -rp, -rpp
    return value, gradient, hessian


def kinematics(states, drive):
    c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
    v, w = states[:, 3], states[:, 4]
    damping = drive.damping_batch(states[:, 3:])
    fv, fw = damping.T
    qdot = np.column_stack((v * c, v * s, w))
    drift = np.column_stack((fv * c - v * w * s, fv * s + v * w * c, fw))
    gains = np.zeros((len(states), 3, 2))
    gains[:, 0, 0], gains[:, 1, 0] = drive.parameters.b_v * c, drive.parameters.b_v * s
    gains[:, 2, 1] = drive.parameters.b_omega
    return qdot, drift, gains, damping


def _braking_terms(h, p):
    if isinstance(p, LinearBarrierParameters):
        return p.k1 * h, np.full_like(h, p.k1, dtype=float)
    positive = np.maximum(h, 0)
    alpha = np.where(
        h < 0,
        p.slope_at_zero * h,
        math.sqrt(2 * p.eta * p.a_eff)
        * h
        / (np.sqrt(positive + p.epsilon_h) + math.sqrt(p.epsilon_h)),
    )
    prime = np.where(
        h < 0, p.slope_at_zero, np.sqrt(p.eta * p.a_eff / (2 * (positive + p.epsilon_h)))
    )
    return alpha, prime


def braking_hocbf(geometry, body_kinematics, p):
    h, gradient, hessian = geometry
    qdot = (
        body_kinematics[0][0]
        if len(body_kinematics) == 1
        else np.concatenate([item[0] for item in body_kinematics], axis=-1)
    )
    qddrift = (
        body_kinematics[0][1]
        if len(body_kinematics) == 1
        else np.concatenate([item[1] for item in body_kinematics], axis=-1)
    )
    hdot = (gradient[:, None, :] @ qdot[:, :, None])[:, 0, 0]
    lf2 = (qdot[:, None, :] @ hessian @ qdot[:, :, None])[:, 0, 0]
    lf2 += (gradient[:, None, :] @ qddrift[:, :, None])[:, 0, 0]
    gains = np.stack(
        [
            (gradient[:, None, 3 * k : 3 * k + 3] @ item[2])[:, 0, :]
            for k, item in enumerate(body_kinematics)
        ],
        axis=1,
    )
    alpha, prime = _braking_terms(h, p)
    psi1 = hdot + alpha
    return h, hdot, lf2, psi1, lf2 + prime * hdot + p.k2 * psi1, gains


def parallel_rows(states, drive, wall, geometry, shape, smoothing, braking, activation, kin):
    h, gradient, _ = geometry
    heading = np.column_stack((np.cos(states[:, 2]), np.sin(states[:, 2])))
    tangent = np.array([wall.normal[1], -wall.normal[0]])
    active = (abs(heading @ wall.normal) <= math.sin(activation.angle_activation)) & (
        h <= activation.clearance_activation
    )
    if not np.any(active):
        return active, np.zeros((len(states), 2, 2)), np.zeros((len(states), 2))
    orientation = np.where(heading @ tangent >= 0, 1.0, -1.0)
    v = orientation * states[:, 3]
    curvature = parallel_curvature(shape, smoothing.epsilon_s)
    alpha, prime = _braking_terms(h, braking)
    root = np.sqrt(v * v + 4 * curvature * braking.k2 * np.maximum(0, alpha))
    ratio = np.divide(v, root, out=np.zeros_like(v), where=root > 0)
    upper_h = np.divide(braking.k2 * prime, root, out=np.zeros_like(v), where=h > 0)
    lower, upper = (-v - root) / (2 * curvature), (-v + root) / (2 * curvature)
    upper_v, lower_v = (-1 + ratio) / (2 * curvature), (-1 - ratio) / (2 * curvature)
    fv, fw = kin[3].T
    hdot = (gradient[:, None, :] @ kin[0][:, :, None])[:, 0, 0]
    bv, bw = drive.parameters.gains
    normals, offsets = np.empty((len(states), 2, 2)), np.empty((len(states), 2))
    normals[:, 0, 0], normals[:, 0, 1] = upper_v * orientation * bv, -bw
    normals[:, 1, 0], normals[:, 1, 1] = -lower_v * orientation * bv, bw
    offsets[:, 0] = (
        upper_v * orientation * fv
        + upper_h * hdot
        - fw
        + activation.k_omega * (upper - states[:, 4])
    )
    offsets[:, 1] = (
        fw
        - lower_v * orientation * fv
        + upper_h * hdot
        + activation.k_omega * (states[:, 4] - lower)
    )
    return active, normals, offsets
