"""Smooth SAT jets contracted with the actual prediction velocity.

Only the Hessian quadratic form is needed by the braking HOCBF. Evaluate it
directly, including the moving axes and log-sum-exp covariance, without an
array of four full Hessians. ``_batch_geometry`` retains the independent full
Hessian implementation. Ordinary scalar constraints are unchanged.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from python_sim import acceleration

from ._batch_geometry import _braking_terms, _radius


def pair_geometry(qi, qj, shape_i, shape_j, p, qdot, *, fixed_second=False, sample_indices=None):
    """Return h, grad(h), and qdot.T H(h) qdot at every velocity sample.

    A single pose can broadcast over different velocities. For packed obstacle
    pairs, ``sample_indices`` maps each velocity to its exact pose sample;
    this preserves constant-pose compression without assuming zero velocity.
    """
    if acceleration.ENABLED:
        from ._jit_geometry import directional_batch

        count = len(qi)
        halves = [
            np.broadcast_to(np.asarray(v, dtype=float), (count,))
            for v in (
                shape_i.half_length,
                shape_i.half_width,
                shape_j.half_length,
                shape_j.half_width,
            )
        ]
        indices = sample_indices
        if indices is None:
            indices = np.zeros(len(qdot), dtype=np.int64) if count == 1 else np.arange(count)
        return directional_batch(
            qi,
            qj,
            *halves,
            p.epsilon_d,
            p.epsilon_s,
            p.kappa,
            p.pair_clearance,
            qdot,
            fixed_second,
            indices,
        )
    d = qj[:, :2] - qi[:, :2]
    count, dimension = len(d), qdot.shape[-1]
    delta_velocity = -qdot[:, :2] if fixed_second else qdot[:, 3:5] - qdot[:, :2]

    def at_samples(value):
        return value if sample_indices is None else value[sample_indices]

    # Axes [i-longitudinal, i-lateral, j-longitudinal, j-lateral].
    owner_angles = np.empty((count, 4))
    owner_angles[:, :2], owner_angles[:, 2:] = qi[:, 2, None], qj[:, 2, None]
    phi = owner_angles + np.array([0.0, math.pi / 2, 0.0, math.pi / 2])
    normal = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    prime = np.stack((-normal[:, :, 1], normal[:, :, 0]), axis=-1)
    z = np.sum(normal * d[:, None], axis=-1)
    dz = np.zeros((count, 4, dimension))
    dz[:, :, :2] = -normal
    z_angle = np.sum(prime * d[:, None], axis=-1)
    dz[:, :2, 2] = z_angle[:, :2]
    if not fixed_second:
        dz[:, :, 3:5] = normal
        dz[:, 2:, 5] = z_angle[:, 2:]
    az = np.hypot(z, p.epsilon_d)
    gaps = az - p.epsilon_d - p.pair_clearance
    gradients = (z / az)[:, :, None] * dz
    omega = np.zeros((len(qdot), 4))
    omega[:, :2] = qdot[:, 2, None]
    if not fixed_second:
        omega[:, 2:] = qdot[:, 5, None]
    z_rate = (at_samples(dz) @ qdot[:, :, None])[:, :, 0]
    # D^2(n.d)[qdot,qdot] includes both translation/rotation cross terms.
    z_second = 2 * omega * np.sum(
        at_samples(prime) * delta_velocity[:, None], axis=-1
    ) - omega**2 * at_samples(z)
    second = at_samples(p.epsilon_d**2 / az**3) * z_rate**2 + at_samples(z / az) * z_second

    lengths, widths = np.empty((count, 4)), np.empty((count, 4))
    lengths[:, :2], lengths[:, 2:] = (
        np.asarray(shape_i.half_length)[..., None],
        np.asarray(shape_j.half_length)[..., None],
    )
    widths[:, :2], widths[:, 2:] = (
        np.asarray(shape_i.half_width)[..., None],
        np.asarray(shape_j.half_width)[..., None],
    )
    # The owner's support angle has zero derivatives, including the small
    # rounding in (theta + pi/2) - theta. The other body keeps relative motion.
    own_angle = owner_angles - phi
    own_radius = lengths * np.hypot(np.cos(own_angle), p.epsilon_s) + widths * np.hypot(
        np.sin(own_angle), p.epsilon_s
    )
    other_axes = [2, 3, 0, 1]
    radius, rp, rpp = _radius(
        owner_angles[:, other_axes] - phi,
        SimpleNamespace(half_length=lengths[:, other_axes], half_width=widths[:, other_axes]),
        p.epsilon_s,
    )
    # Preserve the reference's subtraction order: first body i, then body j.
    gaps[:, :2] -= own_radius[:, :2]
    gaps[:, 2:] -= radius[:, 2:]
    gaps[:, :2] -= radius[:, :2]
    gaps[:, 2:] -= own_radius[:, 2:]
    direction = np.zeros((4, dimension))
    direction[:2, 2], direction[2:, 2] = -1, 1
    if not fixed_second:
        direction[:2, 5], direction[2:, 5] = 1, -1
    gradients -= rp[:, :, None] * direction
    relative_omega = -qdot[:, 2] if fixed_second else qdot[:, 5] - qdot[:, 2]
    second -= at_samples(rpp) * relative_omega[:, None] ** 2
    maximum = np.max(gaps, axis=-1)
    weights = np.exp(p.kappa * (gaps - maximum[:, None]))
    total = weights.sum(axis=-1)
    value = maximum + np.log(total / 4) / p.kappa
    weights /= total[:, None]
    gradient = (weights[:, None, :] @ gradients)[:, 0, :]
    rates = (at_samples(gradients) @ qdot[:, :, None])[:, :, 0]
    mean_rate = (at_samples(gradient)[:, None, :] @ qdot[:, :, None])[:, 0, 0]
    curvature = np.sum(at_samples(weights) * second, axis=-1) + p.kappa * (
        np.sum(at_samples(weights) * rates**2, axis=-1) - mean_rate**2
    )
    return (
        np.broadcast_to(at_samples(value), (len(qdot),)),
        np.broadcast_to(at_samples(gradient), qdot.shape),
        curvature,
    )


def obstacle_geometries(poses, shapes, obstacles, parameters, velocities):
    """Pack finite obstacles, preserving compressed geometry and every velocity."""
    if not obstacles:
        return [[] for _ in poses]
    qi, qj, lengths_i, widths_i, lengths_j, widths_j = ([] for _ in range(6))
    indices, qdot, sizes, begin = [], [], [], 0
    compressed = any(len(q) != len(v) for q, v in zip(poses, velocities, strict=True))
    for q, shape, velocity in zip(poses, shapes, velocities, strict=True):
        for obstacle in obstacles:
            n = len(q)
            qi.append(q)
            qj.append(np.broadcast_to(obstacle.pose, (n, 3)))
            lengths_i.extend([shape.half_length] * n)
            widths_i.extend([shape.half_width] * n)
            lengths_j.extend([obstacle.shape.half_length] * n)
            widths_j.extend([obstacle.shape.half_width] * n)
            if compressed:
                indices.append(np.full(len(velocity), begin) if n == 1 else begin + np.arange(n))
            begin += n
            qdot.append(velocity)
            sizes.append(len(velocity))
    values = pair_geometry(
        np.concatenate(qi),
        np.concatenate(qj),
        SimpleNamespace(half_length=np.asarray(lengths_i), half_width=np.asarray(widths_i)),
        SimpleNamespace(half_length=np.asarray(lengths_j), half_width=np.asarray(widths_j)),
        parameters,
        np.concatenate(qdot),
        fixed_second=True,
        sample_indices=np.concatenate(indices) if compressed else None,
    )
    result, begin = [[] for _ in poses], 0
    for index, size in enumerate(sizes):
        result[index // len(obstacles)].append(tuple(v[begin : begin + size] for v in values))
        begin += size
    return result


def fleet_pair_geometries(poses, shapes, parameters, velocities):
    """Evaluate all fleet pairs together, retaining their independent axes.

    The two-robot case needs no packing. Larger fleets share one array kernel;
    a pair whose two poses are constant still retains every velocity sample.
    """
    pairs = [(i, j) for i in range(len(poses)) for j in range(i + 1, len(poses))]
    if not pairs:
        return {}
    if len(pairs) == 1:
        return {
            (0, 1): pair_geometry(*poses, *shapes, parameters, np.concatenate(velocities, axis=-1))
        }
    length = len(velocities[0])
    sizes = [max(len(poses[i]), len(poses[j])) for i, j in pairs]
    qi = np.concatenate(
        [np.broadcast_to(poses[i], (n, 3)) for (i, _), n in zip(pairs, sizes, strict=True)]
    )
    qj = np.concatenate(
        [np.broadcast_to(poses[j], (n, 3)) for (_, j), n in zip(pairs, sizes, strict=True)]
    )
    qdot = np.concatenate(
        [np.concatenate((velocities[i], velocities[j]), axis=-1) for i, j in pairs]
    )
    packed_shapes = [
        SimpleNamespace(
            half_length=np.repeat([shapes[pair[side]].half_length for pair in pairs], sizes),
            half_width=np.repeat([shapes[pair[side]].half_width for pair in pairs], sizes),
        )
        for side in (0, 1)
    ]
    indices = None
    if any(n != length for n in sizes):
        begin, mapping = 0, []
        for n in sizes:
            mapping.append(np.full(length, begin) if n == 1 else begin + np.arange(n))
            begin += n
        indices = np.concatenate(mapping)
    values = pair_geometry(qi, qj, *packed_shapes, parameters, qdot, sample_indices=indices)
    return {
        pair: tuple(value[k * length : (k + 1) * length] for value in values)
        for k, pair in enumerate(pairs)
    }


def wall_geometry(q, wall, shape, p, qdot):
    radius, rp, rpp = _radius(
        q[:, 2] - math.atan2(wall.normal[1], wall.normal[0]), shape, p.epsilon_s
    )
    value = wall.offset - q[:, :2] @ wall.normal - radius - p.wall_clearance
    gradient = np.empty((len(q), 3))
    gradient[:, :2], gradient[:, 2] = -wall.normal, -rp
    return (
        np.broadcast_to(value, (len(qdot),)),
        np.broadcast_to(gradient, qdot.shape),
        -rpp * qdot[:, 2] ** 2,
    )


def braking_hocbf(geometry, body_kinematics, p):
    h, gradient, curvature = geometry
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
    lf2 = curvature + (gradient[:, None, :] @ qddrift[:, :, None])[:, 0, 0]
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
