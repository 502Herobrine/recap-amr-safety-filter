"""Smooth polygon-distance CBF baseline (Poly-CBF) after [R3], on the second-order drive.

[R3] writes every convex body as halfspaces ``A z <= b`` with unit normals and
uses the atomic terms ``phi_kl = A_k^i v_l^j - b_k^i``: the signed distance of
vertex ``l`` of body ``j`` beyond face ``k`` of body ``i`` (``psi_kl`` swaps the
roles). The nonsmooth barrier ``h_a = max(max_k min_l phi_kl, max_k min_l psi_kl)``
is the separation along the best face normal: positive exactly when the two
convex polygons are disjoint, and never larger than their Euclidean distance.
Its smooth version

    h = (1/kappa) ln( sum_k 1/sum_l exp(-kappa phi_kl) + the same over psi ) - b/kappa

takes ``b = ln(number of faces)``, so ``h <= h_a`` and
``h >= h_a - (ln(number of vertices) + b)/kappa``.

The extension declared for Exp 4 keeps that barrier and handles relative degree
two with the same linear HOCBF as Disk-HOCBF (``psi1 = hdot + k1 h``, ``psi2 >=
0``, ``k2`` from the common braking block). ``kappa`` equals Full's; pair rows
use the raw pair priority (Exp 4 declares 0.5 and ``capability_projection``
False: the equal split of [R3]); walls
use the soft minimum of the robot-vertex distances; rack boxes are static
polygons in the pair barrier. The plant, nominal, input/stopping boxes and the
lexicographic solver are shared with Full; there are no parallel rows, robust
margins or successor guard. The independent oracle still checks real rectangles.
"""

from __future__ import annotations

import math

import numpy as np

from python_sim import acceleration
from python_sim.baselines.disk_hocbf import LinearHOCBFParameters, linear_hocbf
from python_sim.controller import ConstraintSnapshot, DistributedSafetyFilter
from python_sim.core.decoupled_responsibility import allocate_responsibility
from python_sim.core.smooth_sat_cbf import GeometryEvaluation
from python_sim.core.sqrt_stopping_automaton import net_input_box
from python_sim.core.types import AffineConstraint

_NORMALS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
_SIGNS = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
_J = np.array([[0.0, -1.0], [1.0, 0.0]])  # d/dtheta R(theta) = R(theta) @ _J
_SWAP = np.array([3, 4, 5, 0, 1, 2])


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def _halves(shape):
    return np.array([shape.half_length, shape.half_width])


def face_vertex_terms(qf, half_f, qv, half_v):
    """phi[b,k,l] for faces of body f and vertices of body v, batch b.

    Returns values (B,4,4) with exact first and second derivatives over the
    stacked pose ``[x_f, y_f, theta_f, x_v, y_v, theta_v]``.
    """
    qf, qv = np.atleast_2d(qf), np.atleast_2d(qv)
    half_f, half_v = np.atleast_2d(half_f), np.atleast_2d(half_v)
    rf, rv = _rotation(qf[:, 2]), _rotation(qv[:, 2])
    n = np.einsum("bij,kj->bki", rf, _NORMALS)
    dn = np.einsum("bij,jm,km->bki", rf, _J, _NORMALS)
    offsets = half_f[:, [0, 0, 1, 1]]
    corners = _SIGNS[None] * half_v[:, None, :]
    w = np.einsum("bij,blj->bli", rv, corners)
    dw = np.einsum("bij,jm,blm->bli", rv, _J, corners)
    delta = qv[:, None, :2] + w - qf[:, None, :2]
    value = np.einsum("bki,bli->bkl", n, delta) - offsets[:, :, None]
    count = len(qf)
    grad = np.zeros((count, 4, 4, 6))
    grad[..., 0:2] = -n[:, :, None, :]
    grad[..., 2] = np.einsum("bki,bli->bkl", dn, delta)
    grad[..., 3:5] = n[:, :, None, :]
    grad[..., 5] = np.einsum("bki,bli->bkl", n, dw)
    hess = np.zeros((count, 4, 4, 6, 6))
    hess[..., 0:2, 2] = hess[..., 2, 0:2] = -dn[:, :, None, :]
    hess[..., 2, 2] = -np.einsum("bki,bli->bkl", n, delta)
    hess[..., 2, 3:5] = hess[..., 3:5, 2] = dn[:, :, None, :]
    hess[..., 2, 5] = hess[..., 5, 2] = np.einsum("bki,bli->bkl", dn, dw)
    hess[..., 5, 5] = -np.einsum("bki,bli->bkl", n, w)
    return value, grad, hess


def _soft_extreme(values, grad, hess, scale):
    """(1/scale) ln sum exp(scale * x) over the last value axis, with derivatives.

    ``scale < 0`` gives the soft minimum (never above the minimum), ``scale > 0``
    the soft maximum (never below the maximum).
    """
    x = scale * values
    top = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - top)
    total = np.sum(e, axis=-1)
    weight = e / total[..., None]
    result = (top[..., 0] + np.log(total)) / scale
    g = np.einsum("...l,...lp->...p", weight, grad)
    h = np.einsum("...l,...lpq->...pq", weight, hess) + scale * (
        np.einsum("...l,...lp,...lq->...pq", weight, grad, grad) - g[..., :, None] * g[..., None, :]
    )
    return result, g, h


def polygon_barrier_batch(qi, half_i, qj, half_j, kappa):
    """Smooth [R3] face-normal separation of B rectangle pairs; (B,), (B,6), (B,6,6)."""
    if not math.isfinite(kappa) or kappa <= 0:
        raise ValueError("kappa must be finite and positive")
    if acceleration.ENABLED:
        from python_sim.core._jit_baselines import polygon_batch

        qi, qj = np.atleast_2d(qi), np.atleast_2d(qj)
        hi = np.broadcast_to(np.atleast_2d(half_i), (len(qi), 2))
        hj = np.broadcast_to(np.atleast_2d(half_j), (len(qi), 2))
        return polygon_batch(qi, hi, qj, hj, kappa)
    parts = []
    for qf, hf, qv, hv, swap in ((qi, half_i, qj, half_j, False), (qj, half_j, qi, half_i, True)):
        value, grad, hess = face_vertex_terms(qf, hf, qv, hv)
        if swap:  # derivatives back to the [q_i, q_j] order
            grad = grad[..., _SWAP]
            hess = hess[..., _SWAP, :][..., :, _SWAP]
        parts.append(_soft_extreme(value, grad, hess, -kappa))  # min over vertices
    faces = [np.concatenate([p[k] for p in parts], axis=1) for k in range(3)]
    value, grad, hess = _soft_extreme(*faces, kappa)  # max over all eight faces
    return value - math.log(faces[0].shape[1]) / kappa, grad, hess


def polygon_pair_geometry(qi, qj, shape_i, shape_j, kappa, clearance) -> GeometryEvaluation:
    """Pair barrier h - clearance over the stacked pose [q_i, q_j]."""
    value, grad, hess = polygon_barrier_batch(
        np.asarray(qi, float)[None],
        _halves(shape_i)[None],
        np.asarray(qj, float)[None],
        _halves(shape_j)[None],
        kappa,
    )
    return GeometryEvaluation(float(value[0] - clearance), grad[0], hess[0])


def polygon_obstacle_geometries(q, shape, obstacles, kappa, clearance):
    """Robot-versus-static-box barriers (robot pose block only), one per obstacle."""
    if not obstacles:
        return []
    count = len(obstacles)
    poses = np.array([o.pose for o in obstacles], dtype=float)
    halves = np.array([_halves(o.shape) for o in obstacles])
    value, grad, hess = polygon_barrier_batch(
        np.repeat(np.asarray(q, float)[None], count, 0),
        np.repeat(_halves(shape)[None], count, 0),
        poses,
        halves,
        kappa,
    )
    return [
        GeometryEvaluation(float(value[k] - clearance), grad[k, :3], hess[k, :3, :3])
        for k in range(count)
    ]


def polygon_wall_geometry(q, wall, shape, kappa, clearance) -> GeometryEvaluation:
    """Soft minimum over the robot vertices of offset - normal @ vertex, minus clearance."""
    q = np.asarray(q, dtype=float)
    rotation = _rotation(np.array([q[2]]))[0]
    corners = _SIGNS * _halves(shape)
    w = corners @ rotation.T
    dw = corners @ (rotation @ _J).T
    normal = np.asarray(wall.normal, dtype=float)
    distance = wall.offset - (q[:2] + w) @ normal
    grad = np.zeros((4, 3))
    grad[:, 0:2] = -normal
    grad[:, 2] = -dw @ normal
    hess = np.zeros((4, 3, 3))
    hess[:, 2, 2] = w @ normal
    value, g, h = _soft_extreme(distance, grad, hess, -kappa)
    return GeometryEvaluation(float(value - clearance), g, h)


class PolyCBF(DistributedSafetyFilter):
    """[R3] polygon barrier with a linear HOCBF and equal pair responsibility."""

    def __init__(self, *args, linear=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.constraint_parameters = LinearHOCBFParameters() if linear is None else linear
        if not isinstance(self.constraint_parameters, LinearHOCBFParameters):
            raise ValueError("linear must be LinearHOCBFParameters")
        if (
            np.any(self.robustness.gain_error)
            or self.robustness.drift_error
            or self.robustness.temporal_lipschitz
        ):
            raise ValueError("Polygon pair/wall uncertainty bounds need separate calibration")

    def constraints(self, states, modes, priorities=None) -> ConstraintSnapshot:
        count = len(self.drives)
        if not len(states) == len(modes) == count:
            raise ValueError("State and mode arrays must match the fleet")
        if acceleration.ENABLED and type(self) is PolyCBF:
            from python_sim._compiled_constraints import ordinary, supported

            if supported(self):
                return ordinary(self, states, modes, priorities, geometry_kind=2)
        kappa, clearance = self.geometry.kappa, self.geometry.wall_clearance
        boxes, rows, brake_inputs = [], [], []
        min_h, min_psi, min_drift = (np.full(count, np.inf) for _ in range(3))

        def evaluate(geometry, indices):
            return linear_hocbf(
                geometry,
                [states[i] for i in indices],
                [self.drives[i] for i in indices],
                k1=self.constraint_parameters.k1,
                k2=self.braking.k2,
            )

        for i, (state, mode, shape, drive) in enumerate(
            zip(states, modes, self.shapes, self.drives, strict=True)
        ):
            net_box = net_input_box(state, mode, drive, self.stopping)
            boxes.append(drive.actuator_box_for_net(state, net_box))
            brake_inputs.append(
                drive.raw_control(state.nu, net_box.clip(-state.nu / self.stopping.dt))
            )
            local = []
            static = [
                (polygon_wall_geometry(state.q, wall, shape, kappa, clearance), wall.label)
                for wall in self.walls
            ] + list(
                zip(
                    polygon_obstacle_geometries(state.q, shape, self.obstacles, kappa, clearance),
                    [o.label for o in self.obstacles],
                    strict=True,
                )
            )
            for geometry, label in static:
                value = evaluate(geometry, [i])
                local.append(AffineConstraint(value.gains[0], value.drift, label, "wall"))
                min_h[i] = min(min_h[i], value.h)
                min_psi[i] = min(min_psi[i], value.psi1)
                min_drift[i] = min(min_drift[i], value.drift)
            rows.append(local)
        pairs, allocations = {}, {}
        index = [(i, j) for i in range(count) for j in range(i + 1, count)]
        if index:
            first, second = np.array(index).T
            poses = np.array([s.q for s in states])
            halves = np.array([_halves(s) for s in self.shapes])
            values, grads, hesses = polygon_barrier_batch(
                poses[first], halves[first], poses[second], halves[second], kappa
            )
        for k, (i, j) in enumerate(index):
            geometry = GeometryEvaluation(
                float(values[k] - self.geometry.pair_clearance), grads[k], hesses[k]
            )
            pair = evaluate(geometry, [i, j])
            allocation = allocate_responsibility(
                *pair.gains,
                pair.drift,
                boxes[i],
                boxes[j],
                priority=0.5 if priorities is None else priorities.get((i, j), 0.5),
                fixed_k2=self.braking.k2,
                dt=self.stopping.dt,
                bounds_i=self.robustness,
                bounds_j=self.robustness,
                label=f"pair:{i}:{j}",
                project=self.capability_projection,
            )
            pairs[i, j], allocations[i, j] = pair, allocation
            rows[i].append(allocation.row_i)
            rows[j].append(allocation.row_j)
        return ConstraintSnapshot(
            boxes,
            rows,
            pairs,
            allocations,
            min_h,
            min_psi,
            min_drift,
            np.zeros(count, dtype=int),
            np.array(brake_inputs),
        )
