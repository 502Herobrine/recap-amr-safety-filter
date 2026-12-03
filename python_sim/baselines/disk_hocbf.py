"""Circumscribed disks with a linear, relative-degree-two HOCBF.

This external baseline shares the plant, nominal planner, input/stopping boxes,
responsibility projection and lexicographic solver with Full. Its pair barrier
is squared center distance minus squared required distance; wall barriers use
the circumscribed radius. Rectangle-specific parallel rows do not apply.
Finite static boxes (Exp 3 pockets, Exp 4 racks) use the squared distance
from the disk centre to the box minus the squared required distance; without
boxes the rows are exactly those of the Exp 1 benchmark. Only nominal (zero
uncertainty) bounds are covered. The inherited guard checks these rows, never
Full's SAT rows, and the independent physical oracle still checks real rectangles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python_sim import acceleration
from python_sim.controller import ConstraintSnapshot, DistributedSafetyFilter
from python_sim.core.decoupled_responsibility import allocate_responsibility
from python_sim.core.smooth_sat_cbf import GeometryEvaluation, HOCBFEvaluation
from python_sim.core.sqrt_stopping_automaton import net_input_box
from python_sim.core.types import AffineConstraint, finite_vector


@dataclass(frozen=True)
class LinearHOCBFParameters:
    k1: float = 2.0

    def __post_init__(self):
        if not math.isfinite(self.k1) or self.k1 <= 0:
            raise ValueError("Linear HOCBF k1 must be finite and positive")


def disk_pair_geometry(qi, qj, shape_i, shape_j, clearance) -> GeometryEvaluation:
    """h = ||p_j-p_i||² - (r_i+r_j+clearance)², finite even at coincidence."""
    qi, qj = finite_vector(qi, 3, "qi"), finite_vector(qj, 3, "qj")
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("Clearance must be finite and nonnegative")
    delta = qj[:2] - qi[:2]
    gradient, hessian = np.zeros(6), np.zeros((6, 6))
    gradient[:2], gradient[3:5] = -2 * delta, 2 * delta
    hessian[:2, :2] = hessian[3:5, 3:5] = 2 * np.eye(2)
    hessian[:2, 3:5] = hessian[3:5, :2] = -2 * np.eye(2)
    radius = shape_i.radius + shape_j.radius + clearance
    return GeometryEvaluation(float(delta @ delta - radius**2), gradient, hessian)


def disk_wall_geometry(q, wall, shape, clearance) -> GeometryEvaluation:
    q = finite_vector(q, 3, "q")
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("Clearance must be finite and nonnegative")
    return GeometryEvaluation(
        float(wall.offset - wall.normal @ q[:2] - shape.radius - clearance),
        np.array([-wall.normal[0], -wall.normal[1], 0.0]),
        np.zeros((3, 3)),
    )


def disk_box_geometry(q, obstacle, shape, clearance) -> GeometryEvaluation:
    """h = dist(p, box)² - (r+clearance)²; C¹, piecewise-constant Hessian in p.

    With ``d`` the centre in the box frame and ``e = d - clip(d, -half, half)``
    the outward excess, dist² = e·e, its gradient is 2Re and its Hessian
    2R diag(|d| > half)Rᵀ. Inside the box h = -(r+c)² with zero gradient.
    """
    q = finite_vector(q, 3, "q")
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("Clearance must be finite and nonnegative")
    x, y, theta = obstacle.pose
    c, s = math.cos(theta), math.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    half = np.array([obstacle.shape.half_length, obstacle.shape.half_width])
    local = rotation.T @ (q[:2] - np.array([x, y]))
    excess = local - np.clip(local, -half, half)
    outside = (np.abs(local) > half).astype(float)
    gradient, hessian = np.zeros(3), np.zeros((3, 3))
    gradient[:2] = 2 * rotation @ excess
    hessian[:2, :2] = 2 * rotation @ np.diag(outside) @ rotation.T
    radius = shape.radius + clearance
    return GeometryEvaluation(float(excess @ excess - radius**2), gradient, hessian)


def linear_hocbf(geometry, states, drives, *, k1, k2) -> HOCBFEvaluation:
    """psi1 = hdot+k1*h; psi2 = hddot+(k1+k2)*hdot+k1*k2*h."""
    if not all(math.isfinite(k) and k > 0 for k in (k1, k2)):
        raise ValueError("Linear HOCBF gains must be finite and positive")
    if len(states) != len(drives) or geometry.gradient.shape != (3 * len(states),):
        raise ValueError("Geometry and drive dimensions must agree")
    kin = [drive.kinematics(state) for drive, state in zip(drives, states, strict=True)]
    qdot, qddrift = (np.concatenate([item[k] for item in kin]) for k in (0, 1))
    hdot = float(geometry.gradient @ qdot)
    lf2 = float(qdot @ geometry.hessian @ qdot + geometry.gradient @ qddrift)
    gains = np.array([geometry.gradient[3 * i : 3 * i + 3] @ item[2] for i, item in enumerate(kin)])
    psi1 = hdot + k1 * geometry.value
    return HOCBFEvaluation(geometry.value, hdot, lf2, psi1, lf2 + k1 * hdot + k2 * psi1, gains)


class DiskHOCBF(DistributedSafetyFilter):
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
            raise ValueError("Disk pair/wall uncertainty bounds need separate calibration")

    def constraints(self, states, modes, priorities=None) -> ConstraintSnapshot:
        count = len(self.drives)
        if not len(states) == len(modes) == count:
            raise ValueError("State and mode arrays must match the fleet")
        if acceleration.ENABLED and type(self) is DiskHOCBF:
            from python_sim._compiled_constraints import ordinary, supported

            if supported(self):
                return ordinary(self, states, modes, priorities, geometry_kind=1)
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
            clearance = self.geometry.wall_clearance
            static = [
                (disk_wall_geometry(state.q, wall, shape, clearance), wall.label)
                for wall in self.walls
            ] + [
                (disk_box_geometry(state.q, box, shape, clearance), box.label)
                for box in self.obstacles
            ]
            for geometry, label in static:
                value = evaluate(geometry, [i])
                local.append(AffineConstraint(value.gains[0], value.drift, label, "wall"))
                min_h[i] = min(min_h[i], value.h)
                min_psi[i] = min(min_psi[i], value.psi1)
                min_drift[i] = min(min_drift[i], value.drift)
            rows.append(local)
        pairs, allocations = {}, {}
        for i in range(count):
            for j in range(i + 1, count):
                pair = evaluate(
                    disk_pair_geometry(
                        states[i].q,
                        states[j].q,
                        self.shapes[i],
                        self.shapes[j],
                        self.geometry.pair_clearance,
                    ),
                    [i, j],
                )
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
