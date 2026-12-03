"""Full-body smooth SAT, analytic derivatives and globally extended braking CBFs.

Geometry derivatives include the motion of *all four* candidate axes. The
parallel-wall constraints also differentiate both moving omega bounds with
respect to longitudinal speed and clearance (appendix sections 3--5).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from python_sim import acceleration
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State

from .types import AffineConstraint, finite_vector


@dataclass(frozen=True)
class Rectangle:
    half_length: float = 0.5
    half_width: float = 0.3

    def __post_init__(self):
        if (
            not np.isfinite(self.half_length + self.half_width)
            or min(self.half_length, self.half_width) <= 0
        ):
            raise ValueError("Rectangle dimensions must be finite and positive")

    @property
    def radius(self) -> float:
        return math.hypot(self.half_length, self.half_width)

    def corner(self, q, index: int) -> np.ndarray:
        """World position of corner 0..3: (-l,-w), (+l,-w), (-l,+w), (+l,+w)."""
        c, s = math.cos(q[2]), math.sin(q[2])
        lx = self.half_length * (1 if index & 1 else -1)
        ly = self.half_width * (1 if index & 2 else -1)
        return np.array([q[0] + c * lx - s * ly, q[1] + s * lx + c * ly])

    def corners(self, q) -> np.ndarray:
        return np.array([self.corner(q, i) for i in range(4)])


@dataclass(frozen=True)
class GeometryParameters:
    epsilon_d: float = 0.001
    epsilon_s: float = 0.001
    kappa: float = 100.0
    pair_clearance: float = 0.02
    wall_clearance: float = 0.02

    def __post_init__(self):
        if (
            not all(np.isfinite(v) for v in vars(self).values())
            or min(self.epsilon_d, self.epsilon_s, self.kappa) <= 0
            or min(self.pair_clearance, self.wall_clearance) < 0
        ):
            raise ValueError("Invalid smoothing or clearance parameters")


@dataclass(frozen=True)
class BrakingParameters:
    a_eff: float = 1.0
    eta: float = 0.9
    epsilon_h: float = 1e-4
    k2: float = 2.0

    def __post_init__(self):
        if (
            not all(np.isfinite(v) for v in vars(self).values())
            or min(self.a_eff, self.epsilon_h, self.k2) <= 0
            or not 0 < self.eta < 1
        ):
            raise ValueError("Require a_eff, epsilon_h, k2 > 0 and 0 < eta < 1")

    @property
    def slope_at_zero(self) -> float:
        return math.sqrt(self.eta * self.a_eff / (2 * self.epsilon_h))


@dataclass(frozen=True)
class LinearBarrierParameters(BrakingParameters):
    """Ablation-2: alpha(h) = k1*h replaces the C1 square-root braking map."""

    k1: float = 2.0

    def __post_init__(self):
        if not math.isfinite(self.k1) or self.k1 <= 0:
            raise ValueError("Linear barrier k1 must be finite and positive")
        super().__post_init__()


@dataclass(frozen=True)
class Wall:
    """Free halfspace normal @ position <= offset; normal is a unit vector."""

    normal: np.ndarray
    offset: float
    label: str = "wall"

    def __post_init__(self):
        object.__setattr__(self, "normal", finite_vector(self.normal, 2, "wall normal"))
        if not np.isfinite(self.offset) or abs(np.linalg.norm(self.normal) - 1) > 1e-10:
            raise ValueError("Wall requires a finite offset and a unit normal")


@dataclass(frozen=True)
class GeometryEvaluation:
    value: float
    gradient: np.ndarray
    hessian: np.ndarray


@dataclass(frozen=True)
class HOCBFEvaluation:
    h: float
    hdot: float
    lf2: float
    psi1: float
    drift: float
    gains: np.ndarray  # one [a, alpha] row per body

    def residual(self, controls) -> float:
        return float(np.sum(self.gains * np.asarray(controls)) + self.drift)


@dataclass(frozen=True)
class WallSamplingParameters:
    dt: float = 0.02
    substeps: int = 10
    reserve: float = 0.0005
    state_assertions_in_qp: bool = False

    def __post_init__(self):
        if (
            not math.isfinite(self.dt + self.reserve)
            or self.dt <= 0
            or self.reserve < 0
            or type(self.substeps) is not int
            or self.substeps <= 0
            or type(self.state_assertions_in_qp) is not bool
        ):
            raise ValueError("Invalid wall sampling budget")

    @property
    def dt_sub(self):
        return self.dt / self.substeps


def wall_sample_array(state, drive, shape, parameters, net_box=None):
    limits, error = drive.parameters.net_limits, drive.parameters.residual_bounds
    lower, upper = (-limits, limits) if net_box is None else (net_box.lower, net_box.upper)
    A, B = np.maximum(abs(lower), abs(upper)) + error
    speed = np.maximum(
        abs(state.nu),
        np.maximum(abs(state.nu + lower * parameters.dt), abs(state.nu + upper * parameters.dt)),
    )
    V, W = speed + error * parameters.dt
    return np.array([parameters.dt, parameters.dt_sub, parameters.reserve, A, B, V, W, *error])


def wall_interval_bounds(
    state,
    drive,
    wall,
    shape=Rectangle(),
    geometry=GeometryParameters(),
    sampling=WallSamplingParameters(),
    net_box=None,
):
    """Return all vertex jets, curvature bounds and signed cycle lower bounds."""
    from ._jit_wall_sampling import wall_interval_bounds as kernel

    function = kernel if acceleration.ENABLED else getattr(kernel, "py_func", kernel)
    return function(
        state.q,
        state.nu,
        wall.normal,
        wall.offset,
        np.array([shape.half_length, shape.half_width]),
        geometry.wall_clearance,
        wall_sample_array(state, drive, shape, sampling, net_box),
    )


def fast_corner_wall_rows(q, normal, offset, half_length, half_width, clearance):
    """
    Returns 4 vertex constraints: b_w - n_w^T (p + R(theta) r_k) - delta_w >= 0
    where p = [q0, q1], R(theta) = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]
    r_k are the four corners.
    Returns (values, gradients, hessians_theta)
    """
    c, s = math.cos(q[2]), math.sin(q[2])
    # Corners: (-l,-w), (l,-w), (-l,w), (l,w)
    l_xs = np.array([-half_length, half_length, -half_length, half_length])
    l_ys = np.array([-half_width, -half_width, half_width, half_width])

    values = np.empty(4)
    gradients = np.empty((4, 3))
    hessians_theta = np.empty(4)

    for k in range(4):
        lx, ly = l_xs[k], l_ys[k]
        rx = c * lx - s * ly
        ry = s * lx + c * ly

        values[k] = offset - (normal[0] * (q[0] + rx) + normal[1] * (q[1] + ry)) - clearance

        drx_dtheta = -s * lx - c * ly
        dry_dtheta = c * lx - s * ly

        grad_theta = -normal[0] * drx_dtheta - normal[1] * dry_dtheta

        gradients[k, 0] = -normal[0]
        gradients[k, 1] = -normal[1]
        gradients[k, 2] = grad_theta

        hessians_theta[k] = normal[0] * rx + normal[1] * ry

    return values, gradients, hessians_theta


def fixed_axis_smooth_evaluation(
    states: list[State],
    shapes: list[Rectangle],
    parameters: GeometryParameters = GeometryParameters(),
    drives: list[DifferentialDrive] | None = None,
    braking: BrakingParameters = BrakingParameters(),
    axis: int = 1,
    *,
    kinematics=None,
) -> HOCBFEvaluation:
    """Signed fixed world-axis (0=x, 1=y) smooth support separation certificate."""
    if len(states) != 2 or len(shapes) != 2 or axis not in (0, 1):
        raise ValueError("Require two states, two shapes and axis in {0, 1}")
    if drives is None:
        drives = [DifferentialDrive(), DifferentialDrive()]
    sign = 1.0 if states[1].q[axis] >= states[0].q[axis] else -1.0
    phase = 0.0 if axis == 0 else math.pi / 2
    value = sign * (states[1].q[axis] - states[0].q[axis]) - parameters.pair_clearance
    gradient, hessian = np.zeros(6), np.zeros((6, 6))
    gradient[axis], gradient[3 + axis] = -sign, sign
    for idx, (s, shape) in enumerate(zip(states, shapes, strict=True)):
        r, rp, rpp = _radius_derivatives(s.theta - phase, shape, parameters.epsilon_s)
        value -= r
        gradient[3 * idx + 2] = -rp
        hessian[3 * idx + 2, 3 * idx + 2] = -rpp
    return braking_hocbf(
        GeometryEvaluation(float(value), gradient, hessian),
        states,
        drives,
        braking,
        kinematics=kinematics,
    )


def legacy_pair_candidates(
    states: list[State],
    shapes: list[Rectangle],
    drives: list[DifferentialDrive],
    geometry: GeometryParameters = GeometryParameters(),
    braking: BrakingParameters = BrakingParameters(),
    *,
    include_sat: bool = True,
    kinematics=None,
    whole_body_only: bool = False,
) -> list[HOCBFEvaluation]:
    """Historical diagnostic candidates; representative rows are not group certificates.

    Retained for the older coordination/probe tests. The revised controller
    exclusively uses certified_pair_branches with complete vertex row groups.
    """
    from ._jit_geometry import fast_fixed_axis_vertex_candidates

    if kinematics is None:
        kinematics = [drive.kinematics(state) for drive, state in zip(drives, states, strict=True)]
    candidates = []
    if include_sat:
        sat_geo = pair_geometry(states[0].q, states[1].q, shapes[0], shapes[1], geometry)
        candidates.append(braking_hocbf(sat_geo, states, drives, braking, kinematics=kinematics))
    py = fixed_axis_smooth_evaluation(
        states, shapes, geometry, drives, braking, axis=1, kinematics=kinematics
    )
    if py.h >= 0.0 and py.psi1 >= 0.0:
        candidates.append(py)
    if whole_body_only:
        # Each smooth support bounds every corner. A single minimum-drift
        # vertex pair is not a certificate for the other fifteen pairs.
        px = fixed_axis_smooth_evaluation(
            states, shapes, geometry, drives, braking, axis=0, kinematics=kinematics
        )
        if px.h >= 0.0 and px.psi1 >= 0.0:
            candidates.append(px)
        return candidates
    p0, p1 = drives[0].parameters, drives[1].parameters
    d0 = np.array(
        [
            p0.b_v,
            p0.b_omega,
            p0.damping_v_bound,
            p0.damping_omega_bound,
            p0.damping_v_slope,
            p0.damping_omega_slope,
        ]
    )
    d1 = np.array(
        [
            p1.b_v,
            p1.b_omega,
            p1.damping_v_bound,
            p1.damping_omega_bound,
            p1.damping_v_slope,
            p1.damping_omega_slope,
        ]
    )
    h0 = np.array([shapes[0].half_length, shapes[0].half_width])
    h1 = np.array([shapes[1].half_length, shapes[1].half_width])
    brk_p = np.array([braking.a_eff, braking.eta, braking.epsilon_h, braking.k2])
    v_cands = fast_fixed_axis_vertex_candidates(
        states[0].q,
        states[0].nu,
        d0,
        h0,
        states[1].q,
        states[1].nu,
        d1,
        h1,
        geometry.pair_clearance,
        brk_p,
    )
    for axis in range(2):
        if v_cands[axis, 0] > 0.5:
            row = v_cands[axis]
            candidates.append(
                HOCBFEvaluation(
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                    row[6:].reshape((2, 2)).copy(),
                )
            )
    return candidates


@dataclass(frozen=True)
class PairBranch:
    label: str
    rows: tuple[HOCBFEvaluation, ...]

    @property
    def representative(self):
        return min(self.rows, key=lambda row: row.h)


def frozen_pair_vertex_branch(
    states,
    shapes,
    drives,
    axis,
    geometry=GeometryParameters(),
    braking=BrakingParameters(),
    *,
    kinematics=None,
    label="frozen_axis",
):
    """All sixteen two-body braking rows for one fixed separating direction.

    This is a separate geometric function with a fixed observation-time axis;
    the original moving-axis Smooth SAT derivatives remain unchanged. State,
    complete-group and final common-domain admission belong to the caller.
    """
    if not all(len(values) == 2 for values in (states, shapes, drives)):
        raise ValueError("A frozen pair branch requires two states, shapes and drives")
    normal = finite_vector(axis, 2, "pair separating axis")
    length = float(np.linalg.norm(normal))
    if length <= 0:
        raise ValueError("A pair separating axis must be nonzero")
    normal = normal / length
    if normal @ (states[1].q[:2] - states[0].q[:2]) < 0:
        normal = -normal
    if kinematics is None:
        kinematics = [drive.kinematics(state) for drive, state in zip(drives, states, strict=True)]
    rows = []
    for first in range(4):
        for second in range(4):
            ri = shapes[0].corner(states[0].q, first) - states[0].q[:2]
            rj = shapes[1].corner(states[1].q, second) - states[1].q[:2]
            gradient = np.r_[
                -normal,
                normal @ np.array([ri[1], -ri[0]]),
                normal,
                normal @ np.array([-rj[1], rj[0]]),
            ]
            hessian = np.zeros((6, 6))
            hessian[2, 2], hessian[5, 5] = normal @ ri, -normal @ rj
            value = normal @ (states[1].q[:2] + rj - states[0].q[:2] - ri)
            rows.append(
                braking_hocbf(
                    GeometryEvaluation(float(value - geometry.pair_clearance), gradient, hessian),
                    states,
                    drives,
                    braking,
                    kinematics=kinematics,
                )
            )
    return PairBranch(label, tuple(rows))


def frozen_static_vertex_branch(
    state,
    shape,
    drive,
    obstacle,
    axis,
    geometry=GeometryParameters(),
    braking=BrakingParameters(),
    *,
    kinematics=None,
    label="frozen_axis",
):
    """Four moving-vertex braking rows against one frozen static support plane.

    The axis and the static rectangle's minimum projection are held fixed when
    differentiating. Every moving corner is retained. These are derivatives of
    this certificate, rather than a moving SAT row with axis terms removed.
    Geometric and input-domain admission remain the caller's responsibility.
    """
    normal = finite_vector(axis, 2, "static separating axis")
    length = float(np.linalg.norm(normal))
    if length <= 0:
        raise ValueError("A static separating axis must be nonzero")
    normal = normal / length
    if normal @ (np.asarray(obstacle.pose)[:2] - state.q[:2]) < 0:
        normal = -normal
    support = float(np.min(obstacle.shape.corners(obstacle.pose) @ normal))
    values, gradients, angular_hessians = fast_corner_wall_rows(
        state.q,
        normal,
        support,
        shape.half_length,
        shape.half_width,
        geometry.wall_clearance,
    )
    if kinematics is None:
        kinematics = drive.kinematics(state)
    rows = []
    for value, gradient, angular_hessian in zip(values, gradients, angular_hessians, strict=True):
        hessian = np.zeros((3, 3))
        hessian[2, 2] = angular_hessian
        rows.append(
            braking_hocbf(
                GeometryEvaluation(float(value), gradient, hessian),
                [state],
                [drive],
                braking,
                kinematics=[kinematics],
            )
        )
    return PairBranch(label, tuple(rows))


def active_wall_basis(states, shapes, walls, *, activation_distance=1.0):
    """Closest shared finite wall; stable semantic labels resolve geometric ties."""
    candidates = []
    corners = None
    for wall in {wall.label: wall for wall in walls}.values():
        if corners is None:
            corners = [shape.corners(state.q) for state, shape in zip(states, shapes, strict=True)]
        distance = min(wall.offset - float(np.max(vertices @ wall.normal)) for vertices in corners)
        if distance <= activation_distance:
            candidates.append((distance, wall.label, wall))
    if not candidates:
        return None
    # Quantization only resolves floating roundoff of equal transformed gaps;
    # the named walls, not coordinate components, define the tie order.
    wall = min(candidates, key=lambda item: (round(item[0], 10), item[1]))[2]
    n = wall.normal
    return np.array([[-n[1], n[0]], n])


def iter_certified_pair_branches(
    states,
    shapes,
    drives,
    geometry=GeometryParameters(),
    braking=BrakingParameters(),
    *,
    walls=(),
    kinematics=None,
    include_sat=True,
    include_nonrotating=True,
    activation_distance=1.0,
    sat_evaluation: HOCBFEvaluation | None = None,
    diagnostics=None,
    diagnostic_key=None,
) -> Iterator[PairBranch]:
    """Yield the existing SAT, tangent and normal groups in their original order.

    ``sat_evaluation`` may reuse a two-body braking evaluation computed for
    exactly these states, shapes, drives, geometry, braking and kinematics.
    It still passes the original ``h >= 0`` and ``psi1 >= 0`` admission test.
    Keep those inputs fixed while consuming the iterator.

    The wall basis and each complete sixteen-row group are constructed only
    when requested. A caller whose ranking prefers a fully feasible SAT group
    can stop after that group; geometric admission alone does not establish
    feasibility. No minimum vertex row is substituted for a complete group.
    """
    if diagnostics is not None and not include_nonrotating:
        diagnostics.skipped(diagnostic_key, "tangent_normal_braking_generator")
    if include_sat:
        if sat_evaluation is None:
            if kinematics is None:
                kinematics = [d.kinematics(s) for d, s in zip(drives, states, strict=True)]
            sat = braking_hocbf(
                pair_geometry(states[0].q, states[1].q, *shapes, geometry),
                states,
                drives,
                braking,
                kinematics=kinematics,
            )
        else:
            sat = sat_evaluation
        sat_admitted = sat.h >= 0 and sat.psi1 >= 0
        if diagnostics is not None:
            diagnostics.generated(diagnostic_key, "sat", (sat,), sat_admitted)
        if sat_admitted:
            yield PairBranch("sat", (sat,))
    if not include_nonrotating:
        return
    axes = active_wall_basis(states, shapes, walls, activation_distance=activation_distance)
    if axes is None:
        return
    from ._jit_vertex_rows import vertex_rows

    if kinematics is None:
        kinematics = [d.kinematics(s) for d, s in zip(drives, states, strict=True)]
    qdot, drift, gains = (np.array([item[k] for item in kinematics]) for k in range(3))
    b = np.array(
        [
            braking.a_eff,
            braking.eta,
            braking.epsilon_h,
            braking.k2,
            braking.k1 if isinstance(braking, LinearBarrierParameters) else -1.0,
        ]
    )
    for name, axis in zip(("tangent", "normal"), axes, strict=True):
        if acceleration.ENABLED:
            packed = vertex_rows(
                np.array([s.q for s in states]),
                np.array([[s.half_length, s.half_width] for s in shapes]),
                qdot,
                drift,
                gains,
                axis,
                geometry.pair_clearance,
                b,
            )
            rows = tuple(HOCBFEvaluation(*row[:5], row[5:].reshape(2, 2).copy()) for row in packed)
        else:
            sign = 1.0 if axis @ (states[1].q[:2] - states[0].q[:2]) >= 0 else -1.0
            n, rows = sign * axis, []
            for i in range(4):
                for j in range(4):
                    ri = shapes[0].corner(states[0].q, i) - states[0].q[:2]
                    rj = shapes[1].corner(states[1].q, j) - states[1].q[:2]
                    grad = np.r_[
                        -n, n @ np.array([ri[1], -ri[0]]), n, n @ np.array([-rj[1], rj[0]])
                    ]
                    hessian = np.zeros((6, 6))
                    hessian[2, 2], hessian[5, 5] = n @ ri, -n @ rj
                    value = n @ (states[1].q[:2] + rj - states[0].q[:2] - ri)
                    rows.append(
                        braking_hocbf(
                            GeometryEvaluation(
                                float(value - geometry.pair_clearance), grad, hessian
                            ),
                            states,
                            drives,
                            braking,
                            kinematics=kinematics,
                        )
                    )
            rows = tuple(rows)
        state_admitted = all(row.h >= 0 and row.psi1 >= 0 for row in rows)
        if diagnostics is not None:
            diagnostics.generated(diagnostic_key, name, rows, state_admitted)
        if state_admitted:
            yield PairBranch(name, rows)


def certified_pair_branches(
    states,
    shapes,
    drives,
    geometry=GeometryParameters(),
    braking=BrakingParameters(),
    *,
    walls=(),
    kinematics=None,
    include_sat=True,
    include_nonrotating=True,
    activation_distance=1.0,
    sat_evaluation: HOCBFEvaluation | None = None,
    diagnostics=None,
    diagnostic_key=None,
) -> list[PairBranch]:
    """Return all existing certified groups, retaining the eager list interface."""
    return list(
        iter_certified_pair_branches(
            states,
            shapes,
            drives,
            geometry,
            braking,
            walls=walls,
            kinematics=kinematics,
            include_sat=include_sat,
            include_nonrotating=include_nonrotating,
            activation_distance=activation_distance,
            sat_evaluation=sat_evaluation,
            diagnostics=diagnostics,
            diagnostic_key=diagnostic_key,
        )
    )


def corner_wall_constraints(
    state: State,
    drive: DifferentialDrive,
    wall: Wall,
    shape: Rectangle = Rectangle(),
    smoothing: GeometryParameters = GeometryParameters(),
    braking: BrakingParameters = BrakingParameters(),
    margin: float = 0.0,
    sampling: WallSamplingParameters = WallSamplingParameters(),
    net_box=None,
    *,
    four_vertex_braking: bool = True,
    evaluation_collector=None,
) -> tuple[list[AffineConstraint], float, float, float]:
    if type(four_vertex_braking) is not bool:
        raise ValueError("four_vertex_braking must be a boolean")
    values, gradients, hessians_theta = fast_corner_wall_rows(
        state.q,
        wall.normal,
        wall.offset,
        shape.half_length,
        shape.half_width,
        smoothing.wall_clearance,
    )
    rows = []
    min_h = math.inf
    min_psi = math.inf
    min_drift = math.inf

    for k in range(4):
        hessian = np.zeros((3, 3))
        hessian[2, 2] = hessians_theta[k]
        geo = GeometryEvaluation(float(values[k]), gradients[k], hessian)
        evaluation = braking_hocbf(geo, [state], [drive], braking)
        if evaluation_collector is not None and four_vertex_braking:
            evaluation_collector.append(evaluation)
        rows.append(
            AffineConstraint(
                evaluation.gains[0],
                evaluation.drift
                - margin
                - float(
                    abs(evaluation.gains[0] / drive.parameters.gains)
                    @ drive.parameters.residual_bounds
                ),
                f"{wall.label}:corner:{k}",
                "wall",
            )
        )
        if evaluation.h < min_h:
            min_h = evaluation.h
        min_psi = min(min_psi, evaluation.psi1)
        min_drift = min(min_drift, evaluation.drift)

    sample = wall_sample_array(state, drive, shape, sampling, net_box)
    _, _, _, lower = wall_interval_bounds(state, drive, wall, shape, smoothing, sampling, net_box)
    cycle_lower = float(np.min(lower))
    # Every inactive wall is too far to consume the Taylor motion budget.
    activation = (sample[5] + shape.radius * sample[6]) * sampling.dt + 0.5 * (
        math.hypot(sample[3], sample[5] * sample[6])
        + shape.radius * math.hypot(sample[4], sample[6] ** 2)
    ) * sampling.dt**2
    if min_h <= activation:
        R = shape.radius
        fv, fw = drive.damping(state.nu)
        bv, bw = drive.parameters.gains
        rhs = 2 * (sampling.reserve + cycle_lower) / sampling.dt_sub
        if sampling.state_assertions_in_qp:
            rows.extend(
                [
                    AffineConstraint(
                        [0, 0],
                        (cycle_lower + sampling.reserve) / sampling.dt**2,
                        f"{wall.label}:cycle",
                        "wall",
                    ),
                    AffineConstraint(
                        [0, 0],
                        (rhs - abs(state.v) - R * abs(state.omega)) / sampling.dt,
                        f"{wall.label}:start",
                        "wall",
                    ),
                ]
            )
        error_speed = float(np.array([1.0, R]) @ drive.parameters.residual_bounds)
        for idx, (sv, sw) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            val = rhs - error_speed * sampling.dt - sv * state.v - sw * R * state.omega
            gains = np.array([-sv * bv, -sw * R * bw])
            drift = -sv * fv - sw * R * fw + val / sampling.dt
            rows.append(
                AffineConstraint(
                    gains,
                    drift,
                    f"{wall.label}:rem:{idx}",
                    "wall",
                )
            )

    if not four_vertex_braking:
        # The remainder activation and rows above retain the exact original
        # corner budget. Only the four HOCBF rows change to the smooth support
        # scalar, including its own derivatives and execution-error margin.
        evaluation = braking_hocbf(
            wall_geometry(state.q, wall, shape, smoothing), [state], [drive], braking
        )
        rows[:4] = [
            AffineConstraint(
                evaluation.gains[0],
                evaluation.drift
                - margin
                - float(
                    abs(evaluation.gains[0] / drive.parameters.gains)
                    @ drive.parameters.residual_bounds
                ),
                f"{wall.label}:smooth_support",
                "wall",
            )
        ]
        min_h, min_psi, min_drift = evaluation.h, evaluation.psi1, evaluation.drift
        if evaluation_collector is not None:
            evaluation_collector.append(evaluation)
    return rows, min_h, min_psi, min_drift


def _radius_derivatives(angle: float, shape: Rectangle, epsilon: float):
    """Smooth support radius and first/second derivatives with respect to angle."""
    c, s = math.cos(angle), math.sin(angle)
    fc, fs = math.hypot(c, epsilon), math.hypot(s, epsilon)
    first_c, first_s = c / fc, s / fs
    second_c, second_s = epsilon**2 / fc**3, epsilon**2 / fs**3
    length, width = shape.half_length, shape.half_width
    value = length * fc + width * fs
    first = -length * first_c * s + width * first_s * c
    second = length * (second_c * s**2 - first_c * c) + width * (second_s * c**2 - first_s * s)
    return value, first, second


def pair_geometry(
    q_i,
    q_j,
    shape_i: Rectangle = Rectangle(),
    shape_j: Rectangle = Rectangle(),
    parameters: GeometryParameters = GeometryParameters(),
) -> GeometryEvaluation:
    """h_sep, gradient and Hessian in coordinates [x_i,y_i,theta_i,x_j,y_j,theta_j]."""
    qi, qj = finite_vector(q_i, 3, "q_i"), finite_vector(q_j, 3, "q_j")
    if acceleration.ENABLED:
        from ._jit_geometry import sat_pair

        return GeometryEvaluation(
            *sat_pair(
                qi,
                qj,
                shape_i.half_length,
                shape_i.half_width,
                shape_j.half_length,
                shape_j.half_width,
                parameters.epsilon_d,
                parameters.epsilon_s,
                parameters.kappa,
                parameters.pair_clearance,
                False,
            )
        )
    poses, shapes = (qi, qj), (shape_i, shape_j)
    d = qj[:2] - qi[:2]
    gaps, gradients, hessians = [], [], []
    for owner in range(2):
        angle_index = 3 * owner + 2
        for phase in (0.0, math.pi / 2):
            phi = poses[owner][2] + phase
            normal = np.array([math.cos(phi), math.sin(phi)])
            normal_prime = np.array([-normal[1], normal[0]])
            z = float(normal @ d)
            dz = np.zeros(6)
            dz[:2], dz[3:5] = -normal, normal
            dz[angle_index] = normal_prime @ d
            hz = np.zeros((6, 6))
            hz[:2, angle_index] = hz[angle_index, :2] = -normal_prime
            hz[3:5, angle_index] = hz[angle_index, 3:5] = normal_prime
            hz[angle_index, angle_index] = -z
            az = math.hypot(z, parameters.epsilon_d)
            gap = az - parameters.epsilon_d - parameters.pair_clearance
            gradient = (z / az) * dz
            hessian = (parameters.epsilon_d**2 / az**3) * np.outer(dz, dz) + (z / az) * hz
            for body in range(2):
                radius, rp, rpp = _radius_derivatives(
                    poses[body][2] - phi, shapes[body], parameters.epsilon_s
                )
                direction = np.zeros(6)
                direction[3 * body + 2] += 1
                direction[angle_index] -= 1
                gap -= radius
                gradient -= rp * direction
                hessian -= rpp * np.outer(direction, direction)
            gaps.append(gap)
            gradients.append(gradient)
            hessians.append(hessian)
    gaps, gradients, hessians = np.array(gaps), np.array(gradients), np.array(hessians)
    maximum = float(np.max(gaps))
    weights = np.exp(parameters.kappa * (gaps - maximum))
    value = maximum + math.log(float(weights.sum()) / 4) / parameters.kappa
    weights /= weights.sum()
    gradient = weights @ gradients
    hessian = np.einsum("n,nij->ij", weights, hessians) + parameters.kappa * (
        np.einsum("n,ni,nj->ij", weights, gradients, gradients) - np.outer(gradient, gradient)
    )
    return GeometryEvaluation(value, gradient, (hessian + hessian.T) / 2)


def wall_geometry(
    q,
    wall: Wall,
    shape: Rectangle = Rectangle(),
    parameters: GeometryParameters = GeometryParameters(),
) -> GeometryEvaluation:
    q = finite_vector(q, 3, "q")
    angle = q[2] - math.atan2(wall.normal[1], wall.normal[0])
    radius, rp, rpp = _radius_derivatives(angle, shape, parameters.epsilon_s)
    value = wall.offset - wall.normal @ q[:2] - radius - parameters.wall_clearance
    gradient = np.r_[-wall.normal, -rp]
    hessian = np.zeros((3, 3))
    hessian[2, 2] = -rpp
    return GeometryEvaluation(float(value), gradient, hessian)


def approximation_error_bound(
    shape_i: Rectangle, shape_j: Rectangle, parameters: GeometryParameters = GeometryParameters()
) -> float:
    return (
        parameters.epsilon_d
        + parameters.epsilon_s
        * (shape_i.half_length + shape_i.half_width + shape_j.half_length + shape_j.half_width)
        + math.log(4) / parameters.kappa
    )


def alpha_brk(h: float, parameters: BrakingParameters = BrakingParameters()) -> float:
    if not math.isfinite(h):
        raise ValueError("Observed h must be finite")
    if isinstance(parameters, LinearBarrierParameters):
        return parameters.k1 * h
    if h < 0:
        return parameters.slope_at_zero * h
    # Rationalization avoids cancellation of the two roots at tiny positive h.
    coefficient = 2 * parameters.eta * parameters.a_eff
    return (
        math.sqrt(coefficient)
        * h
        / (math.sqrt(h + parameters.epsilon_h) + math.sqrt(parameters.epsilon_h))
    )


def alpha_brk_prime(h: float, parameters: BrakingParameters = BrakingParameters()) -> float:
    if not math.isfinite(h):
        raise ValueError("Observed h must be finite")
    if isinstance(parameters, LinearBarrierParameters):
        return parameters.k1
    if h < 0:
        return parameters.slope_at_zero
    return math.sqrt(parameters.eta * parameters.a_eff / (2 * (h + parameters.epsilon_h)))


def braking_hocbf(
    geometry: GeometryEvaluation,
    states: list[State],
    drives: list[DifferentialDrive],
    parameters: BrakingParameters = BrakingParameters(),
    *,
    kinematics=None,
) -> HOCBFEvaluation:
    if len(states) != len(drives) or geometry.gradient.shape != (3 * len(states),):
        raise ValueError("Geometry, states and drive models must have matching dimensions")
    if kinematics is None:
        kinematics = [drive.kinematics(state) for drive, state in zip(drives, states, strict=True)]
    qdot = np.concatenate([item[0] for item in kinematics])
    qddrift = np.concatenate([item[1] for item in kinematics])
    hdot = float(geometry.gradient @ qdot)
    lf2 = float(qdot @ geometry.hessian @ qdot + geometry.gradient @ qddrift)
    gains = np.array(
        [geometry.gradient[3 * k : 3 * k + 3] @ item[2] for k, item in enumerate(kinematics)]
    )
    psi1 = hdot + alpha_brk(geometry.value, parameters)
    drift = lf2 + alpha_brk_prime(geometry.value, parameters) * hdot + parameters.k2 * psi1
    return HOCBFEvaluation(geometry.value, hdot, lf2, psi1, drift, gains)


def parallel_curvature(shape: Rectangle, epsilon_s: float) -> float:
    length, width = shape.half_length, shape.half_width
    if length <= width or not 0 < epsilon_s < width / math.sqrt(length * length - width * width):
        raise ValueError("Lemma 1 requires l > w and epsilon_s < w / sqrt(l^2-w^2)")
    return length / epsilon_s - width / math.sqrt(1 + epsilon_s**2)


def critical_angle(shape: Rectangle, epsilon_s: float) -> float:
    parallel_curvature(shape, epsilon_s)
    length, width = shape.half_length, shape.half_width
    return math.atan(
        math.sqrt(
            (length * length + (length * length - width * width) * epsilon_s**2)
            / (width * width - (length * length - width * width) * epsilon_s**2)
        )
    )


@dataclass(frozen=True)
class ParallelBounds:
    lower: float
    upper: float
    upper_v: float
    upper_h: float
    lower_v: float
    lower_h: float


def parallel_omega_bounds(
    v: float, h: float, kappa_theta: float, parameters: BrakingParameters = BrakingParameters()
) -> ParallelBounds:
    if not math.isfinite(v) or not math.isfinite(kappa_theta) or kappa_theta <= 0:
        raise ValueError("v must be finite and kappa_theta must be positive")
    alpha_plus = max(0, alpha_brk(h, parameters))
    root = math.sqrt(v * v + 4 * kappa_theta * parameters.k2 * alpha_plus)
    ratio = v / root if root > 0 else 0.0
    derivative_h = parameters.k2 * alpha_brk_prime(h, parameters) / root if h > 0 else 0.0
    # At (v=0,h<=0), these are the finite evaluation conventions of the frozen
    # regression, not a claim that the max/sqrt boundary is differentiable.
    return ParallelBounds(
        (-v - root) / (2 * kappa_theta),
        (-v + root) / (2 * kappa_theta),
        (-1 + ratio) / (2 * kappa_theta),
        derivative_h,
        (-1 - ratio) / (2 * kappa_theta),
        -derivative_h,
    )


@dataclass(frozen=True)
class ParallelParameters:
    angle_activation: float = math.radians(6)
    clearance_activation: float = 0.15
    k_omega: float = 2.0

    def __post_init__(self):
        if (
            not all(np.isfinite(v) for v in vars(self).values())
            or not 0 < self.angle_activation < math.pi / 2
            or self.clearance_activation < 0
            or self.k_omega <= 0
        ):
            raise ValueError("Invalid parallel activation parameters")


def parallel_wall_constraints(
    state: State,
    drive: DifferentialDrive,
    wall: Wall,
    geometry: GeometryEvaluation,
    shape: Rectangle = Rectangle(),
    smoothing: GeometryParameters = GeometryParameters(),
    braking: BrakingParameters = BrakingParameters(),
    activation: ParallelParameters = ParallelParameters(),
    force_active: bool = False,
) -> list[AffineConstraint]:
    heading = np.array([math.cos(state.theta), math.sin(state.theta)])
    tangent = np.array([wall.normal[1], -wall.normal[0]])
    near_parallel = abs(wall.normal @ heading) <= math.sin(activation.angle_activation)
    if not force_active and not (
        near_parallel and geometry.value <= activation.clearance_activation
    ):
        return []
    orientation = 1.0 if tangent @ heading >= 0 else -1.0
    bounds = parallel_omega_bounds(
        orientation * state.v,
        geometry.value,
        parallel_curvature(shape, smoothing.epsilon_s),
        braking,
    )
    fv, fw = drive.damping(state.nu)
    hdot = float(geometry.gradient @ drive.kinematics(state)[0])
    bv, bw = drive.parameters.gains
    upper = AffineConstraint(
        [bounds.upper_v * orientation * bv, -bw],
        bounds.upper_v * orientation * fv
        + bounds.upper_h * hdot
        - fw
        + activation.k_omega * (bounds.upper - state.omega),
        wall.label + ":parallel+",
        "parallel",
    )
    lower = AffineConstraint(
        [-bounds.lower_v * orientation * bv, bw],
        fw
        - bounds.lower_v * orientation * fv
        - bounds.lower_h * hdot
        + activation.k_omega * (state.omega - bounds.lower),
        wall.label + ":parallel-",
        "parallel",
    )
    return [upper, lower]
