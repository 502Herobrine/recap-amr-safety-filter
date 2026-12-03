"""Affine, input-dependent separation certificates for one compensated hold.

A separating axis is frozen only for the certified hold.  The original moving
SAT derivatives and braking rows are unchanged.  Every moving vertex is kept;
a static rectangle can be reduced exactly to its constant support on the axis.

The clearance argument is the protected physical clearance, including geometry
inflation but excluding any separately declared refundable numerical reserve.
This module neither changes that clearance nor infers a reserve from it.

AMR_SAMPLED_NUMBA selects the numeric row backend directly. Both backends
consume the supplied damping and input gains; state, shape and input-box
validation belongs to their constructors and the certificate entry points.
The backend choice does not change the 16 joint rows (four for a static
support), the acceleration error, or the remainder rate divided by three.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from python_sim import acceleration

from .types import InputBox, finite_vector

_NUMBA_SELECTION = os.environ.get("AMR_SAMPLED_NUMBA", "0")
if _NUMBA_SELECTION not in ("0", "1"):
    raise ValueError("AMR_SAMPLED_NUMBA must be 0 or 1")
SAMPLED_NUMBA_ENABLED = _NUMBA_SELECTION == "1" and acceleration.ENABLED


def environment():
    """Record the explicitly selected cycle kernel in experimental manifests."""
    return {
        "requested": _NUMBA_SELECTION,
        "enabled": SAMPLED_NUMBA_ENABLED,
        "kernel_backend": "numba" if SAMPLED_NUMBA_ENABLED else "python",
        "fastmath": False,
    }


def gap_acceleration_requirement(h0: float, hdot: float, dt: float) -> float:
    """Least acceleration of ``h0 + hdot*t + a*t**2/2`` safe on [0, dt].

    An initially negative gap, or a zero gap with negative initial derivative,
    has no finite acceleration certificate.  Infinity is a diagnostic return
    value; it is never placed in an affine control row.
    """
    if not all(math.isfinite(value) for value in (h0, hdot, dt)) or dt <= 0:
        raise ValueError("Gap, gap derivative and positive hold time must be finite")
    if h0 < 0 or (h0 == 0 and hdot < 0):
        return math.inf
    if h0 > 0 and hdot < 0 and -hdot * dt > 2 * h0:
        # The worst time is -2*h0/hdot, strictly inside the hold.
        return hdot * hdot / (2 * h0)
    return -2 * (h0 + hdot * dt) / dt**2


@dataclass(frozen=True)
class CycleGapDiagnostic:
    corners: tuple[int, int]
    h: float
    hdot: float
    reason: str


@dataclass(frozen=True)
class CycleSeparationRow:
    """Joint acceleration row, compatible with ``allocate_row_group``.

    ``lf2`` and ``gains`` are the frozen-axis vertex jets in raw-input
    coordinates at the observation epoch.  ``drift`` additionally subtracts
    the residual envelope, local third-order remainder and gap acceleration
    requirement.  It is a period-budget drift, not a braking-HOCBF drift.
    """

    h: float
    hdot: float
    lf2: float
    drift: float
    gains: np.ndarray
    required_acceleration: float
    acceleration_error: float
    remainder_rate: float
    dt: float
    corners: tuple[int, int]

    def __post_init__(self):
        values = (
            self.h,
            self.hdot,
            self.lf2,
            self.drift,
            self.required_acceleration,
            self.acceleration_error,
            self.remainder_rate,
            self.dt,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Cycle-row values must be finite")
        if self.dt <= 0 or min(self.acceleration_error, self.remainder_rate) < 0:
            raise ValueError("Invalid cycle-row period or remainder")
        gains = np.asarray(self.gains, dtype=float)
        if gains.shape != (2, 2):
            raise ValueError("Cycle-row gains must have shape (2, 2)")
        object.__setattr__(self, "gains", finite_vector(gains.ravel(), 4, "gains").reshape(2, 2))

    def residual(self, controls) -> float:
        controls = np.asarray(controls, dtype=float)
        if controls.shape != (2, 2) or not np.isfinite(controls).all():
            raise ValueError("Two finite raw-input controls are required")
        return float(np.sum(self.gains * controls) + self.drift)

    def effective_acceleration(self, controls) -> float:
        return self.residual(controls) + self.required_acceleration

    def quadratic_lower(self, times, controls) -> np.ndarray:
        """Analytic all-time lower polynomial; no trajectory oracle is used."""
        times = np.asarray(times, dtype=float)
        if not np.isfinite(times).all() or np.any(times < 0) or np.any(times > self.dt):
            raise ValueError("Certificate times must lie within the hold")
        return self.h + self.hdot * times + 0.5 * self.effective_acceleration(controls) * times**2

    def minimum_cycle_lower_bound(self, controls) -> float:
        """Minimum of the certified quadratic, including its interior minimum."""
        a = self.effective_acceleration(controls)
        end = self.h + self.hdot * self.dt + 0.5 * a * self.dt**2
        minimum = min(self.h, end)
        if a > 0 and self.hdot < 0:
            time = -self.hdot / a
            if time < self.dt:
                minimum = min(minimum, self.h - self.hdot**2 / (2 * a))
        return float(minimum)


_CYCLE_CORNER_METADATA = tuple(
    tuple((first, second) for second in range(-1, 4)) for first in range(4)
)


def _validated_cycle_rows(numeric, corners, count, acceleration_error, remainder_rate, dt):
    """Detach one validated numeric batch, preserving the public frozen type."""
    values = numeric[:count].copy()
    if not np.isfinite(values).all():
        raise ValueError("Cycle-row values and gains must be finite")
    errors = np.broadcast_to(acceleration_error, (count,))
    if dt <= 0 or min(float(np.min(errors)), remainder_rate) < 0:
        raise ValueError("Invalid cycle-row period or remainder")
    values.setflags(write=False)
    rows = []
    for number in range(count):
        entry = values[number]
        row = object.__new__(CycleSeparationRow)
        object.__setattr__(row, "h", float(entry[0]))
        object.__setattr__(row, "hdot", float(entry[1]))
        object.__setattr__(row, "lf2", float(entry[2]))
        object.__setattr__(row, "drift", float(entry[3]))
        object.__setattr__(row, "required_acceleration", float(entry[4]))
        object.__setattr__(row, "gains", entry[5:].reshape(2, 2))
        object.__setattr__(row, "acceleration_error", float(errors[number]))
        object.__setattr__(row, "remainder_rate", remainder_rate)
        object.__setattr__(row, "dt", dt)
        object.__setattr__(
            row,
            "corners",
            _CYCLE_CORNER_METADATA[int(corners[number, 0])][int(corners[number, 1]) + 1],
        )
        rows.append(row)
    return tuple(rows)


@dataclass(frozen=True)
class FrozenAxisCycleRows:
    axis: np.ndarray
    rows: tuple[CycleSeparationRow, ...]
    admissible: bool
    diagnostics: tuple[CycleGapDiagnostic, ...]
    minimum_h: float
    jerk_bounds: tuple[float, float]
    residual_transport_rates: tuple[float, float]
    acceleration_error: float
    dt: float
    static_second: bool

    def __post_init__(self):
        object.__setattr__(self, "axis", finite_vector(self.axis, 2, "axis"))

    def minimum_cycle_lower_bound(self, controls) -> float:
        if not self.admissible:
            return -math.inf
        return min(row.minimum_cycle_lower_bound(controls) for row in self.rows)


def sat_axes(states) -> tuple[np.ndarray, ...]:
    """The four body-owned SAT axes, transformed with the supplied poses."""
    if len(states) != 2:
        raise ValueError("Two states are required")
    result = []
    for state in states:
        c, s = math.cos(state.theta), math.sin(state.theta)
        result.extend((finite_vector([c, s], 2, "axis"), finite_vector([-s, c], 2, "axis")))
    return tuple(result)


def _body_bounds(state, shape, drive, box, dt):
    if not isinstance(box, InputBox):
        raise ValueError("Each moving body needs a net-input box")
    if np.any(box.lower < -drive.parameters.net_limits - 1e-12) or np.any(
        box.upper > drive.parameters.net_limits + 1e-12
    ):
        raise ValueError("Cycle certificate net box exceeds compensated input authority")
    A, B = np.maximum(abs(box.lower), abs(box.upper))
    V, W = np.maximum(
        abs(state.nu),
        np.maximum(abs(state.nu + box.lower * dt), abs(state.nu + box.upper * dt)),
    )
    jerk = math.hypot(V * W**2, 2 * A * W + V * B) + shape.radius * math.hypot(3 * B * W, W**3)
    dv, dw = drive.parameters.residual_bounds
    # Residual yaw error also rotates the nominal translational velocity.
    return float(jerk), float(V * dw), float(dv + shape.radius * dw)


def harmonic_absolute_maximum(a, b, lower, upper):
    """Exact maximum of |a cos(theta)+b sin(theta)| on a closed interval."""
    phase = math.atan2(b, a)
    amplitude = math.hypot(a, b)
    if math.ceil((lower - phase) / math.pi) <= math.floor((upper - phase) / math.pi):
        return amplitude
    return min(amplitude, max(abs(a * math.cos(t) + b * math.sin(t)) for t in (lower, upper)))


def wall_residual_bounds(state, shape, drive, axis, dt, net_box, yaw_error_bound=0.0):
    """Four vertex residual projections over every possible held heading.

    Initial yaw error and the bounded angular acceleration enclose the actual
    and nominal headings, including the mean-value angles of their rotation
    difference. Transport/jerk remainders are computed separately and unchanged.
    """
    if not math.isfinite(yaw_error_bound) or yaw_error_bound < 0:
        raise ValueError("The initial yaw error bound must be finite nonnegative")
    dv, dw = drive.parameters.residual_bounds
    radius = yaw_error_bound + abs(state.omega) * dt
    radius += .5 * (max(abs(net_box.lower[1]), abs(net_box.upper[1])) + dw) * dt**2
    lower, upper = state.theta - radius, state.theta + radius
    translation = harmonic_absolute_maximum(axis[0], axis[1], lower, upper)
    errors = []
    for x, y in shape.corners([0.0, 0.0, 0.0]):
        rotation = harmonic_absolute_maximum(axis[1] * x - axis[0] * y,
                                             -axis[0] * x - axis[1] * y, lower, upper)
        errors.append(float(dv * translation + dw * rotation))
    return np.asarray(errors)


def _vertex_jets(state, shape, drive, axis, *, workspace=None):
    from ._construction_workspace import _VertexSlot

    if workspace is None:
        slot = _VertexSlot()
        slot.prepare(state, shape, drive)
    else:
        slot = workspace.slot(state, shape, drive)
    return slot.project(axis)


def _from_numeric_cycle_rows(
    numeric,
    corners,
    codes,
    minimum_h,
    axis,
    dt,
    jerk_bounds,
    residual_transport_rates,
    acceleration_error,
    static_second,
    wall_projection=False,
):
    remainder_rate = sum(jerk_bounds) + sum(residual_transport_rates)
    errors = np.broadcast_to(acceleration_error, (len(numeric),))
    gap_scalar = np.float64 if wall_projection else float
    reasons = {
        1: "negative_initial_gap",
        2: "closing_at_zero_gap",
        3: "nonfinite_acceleration_requirement",
    }
    diagnostics = tuple(
        CycleGapDiagnostic(
            tuple(int(k) for k in pair), gap_scalar(values[0]), float(values[1]), reasons[code]
        )
        for values, pair, code in zip(numeric, corners, codes, strict=True)
        if code
    )
    rows = ()
    if not diagnostics:
        rows = tuple(
            CycleSeparationRow(
                gap_scalar(values[0]),
                float(values[1]),
                float(values[2]),
                gap_scalar(values[3]),
                values[5:].reshape(2, 2),
                gap_scalar(values[4]),
                float(errors[number]),
                remainder_rate,
                dt,
                tuple(int(k) for k in pair),
            )
            for number, (values, pair) in enumerate(zip(numeric, corners, strict=True))
        )
    return FrozenAxisCycleRows(
        axis,
        rows,
        not diagnostics,
        diagnostics,
        gap_scalar(minimum_h),
        jerk_bounds,
        residual_transport_rates,
        float(np.max(errors)),
        dt,
        static_second,
    )


def frozen_axis_cycle_rows(
    states,
    shapes,
    drives,
    axis,
    clearance,
    dt,
    net_boxes,
    static_second=False,
    *,
    workspace=None,
) -> FrozenAxisCycleRows:
    """Build 16 joint rows, or four rows against an exact static support.

    The sign of a unit axis is canonicalized by center order at the common
    observation.  Each bound covers every legal *held net command* in the
    supplied net boxes, with the declared additive acceleration residuals.
    The generated gains act on the raw inputs at that same observation; the
    drive loop must continue recomputing damping compensation during the hold.

    Initial gap failures return an inadmissible result with no hard rows.
    Algebraic admissibility only means that finite budget rows exist; it does
    not assert feasibility of those rows or of a complete multi-neighbor QP.
    """
    if not all(len(values) == 2 for values in (states, shapes, drives, net_boxes)):
        raise ValueError("Two states, shapes, drives and net-box entries are required")
    if type(static_second) is not bool:
        raise ValueError("static_second must be boolean")
    if not math.isfinite(clearance) or clearance < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Protected clearance must be nonnegative and hold time positive")
    axis = finite_vector(axis, 2, "axis")
    norm = np.linalg.norm(axis)
    if abs(norm - 1) > 1e-10:
        raise ValueError("A unit separating axis is required")
    axis = axis / norm
    if static_second and (states[1].v != 0 or states[1].omega != 0):
        raise ValueError("A static second body must have zero velocity")
    sign = 1.0 if axis @ (states[1].q[:2] - states[0].q[:2]) >= 0 else -1.0
    axis = sign * axis
    bounds = [_body_bounds(states[0], shapes[0], drives[0], net_boxes[0], dt)]
    bounds.append(
        (0.0, 0.0, 0.0)
        if static_second
        else _body_bounds(states[1], shapes[1], drives[1], net_boxes[1], dt)
    )
    jerk_bounds = tuple(item[0] for item in bounds)
    residual_transport_rates = tuple(item[1] for item in bounds)
    acceleration_error = sum(item[2] for item in bounds)
    remainder_rate = sum(jerk_bounds) + sum(residual_transport_rates)
    if SAMPLED_NUMBA_ENABLED:
        from ._jit_sampled_separation import cycle_rows

        numeric = cycle_rows(
            np.array(
                [[state.x, state.y, state.theta, state.v, state.omega] for state in states],
                dtype=float,
            ),
            np.array([[shape.half_length, shape.half_width] for shape in shapes], dtype=float),
            np.array(
                [drive.damping(state.nu) for drive, state in zip(drives, states, strict=True)]
            ),
            np.array([drive.parameters.gains for drive in drives]),
            axis,
            clearance,
            dt,
            acceleration_error,
            remainder_rate,
            static_second,
        )
        return _from_numeric_cycle_rows(
            *numeric,
            axis,
            dt,
            jerk_bounds,
            residual_transport_rates,
            acceleration_error,
            static_second,
        )
    jets = [
        _vertex_jets(state, shape, drive, axis, workspace=workspace)
        for state, shape, drive in zip(states, shapes, drives, strict=True)
    ]
    static_corner = min(range(4), key=lambda corner: (jets[1][corner][0], corner))
    numeric = np.empty((16, 9)) if workspace is None else workspace.cycle_numeric
    corners = np.empty((16, 2), dtype=np.int64) if workspace is None else workspace.cycle_corners
    count = 4 if static_second else 16
    diagnostics, minimum_h = [], math.inf
    for number in range(count):
        first = number if static_second else number // 4
        second = static_corner if static_second else number % 4
        pi, vi, fi, gi = jets[0][first]
        pj, vj, fj, gj = jets[1][second]
        h, hdot = pj - pi - clearance, vj - vi
        lf2 = -fi if static_second else fj - fi
        requirement = gap_acceleration_requirement(h, hdot, dt)
        minimum_h = min(minimum_h, h)
        if not math.isfinite(requirement):
            reason = "negative_initial_gap" if h < 0 else "closing_at_zero_gap"
            if h > 0:
                reason = "nonfinite_acceleration_requirement"
            diagnostics.append(CycleGapDiagnostic((first, second), h, hdot, reason))
            continue
        numeric[number, 0], numeric[number, 1], numeric[number, 2] = h, hdot, lf2
        numeric[number, 3] = lf2 - acceleration_error - remainder_rate * dt / 3 - requirement
        numeric[number, 4] = requirement
        np.negative(gi, out=numeric[number, 5:7])
        numeric[number, 7:9] = 0.0 if static_second else gj
        corners[number, 0], corners[number, 1] = first, second
    rows = (
        ()
        if diagnostics
        else _validated_cycle_rows(numeric, corners, count, acceleration_error, remainder_rate, dt)
    )
    return FrozenAxisCycleRows(
        axis,
        rows,
        not diagnostics,
        tuple(diagnostics),
        minimum_h,
        jerk_bounds,
        residual_transport_rates,
        acceleration_error,
        dt,
        static_second,
    )


def wall_cycle_rows(
    state, shape, drive, wall, clearance, dt, net_box, *, yaw_error_bound=0.0, workspace=None
) -> FrozenAxisCycleRows:
    """Certify all four moving vertices against a free infinite halfspace.

    The second body is a supporting plane, not a synthetic rectangle.  Its
    raw-input gains and motion bounds are identically zero.  Corner metadata
    is ``(moving_corner, -1)``, where -1 denotes the plane.  Every other row
    field and raw-input/compensated-hold assumption matches pair cycle rows.
    """
    if not math.isfinite(clearance) or clearance < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Protected clearance must be nonnegative and hold time positive")
    normal = finite_vector(wall.normal, 2, "wall normal")
    norm = np.linalg.norm(normal)
    if abs(norm - 1) > 1e-10 or not math.isfinite(wall.offset):
        raise ValueError("A finite wall offset and unit wall normal are required")
    # Normalizing the entire plane preserves its free halfspace and makes the
    # clearance and projected remainder bounds use exact physical units.
    axis, offset = normal / norm, wall.offset / norm
    jerk, transport, _ = _body_bounds(state, shape, drive, net_box, dt)
    errors = wall_residual_bounds(state, shape, drive, axis, dt, net_box, yaw_error_bound)
    acceleration_error = float(np.max(errors))
    jerk_bounds, residual_transport_rates = (jerk, 0.0), (transport, 0.0)
    remainder_rate = jerk + transport
    if SAMPLED_NUMBA_ENABLED:
        from ._jit_sampled_separation import wall_rows

        numeric = wall_rows(
            np.array([[state.x, state.y, state.theta, state.v, state.omega]], dtype=float),
            np.array([[shape.half_length, shape.half_width]], dtype=float),
            np.asarray(drive.damping(state.nu)).reshape(1, 2),
            np.asarray(drive.parameters.gains).reshape(1, 2),
            axis,
            offset,
            clearance,
            dt,
            errors,
            remainder_rate,
        )
        return _from_numeric_cycle_rows(
            *numeric,
            axis,
            dt,
            jerk_bounds,
            residual_transport_rates,
            errors,
            True,
            wall_projection=True,
        )
    jets = _vertex_jets(state, shape, drive, axis, workspace=workspace)
    numeric = np.empty((16, 9)) if workspace is None else workspace.cycle_numeric
    corners = np.empty((16, 2), dtype=np.int64) if workspace is None else workspace.cycle_corners
    diagnostics, minimum_h = [], math.inf
    for corner, (position, velocity, drift0, gain) in enumerate(jets):
        h, hdot, lf2 = offset - position - clearance, -velocity, -drift0
        requirement = gap_acceleration_requirement(h, hdot, dt)
        minimum_h = min(minimum_h, h)
        if not math.isfinite(requirement):
            reason = "negative_initial_gap" if h < 0 else "closing_at_zero_gap"
            if h > 0:
                reason = "nonfinite_acceleration_requirement"
            diagnostics.append(CycleGapDiagnostic((corner, -1), h, hdot, reason))
            continue
        numeric[corner, 0], numeric[corner, 1], numeric[corner, 2] = h, hdot, lf2
        numeric[corner, 3] = lf2 - errors[corner] - remainder_rate * dt / 3 - requirement
        numeric[corner, 4] = requirement
        np.negative(gain, out=numeric[corner, 5:7])
        numeric[corner, 7:9] = 0.0
        corners[corner, 0], corners[corner, 1] = corner, -1
    rows = (
        ()
        if diagnostics
        else _validated_cycle_rows(numeric, corners, 4, errors, remainder_rate, dt)
    )
    return FrozenAxisCycleRows(
        axis,
        rows,
        not diagnostics,
        tuple(diagnostics),
        minimum_h,
        jerk_bounds,
        residual_transport_rates,
        acceleration_error,
        dt,
        True,
    )
