"""A complete fixed-axis backup's braking qualification at the next epoch.

The normal SAT braking group remains in the QP. These rows strengthen the
already declared full-vertex period budget and keep its original physical
lower polynomial. Axis history is immutable input, committed only for the
actual synchronous, zero-slack Tier-1 command after complete entity checks.
Pose-error endpoint budgets cover initial and fresh pose observations with
exact velocities and the same synchronous NET hold. They strengthen endpoint
input rows without changing the physical period polynomial or returning rho.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

from .smooth_sat_cbf import BrakingParameters, LinearBarrierParameters, alpha_brk


def _epoch(value):
    if type(value) is not int or value < 0:
        raise ValueError("Continuation observation epoch must be a nonnegative integer")
    return value


def endpoint_acceleration_requirement(ch, cd, dt, braking):
    """Least nominal gap acceleration satisfying H>=0 and D+alpha(H)>=0."""
    if not all(math.isfinite(value) for value in (ch, cd, dt)) or dt <= 0:
        raise ValueError("Finite endpoint coefficients and a positive period are required")
    if type(braking) not in (BrakingParameters, LinearBarrierParameters):
        raise ValueError("Unsupported endpoint braking map")
    gap_boundary = -2 * ch / dt**2
    if isinstance(braking, LinearBarrierParameters):
        root = -(cd + braking.k1 * ch) / (dt + braking.k1 * dt**2 / 2)
        result = max(gap_boundary, root)
    elif cd + dt * gap_boundary >= 0:
        result = gap_boundary
    else:
        scale = math.sqrt(2 * braking.eta * braking.a_eff)
        b = ch - dt * cd / 2
        c = 2 * scale * math.sqrt(braking.epsilon_h) + dt * scale**2 / 2
        # Here b>0 and the unsquared root has D<=0. Rationalization avoids
        # subtracting two almost equal square roots at a small protected gap.
        d_star = -2 * scale**2 * b / (c + math.hypot(c, 2 * scale * math.sqrt(b)))
        result = (d_star - cd) / dt
    if not math.isfinite(result):
        raise ValueError("Endpoint acceleration threshold is not finite")
    return result


@dataclass(frozen=True)
class PairEndpointRow:
    period_row: object
    allocation_row: object
    h_braking: float
    psi_initial: float
    ch: float
    cd: float
    velocity_remainder_rate: float
    terminal_required_nominal_acceleration: float

    def endpoint_lower(self, controls, braking):
        row = self.period_row
        a_nominal = row.lf2 + float(np.sum(row.gains * np.asarray(controls)))
        h = self.ch + 0.5 * row.dt**2 * a_nominal
        d = self.cd + row.dt * a_nominal
        return h, d, d + alpha_brk(h, braking)


@dataclass(frozen=True)
class PairEndpointCertificate:
    rows: tuple[PairEndpointRow, ...]
    admissible: bool
    minimum_initial_h: float
    minimum_initial_psi: float
    velocity_remainder_rate: float
    numerical_reserve: float
    reason: str | None = None

    def minimum_endpoint_lower(self, controls, braking):
        if not self.admissible:
            return (-math.inf,) * 3
        lower = [row.endpoint_lower(controls, braking) for row in self.rows]
        return tuple(min(values[k] for values in lower) for k in range(3))


def pair_endpoint_certificate(period, states, shapes, drives, net_boxes, reserve, braking,
                              pose_error_bounds=(0.0, 0.0)):
    """Keep period B0 in a_lower coordinates; inverse threshold is in a_nom."""
    if period.static_second or len(period.rows) != 16 or not period.admissible:
        return PairEndpointCertificate(
            (), False, -math.inf, -math.inf, 0.0, reserve, "incomplete_pair_period"
        )
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError("Pair endpoint numerical reserve must be finite and nonnegative")
    transport = 0.0
    for state, shape, drive, box in zip(states, shapes, drives, net_boxes, strict=True):
        v, w = np.maximum(
            abs(state.nu),
            np.maximum(
                abs(state.nu + box.lower * period.dt), abs(state.nu + box.upper * period.dt)
            ),
        )
        transport += (v + shape.radius * w) * drive.parameters.residual_bounds[1]
    qd = float(sum(period.jerk_bounds) + transport)
    from .clearance_budget import body_pose_endpoint_error

    error = np.sum([body_pose_endpoint_error(state, shape, drive, box, period.dt, pose_error_bounds)
                    for state, shape, drive, box in zip(states, shapes, drives, net_boxes, strict=True)], axis=0)
    return _fixed_axis_endpoint_certificate(period, qd, reserve, braking, error)


def _fixed_axis_endpoint_certificate(period, qd, reserve, braking, endpoint_error=(0.0, 0.0)):
    """Shared inverse budget after the caller validates its complete geometry."""
    result = []
    for row in period.rows:
        h = row.h - reserve  # Braking retains the full geometry clearance.
        psi = row.hdot + alpha_brk(h, braking)
        ch = h + row.hdot * row.dt - row.acceleration_error * row.dt**2 / 2
        ch -= row.remainder_rate * row.dt**3 / 6
        cd = row.hdot - row.acceleration_error * row.dt - qd * row.dt**2 / 2
        if endpoint_error[0] != 0:
            ch -= endpoint_error[0]
        if endpoint_error[1] != 0:
            cd -= endpoint_error[1]
        a_end = endpoint_acceleration_requirement(ch, cd, row.dt, braking)
        # The existing field is an effective-acceleration threshold. The
        # effective acceleration itself stays unchanged after strengthening.
        required = max(
            row.required_acceleration,
            a_end - row.acceleration_error - row.remainder_rate * row.dt / 3,
        )
        strengthened = replace(
            row,
            required_acceleration=required,
            drift=row.lf2 - row.acceleration_error - row.remainder_rate * row.dt / 3 - required,
        )
        result.append(PairEndpointRow(row, strengthened, h, psi, ch, cd, qd, a_end))
    min_h = min(row.h_braking for row in result)
    min_psi = min(row.psi_initial for row in result)
    admissible = min_h >= 0 and min_psi >= 0
    return PairEndpointCertificate(
        tuple(result),
        admissible,
        min_h,
        min_psi,
        qd,
        reserve,
        None if admissible else "initial_fixed_axis_braking_not_qualified",
    )


@dataclass(frozen=True)
class PairAxisEntry:
    pair: tuple[int, int]
    axis: tuple[float, float]
    source_epoch: int
    target_epoch: int

    def __post_init__(self):
        pair = tuple(self.pair)
        if len(pair) != 2 or any(type(k) is not int or k < 0 for k in pair) or pair[0] >= pair[1]:
            raise ValueError("History pair must be an ordered pair of distinct robot indices")
        axis = tuple(float(v) for v in self.axis)
        if (
            len(axis) != 2
            or not all(math.isfinite(v) for v in axis)
            or abs(math.hypot(*axis) - 1) > 1e-10
        ):
            raise ValueError("History axis must be a finite unit world vector")
        if _epoch(self.target_epoch) != _epoch(self.source_epoch) + 1:
            raise ValueError("History must target the immediately following observation epoch")
        object.__setattr__(self, "pair", pair)
        object.__setattr__(self, "axis", axis)


@dataclass(frozen=True)
class PairAxisHistory:
    target_epoch: int
    configuration_version: int
    entries: tuple[PairAxisEntry, ...]

    def __post_init__(self):
        _epoch(self.target_epoch)
        from .types import configuration_version

        configuration_version(self.configuration_version)
        entries = tuple(self.entries)
        if any(type(entry) is not PairAxisEntry for entry in entries):
            raise ValueError("History requires immutable PairAxisEntry values")
        if any(entry.target_epoch != self.target_epoch for entry in entries):
            raise ValueError("History entries must share the target epoch")
        if [entry.pair for entry in entries] != sorted({entry.pair for entry in entries}):
            raise ValueError("History pair entries must be ordered and unique")
        object.__setattr__(self, "entries", entries)


@dataclass(frozen=True)
class PairObservationContext:
    observation_epoch: int
    configuration_version: int
    state_values: tuple
    mode_values: tuple
    history_status: str
    cached_entries: tuple[PairAxisEntry, ...]

    def axis_for(self, pair):
        return next((entry.axis for entry in self.cached_entries if entry.pair == pair), None)


def observation_values(states, modes):
    """Current finite state/mode values, independent of Python object identity."""
    from .sqrt_stopping_automaton import MotionMode

    return (
        tuple((s.x, s.y, s.theta, s.v, s.omega) for s in states),
        tuple(MotionMode(mode).value for mode in modes),
    )


def observation_context(controller, states, modes, epoch, history):
    epoch = _epoch(epoch)
    version = controller.configuration_version
    if len(states) != len(modes) or len(states) != len(controller.drives):
        raise ValueError("Observation states and modes must cover the fleet")
    if history is not None and type(history) is not PairAxisHistory:
        raise ValueError("Pair axis history must be an immutable PairAxisHistory")
    status, entries = "initial", ()
    if history is not None:
        if history.target_epoch != epoch:
            status = "epoch_mismatch"
        elif history.configuration_version != version:
            status = "configuration_version_mismatch"
        else:
            status, entries = "accepted_previous_epoch", history.entries
        if any(entry.pair[1] >= len(states) for entry in history.entries):
            raise ValueError("History pair is outside the observed fleet")
    return PairObservationContext(
        epoch, version, *observation_values(states, modes), status, entries
    )


@dataclass(frozen=True)
class PairContinuationCommit:
    history: PairAxisHistory | None
    pairs: tuple[tuple[int, int], ...]
    certified: tuple[bool, ...]
    reasons: tuple[str, ...]
    endpoint_h: tuple[float, ...]
    endpoint_d: tuple[float, ...]
    endpoint_psi: tuple[float, ...]
    minimum_residual: tuple[float, ...]


def continuation_tolerances(controller):
    dt = controller.stopping.dt
    residual, gap = 2e-12 / dt**2, 1e-12
    slope = (controller.braking.k1 if isinstance(controller.braking, LinearBarrierParameters)
             else controller.braking.slope_at_zero)
    return residual, gap, dt * residual + gap * slope


def certify_applied_continuation(
    controller, snapshot, states, actual_controls, actual_modes, *, execution_contract
):
    """Pure actual-command check; neither a candidate call nor a precheck writes history."""
    count = len(states)
    pairs = tuple(itertools.combinations(range(count), 2))
    controls = np.asarray(actual_controls, dtype=float)
    if controls.shape != (count, 2) or not np.isfinite(controls).all():
        raise ValueError("Continuation requires finite actual fleet controls")
    epoch = _epoch(execution_contract.validate(count, controller.stopping.dt))
    context = snapshot.pair_observation_context
    problems = []
    if context is None or context.observation_epoch != epoch:
        problems.append("observation_epoch_mismatch")
    elif context.configuration_version != controller.configuration_version or (
        context.state_values,
        context.mode_values,
    ) != observation_values(states, actual_modes):
        problems.append("model_or_actual_snapshot_mismatch")
    solutions = getattr(snapshot, "solutions", ())
    if len(solutions) != count or any(
        solution.tier != 1
        or solution.maximum_slack != 0
        or not np.array_equal(solution.control, controls[i])
        for i, solution in enumerate(solutions)
    ):
        problems.append("actual_command_not_zero_slack_tier1_candidate")
    if any(
        np.asarray(mask).shape != (count,) or np.asarray(mask).dtype.kind != "b" or not np.all(mask)
        for mask in (snapshot.common_feasible, snapshot.static_support_nonempty)
    ):
        problems.append("incomplete_final_domain")
    dt = controller.stopping.dt
    residual_tol, gap_tol, psi_tol = continuation_tolerances(controller)
    from ._constraint_rows import minimum_residuals

    joint = np.empty((2, 2))
    if any(
        not box.contains(control, tolerance=2e-10)
        for box, control in zip(snapshot.boxes, controls, strict=True)
    ) or np.any(minimum_residuals(snapshot.rows, controls) < -residual_tol):
        problems.append("actual_command_outside_complete_domain")
    from .static_distance_filter import certify_inactive_static, static_coverage_complete

    if not static_coverage_complete(controller, snapshot, count) or set(
        snapshot.pair_cycle_certificates
    ) != set(pairs):
        problems.append("incomplete_physical_entity_coverage")
    if not np.all(certify_inactive_static(controller, snapshot, states, actual_modes, controls)):
        problems.append("actual_inactive_static_period_not_certified")
    for (robot, entity_label), choice in snapshot.static_cycle_certificates.items():
        joint[0] = controls[robot]
        joint[1] = 0.0
        margin = controller.robustness.margin(
            snapshot.boxes[robot], dt, fixed_k2=controller.braking.k2, share=1
        )
        if (
            not choice.admitted
            or not choice.certificate.admissible
            or choice.certificate.minimum_cycle_lower_bound(joint) < -gap_tol
            or min(
                (row.residual(joint) - margin for row in choice.certificate.rows),
                default=-math.inf,
            )
            < -residual_tol
        ):
            problems.append("actual_static_period_not_certified")
            break
        if controller.sampled_wall_braking and any(wall.label == entity_label for wall in controller.walls):
            endpoint = choice.endpoint_certificate
            if endpoint is None:
                problems.append("actual_wall_endpoint_not_certified")
                break
            else:
                lower = endpoint.minimum_endpoint_lower(joint, controller.braking)
                if (not endpoint.admissible or len(endpoint.rows) != 4 or lower[0] < -gap_tol
                        or lower[2] < -psi_tol or min(
                            row.allocation_row.residual(joint) - margin for row in endpoint.rows
                        ) < -residual_tol):
                    problems.append("actual_wall_endpoint_not_certified")
                    break
    endpoint_values, residuals, reasons, certified, entries = [], [], [], [], []
    for pair in pairs:
        choice = snapshot.pair_cycle_certificates.get(pair)
        endpoint = None if choice is None else choice.endpoint_certificate
        joint[0], joint[1] = controls[pair[0]], controls[pair[1]]
        reason = "accepted"
        lower, residual = (-math.inf,) * 3, -math.inf
        if (
            choice is None
            or not choice.admitted
            or not choice.certificate.admissible
            or endpoint is None
            or not endpoint.admissible
            or len(endpoint.rows) != 16
        ):
            reason = "complete_endpoint_candidate_not_admitted"
        else:
            margin = sum(
                controller.robustness.margin(snapshot.boxes[k], dt, fixed_k2=controller.braking.k2)
                for k in pair
            )
            lower = endpoint.minimum_endpoint_lower(joint, controller.braking)
            residual = min(
                row.allocation_row.residual(joint) - margin for row in endpoint.rows
            )
            if (
                choice.certificate.minimum_cycle_lower_bound(joint) < -gap_tol
                or residual < -residual_tol
                or lower[0] < -gap_tol
                or lower[2] < -psi_tol
            ):
                reason = "actual_pair_period_or_endpoint_not_certified"
        endpoint_values.append(lower)
        residuals.append(residual)
        reasons.append(reason)
        certified.append(reason == "accepted")
        if reason == "accepted":
            entries.append(PairAxisEntry(pair, tuple(choice.certificate.axis), epoch, epoch + 1))
    if problems or not all(certified):
        failure = ";".join(dict.fromkeys(problems)) or "another_pair_not_certified"
        reasons = [failure if reason == "accepted" else reason for reason in reasons]
        certified = [False] * len(pairs)
        history = None
    else:
        history = PairAxisHistory(
            epoch + 1,
            context.configuration_version,
            tuple(entries),
        )
    return PairContinuationCommit(
        history,
        pairs,
        tuple(certified),
        tuple(reasons),
        *(tuple(row[k] for row in endpoint_values) for k in range(3)),
        tuple(residuals),
    )
