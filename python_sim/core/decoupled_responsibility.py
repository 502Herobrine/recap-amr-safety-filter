"""Fixed-gain robust margins and the full-sign responsibility interval.

Shares range over the full real line, including capability transfers outside
[0,1]. Error/Lipschitz bounds
are explicit inputs, never estimated from random perturbations and called
certificates. A zero-bound nominal run makes no noisy-observation claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._polytope import clip_polygon, feasible_polygon
from .types import AffineConstraint, InputBox, finite_vector


@dataclass(frozen=True)
class RobustnessBounds:
    k2: float = 2.0
    gain_error: tuple[float, float] = (0.0, 0.0)
    drift_error: float = 0.0
    temporal_lipschitz: float = 0.0

    def __post_init__(self):
        gain = finite_vector(self.gain_error, 2, "gain_error")
        if (
            np.any(gain < 0)
            or not all(
                math.isfinite(v) for v in (self.k2, self.drift_error, self.temporal_lipschitz)
            )
            or self.k2 <= 0
            or min(self.drift_error, self.temporal_lipschitz) < 0
        ):
            raise ValueError("Robustness bounds must be finite and nonnegative, with k2 > 0")

    def margin(self, box: InputBox, dt: float, *, fixed_k2: float, share: float = 0.5) -> float:
        if fixed_k2 != self.k2:
            raise ValueError("Robustness bounds were computed for a different fixed k2")
        if not math.isfinite(dt) or dt <= 0 or not 0 < share <= 1:
            raise ValueError("Invalid sample time or uncertainty share")
        amplitude = np.maximum(abs(box.lower), abs(box.upper))
        return float(
            np.asarray(self.gain_error) @ amplitude
            + share * self.drift_error
            + share * self.temporal_lipschitz * dt
        )


@dataclass(frozen=True)
class ResponsibilityInterval:
    lower: float
    upper: float

    @property
    def feasible(self) -> bool:
        return self.lower <= self.upper

    def project(self, priority: float) -> float:
        if not self.feasible:
            raise ValueError("Cannot project onto an empty responsibility interval")
        if not math.isfinite(priority):
            raise ValueError("Priority must be finite")
        return float(np.clip(priority, self.lower, self.upper))


def responsibility_interval(
    capacity_i: float, capacity_j: float, psi: float
) -> ResponsibilityInterval:
    if not all(math.isfinite(v) for v in (capacity_i, capacity_j, psi)):
        raise ValueError("Capacities and drift must be finite")
    if psi < 0:
        return ResponsibilityInterval(1 + capacity_j / psi, -capacity_i / psi)
    if psi > 0:
        return ResponsibilityInterval(-capacity_i / psi, 1 + capacity_j / psi)
    return (
        ResponsibilityInterval(-math.inf, math.inf)
        if min(capacity_i, capacity_j) >= 0
        else ResponsibilityInterval(1, -1)
    )


def control_support(
    gain, box: InputBox, parallel: list[AffineConstraint] | None = None
) -> tuple[float, bool]:
    """Use box intersect parallel constraints if nonempty, otherwise the pure box."""
    gain = finite_vector(gain, 2, "gain")
    if not parallel:
        return box.support(gain), False
    polygon = feasible_polygon(box, parallel)
    if len(polygon):
        return float(np.max(polygon @ gain)), False
    return box.support(gain), True


@dataclass(frozen=True)
class HoldResponsibilityDecision:
    """A recorded choice inside the original fixed-margin interval."""

    baseline_gamma: float
    boundary_gamma: float
    drift: float
    held_side: int
    selected: bool
    changed: bool
    released_drift: float
    held_residual: float
    reason: str


def _exact_hold_gamma(
    gamma, interval, psi, box_i, box_j, ci, cj, mi, mj, fallback_i, fallback_j,
    project, exact_hold,
):
    if exact_hold is None:
        return gamma, None
    if (
        type(exact_hold) is not tuple or len(exact_hold) != 2
        or any(type(value) is not bool for value in exact_hold)
    ):
        raise ValueError("Exact-HOLD qualification must be a pair of booleans")
    held_side, reason = -1, None
    if not project:
        reason = "capability_projection_disabled"
    elif not any(exact_hold):
        reason = "no_qualified_hold"
    elif all(exact_hold):
        reason = "both_ends_hold"
    elif fallback_i or fallback_j:
        reason = "empty_prefix_support"
    elif not interval.feasible:
        reason = "empty_responsibility_interval"
    elif not math.isfinite(psi) or psi <= 0:
        reason = "drift_is_not_positive"
    elif mi != 0.0 or mj != 0.0:
        reason = "nonzero_actual_row_margin"
    else:
        held_side = 0 if exact_hold[0] else 1
        held_box = box_i if held_side == 0 else box_j
        held_capacity = ci if held_side == 0 else cj
        if (
            np.any(held_box.lower != 0.0) or np.any(held_box.upper != 0.0)
            or held_capacity != 0.0
        ):
            reason = "held_domain_is_not_exact_zero_singleton"
    boundary = gamma if reason is not None else interval.lower if held_side == 0 else interval.upper
    if reason is None and not math.isfinite(boundary):
        reason = "nonfinite_hold_boundary"
    # This first edition is exact c=0, m=0. No tolerance, offset replacement,
    # nextafter credit or clipped [0,1] interval is used to invent a boundary.
    residual = 0.0 if reason is not None else (boundary if held_side == 0 else 1 - boundary) * psi
    if reason is None and residual != 0.0:
        reason = "hold_boundary_is_not_exactly_tight"
    selected = reason is None
    if selected:
        released = (gamma if held_side == 0 else 1 - gamma) * psi
        if not math.isfinite(released) or released < 0.0:
            selected, reason = False, "invalid_released_drift"
    if not selected:
        boundary, released, residual = gamma, 0.0, 0.0
    decision = HoldResponsibilityDecision(
        gamma, boundary, psi, held_side, selected, selected and gamma != boundary,
        released, residual, "exact_hold_singleton_elimination" if selected else reason,
    )
    return boundary if selected else gamma, decision


@dataclass(frozen=True)
class ResponsibilityAllocation:
    gamma_i: float
    interval: ResponsibilityInterval
    capacity_i: float
    capacity_j: float
    margin_i: float
    margin_j: float
    parallel_box_fallback_i: bool
    parallel_box_fallback_j: bool
    row_i: AffineConstraint
    row_j: AffineConstraint
    hold_decision: HoldResponsibilityDecision | None = field(default=None, kw_only=True)

    @property
    def gamma_j(self) -> float:
        return 1 - self.gamma_i


def allocate_responsibility(
    gain_i,
    gain_j,
    psi: float,
    box_i: InputBox,
    box_j: InputBox,
    *,
    priority: float = 0.5,
    fixed_k2: float = 2.0,
    dt: float = 0.02,
    bounds_i: RobustnessBounds = RobustnessBounds(),
    bounds_j: RobustnessBounds = RobustnessBounds(),
    parallel_i: list[AffineConstraint] | None = None,
    parallel_j: list[AffineConstraint] | None = None,
    label: str = "pair",
    project: bool = True,
    extra_margin_i: float = 0.0,
    extra_margin_j: float = 0.0,
    exact_hold=None,
    diagnostics=None,
    actual_i=None,
    actual_j=None,
    diagnostic_evaluation=None,
) -> ResponsibilityAllocation:
    """Allocate one pair's drift; ``project=False`` is the Ablation-3 pure priority.

    The interval and capacities are still computed for diagnostics when the
    projection is disabled, but the rows then use the raw priority weight.
    """
    if not math.isfinite(priority) or not 0 <= priority <= 1:
        raise ValueError("Priority weight must lie in [0,1]")
    if not isinstance(project, bool):
        raise ValueError("project must be a boolean")
    gain_i, gain_j = finite_vector(gain_i, 2, "gain_i"), finite_vector(gain_j, 2, "gain_j")
    # Step 1 is complete before any capacity projection or local QP solve.
    if min(extra_margin_i, extra_margin_j) < 0 or not math.isfinite(
        extra_margin_i + extra_margin_j
    ):
        raise ValueError("Additional margins must be finite and nonnegative")
    margin_i = bounds_i.margin(box_i, dt, fixed_k2=fixed_k2) + extra_margin_i
    margin_j = bounds_j.margin(box_j, dt, fixed_k2=fixed_k2) + extra_margin_j
    support_i, fallback_i = control_support(gain_i, box_i, parallel_i)
    support_j, fallback_j = control_support(gain_j, box_j, parallel_j)
    ci, cj = support_i - margin_i, support_j - margin_j
    interval = (
        ResponsibilityInterval(1, -1)
        if fallback_i or fallback_j
        else responsibility_interval(ci, cj, psi)
    )
    # An empty interval is exposed. Keep the priority only to define diagnostic
    # local rows; the local hard-feasibility check then invokes Tier 2 as needed.
    gamma = interval.project(priority) if project and interval.feasible else priority
    gamma, hold_decision = _exact_hold_gamma(
        gamma, interval, psi, box_i, box_j, ci, cj, margin_i, margin_j,
        fallback_i, fallback_j, project, exact_hold,
    )
    allocation = ResponsibilityAllocation(
        gamma,
        interval,
        ci,
        cj,
        margin_i,
        margin_j,
        fallback_i,
        fallback_j,
        AffineConstraint(gain_i, gamma * psi - margin_i, label),
        AffineConstraint(gain_j, (1 - gamma) * psi - margin_j, label),
        hold_decision=hold_decision,
    )
    if diagnostics is not None:
        from types import SimpleNamespace

        actual = (parallel_i if actual_i is None else actual_i, parallel_j if actual_j is None else actual_j)
        actual = tuple(() if rows is None else rows for rows in actual)
        support = (() if parallel_i is None else parallel_i, () if parallel_j is None else parallel_j)
        actual_before = tuple(feasible_polygon(box, list(rows)) for box, rows in zip((box_i, box_j), actual, strict=True))
        support_before = tuple(feasible_polygon(box, list(rows)) for box, rows in zip((box_i, box_j), support, strict=True))
        actual_after = tuple(clip_polygon(polygon, row.normal, row.offset) for polygon, row in zip(actual_before, (allocation.row_i, allocation.row_j), strict=True))
        support_after = tuple(clip_polygon(polygon, row.normal, row.offset) for polygon, row in zip(support_before, (allocation.row_i, allocation.row_j), strict=True))
        group_id = diagnostics.allocation_group(label, (box_i, box_j), actual, support)
        diagnostics.allocation_step(
            group_id, 0, allocation,
            SimpleNamespace(drift=psi, gains=np.array([gain_i, gain_j]))
            if diagnostic_evaluation is None else diagnostic_evaluation,
            actual_before, support_before, actual_after, support_after,
            interval.feasible and all(len(polygon) for polygon in actual_after),
        )
    return allocation


def circulation_direction(
    position_i, position_j, h: float, *, gain: float = 1.0, beta: float = 0.5, passable: bool = True
) -> np.ndarray:
    """Position-only tangential excitation; remains nonzero at a stationary pair."""
    delta = finite_vector(position_i, 2, "position_i") - finite_vector(position_j, 2, "position_j")
    if not all(math.isfinite(v) for v in (h, gain, beta)) or min(gain, beta) < 0:
        raise ValueError("Invalid circulation parameters")
    distance = float(np.linalg.norm(delta))
    if not passable or distance == 0:
        return np.zeros(2)
    return gain * math.exp(-beta * h * h) * np.array([-delta[1], delta[0]]) / distance


def allocate_row_group(
    evaluations,
    box_i,
    box_j,
    *,
    static_i=(),
    static_j=(),
    priority=0.5,
    fixed_k2=2.0,
    dt=0.02,
    bounds_i=RobustnessBounds(),
    bounds_j=RobustnessBounds(),
    residual_i=(0.0, 0.0),
    residual_j=(0.0, 0.0),
    input_gains_i=(1.0, 1.0),
    input_gains_j=(1.0, 1.0),
    project=True,
    label="pair",
    row_order=None,
    extra_margins=None,
    exact_hold=None,
    capability_i=None,
    capability_j=None,
    diagnostics=None,
    shared_raw_control=None,
):
    """Conservative ordered row-group allocation with a common-input witness.

    Acceptance implies common feasibility. Rejection can depend on row order
    and is not an equivalence with a four-dimensional joint LP. Returned rows
    always follow the original evaluation indices, including their labels.
    Per-row extra margins allow a complete mixed braking/period group to keep
    the execution residual only on the rows that have not already budgeted it.
    """
    evaluations = tuple(evaluations)
    order = tuple(range(len(evaluations))) if row_order is None else tuple(row_order)
    if any(type(k) is not int for k in order) or sorted(order) != list(range(len(evaluations))):
        raise ValueError("Row order must be a complete permutation of the evaluation indices")
    extras = (
        np.zeros((len(evaluations), 2))
        if extra_margins is None
        else np.asarray(extra_margins, dtype=float)
    )
    if extras.shape != (len(evaluations), 2) or not np.isfinite(extras).all() or np.any(extras < 0):
        raise ValueError("Extra row margins must be a finite nonnegative pair for each evaluation")
    witness = None if shared_raw_control is None else np.asarray(shared_raw_control, dtype=float)
    if witness is not None and (witness.shape != (2, 2) or not np.isfinite(witness).all()):
        raise ValueError("A shared raw-control witness must be a finite two-robot input")
    if witness is not None and not project:
        raise ValueError("A shared witness requires capability-projected responsibility")
    pi, pj = feasible_polygon(box_i, list(static_i)), feasible_polygon(box_j, list(static_j))
    # Actual polygons always retain the complete wall/vehicle prefix. A
    # separate capability domain changes capacities and shares only; its
    # nonempty interval cannot certify acceptance of the actual polygons.
    support_i = pi if capability_i is None else feasible_polygon(box_i, list(capability_i))
    support_j = pj if capability_j is None else feasible_polygon(box_j, list(capability_j))
    diagnostic_group = (
        None if diagnostics is None else diagnostics.allocation_group(
            label, (box_i, box_j), (static_i, static_j),
            (static_i if capability_i is None else capability_i,
             static_j if capability_j is None else capability_j),
        )
    )
    accepted = bool(len(pi) and len(pj))
    if witness is not None:
        # A public caller can provide its own witness. The shared input must
        # satisfy the original raw boxes and every actual/support prefix,
        # before any new pair row is split around it.
        for side, box, actual, capability in (
            (0, box_i, static_i, capability_i),
            (1, box_j, static_j, capability_j),
        ):
            control = witness[side]
            accepted = accepted and bool(
                np.all(control >= box.lower) and np.all(control <= box.upper)
            )
            accepted = accepted and all(_witness_row_satisfied(row, control) for row in actual)
            if capability is not None:
                accepted = accepted and all(
                    _witness_row_satisfied(row, control) for row in capability
                )
    result = [None] * len(evaluations)
    for k in order:
        evaluation = evaluations[k]
        ai, aj = evaluation.gains
        mi = (
            bounds_i.margin(box_i, dt, fixed_k2=fixed_k2)
            + float(abs(ai / input_gains_i) @ np.asarray(residual_i))
            + extras[k, 0]
        )
        mj = (
            bounds_j.margin(box_j, dt, fixed_k2=fixed_k2)
            + float(abs(aj / input_gains_j) @ np.asarray(residual_j))
            + extras[k, 1]
        )
        ci = float(np.max(support_i @ ai)) - mi if len(support_i) else box_i.support(ai) - mi
        cj = float(np.max(support_j @ aj)) - mj if len(support_j) else box_j.support(aj) - mj
        interval = responsibility_interval(ci, cj, evaluation.drift)
        if (
            not len(support_i)
            or not len(support_j)
            or (capability_i is None and capability_j is None and not accepted)
        ):
            interval = ResponsibilityInterval(1, -1)
        gamma = interval.project(priority) if project and interval.feasible else priority
        witness_ok = True
        if witness is not None and interval.feasible:
            wi, wj = float(ai @ witness[0]) - mi, float(aj @ witness[1]) - mj
            witness_interval = responsibility_interval(wi, wj, evaluation.drift)
            if witness_interval.feasible:
                gamma = interval.project(witness_interval.project(priority))
            elif evaluation.drift != 0:
                # A tight LP row can have opposite rounded interval endpoints.
                # Select the closest boundary, then check the original local
                # affine rows with the unchanged polygon clipping tolerance.
                low, high = sorted((witness_interval.lower, witness_interval.upper))
                gamma = interval.project(float(np.clip(priority, low, high)))
            else:
                gamma = interval.project(priority)
            witness_ok = math.isfinite(gamma)
            if not witness_ok:
                gamma = priority
        gamma, hold_decision = _exact_hold_gamma(
            gamma, interval, evaluation.drift, box_i, box_j, ci, cj, mi, mj,
            not len(support_i), not len(support_j), project, exact_hold,
        )
        ri = AffineConstraint(ai, gamma * evaluation.drift - mi, f"{label}:row:{k}")
        rj = AffineConstraint(aj, (1 - gamma) * evaluation.drift - mj, f"{label}:row:{k}")
        result[k] = ResponsibilityAllocation(
            gamma, interval, ci, cj, mi, mj, not len(support_i), not len(support_j), ri, rj,
            hold_decision=hold_decision,
        )
        if diagnostics is not None:
            actual_before, capability_before = (pi, pj), (support_i, support_j)
        pi, pj = clip_polygon(pi, ri.normal, ri.offset), clip_polygon(pj, rj.normal, rj.offset)
        support_i = pi if capability_i is None else clip_polygon(support_i, ri.normal, ri.offset)
        support_j = pj if capability_j is None else clip_polygon(support_j, rj.normal, rj.offset)
        if witness is not None:
            witness_ok = witness_ok and _witness_row_satisfied(ri, witness[0]) and _witness_row_satisfied(rj, witness[1])
        accepted = accepted and interval.feasible and bool(len(pi) and len(pj))
        if witness is not None:
            accepted = accepted and witness_ok
        if diagnostics is not None:
            diagnostics.allocation_step(
                diagnostic_group, k, result[k], evaluation, actual_before,
                capability_before, (pi, pj), (support_i, support_j), accepted,
            )
    return tuple(result), accepted, pi, pj


def _witness_row_satisfied(row, control):
    scale = 1 + abs(row.offset) + float(np.linalg.norm(row.normal)) * float(np.max(abs(control)))
    return row.residual(control) >= -2e-13 * scale


@dataclass(frozen=True)
class WitnessResponsibilityCandidate:
    """One raw input shared by every retained row of a failed pair group."""

    allocations: tuple = ()
    admitted: bool = False
    raw_control: tuple[float, float, float, float] | None = None
    minimum_residual: float = -math.inf
    affine_rows: int = 0
    zero_drift_rows: int = 0
    status: str = "not_attempted"


def allocate_witness_row_group(evaluations, box_i, box_j, **options):
    """Recover a common raw input without changing any prefix or row margin.

    Nonzero drifts permit a joint inequality, followed by a witness-compatible
    full-real share. At exactly zero drift both local inequalities are kept
    separately. Solver success is followed by original-scale residual checks
    and the ordinary complete polygon acceptance before a candidate is usable.
    """
    evaluations = tuple(evaluations)
    if options.get("project", True) is not True:
        return WitnessResponsibilityCandidate(status="capability_projection_disabled")
    static_i, static_j = tuple(options.get("static_i", ())), tuple(options.get("static_j", ()))
    capability_i, capability_j = options.get("capability_i"), options.get("capability_j")
    prefixes = [static_i, static_j]
    if capability_i is not None:
        prefixes[0] = (*prefixes[0], *capability_i)
    if capability_j is not None:
        prefixes[1] = (*prefixes[1], *capability_j)
    if not all(len(feasible_polygon(box, list(rows))) for box, rows in zip((box_i, box_j), prefixes, strict=True)):
        return WitnessResponsibilityCandidate(status="empty_prefix")
    extras = (
        np.zeros((len(evaluations), 2))
        if options.get("extra_margins") is None
        else np.asarray(options["extra_margins"], dtype=float)
    )
    if extras.shape != (len(evaluations), 2) or not np.isfinite(extras).all() or np.any(extras < 0):
        raise ValueError("Extra row margins must be a finite nonnegative pair for each evaluation")
    bounds = (options.get("bounds_i", RobustnessBounds()), options.get("bounds_j", RobustnessBounds()))
    residuals = (options.get("residual_i", (0.0, 0.0)), options.get("residual_j", (0.0, 0.0)))
    input_gains = (options.get("input_gains_i", (1.0, 1.0)), options.get("input_gains_j", (1.0, 1.0)))
    boxes = (box_i, box_j)
    dt, fixed_k2 = options.get("dt", 0.02), options.get("fixed_k2", 2.0)
    margins = np.empty((len(evaluations), 2))
    zero_rows = sum(evaluation.drift == 0.0 for evaluation in evaluations)
    count = sum(map(len, prefixes)) + len(evaluations) + zero_rows
    matrix, offset = np.zeros((count, 4)), np.empty(count)
    position = 0
    for side, rows in enumerate(prefixes):
        for row in rows:
            matrix[position, 2 * side:2 * side + 2] = row.normal
            offset[position] = row.offset
            position += 1
    for k, evaluation in enumerate(evaluations):
        for side in range(2):
            margins[k, side] = (
                bounds[side].margin(boxes[side], dt, fixed_k2=fixed_k2)
                + float(abs(evaluation.gains[side] / input_gains[side]) @ np.asarray(residuals[side]))
                + extras[k, side]
            )
        if evaluation.drift == 0.0:
            for side in range(2):
                matrix[position, 2 * side:2 * side + 2] = evaluation.gains[side]
                offset[position] = -margins[k, side]
                position += 1
        else:
            matrix[position, :2], matrix[position, 2:] = evaluation.gains
            offset[position] = evaluation.drift - margins[k, 0] - margins[k, 1]
            position += 1
    lower, upper = np.r_[box_i.lower, box_j.lower], np.r_[box_i.upper, box_j.upper]
    amplitude = float(max(np.max(abs(lower)), np.max(abs(upper))))
    scales = 1 + abs(offset) + np.linalg.norm(matrix, axis=1) * amplitude
    # Maximize normalized row room to avoid returning an unnecessarily tight
    # vertex. Exact constant-zero rows remain present, with no room variable.
    room_rows = np.any(matrix != 0, axis=1) | (offset != 0)
    try:
        from scipy.optimize import linprog
    except ImportError:
        return WitnessResponsibilityCandidate(
            affine_rows=count, zero_drift_rows=zero_rows, status="joint_solver_unavailable"
        )
    variables = 5 if np.any(room_rows) else 4
    inequalities = np.empty((count, variables))
    inequalities[:, :4] = -matrix / scales[:, None]
    objective = np.zeros(variables)
    variable_bounds = list(zip(lower, upper, strict=True))
    if variables == 5:
        inequalities[:, 4] = room_rows
        objective[4] = -1
        variable_bounds.append((0, None))
    solved = linprog(
        objective,
        A_ub=inequalities,
        b_ub=offset / scales,
        bounds=variable_bounds,
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not solved.success:
        return WitnessResponsibilityCandidate(
            affine_rows=count, zero_drift_rows=zero_rows,
            status="joint_infeasible" if solved.status == 2 else "joint_solver_failed",
        )
    raw = np.clip(solved.x[:4], lower, upper)
    signed = matrix @ raw + offset
    minimum = float(np.min(signed)) if count else math.inf
    raw_tuple = tuple(float(value) for value in raw)
    actual_scales = 1 + abs(offset) + np.linalg.norm(matrix, axis=1) * float(np.max(abs(raw)))
    if not np.isfinite(raw).all() or np.any(signed < -2e-13 * actual_scales):
        return WitnessResponsibilityCandidate(
            raw_control=raw_tuple, minimum_residual=minimum, affine_rows=count,
            zero_drift_rows=zero_rows, status="original_residual_rejected",
        )
    group, admitted, _, _ = allocate_row_group(
        evaluations, box_i, box_j, **options, shared_raw_control=raw.reshape(2, 2)
    )
    if any(item.margin_i != margins[k, 0] or item.margin_j != margins[k, 1] for k, item in enumerate(group)):
        raise ValueError("Witness allocation changed a fixed row margin")
    return WitnessResponsibilityCandidate(
        group, bool(admitted), raw_tuple, minimum, count, zero_rows,
        "accepted" if admitted else "complete_local_domain_rejected",
    )
