"""Choose a complete local hold certificate on the current input domains.

The original braking rows remain in the filter. These helpers add an exact
frozen-axis period budget; a row already true on the complete product domain
needs no responsibility split. This is the sampled method's allocation rule,
not an equivalence with the historical split of a redundant joint row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ._polytope import feasible_polygon
from .constraint_timing import ConstraintTiming
from .decoupled_responsibility import allocate_row_group, allocate_witness_row_group
from .sampled_separation import frozen_axis_cycle_rows, sat_axes
from .types import AffineConstraint


@dataclass(frozen=True)
class CycleChoice:
    certificate: object
    admitted: bool
    rows: tuple = ()
    allocations: tuple = ()
    redundant_rows: int = 0
    evaluations: tuple = ()
    endpoint_certificate: object = None
    axis_source: str = "current"


def pair_candidate_cost(controller, pair, states, boxes, existing, allocations, cycle,
                        static_cycles, brake_inputs, nominal_controls, references):
    """Original joint QP objective, after checking the actual complete candidate."""
    from python_sim.controller import tracking_clf
    from .pair_braking_continuation import continuation_tolerances

    residual_tol, gap_tol, psi_tol = continuation_tolerances(controller)
    controls, cost = [], 0.0
    for side, robot in enumerate(pair):
        local = list(existing[robot]) + [a.row_i if side == 0 else a.row_j for a in allocations]
        nominal = np.zeros(2) if nominal_controls is None else nominal_controls[robot]
        clf = None if references is None else tracking_clf(states[robot], controller.drives[robot], references[robot])
        solution = controller.solver.solve(nominal, boxes[robot], local, clf=clf, brake=brake_inputs[robot])
        if (solution.tier != 1 or solution.maximum_slack != 0
                or not boxes[robot].contains(solution.control, tolerance=2e-10)
                or np.min(solution.residuals, initial=math.inf) < -residual_tol):
            return False, math.inf
        controls.append(solution.control)
        cost += solution.objective
        if not controller.sampled_separation:
            continue
        joint = np.array([solution.control, np.zeros(2)])
        margin = controller.robustness.margin(boxes[robot], controller.stopping.dt,
                                             fixed_k2=controller.braking.k2, share=1)
        for (owner, label), choice in static_cycles.items():
            if owner != robot:
                continue
            if (not choice.admitted or not choice.certificate.admissible
                    or choice.certificate.minimum_cycle_lower_bound(joint) < -gap_tol
                    or min((row.residual(joint)-margin for row in choice.certificate.rows), default=-math.inf) < -residual_tol):
                return False, math.inf
            if controller.sampled_wall_braking and any(wall.label == label for wall in controller.walls):
                endpoint = choice.endpoint_certificate
                if endpoint is None or not endpoint.admissible or len(endpoint.rows) != 4:
                    return False, math.inf
                lower = endpoint.minimum_endpoint_lower(joint, controller.braking)
                if (lower[0] < -gap_tol or lower[2] < -psi_tol
                        or min(row.allocation_row.residual(joint)-margin for row in endpoint.rows) < -residual_tol):
                    return False, math.inf
    if controller.sampled_separation:
        joint = np.asarray(controls)
        if cycle is None or not cycle.admitted or not cycle.certificate.admissible or cycle.certificate.minimum_cycle_lower_bound(joint) < -gap_tol:
            return False, math.inf
        if controller.pair_braking_continuation:
            endpoint = cycle.endpoint_certificate
            if endpoint is None or not endpoint.admissible or len(endpoint.rows) != 16:
                return False, math.inf
            margin = sum(controller.robustness.margin(boxes[k], controller.stopping.dt,
                         fixed_k2=controller.braking.k2) for k in pair)
            lower = endpoint.minimum_endpoint_lower(joint, controller.braking)
            if (lower[0] < -gap_tol or lower[2] < -psi_tol
                    or min(row.allocation_row.residual(joint)-margin for row in endpoint.rows) < -residual_tol):
                return False, math.inf
    return True, cost


@dataclass(frozen=True)
class StaticRecoveryChoice:
    """An attempted complete static fallback, including rejected-axis counts."""

    branch: object = None
    cycle: CycleChoice | None = None
    rows: tuple = ()
    axis_trials: int = 0
    state_rejections: int = 0
    skip_reason: str | None = None

    @property
    def admitted(self):
        return self.branch is not None and self.cycle is not None and self.cycle.admitted


@dataclass(frozen=True)
class PairRecoveryChoice:
    """A complete delayed pair candidate, including rejected-state diagnostics."""

    branch: object = None
    cycle: CycleChoice | None = None
    allocations: tuple = ()
    axis_trials: int = 0
    state_rejections: int = 0
    group_order_attempts: int = 0
    group_order_blocker: int = -1
    group_order: tuple[int, ...] = ()
    group_order_accepted: bool = False
    group_order_axis_attempts: int = 0
    group_order_blockers: tuple[int, ...] = ()
    group_order_terminal_blocker: int = -1
    group_order_stop_reason: str = "not_attempted"
    skip_reason: str | None = None
    witness: object = field(default=None, kw_only=True)
    witness_attempts: int = field(default=0, kw_only=True)

    @property
    def admitted(self):
        return self.branch is not None and self.cycle is not None and self.cycle.admitted


@dataclass(frozen=True)
class _GroupOrderRecovery:
    restored: tuple | None = None
    attempts: int = 0
    blockers: tuple[int, ...] = ()
    order: tuple[int, ...] = ()
    terminal_blocker: int = -1
    stop_reason: str = "not_attempted"

    @property
    def first_blocker(self):
        return self.blockers[0] if self.blockers else -1


def _guard(offset, normals, polygons):
    scale = 1 + abs(offset)
    for normal, polygon in zip(normals, polygons, strict=True):
        if len(polygon):
            scale += float(np.max(abs(polygon @ normal)))
    return 32 * np.finfo(float).eps * scale


def static_period_rows(certificate, box, existing, margin, label, *, workspace=None):
    """Keep every non-redundant moving vertex and test the complete domain."""
    polygon = feasible_polygon(box, existing)
    if not certificate.admissible:
        return CycleChoice(certificate, False)
    retained = []
    redundant = 0
    for number, evaluation in enumerate(certificate.rows):
        normal, offset = evaluation.gains[0], evaluation.drift - margin
        redundant_row = False
        if len(polygon):
            if workspace is None:
                redundant_row = float(np.min(polygon @ normal) + offset) >= _guard(
                    offset, (normal,), (polygon,)
                )
            else:
                workspace.project_polygon(polygon, normal)
                scale = 1 + abs(offset)
                scale += workspace.polygon_maximum_absolute
                redundant_row = (
                    workspace.polygon_minimum + offset >= 32 * np.finfo(float).eps * scale
                )
        if redundant_row:
            redundant += 1
            continue
        retained.append(AffineConstraint(normal, offset, f"{label}:cycle:{number}", "wall"))
    # With no retained rows the complete domain is exactly the polygon already
    # computed above; rebuilding it cannot change the admission result.
    from ._constraint_rows import ConstructionRows, ConstructionRowSpan

    complete = (
        (
            existing + retained
            if isinstance(existing, (ConstructionRows, ConstructionRowSpan))
            else [*existing, *retained]
        )
        if retained
        else existing
    )
    admitted = bool(len(polygon)) if not retained else bool(len(feasible_polygon(box, complete)))
    return CycleChoice(certificate, admitted, tuple(retained), redundant_rows=redundant)


def static_wall_endpoint_rows(period, endpoint, box, existing, margin, label, *, workspace=None):
    """Use endpoint input rows while retaining the original physical period."""
    from dataclasses import replace

    if not period.admissible or not endpoint.admissible:
        return CycleChoice(period, False, endpoint_certificate=endpoint)
    strengthened = replace(period, rows=tuple(row.allocation_row for row in endpoint.rows))
    allocated = static_period_rows(strengthened, box, existing, margin, label, workspace=workspace)
    return replace(allocated, certificate=period, endpoint_certificate=endpoint)


def _closest_axis(states, shapes):
    """Vertex-to-edge closest-point axis, also covering diagonal corner gaps."""
    vertices = [
        shape.corners(state.q)[[0, 1, 3, 2]] for state, shape in zip(states, shapes, strict=True)
    ]
    candidates = []
    for owner in range(2):
        for vertex in range(4):
            point = vertices[owner][vertex]
            for edge in range(4):
                start = vertices[1 - owner][edge]
                direction = vertices[1 - owner][(edge + 1) % 4] - start
                fraction = np.clip(
                    float((point - start) @ direction / (direction @ direction)), 0, 1
                )
                closest = start + fraction * direction
                delta = closest - point if owner == 0 else point - closest
                candidates.append((float(delta @ delta), owner, vertex, edge, delta))
    distance, _, _, _, delta = min(candidates, key=lambda item: (round(item[0], 14), *item[1:4]))
    return None if distance <= 0 else delta / np.sqrt(distance)


def cycle_axes(states, shapes):
    """Semantic body-axis order resolves equal gaps; a closest axis is fallback."""
    axes = sat_axes(states)
    vertices = [shape.corners(state.q) for state, shape in zip(states, shapes, strict=True)]
    delta = states[1].q[:2] - states[0].q[:2]
    candidates = []
    for number, axis in enumerate(axes):
        axis = axis if axis @ delta >= 0 else -axis
        gap = float(np.min(vertices[1] @ axis) - np.max(vertices[0] @ axis))
        candidates.append((gap, number, axis))
    emitted = []
    for _, _, axis in sorted(candidates, key=lambda item: (-round(item[0], 10), item[1])):
        if any(abs(float(axis @ previous)) > 1 - 1e-12 for previous in emitted):
            continue
        emitted.append(axis)
        yield axis
    closest = _closest_axis(states, shapes)
    if closest is not None and not any(
        abs(float(closest @ previous)) > 1 - 1e-12 for previous in emitted
    ):
        yield closest


def _pair_axes(states, shapes, cached_axis=None, axis=None, axis_source=None):
    """Try current geometry first, retaining the same oriented history last.

    Keeping a longitudinal history first can prevent two laterally separated
    bodies from exchanging longitudinal order. History preserves a qualified
    fallback function; it does not reserve that function as the preferred axis.
    """
    cached = None if cached_axis is None else np.asarray(cached_axis, dtype=float)
    if cached is not None and cached @ (states[1].q[:2] - states[0].q[:2]) <= 0:
        cached = None  # Never flip the previously certified function's sign.
    if axis is not None:
        # A nearby current axis is not a history event. The caller that chose
        # this fixed axis carries its source through the complete recheck.
        yield "current" if axis_source is None else axis_source, axis
        return
    for current in cycle_axes(states, shapes):
        yield "current", current
    if cached is not None:
        # Recheck the exact certified axis even when a new body axis is close
        # to it: the endpoint guarantee belongs to this fixed world function.
        yield "history", cached


def static_rectangle_period(
    controller,
    state,
    shape,
    drive,
    obstacle,
    net_box,
    box,
    existing,
    margin,
    *,
    timing=None,
    workspace=None,
):
    from python_sim.dynamics.diff_drive_2nd_order import State

    states = [
        state,
        State(*obstacle.pose, 0.0, 0.0) if workspace is None else workspace.static_state(obstacle),
    ]
    timing = timing or ConstraintTiming(False)
    shapes = [shape, obstacle.shape]
    best = None
    for axis in timing.iterate("geometry", cycle_axes(states, shapes)):
        certificate = timing.call(
            "geometry",
            frozen_axis_cycle_rows,
            states,
            shapes,
            [drive, drive],
            axis,
            controller.geometry.wall_clearance - controller.wall_sampling.reserve,
            controller.stopping.dt,
            [net_box, None],
            static_second=True,
            workspace=workspace,
        )
        choice = static_period_rows(
            certificate, box, existing, margin, obstacle.label, workspace=workspace
        )
        if choice.admitted:
            return choice
        if best is None or (certificate.admissible, certificate.minimum_h) > (
            best.certificate.admissible,
            best.certificate.minimum_h,
        ):
            best = choice
    return best


def recover_static_rectangle(
    controller,
    state,
    shape,
    drive,
    obstacle,
    net_box,
    box,
    existing,
    margin,
    *,
    kinematics=None,
    timing=None,
    diagnostic_key=None,
    workspace=None,
):
    """Try four-vertex braking and period rows on the same frozen axis.

    Call only after all original complete static candidates fail admission on
    the current domain. Earlier entities and parallel rows stay in ``existing``.
    The final all-entity domain must still be checked by the controller.
    """
    if not getattr(controller, "nonrotating_braking_candidates", True):
        if getattr(controller, "_factor_diagnostics", None) is not None:
            controller._factor_diagnostics.skipped(
                diagnostic_key or f"static:{getattr(obstacle, 'label', '?')}",
                "frozen_static_braking_recovery",
            )
        return StaticRecoveryChoice(skip_reason="nonrotating_braking_candidates_disabled")

    from python_sim.dynamics.diff_drive_2nd_order import State

    from .smooth_sat_cbf import frozen_static_vertex_branch

    timing = timing or ConstraintTiming(False)
    states = [state, State(*obstacle.pose, 0.0, 0.0)]
    shapes = [shape, obstacle.shape]
    trials = rejected = 0
    for number, axis in enumerate(timing.iterate("geometry", cycle_axes(states, shapes))):
        trials += 1
        branch = timing.call(
            "geometry",
            frozen_static_vertex_branch,
            state,
            shape,
            drive,
            obstacle,
            axis,
            controller.geometry,
            controller.braking,
            kinematics=kinematics,
            label=f"frozen_axis:{number}",
        )
        state_admitted = all(row.h >= 0 and row.psi1 >= 0 for row in branch.rows)
        diagnostics = getattr(controller, "_factor_diagnostics", None)
        key = diagnostic_key or f"static:{obstacle.label}"
        if diagnostics is not None:
            diagnostics.generated(
                key, branch.label, branch.rows, state_admitted, source="static_recovery"
            )
        if not state_admitted:
            rejected += 1
            continue
        branch_rows = [
            AffineConstraint(
                row.gains[0],
                row.drift
                - margin
                - float(
                    abs(row.gains[0] / drive.parameters.gains) @ drive.parameters.residual_bounds
                ),
                f"{obstacle.label}:{branch.label}:corner:{corner}",
                "wall",
            )
            for corner, row in enumerate(branch.rows)
        ]
        if not len(feasible_polygon(box, [*existing, *branch_rows])):
            if diagnostics is not None:
                diagnostics.domain(key, branch.label, False, stage="braking_prefix")
            continue
        certificate = timing.call(
            "geometry",
            frozen_axis_cycle_rows,
            states,
            shapes,
            [drive, drive],
            axis,
            controller.geometry.wall_clearance - controller.wall_sampling.reserve,
            controller.stopping.dt,
            [net_box, None],
            static_second=True,
            workspace=workspace,
        )
        cycle = static_period_rows(
            certificate,
            box,
            [*existing, *branch_rows],
            margin,
            obstacle.label,
            workspace=workspace,
        )
        if diagnostics is not None:
            diagnostics.domain(key, branch.label, cycle.admitted, stage="complete_static_recovery")
        if cycle.admitted:
            return StaticRecoveryChoice(
                branch, cycle, tuple([*branch_rows, *cycle.rows]), trials, rejected
            )
    return StaticRecoveryChoice(axis_trials=trials, state_rejections=rejected)


def pair_period_allocation(
    controller,
    first,
    second,
    states,
    net_boxes,
    boxes,
    existing,
    priority,
    *,
    timing=None,
    axis=None,
    cached_axis=None,
    axis_source=None,
    workspace=None,
):
    """Allocate non-redundant joint rows after all previously accepted entities."""
    i, j = first, second
    timing = timing or ConstraintTiming(False)
    polygons = [feasible_polygon(boxes[k], existing[k]) for k in (i, j)]
    margins = [
        controller.robustness.margin(
            boxes[k], controller.stopping.dt, fixed_k2=controller.braking.k2
        )
        for k in (i, j)
    ]
    best = None
    axes = _pair_axes(
        [states[i], states[j]],
        [controller.shapes[i], controller.shapes[j]],
        cached_axis,
        axis,
        axis_source,
    )
    for axis_source, axis in timing.iterate("geometry", axes):
        certificate = timing.call(
            "geometry",
            frozen_axis_cycle_rows,
            [states[i], states[j]],
            [controller.shapes[i], controller.shapes[j]],
            [controller.drives[i], controller.drives[j]],
            axis,
            controller.geometry.pair_clearance - controller.pair_sampling_reserve,
            controller.stopping.dt,
            [net_boxes[i], net_boxes[j]],
            workspace=workspace,
        )
        endpoint = None
        evaluations = certificate.rows
        if controller.pair_braking_continuation:
            from .pair_braking_continuation import pair_endpoint_certificate

            endpoint = timing.call(
                "geometry",
                pair_endpoint_certificate,
                certificate,
                [states[i], states[j]],
                [controller.shapes[i], controller.shapes[j]],
                [controller.drives[i], controller.drives[j]],
                [net_boxes[i], net_boxes[j]],
                controller.pair_sampling_reserve,
                controller.braking,
                controller.pose_error_bounds,
            )
            evaluations = tuple(row.allocation_row for row in endpoint.rows)
        if not certificate.admissible or (endpoint is not None and not endpoint.admissible):
            choice = CycleChoice(
                certificate, False, endpoint_certificate=endpoint, axis_source=axis_source
            )
        else:
            retained = []
            for evaluation in evaluations:
                normals, offset = evaluation.gains, evaluation.drift - sum(margins)
                if all(len(polygon) for polygon in polygons):
                    if workspace is None:
                        lower = offset + sum(
                            float(np.min(polygon @ normal))
                            for polygon, normal in zip(polygons, normals, strict=True)
                        )
                        guard = _guard(offset, normals, polygons)
                    else:
                        lower_sum, scale = 0, 1 + abs(offset)
                        for polygon, normal in zip(polygons, normals, strict=True):
                            workspace.project_polygon(polygon, normal)
                            lower_sum += workspace.polygon_minimum
                            scale += workspace.polygon_maximum_absolute
                        lower = offset + lower_sum
                        guard = 32 * np.finfo(float).eps * scale
                    if lower >= guard:
                        continue
                retained.append(evaluation)
            if retained:
                group, admitted, _, _ = allocate_row_group(
                    retained,
                    boxes[i],
                    boxes[j],
                    static_i=existing[i],
                    static_j=existing[j],
                    priority=priority,
                    fixed_k2=controller.braking.k2,
                    dt=controller.stopping.dt,
                    bounds_i=controller.robustness,
                    bounds_j=controller.robustness,
                    # E,Q in these period rows already cover the execution residual.
                    residual_i=(0.0, 0.0),
                    residual_j=(0.0, 0.0),
                    label=f"pair:{i}:{j}:cycle",
                    project=controller.capability_projection,
                    **controller.capability_options(existing[i], existing[j]),
                )
            else:
                group, admitted = (), all(len(polygon) for polygon in polygons)
            choice = CycleChoice(
                certificate,
                bool(admitted),
                allocations=group,
                redundant_rows=len(certificate.rows) - len(retained),
                evaluations=tuple(retained),
                endpoint_certificate=endpoint,
                axis_source=axis_source,
            )
        if choice.admitted:
            return choice
        if best is None or (certificate.admissible, certificate.minimum_h) > (
            best.certificate.admissible,
            best.certificate.minimum_h,
        ):
            best = choice
    return best


def recover_pair_rectangle(
    controller,
    first,
    second,
    states,
    net_boxes,
    boxes,
    existing,
    priority,
    *,
    kinematics=None,
    timing=None,
    cached_axis=None,
    workspace=None,
):
    """Try complete fixed-axis braking and hold groups after original failure.

    No current ``h`` or ``psi1`` admission is relaxed. The full prefix includes
    static entities and all earlier physical neighbors; successful candidates
    still need the controller's final all-neighbor domain and applied-input
    checks. A state already outside every braking candidate is left rejected.
    """
    if not getattr(controller, "nonrotating_braking_candidates", True):
        if getattr(controller, "_factor_diagnostics", None) is not None:
            controller._factor_diagnostics.skipped(
                f"pair:{first}:{second}", "frozen_pair_braking_recovery"
            )
        return PairRecoveryChoice(skip_reason="nonrotating_braking_candidates_disabled")

    from .smooth_sat_cbf import frozen_pair_vertex_branch

    timing = timing or ConstraintTiming(False)
    pair = (first, second)
    pair_states = [states[k] for k in pair]
    pair_shapes = [controller.shapes[k] for k in pair]
    pair_drives = [controller.drives[k] for k in pair]
    trials = rejected = order_attempts = 0
    last_order_recovery = _GroupOrderRecovery()
    qualified = []
    axes = _pair_axes(pair_states, pair_shapes, cached_axis)
    for number, (axis_source, axis) in enumerate(timing.iterate("geometry", axes)):
        trials += 1
        branch = timing.call(
            "geometry",
            frozen_pair_vertex_branch,
            pair_states,
            pair_shapes,
            pair_drives,
            axis,
            controller.geometry,
            controller.braking,
            kinematics=kinematics,
            label="frozen_history" if axis_source == "history" else f"frozen_axis:{number}",
        )
        state_admitted = all(row.h >= 0 and row.psi1 >= 0 for row in branch.rows)
        diagnostics = getattr(controller, "_factor_diagnostics", None)
        key = f"pair:{first}:{second}"
        if diagnostics is not None:
            diagnostics.generated(
                key, branch.label, branch.rows, state_admitted, source=axis_source
            )
        if not state_admitted:
            rejected += 1
            continue
        qualified.append((branch, axis, axis_source))
        group, admitted, _, _ = timing.call(
            "responsibility",
            allocate_row_group,
            branch.rows,
            boxes[first],
            boxes[second],
            static_i=existing[first],
            static_j=existing[second],
            priority=priority,
            fixed_k2=controller.braking.k2,
            dt=controller.stopping.dt,
            bounds_i=controller.robustness,
            bounds_j=controller.robustness,
            residual_i=pair_drives[0].parameters.residual_bounds,
            residual_j=pair_drives[1].parameters.residual_bounds,
            input_gains_i=pair_drives[0].parameters.gains,
            input_gains_j=pair_drives[1].parameters.gains,
            label=f"pair:{first}:{second}:{branch.label}",
            project=controller.capability_projection,
            **controller.capability_options(existing[first], existing[second]),
        )
        if diagnostics is not None and not admitted:
            diagnostics.domain(key, branch.label, False, stage="braking_prefix")
        if admitted:
            prefix = list(existing)
            prefix[first] = [*existing[first], *(allocation.row_i for allocation in group)]
            prefix[second] = [*existing[second], *(allocation.row_j for allocation in group)]
            cycle = pair_period_allocation(
                controller,
                first,
                second,
                states,
                net_boxes,
                boxes,
                prefix,
                priority,
                timing=timing,
                axis=axis,
                cached_axis=cached_axis,
                axis_source=axis_source,
                workspace=workspace,
            )
            if diagnostics is not None:
                diagnostics.domain(
                    key, branch.label, cycle.admitted, stage="complete_pair_recovery"
                )
            if cycle.admitted:
                return PairRecoveryChoice(
                    branch,
                    cycle,
                    group + cycle.allocations,
                    trials,
                    rejected,
                )
    # Preserve every original candidate success, including a later axis. Only
    # complete failure of that unchanged loop enables the second allocation pass.
    if controller.pair_braking_continuation and controller.capability_projection:
        for branch, axis, axis_source in qualified:
            order_recovery = _recover_complete_pair_group_order(
                controller,
                pair,
                states,
                net_boxes,
                boxes,
                existing,
                priority,
                branch,
                axis,
                axis_source,
                timing,
                workspace=workspace,
            )
            order_attempts += order_recovery.attempts
            if order_recovery.attempts:
                last_order_recovery = order_recovery
            if order_recovery.restored is not None:
                cycle, group = order_recovery.restored
                return PairRecoveryChoice(
                    branch=branch,
                    cycle=cycle,
                    allocations=group,
                    axis_trials=trials,
                    state_rejections=rejected,
                    group_order_attempts=order_attempts,
                    group_order_blocker=order_recovery.first_blocker,
                    group_order=order_recovery.order,
                    group_order_accepted=True,
                    group_order_axis_attempts=order_recovery.attempts,
                    group_order_blockers=order_recovery.blockers,
                    group_order_terminal_blocker=order_recovery.terminal_blocker,
                    group_order_stop_reason=order_recovery.stop_reason,
                )
        # A witness may not replace any successful original axis or ordered
        # recovery. Enable it only after both complete old passes have failed.
        witness_attempts, last_witness = 0, None
        for branch, axis, axis_source in qualified:
            cycle, witness = _recover_complete_pair_group_witness(
                controller,
                pair,
                states,
                net_boxes,
                boxes,
                existing,
                priority,
                branch,
                axis,
                axis_source,
                timing,
                workspace=workspace,
            )
            witness_attempts += 1
            last_witness = witness
            if cycle is not None and witness.admitted:
                return PairRecoveryChoice(
                    branch=branch,
                    cycle=cycle,
                    allocations=witness.allocations,
                    axis_trials=trials,
                    state_rejections=rejected,
                    group_order_attempts=order_attempts,
                    group_order_blocker=last_order_recovery.first_blocker,
                    group_order=last_order_recovery.order,
                    group_order_axis_attempts=last_order_recovery.attempts,
                    group_order_blockers=last_order_recovery.blockers,
                    group_order_terminal_blocker=last_order_recovery.terminal_blocker,
                    group_order_stop_reason=last_order_recovery.stop_reason,
                    witness=witness,
                    witness_attempts=witness_attempts,
                )
    else:
        witness_attempts, last_witness = 0, None
    return PairRecoveryChoice(
        axis_trials=trials,
        state_rejections=rejected,
        group_order_attempts=order_attempts,
        group_order_blocker=last_order_recovery.first_blocker,
        group_order=last_order_recovery.order,
        group_order_axis_attempts=last_order_recovery.attempts,
        group_order_blockers=last_order_recovery.blockers,
        group_order_terminal_blocker=last_order_recovery.terminal_blocker,
        group_order_stop_reason=last_order_recovery.stop_reason,
        witness=last_witness,
        witness_attempts=witness_attempts,
    )


def _recover_complete_pair_group_witness(
    controller,
    pair,
    states,
    net_boxes,
    boxes,
    existing,
    priority,
    branch,
    axis,
    axis_source,
    timing,
    *,
    workspace=None,
):
    """Use the complete unchanged braking/endpoint group for one shared input."""
    from .decoupled_responsibility import WitnessResponsibilityCandidate
    from .pair_braking_continuation import pair_endpoint_certificate

    i, j = pair
    pair_states = [states[k] for k in pair]
    pair_shapes = [controller.shapes[k] for k in pair]
    pair_drives = [controller.drives[k] for k in pair]
    pair_boxes = [net_boxes[k] for k in pair]
    certificate = timing.call(
        "geometry",
        frozen_axis_cycle_rows,
        pair_states,
        pair_shapes,
        pair_drives,
        axis,
        controller.geometry.pair_clearance - controller.pair_sampling_reserve,
        controller.stopping.dt,
        pair_boxes,
        workspace=workspace,
    )
    endpoint = timing.call(
        "geometry",
        pair_endpoint_certificate,
        certificate,
        pair_states,
        pair_shapes,
        pair_drives,
        pair_boxes,
        controller.pair_sampling_reserve,
        controller.braking,
        controller.pose_error_bounds,
    )
    if not certificate.admissible or not endpoint.admissible:
        return None, WitnessResponsibilityCandidate(status="complete_certificate_not_admissible")
    period_rows = tuple(row.allocation_row for row in endpoint.rows)
    evaluations = branch.rows + period_rows
    extras = [
        [
            float(abs(row.gains[r] / drive.parameters.gains) @ drive.parameters.residual_bounds)
            for r, drive in enumerate(pair_drives)
        ]
        for row in branch.rows
    ] + [[0.0, 0.0] for _ in period_rows]
    candidate = timing.call(
        "responsibility",
        allocate_witness_row_group,
        evaluations,
        boxes[i],
        boxes[j],
        static_i=existing[i],
        static_j=existing[j],
        priority=priority,
        fixed_k2=controller.braking.k2,
        dt=controller.stopping.dt,
        bounds_i=controller.robustness,
        bounds_j=controller.robustness,
        extra_margins=extras,
        label=f"pair:{i}:{j}:complete_order",
        **(
            controller.capability_options(existing[i], existing[j])
            if hasattr(controller, "capability_options")
            else {}
        ),
    )
    if getattr(controller, "_factor_diagnostics", None) is not None:
        controller._factor_diagnostics.domain(
            f"pair:{i}:{j}", branch.label, candidate.admitted, stage="complete_group_witness"
        )
    if not candidate.admitted:
        return None, candidate
    return CycleChoice(
        certificate,
        True,
        allocations=candidate.allocations[len(branch.rows) :],
        evaluations=period_rows,
        endpoint_certificate=endpoint,
        axis_source=axis_source,
    ), candidate


def _recover_complete_pair_group_order(
    controller,
    pair,
    states,
    net_boxes,
    boxes,
    existing,
    priority,
    branch,
    axis,
    axis_source,
    timing,
    *,
    workspace=None,
):
    """Reallocate all braking/endpoint rows from the unchanged pair prefix.

    Canonical order is attempted first. Each newly encountered first blocking
    original row joins a stable prefix; the rest retain canonical order. Every
    attempt starts from the unchanged full entity prefix. A repeated blocker,
    empty original prefix or unidentified interval failure stops the search,
    so N rows permit at most N+1 attempts. Finite rejection is not a joint
    infeasibility proof. Any original candidate success skips this second pass.
    """
    if not getattr(controller, "nonrotating_braking_candidates", True):
        return _GroupOrderRecovery(stop_reason="nonrotating_braking_candidates_disabled")

    from .pair_braking_continuation import pair_endpoint_certificate

    i, j = pair
    pair_states = [states[k] for k in pair]
    pair_shapes = [controller.shapes[k] for k in pair]
    pair_drives = [controller.drives[k] for k in pair]
    pair_boxes = [net_boxes[k] for k in pair]
    certificate = timing.call(
        "geometry",
        frozen_axis_cycle_rows,
        pair_states,
        pair_shapes,
        pair_drives,
        axis,
        controller.geometry.pair_clearance - controller.pair_sampling_reserve,
        controller.stopping.dt,
        pair_boxes,
        workspace=workspace,
    )
    endpoint = timing.call(
        "geometry",
        pair_endpoint_certificate,
        certificate,
        pair_states,
        pair_shapes,
        pair_drives,
        pair_boxes,
        controller.pair_sampling_reserve,
        controller.braking,
        controller.pose_error_bounds,
    )
    if not certificate.admissible or not endpoint.admissible:
        return _GroupOrderRecovery()
    period_rows = tuple(row.allocation_row for row in endpoint.rows)
    evaluations = branch.rows + period_rows
    # Original HOCBF rows still need the acceleration-error margin. The
    # period/endpoint rows already carry E,Qh,Qd and receive no second copy.
    extras = [
        [
            float(abs(row.gains[r] / drive.parameters.gains) @ drive.parameters.residual_bounds)
            for r, drive in enumerate(pair_drives)
        ]
        for row in branch.rows
    ] + [[0.0, 0.0] for _ in period_rows]
    options = dict(
        static_i=existing[i],
        static_j=existing[j],
        priority=priority,
        fixed_k2=controller.braking.k2,
        dt=controller.stopping.dt,
        bounds_i=controller.robustness,
        bounds_j=controller.robustness,
        extra_margins=extras,
        label=f"pair:{i}:{j}:complete_order",
        **controller.capability_options(existing[i], existing[j]),
    )
    canonical = tuple(range(len(evaluations)))
    blockers, order, attempts = (), canonical, 0
    prefix_nonempty = None
    while True:
        group, admitted, _, _ = timing.call(
            "responsibility",
            allocate_row_group,
            evaluations,
            boxes[i],
            boxes[j],
            row_order=order,
            **options,
        )
        attempts += 1
        if getattr(controller, "_factor_diagnostics", None) is not None:
            controller._factor_diagnostics.domain(
                f"pair:{i}:{j}",
                branch.label,
                admitted,
                stage=f"complete_group_order_attempt:{attempts}",
            )
        if admitted:
            cycle = CycleChoice(
                certificate,
                True,
                allocations=group[len(branch.rows) :],
                evaluations=period_rows,
                endpoint_certificate=endpoint,
                axis_source=axis_source,
            )
            return _GroupOrderRecovery((cycle, group), attempts, blockers, order, -1, "accepted")
        if prefix_nonempty is None:
            prefix_nonempty = all(len(feasible_polygon(boxes[k], list(existing[k]))) for k in pair)
        if not prefix_nonempty:
            return _GroupOrderRecovery(
                attempts=attempts, blockers=blockers, order=order, stop_reason="empty_prefix"
            )
        # Allocations return in canonical order, while a failed earlier row
        # marks later diagnostic intervals empty. Inspect execution order to
        # identify the first real conflict, not the smallest returned row ID.
        blocker = next((k for k in order if not group[k].interval.feasible), -1)
        if blocker < 0 or (
            group[blocker].parallel_box_fallback_i or group[blocker].parallel_box_fallback_j
        ):
            return _GroupOrderRecovery(
                attempts=attempts,
                blockers=blockers,
                order=order,
                stop_reason="no_interval_blocker",
            )
        if blocker in blockers:
            return _GroupOrderRecovery(
                attempts=attempts,
                blockers=blockers,
                order=order,
                terminal_blocker=blocker,
                stop_reason="repeated_blocker",
            )
        blockers = (*blockers, blocker)
        order = (*blockers, *(k for k in canonical if k not in blockers))
