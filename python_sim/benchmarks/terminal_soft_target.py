"""Opt-in, frozen-jet terminal soft target in the unchanged complete QP domain.

This helper never integrates, resets a state, predicts a successor, or adds a
hard row.  Real next-stop and HOLD acceptance belongs to the isolated audit.
Unsupported or rejected candidates retain the existing one-step-rest target.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from python_sim.core._polytope import feasible_polygon
from python_sim.core.lexicographic_hocbf_qp import LexicographicQP
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryEvaluation,
    alpha_brk,
    alpha_brk_prime,
    braking_hocbf,
    corner_wall_constraints,
    fast_corner_wall_rows,
    wall_geometry,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters


def _polygon_tolerance(row, polygon):
    return 2e-13 * (
        1 + abs(row.offset) + np.linalg.norm(row.normal) * abs(polygon).max()
    )


def _wall_jets(controller, states, modes, snapshot, index):
    """Rebuild and bind original corner jets to their complete snapshot rows."""
    from python_sim.controller import wall_row_publication

    if not getattr(controller, "four_vertex_wall_braking", True):
        return _smooth_wall_jets(controller, states, modes, snapshot, index)
    braking_count = 4 if controller.four_vertex_wall_braking else 1
    state, drive, shape = states[index], controller.drives[index], controller.shapes[index]
    net_box = net_input_box(state, modes[index], drive, controller.stopping)
    margin = controller.robustness.margin(
        snapshot.boxes[index], controller.stopping.dt, fixed_k2=controller.braking.k2, share=1
    )
    active = list(
        {
            wall.label: wall
            for wall in (
                *controller.walls,
                *([] if controller.sampled_separation else controller.world.parallel_faces(state)),
            )
        }.values()
    )
    actual = {
        row.label: row
        for row in snapshot.rows[index]
        if row.family == "wall" and row.label.startswith("wall:c")
        and row.label.removeprefix("wall:c").isdecimal()
    }
    reconstructed, jets, offset = [], [], 0
    for wall in active:
        group = corner_wall_constraints(
            state,
            drive,
            wall,
            shape,
            controller.geometry,
            controller.braking,
            margin,
            controller.wall_sampling,
            net_box,
        )
        values, gradients, angular_hessians = fast_corner_wall_rows(
            state.q,
            wall.normal,
            wall.offset,
            shape.half_length,
            shape.half_width,
            controller.geometry.wall_clearance,
        )
        published = wall_row_publication(
            group, wall, controller.stopping.dt,
            controller.sampled_separation, controller.sampled_wall_braking, braking_count,
        )
        for ordinal, expected in enumerate(published):
            label = f"wall:c{offset + ordinal}"
            row = actual.get(label)
            if row is None:
                raise ValueError("original_complete_corner_group_missing")
            # Compare the affine functions over the complete original raw box.
            vertices = snapshot.boxes[index].vertices()
            differences = vertices @ (row.normal - expected.normal) + row.offset - expected.offset
            if np.max(abs(differences)) > _polygon_tolerance(row, vertices):
                raise ValueError("original_complete_corner_group_not_bound_to_frozen_jets")
            reconstructed.append(label)
            if not controller.sampled_wall_braking and ordinal < braking_count:
                position = ordinal
                hessian = np.zeros((3, 3))
                hessian[2, 2] = angular_hessians[position]
                geometry = GeometryEvaluation(float(values[position]), gradients[position], hessian)
                evaluation = braking_hocbf(geometry, [state], [drive], controller.braking)
                jets.append(
                    {
                        "key": (wall.label, position),
                        "label": label,
                        "row": row,
                        "h": evaluation.h,
                        "hdot": evaluation.hdot,
                        "lf2": evaluation.lf2,
                        "raw_gain": evaluation.gains[0],
                    }
                )
        offset += len(published)
    if set(actual) != set(reconstructed):
        raise ValueError("original_complete_corner_group_has_unbound_rows")
    return jets, net_box


def _smooth_wall_jets(controller, states, modes, snapshot, index):
    """Bind the actual scalar wall jet and the unchanged remainder row group."""
    from python_sim.controller import wall_row_publication

    braking_count = 1
    state, drive, shape = states[index], controller.drives[index], controller.shapes[index]
    net_box = net_input_box(state, modes[index], drive, controller.stopping)
    margin = controller.robustness.margin(
        snapshot.boxes[index], controller.stopping.dt, fixed_k2=controller.braking.k2, share=1
    )
    active = list(
        {
            wall.label: wall
            for wall in (
                *controller.walls,
                *([] if controller.sampled_separation else controller.world.parallel_faces(state)),
            )
        }.values()
    )
    actual = {
        row.label: row
        for row in snapshot.rows[index]
        if row.family == "wall" and row.label.startswith("wall:c")
        and row.label.removeprefix("wall:c").isdecimal()
    }
    reconstructed, jets, offset = [], [], 0
    for wall in active:
        group = corner_wall_constraints(
            state,
            drive,
            wall,
            shape,
            controller.geometry,
            controller.braking,
            margin,
            controller.wall_sampling,
            net_box,
            four_vertex_braking=False,
        )
        published = wall_row_publication(
            group, wall, controller.stopping.dt,
            controller.sampled_separation, controller.sampled_wall_braking, braking_count,
        )
        for ordinal, expected in enumerate(published):
            label = f"wall:c{offset + ordinal}"
            row = actual.get(label)
            if row is None:
                raise ValueError("actual_complete_smooth_wall_group_missing")
            vertices = snapshot.boxes[index].vertices()
            difference = vertices @ (row.normal - expected.normal) + row.offset - expected.offset
            if np.max(abs(difference)) > _polygon_tolerance(row, vertices):
                raise ValueError("actual_smooth_wall_group_not_bound_to_frozen_jets")
            reconstructed.append(label)
            if not controller.sampled_wall_braking and ordinal < braking_count:
                evaluation = braking_hocbf(
                    wall_geometry(state.q, wall, shape, controller.geometry),
                    [state],
                    [drive],
                    controller.braking,
                )
                jets.append(
                    {
                        "key": (wall.label, "smooth_support"),
                        "label": label,
                        "row": row,
                        "h": evaluation.h,
                        "hdot": evaluation.hdot,
                        "lf2": evaluation.lf2,
                        "raw_gain": evaluation.gains[0],
                    }
                )
        offset += len(published)
    if set(actual) != set(reconstructed):
        raise ValueError("actual_complete_smooth_wall_group_has_unbound_rows")
    return jets, net_box


def _ray_interval(box, rows, raw0, raw_direction, net_box, net0, net_direction):
    """Intersect the soft ray with every original box and affine halfspace."""
    halfspaces = []
    for coordinate in range(2):
        halfspaces.extend(
            (
                (f"raw_lower:{coordinate}", raw0[coordinate] - box.lower[coordinate], raw_direction[coordinate]),
                (f"raw_upper:{coordinate}", box.upper[coordinate] - raw0[coordinate], -raw_direction[coordinate]),
                (f"net_lower:{coordinate}", net0[coordinate] - net_box.lower[coordinate], net_direction[coordinate]),
                (f"net_upper:{coordinate}", net_box.upper[coordinate] - net0[coordinate], -net_direction[coordinate]),
            )
        )
    halfspaces.extend((row.label, row.residual(raw0), float(row.normal @ raw_direction)) for row in rows)
    lower, upper, lower_source, upper_source = 0.0, math.inf, "nonnegative_lambda", None
    for label, intercept, slope in halfspaces:
        if not math.isfinite(intercept) or not math.isfinite(slope):
            raise ValueError("nonfinite_original_ray_halfspace")
        if slope > 0 and -intercept / slope > lower:
            lower, lower_source = -intercept / slope, label
        elif slope < 0 and -intercept / slope < upper:
            upper, upper_source = -intercept / slope, label
        elif slope == 0 and intercept < 0:
            raise ValueError(f"constant_original_ray_halfspace:{label}")
    if not lower <= upper or not math.isfinite(upper):
        raise ValueError("complete_original_soft_ray_empty_or_unbounded")
    return lower, upper, lower_source, upper_source


def _surrogate(z, h, hdot, braking, dt):
    endpoint_speed = 2 * (z - h) / dt - hdot
    return (
        (alpha_brk_prime(z, braking) + braking.k2 - 1 / dt) * endpoint_speed
        + braking.k2 * alpha_brk(z, braking)
    )


def _surrogate_prime(z, h, hdot, braking, dt):
    p, k = 2 / dt, braking.k2 - 1 / dt
    coefficient = math.sqrt(braking.eta * braking.a_eff / 2)
    chi, y = p * (braking.epsilon_h + h) + hdot, math.sqrt(z + braking.epsilon_h)
    return coefficient * ((p + 2 * braking.k2) / (2 * y) + chi / (2 * y**3)) + p * k


def _first_root(base, maximum, h, hdot, goal, braking, dt):
    """First adjacent-binary64 bracket on the provable increasing concave part."""
    chi = 2 * (braking.epsilon_h + h) / dt + hdot
    if (
        not all(math.isfinite(value) for value in (base, maximum, h, hdot, goal))
        or not 0 <= base <= maximum
        or chi < 0
        or braking.k2 - 1 / dt >= 0
        or _surrogate_prime(base, h, hdot, braking, dt) <= 0
    ):
        raise ValueError("strict_concave_increasing_original_surrogate_branch_not_established")
    peak = maximum
    peak_bracket = [maximum, maximum]
    if _surrogate_prime(maximum, h, hdot, braking, dt) < 0:
        low, high = base, maximum
        while True:
            middle = low + (high - low) / 2
            if not low < middle < high:
                break
            if _surrogate_prime(middle, h, hdot, braking, dt) > 0:
                low = middle
            else:
                high = middle
        peak, peak_bracket = low, [low, high]
    if _surrogate(peak, h, hdot, braking, dt) < goal:
        raise ValueError("original_surrogate_goal_above_complete_ray_or_peak")
    low, high = base, peak
    if _surrogate(base, h, hdot, braking, dt) >= goal:
        high = base
    else:
        while True:
            middle = low + (high - low) / 2
            if not low < middle < high:
                break
            if _surrogate(middle, h, hdot, braking, dt) < goal:
                low = middle
            else:
                high = middle
    if (
        _surrogate_prime(high, h, hdot, braking, dt) <= 0
        or _surrogate(high, h, hdot, braking, dt) < goal
    ):
        raise ValueError("first_binary64_root_failed_original_surrogate_gate")
    return high, {
        "base_h_m": base,
        "maximum_h_from_complete_ray_m": maximum,
        "peak_h_bracket_m": peak_bracket,
        "root_h_bracket_m": [low, high],
        "root_residual_bracket_mps2": [_surrogate(z, h, hdot, braking, dt) for z in (low, high)],
        "goal_mps2": goal,
        "root_derivative_s_inv2": _surrogate_prime(high, h, hdot, braking, dt),
    }


def finite_inward_soft_target(controller, states, requested_modes, candidate_modes, original, candidate, index):
    """Return (raw nominal, matched reference, diagnostics), or a rejection."""
    from python_sim.controller import DistributedSafetyFilter

    record = {"attempted": True, "accepted": False, "reason": None}
    try:
        if (
            type(controller) is not DistributedSafetyFilter
            or type(controller.solver) is not LexicographicQP
            or type(controller.braking) is not BrakingParameters
            or controller.linear_stopping is not None
            or not controller.corner_wall_cbf
            or not controller.sampled_separation
            or not controller.pair_braking_continuation
            or any(type(drive) is not DifferentialDrive or drive._custom_damping is not None for drive in controller.drives)
            or any(type(drive.parameters) is not DriveParameters for drive in controller.drives)
            or any(np.any(drive.parameters.residual_bounds != 0) for drive in controller.drives)
        ):
            raise ValueError("unsupported_controller_drive_barrier_or_residual_model")
        if requested_modes[index] not in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP):
            raise ValueError("request_not_original_stop_mode")
        if candidate_modes[index] != (
            MotionMode.CRUISE if requested_modes[index] == MotionMode.YIELD_BRAKE else MotionMode.YIELD_REV_CRUISE
        ):
            raise ValueError("candidate_not_original_compatible_running_mode")
        state, drive, dt = states[index], controller.drives[index], controller.stopping.dt
        net0 = -state.nu / dt
        raw0 = drive.raw_control(state.nu, net0)
        original_net = net_input_box(state, requested_modes[index], drive, controller.stopping)
        if (
            not np.array_equal(original_net.lower, original_net.upper)
            or not np.array_equal(original_net.lower, net0)
            or not np.array_equal(original.boxes[index].lower, original.boxes[index].upper)
            or not np.array_equal(original.boxes[index].lower, raw0)
        ):
            raise ValueError("original_two_channel_stop_not_singleton_exact_capture")
        if len(feasible_polygon(original.boxes[index], [r for r in original.rows[index] if r.family in ("wall", "parallel")])):
            raise ValueError("original_static_stop_precheck_still_accepts")
        from python_sim.core.static_distance_filter import static_coverage_complete

        expected_pairs = set(combinations(range(len(states)), 2))
        if (
            not static_coverage_complete(controller, candidate, len(states))
            or set(candidate.pair_cycle_certificates) != expected_pairs
            or candidate.pair_observation_context is None
            or candidate.pair_observation_context.history_status not in ("initial", "accepted_previous_epoch")
            or any(choice.endpoint_certificate is None or not choice.endpoint_certificate.admissible or len(choice.endpoint_certificate.rows) != 16 for choice in candidate.pair_cycle_certificates.values())
        ):
            raise ValueError("complete_original_entity_period_endpoint_or_history_coverage_missing")
        if (
            not all(len(feasible_polygon(box, rows)) for box, rows in zip(candidate.boxes, candidate.rows, strict=True))
            or not all(choice.admitted and choice.certificate.admissible for choice in (*candidate.static_cycle_certificates.values(), *candidate.pair_cycle_certificates.values()))
            or not all(certificate.admissible for certificate in candidate.inactive_static_certificates.values())
        ):
            raise ValueError("original_complete_running_candidate_not_accepted")
        original_jets, _ = _wall_jets(controller, states, requested_modes, original, index)
        candidate_jets, net_box = _wall_jets(controller, states, candidate_modes, candidate, index)
        by_key = {jet["key"]: jet for jet in original_jets}
        negative = []
        for jet in candidate_jets:
            source = by_key.get(jet["key"])
            if source is None or source["h"] != jet["h"]:
                raise ValueError("original_negative_corner_source_not_bound")
            if jet["h"] < 0:
                original_residual = source["row"].residual(raw0)
                if original_residual >= -_polygon_tolerance(source["row"], original.boxes[index].vertices()):
                    raise ValueError("negative_corner_does_not_exclude_original_exact_stop")
                jet = {**jet, "original_exact_stop_residual": original_residual}
                negative.append(jet)
        if not negative:
            raise ValueError("no_negative_original_wall_corner")
        anchor = min(negative, key=lambda jet: (jet["original_exact_stop_residual"], jet["key"]))
        gains = drive.parameters.gains
        g = anchor["row"].normal / gains
        inverse_metric_g = gains**2 * g / np.asarray(controller.solver.parameters.control_weights)
        denominator = float(g @ inverse_metric_g)
        if not math.isfinite(denominator) or denominator <= 0:
            raise ValueError("original_raw_metric_direction_not_defined")
        direction = inverse_metric_g / denominator
        raw_direction = direction / gains
        low, high, low_source, high_source = _ray_interval(
            candidate.boxes[index], candidate.rows[index], raw0, raw_direction, net_box, net0, direction
        )
        record.update(
            anchor=list(anchor["key"]),
            net_direction=direction.tolist(),
            complete_ray_lambda_interval=[low, high],
            complete_ray_bound_sources=[low_source, high_source],
            complete_original_row_count=len(candidate.rows[index]),
            original_raw_weights=list(controller.solver.parameters.control_weights),
        )
        requirements, roots = [], []
        for jet in negative:
            gradient = jet["row"].normal / gains
            support = float(gradient @ direction)
            if not math.isfinite(support) or support <= 0:
                raise ValueError("negative_original_corners_have_no_common_inward_direction")
            curvature = jet["lf2"] - float(gradient @ drive.damping(state.nu))
            maximum = jet["h"] + jet["hdot"] * dt / 2 + (curvature + support * high) * dt**2 / 2
            goal = max(-jet["original_exact_stop_residual"], controller.solver.parameters.feasibility_tolerance)
            target, root = _first_root(max(0.0, -jet["h"]), maximum, jet["h"], jet["hdot"], goal, controller.braking, dt)
            requirement = 2 * (target - jet["h"] - jet["hdot"] * dt / 2) / dt**2 - curvature
            requirements.append((requirement / support, jet, support, curvature, goal))
            roots.append({"wall_corner": list(jet["key"]), "h_target_m": target, **root})
        lam = max(0.0, *(item[0] for item in requirements))
        if not low <= lam <= high:
            raise ValueError("combined_soft_target_outside_complete_original_ray")

        def combined_checks(value):
            checks = []
            for _, jet, support, curvature, goal in requirements:
                z = jet["h"] + jet["hdot"] * dt / 2 + (curvature + support * value) * dt**2 / 2
                residual = _surrogate(z, jet["h"], jet["hdot"], controller.braking, dt)
                derivative = _surrogate_prime(z, jet["h"], jet["hdot"], controller.braking, dt)
                checks.append({"wall_corner": list(jet["key"]), "combined_frozen_endpoint_h_m": z, "surrogate_residual_mps2": residual, "goal_mps2": goal, "derivative_s_inv2": derivative, "passed": z >= max(0.0, -jet["h"]) and residual >= goal and derivative > 0})
            return checks

        # Inverting the adjacent-binary64 h root and evaluating its lambda ray
        # can round back to the h bracket's lower endpoint. Test only lambda's
        # immediately adjacent upper value, never an empirical displacement.
        # The complete ray and every original surrogate gate still apply.
        original_lam = lam
        checks = combined_checks(lam)
        record["first_root_mapped_lambda"] = lam
        record["first_root_mapped_checks"] = checks
        if not all(check["passed"] for check in checks):
            adjacent = math.nextafter(lam, math.inf)
            if not low <= adjacent <= high:
                raise ValueError("adjacent_binary64_soft_ray_value_outside_original_domain")
            adjacent_checks = combined_checks(adjacent)
            record["adjacent_upper_lambda"] = adjacent
            record["adjacent_upper_checks"] = adjacent_checks
            if not all(check["passed"] for check in adjacent_checks):
                raise ValueError("adjacent_binary64_soft_ray_value_failed_original_surrogate_gate")
            lam, checks = adjacent, adjacent_checks
        record["adjacent_binary64_mapping_step_used"] = lam != original_lam
        record["combined_frozen_checks"] = checks
        nominal_net = net0 + lam * direction
        nominal_raw = drive.raw_control(state.nu, nominal_net)
        reference = dt * lam * direction
        record.update(
            lambda_selected=lam,
            roots=roots,
            nominal_net=nominal_net.tolist(),
            nominal_raw=nominal_raw.tolist(),
            matched_reference=reference.tolist(),
        )
        if not candidate.boxes[index].contains(nominal_raw, tolerance=0) or not net_box.contains(nominal_net, tolerance=0):
            raise ValueError("soft_nominal_not_original_raw_and_net_box_member")
        row_residuals = [row.residual(nominal_raw) for row in candidate.rows[index]]
        record["minimum_original_row_residual"] = min(row_residuals)
        if min(row_residuals) < 0:
            raise ValueError("soft_nominal_not_member_of_every_original_hard_row")
        endpoint = state.nu + dt * nominal_net
        lower_v, upper_v = (
            (0.0, controller.stopping.v_max)
            if candidate_modes[index] == MotionMode.CRUISE
            else (controller.stopping.v_min, 0.0)
        )
        omega_max = (
            controller.stopping.omega_max
            if candidate_modes[index] == MotionMode.CRUISE
            else controller.stopping.omega_max_reverse
        )
        if any(not lower_v <= value[0] <= upper_v or abs(value[1]) > omega_max for value in (reference, endpoint)):
            raise ValueError("soft_reference_or_endpoint_not_original_running_mode_member")
        error = state.nu - reference
        clf = float(error @ nominal_net + (error @ error) / 2)
        record["clf_residual"] = clf
        if clf > 0:
            raise ValueError("matched_soft_nominal_failed_original_clf")
        record.update(accepted=True, reason="complete_original_domain_soft_nominal_accepted")
        return nominal_raw, reference, record
    except (ValueError, ArithmeticError, FloatingPointError) as error:
        record["reason"] = str(error)
        return None, None, record
