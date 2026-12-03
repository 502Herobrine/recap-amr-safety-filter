"""Independent Python reconstruction of the native Full pair certificates.

This module runs offline. It keeps the original binary64 formulas, raw input
domains, fixed margins, clipping tolerance and numerical acceptance criteria.
An allocation count is not a geometric coverage certificate: legally redundant
endpoint rows still have to be present in the complete sixteen-corner proof.
"""

from __future__ import annotations

import itertools
import json
import math
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from python_sim.benchmarks.fleet import build_world
from python_sim.core._polytope import feasible_polygon
from python_sim.core.clearance_budget import apply_clearance_budget
from python_sim.core.decoupled_responsibility import RobustnessBounds, allocate_row_group
from python_sim.core.pair_braking_continuation import pair_endpoint_certificate
from python_sim.core.sampled_constraints import (
    cycle_axes,
    static_period_rows,
    static_rectangle_period,
    static_wall_endpoint_rows,
)
from python_sim.core.sampled_separation import frozen_axis_cycle_rows, wall_cycle_rows
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryParameters,
    ParallelParameters,
    Rectangle,
    WallSamplingParameters,
    alpha_brk,
    braking_hocbf,
    certified_pair_branches,
    corner_wall_constraints,
    frozen_pair_vertex_branch,
    frozen_static_vertex_branch,
    fixed_axis_smooth_evaluation,
    pair_geometry,
    parallel_wall_constraints,
    wall_geometry,
    wall_interval_bounds,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters, net_input_box
from python_sim.core.types import AffineConstraint, InputBox
from python_sim.core.wall_braking_continuation import wall_endpoint_certificate
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

EPSILON = np.finfo(float).eps
CORNER_PAIRS = [[first, second] for first in range(4) for second in range(4)]
CYCLE_FIELDS = ("h", "hdot", "lf2", "drift", "gains", "required_acceleration",
                "acceleration_error", "remainder_rate", "dt")


class _InvalidCertificate(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise _InvalidCertificate(reason)


def _slew_reserve(previous, residual, change, dt):
    deficit = np.longdouble(residual) - np.longdouble(previous)
    n = max(np.longdouble(0), np.ceil(deficit / change) - 1)
    return max(0.0, float(dt * n * (deficit - (n + 1) * change / 2)))


def _bisect_budget(function, lo, hi, direction):
    for _ in range(64):
        mid = lo + (hi - lo) / 2
        if (function(mid) >= 0) == (direction > 0):
            hi = mid
        else:
            lo = mid
    return lo, hi


def _viable_interval(velocity, lower, upper, previous, residual, change, dt, interval):
    low_room, high_room = velocity - lower, upper - velocity
    reserve = lambda value: _slew_reserve(value, residual, change, dt)
    _require(low_room + 1e-12 >= reserve(previous) and high_room + 1e-12 >= reserve(-previous),
             "native_actual_velocity_request_outside_slew_continuation_domain")
    lo, hi = max(interval[0], previous - change), min(interval[1], previous + change)
    if lo > hi and lo - hi <= 32 * EPSILON * max(1.0, abs(lo), abs(hi)):
        lo = hi = (lo + hi) / 2
    low = lambda value: low_room + dt * (value - residual) - reserve(value)
    high = lambda value: high_room - dt * (value + residual) - reserve(-value)
    _require(lo <= hi and low(hi) >= -1e-12 and high(lo) >= -1e-12,
             "native_slew_continuation_and_mode_box_empty")
    if low(lo) < 0:
        lo = _bisect_budget(low, lo, hi, 1)[1]
    if high(hi) < 0:
        hi = _bisect_budget(high, lo, hi, -1)[0]
    _require(lo <= hi and low(lo) >= -1e-12 and high(hi) >= -1e-12,
             "native_joint_slew_velocity_continuation_empty")
    return lo, hi


def _capture_interval(velocity, lower, upper, previous, residual, change, dt, authority, tube, stop_rate):
    reserve = lambda value: _slew_reserve(value, residual, change, dt)
    floor = max(tube, .5 * reserve(-max(authority, residual + change)))
    capacity = min(-lower, upper)
    _require(tube > 0 and authority > residual and floor <= capacity + 1e-12 and
             abs(previous) <= authority + 1e-12 and lower - 1e-12 <= velocity <= upper + 1e-12,
             "native_physical_domain_cannot_contain_slew_capture_envelope")
    floor = min(floor, capacity)
    lo, hi = _viable_interval(velocity, lower, upper, previous, residual, change, dt, (-authority, authority))
    low = lambda value: residual * dt + reserve(value) - velocity - dt * value
    high = lambda value: residual * dt + reserve(-value) + velocity + dt * value
    required = lambda value: max(low(value), high(value))
    source = max(floor, reserve(previous) - velocity, reserve(-previous) + velocity)
    if low(lo) > high(lo) and low(hi) < high(hi):
        left, right = _bisect_budget(lambda value: high(value) - low(value), lo, hi, 1)
    else:
        left = right = lo if low(lo) <= high(lo) else hi
    minimum = min(required(left), required(right))
    _require(minimum <= source + 1e-12, "native_slew_capture_has_no_nonexpanding_envelope")
    target = math.nextafter(max(floor, source - min(stop_rate, (authority - residual) / 2) * dt, minimum), math.inf)
    if low(lo) > target:
        lo = _bisect_budget(lambda value: target - low(value), lo, hi, 1)[1]
    if high(hi) > target:
        hi = _bisect_budget(lambda value: target - high(value), lo, hi, -1)[0]
    _require(lo <= hi and required(lo) <= target + 1e-12 and required(hi) <= target + 1e-12,
             "native_slew_capture_endpoint_interval_empty")
    return lo, hi


def _numeric_match(actual, expected, *, floor=1.0):
    """Compare reconstructed coefficients; this never changes a safety test."""
    if np.isscalar(expected) and not math.isfinite(float(expected)):
        return actual is None
    try:
        first, second = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    except (TypeError, ValueError):
        return False
    if first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        return False
    scale = max(floor, float(np.max(abs(first))), float(np.max(abs(second))))
    return bool(np.all(abs(first - second) <= 128 * EPSILON * scale))


def _match(actual, expected, field, *, floor=1.0):
    _require(_numeric_match(actual, expected, floor=floor), "native_certificate_coefficient_mismatch:" + field)


def _affine(record):
    return AffineConstraint(record["normal"], record["offset"], record["label"], record["family"])


def _match_affine(record, expected, field):
    _match(record["normal"], expected.normal, field + ".normal")
    _match(record["offset"], expected.offset, field + ".offset")
    _require(record["label"] == expected.label and record["family"] == expected.family,
             "native_allocation_label_or_family_mismatch:" + field)


def _match_cycle(record, expected, field):
    _require(record["corners"] == list(expected.corners), "native_complete_corner_identity_mismatch:" + field)
    for key in CYCLE_FIELDS:
        _match(record[key], getattr(expected, key), field + "." + key)


def _match_evaluation(record, expected, field, *, cycle=False):
    for key in ("h", "hdot", "lf2", "drift", "gains"):
        _match(record[key], getattr(expected, key), field + "." + key)
    _match(record["psi1"], expected.hdot if cycle else expected.psi1, field + ".psi1")
    _require(record["body_count"] == 2 and record["from_cycle"] is cycle,
             "native_evaluation_kind_mismatch:" + field)
    if cycle:
        _match_cycle(record, expected, field)
    else:
        _require(record["corners"] == [0, 0], "native_braking_metadata_mismatch:" + field)
        for key in ("required_acceleration", "acceleration_error", "remainder_rate", "dt"):
            _match(record[key], 0.0, field + "." + key)


def model_binding(status, config, source_config=None):
    """Bind a declared configuration version to its actual parameter record."""
    try:
        canonical, version = status["model_canonical_json"], status["configuration_version"]
        _require(isinstance(canonical, str) and type(version) is int and 0 <= version < 2**64, "native_configuration_record_missing")
        decoded = json.loads(canonical, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        _require(decoded == (config if source_config is None else source_config),
                 "native_model_bytes_do_not_bind_original_configuration_source")
        aligned = deepcopy({key: value for key, value in decoded.items() if not key.startswith("resolved_")})
        aligned["common"] = apply_clearance_budget(aligned["common"])
        effective = {key: value for key, value in config.items() if not key.startswith("resolved_")}
        # Seed selects a declared disturbance realization; the native control
        # model consumes the observation bounds, not the random generator.
        if "seed" not in aligned.get("observation", {}) and "seed" in effective.get("observation", {}):
            aligned["observation"]["seed"] = effective["observation"]["seed"]
        _require(aligned == effective, "native_source_config_and_resolved_physical_conditions_differ")
        _require(decoded["common"].get("configuration_version", 0) == version, "native_configuration_version_mismatch")
        return version, None
    except (KeyError, TypeError, ValueError) as error:
        return None, str(error)


def audit_native_row_group(inputs, actual, *, witness=False):
    """Audit a preserved row-group fixture without inventing source geometry.

    The warehouse1011/753 artifact contains original raw boxes, 18/17 prefix
    rows and 32 mixed evaluations. Its 67-by-4 witness domain can be audited
    completely; it cannot establish a missing full-state controller snapshot.
    """
    result = {"kind": "original_row_group_without_source_state", "passed": False,
              "failures": [], "source_geometry_reconstructed": False}
    try:
        boxes = [InputBox(**box) for box in inputs["boxes"]]
        prefixes = [[_affine(row) for row in rows] for rows in inputs["prefixes"]]
        evaluations = [SimpleNamespace(gains=np.asarray(row["gains"], dtype=float), drift=float(row["drift"]))
                       for row in inputs["evaluations"]]
        _require(len(boxes) == len(prefixes) == 2 and all(row.gains.shape == (2, 2) and
                 np.isfinite(row.gains).all() and math.isfinite(row.drift) for row in evaluations),
                 "native_original_row_group_shape_or_finite_data_invalid")
        bounds = [RobustnessBounds(**bound) for bound in inputs["bounds"]]
        extras = np.asarray(inputs.get("extra_margins", np.zeros((len(evaluations), 2))), dtype=float)
        _require(extras.shape == (len(evaluations), 2) and np.isfinite(extras).all() and np.all(extras >= 0),
                 "native_original_row_group_fixed_extra_margin_invalid")
        dt, gain = inputs["dt"], inputs["fixed_k2"]
        margins = np.array([[bounds[side].margin(boxes[side], dt, fixed_k2=gain) + extras[index, side]
                             for side in range(2)] for index in range(len(evaluations))])
        matrix, offset = [], []
        for side in range(2):
            for row in prefixes[side]:
                normal = np.zeros(4)
                normal[2 * side:2 * side + 2] = row.normal
                matrix.append(normal); offset.append(row.offset)
        zero_count = 0
        for index, row in enumerate(evaluations):
            if row.drift == 0.0:
                zero_count += 1
                for side in range(2):
                    normal = np.zeros(4)
                    normal[2 * side:2 * side + 2] = row.gains[side]
                    matrix.append(normal); offset.append(-margins[index, side])
            else:
                matrix.append(row.gains.ravel()); offset.append(row.drift - sum(margins[index]))
        matrix, offset = np.asarray(matrix), np.asarray(offset)
        shared = np.asarray(actual["raw_control"] if witness else inputs["shared_raw_control"], dtype=float)
        _require(shared.shape == (2, 2) and np.isfinite(shared).all() and
                 all(boxes[side].contains(shared[side], 0.0) for side in range(2)),
                 "native_original_row_group_witness_outside_raw_boxes")
        signed = matrix @ shared.ravel() + offset
        scales = 1 + abs(offset) + np.linalg.norm(matrix, axis=1) * np.max(abs(shared))
        _require(np.all(signed >= -2e-13 * scales), "native_original_row_group_joint_residual_rejected")
        if witness:
            _require(actual["status"] == "accepted" and actual["affine_rows"] == len(matrix) and
                     actual["zero_drift_rows"] == zero_count, "native_original_witness_status_or_complete_row_count_mismatch")
            _match(actual["joint_A"], matrix, "original_joint_A")
            _match(actual["joint_b"], offset, "original_joint_b")
            _match(actual["minimum_residual"], min(signed), "original_witness_minimum_residual")
        group, admitted, _, _ = allocate_row_group(evaluations, *boxes,
            static_i=prefixes[0], static_j=prefixes[1], bounds_i=bounds[0], bounds_j=bounds[1],
            extra_margins=extras, priority=inputs["priority"], fixed_k2=gain, dt=dt,
            label=inputs["label"], project=inputs["project"], row_order=inputs.get("row_order"),
            shared_raw_control=shared)
        _require(actual["admitted"] is True and admitted and len(actual["allocations"]) == len(group),
                 "native_original_row_group_complete_prefix_rejected")
        for index, (record, allocation) in enumerate(zip(actual["allocations"], group, strict=True)):
            for key in ("gamma_i", "capacity_i", "capacity_j", "margin_i", "margin_j"):
                _match(record[key], getattr(allocation, key), f"group[{index}].{key}")
            for side, value in enumerate((allocation.interval.lower, allocation.interval.upper)):
                _match(record["interval"][side], value, f"group[{index}].interval[{side}]")
            _require(record["interval_feasible"] is bool(allocation.interval.feasible),
                     "native_original_row_group_responsibility_interval_mismatch")
            for side in ("i", "j"):
                _match_affine(record["row_" + side], getattr(allocation, "row_" + side), f"group[{index}].row_{side}")
                _require(record["parallel_box_fallback_" + side] == getattr(allocation, "parallel_box_fallback_" + side),
                         "native_original_row_group_capability_fallback_mismatch")
        result.update(passed=True, original_prefix_counts=list(map(len, prefixes)),
            original_mixed_rows=len(evaluations), original_joint_shape=list(matrix.shape),
            minimum_original_joint_residual=min(signed), shared_raw_witness=shared.tolist(),
            drift_sign_counts={"positive": sum(row.drift > 0 for row in evaluations),
                               "negative": sum(row.drift < 0 for row in evaluations), "exact_zero": zero_count})
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as error:
        result["failures"].append(str(error))
    return result


class NativeFullCertificateAudit:
    def __init__(self, config):
        self.config = config
        common, scene = apply_clearance_budget(config["common"]), config["scenario"]
        self.count = len(scene["initial_states"])
        self.shape = Rectangle(**common["shape"])
        self.geometry = GeometryParameters(**common.get("geometry", {}))
        self.braking = BrakingParameters(**common.get("braking", {}))
        self.stopping = StoppingParameters(**common.get("stopping", {}))
        robust = config.get("runtime", {}).get("robust_control", {})
        self.tubes = np.array([robust.get("speed_tube_v", 0.0), robust.get("speed_tube_w", 0.0)])
        self.slew = np.array([robust.get("linear_slew_limit_mps2", 0.0), robust.get("angular_slew_limit_radps2", 0.0)])
        observation = config.get("observation", {})
        self.pose_error = (observation.get("position_error_m", 0.0), observation.get("yaw_error_rad", 0.0))
        self.robustness = RobustnessBounds(**common.get("robustness", {}))
        budget = common.get("clearance_budget", {})
        self.required_clearance = budget.get("delta_req_m", common.get("required_clearance_m", 0.02))
        self.reserve = budget.get("delta_num_pair_m", max(0.0,
            self.geometry.pair_clearance - self.required_clearance))
        self.wall_sampling = WallSamplingParameters(dt=self.stopping.dt,
            substeps=common.get("safety_substeps", 10),
            reserve=budget.get("delta_num_wall_m", max(0.0,
                self.geometry.wall_clearance - self.required_clearance)),
            state_assertions_in_qp=config["method"].get("wall_state_assertions_in_qp", False))
        self.parallel = ParallelParameters(**common.get("parallel", {}))
        self.drives = []
        overrides = scene.get("drive_overrides", [None] * self.count)
        for index in range(self.count):
            parameters = {**common.get("drive", {}), **(overrides[index] or {}),
                          "reserve_residual_in_raw_authority": robust.get("reserve_residual_in_raw_authority", True)}
            self.drives.append(DifferentialDrive(DriveParameters(**parameters)))
        self.world = build_world({"type": "corridor", **scene["world"]})
        self.method = config["method"]
        self.pairs = list(itertools.combinations(range(self.count), 2))

    def _net_box(self, state, mode, drive, previous):
        p, authority, residual = self.stopping, drive.parameters.net_limits, drive.parameters.residual_bounds
        tube = bool(np.any(self.tubes))
        reverse = mode in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP) or (
            not tube and mode == MotionMode.YIELD_HOLD and state.v < 0)
        capture = mode in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD)
        low_v = p.v_min if reverse or (tube and mode == MotionMode.YIELD_HOLD) else -self.tubes[0] if tube else 0
        high_v = self.tubes[0] if reverse and tube else 0 if reverse else p.v_max
        wlim = p.omega_max_reverse if reverse else p.omega_max
        bounds = [[low_v, -wlim], [high_v, wlim]]
        _require(not np.any(self.slew) or previous is not None, "native_actual_preceding_request_missing")
        if capture and self.method.get("slew_aware_capture", False):
            _require(np.all(self.slew > 0), "native_capture_requires_two_positive_slew_changes")
            values = [_capture_interval(state.nu[k], p.v_min if k == 0 else -wlim,
                p.v_max if k == 0 else wlim, previous[k], residual[k], self.slew[k], p.dt,
                authority[k], self.tubes[k], p.a_stop if k == 0 else p.alpha_stop) for k in range(2)]
            return InputBox([value[0] for value in values], [value[1] for value in values])
        if tube:
            _require(np.all(self.tubes >= residual * p.dt) and np.all(authority > residual),
                     "native_stopping_tube_lacks_disturbance_reserve_or_authority")
            _require(np.all(state.nu >= np.array(bounds[0]) - 1e-12) and
                     np.all(state.nu <= np.array(bounds[1]) + 1e-12), "native_velocity_outside_robust_mode_domain")
            low, high = np.array(bounds[0]), np.array(bounds[1])
            if capture:
                rate = np.minimum([p.a_stop, p.alpha_stop], (authority - residual) / 2)
                radius = np.maximum(self.tubes, abs(state.nu) - rate * p.dt)
                low, high = np.maximum(low, -radius), np.minimum(high, radius)
            box = InputBox(np.maximum(-authority, (low - state.nu) / p.dt + residual),
                           np.minimum(authority, (high - state.nu) / p.dt - residual))
        else:
            box = net_input_box(state, mode, drive, p)
        lo, hi = box.lower.copy(), box.upper.copy()
        for k in range(2):
            if self.slew[k] > 0:
                lo[k], hi[k] = _viable_interval(state.nu[k], bounds[0][k], bounds[1][k],
                    previous[k], residual[k], self.slew[k], p.dt, (lo[k], hi[k]))
        return InputBox(lo, hi)

    def _inactive_static(self, state, drive, net_box, obstacle):
        """Original radial exclusion, with its hold and braking continuation."""
        current = self.method["name"] in ("full_local_static_core", "full_local_static_local")
        distance_range = self.method.get("static_distance", {}).get("range_m", 2.5 if current else math.inf)
        if not math.isfinite(distance_range):
            return None
        dt = self.stopping.dt
        residual = drive.parameters.residual_bounds + 2e-10
        amplitude = np.maximum(abs(net_box.lower), abs(net_box.upper)) + residual
        travel = abs(state.v) * dt + 0.5 * amplitude[0] * dt**2
        speeds = np.maximum(abs(state.nu),
            np.maximum(abs(state.nu + net_box.lower * dt), abs(state.nu + net_box.upper * dt))) + residual * dt
        corner_speed = speeds[0] + self.shape.radius * speeds[1]
        ratio = corner_speed / math.sqrt(2 * self.braking.eta * self.braking.a_eff)
        braking_gap = ratio**2 + 2 * ratio * math.sqrt(self.braking.epsilon_h)
        effective_range = max(distance_range, self.shape.radius + self.geometry.wall_clearance + travel + braking_gap)
        distance = math.hypot(obstacle.pose[0] - state.x, obstacle.pose[1] - state.y)
        guard = 64 * EPSILON * (1 + abs(state.x) + abs(state.y) + abs(obstacle.pose[0]) +
            abs(obstacle.pose[1]) + distance + effective_range + obstacle.shape.radius)
        if distance <= effective_range + obstacle.shape.radius + guard:
            return None
        cycle = distance - obstacle.shape.radius - self.shape.radius - self.geometry.wall_clearance - guard - travel
        psi = alpha_brk(cycle, self.braking) - corner_speed
        if not math.isfinite(cycle + psi) or cycle <= 0 or psi <= 0:
            return None
        return {"entity": obstacle.label, "radial_distance_m": distance,
                "effective_range_m": effective_range, "guard_m": guard,
                "minimum_cycle_gap_m": cycle, "minimum_endpoint_psi_mps": psi}

    def _static_rectangle(self, state, drive, net_box, box, obstacle, prefix, margin):
        """Reconstruct the complete original finite-obstacle branch selection."""
        obstacle_geometry = replace(self.geometry, pair_clearance=self.geometry.wall_clearance)
        static = State(*obstacle.pose, 0.0, 0.0)
        states, shapes, drives = [state, static], [self.shape, obstacle.shape], [drive, drive]
        walls = [*self.world.walls]
        for wall, active in self.world.parallel_face_masks(state.q):
            if active:
                walls.append(wall)
        options = dict(include_nonrotating=self.method.get("nonrotating_braking_candidates", True),
                       activation_distance=self.method.get("branch_activation_distance", 1.0))
        branches = certified_pair_branches(states, shapes, drives, obstacle_geometry, self.braking,
                                           walls=walls, **options)
        scored = []
        if self.method.get("keep_separation_branch", True):
            for branch in branches:
                rows = [AffineConstraint(value.gains[0], value.drift - margin -
                    abs(value.gains[0] / drive.parameters.gains) @ drive.parameters.residual_bounds,
                    f"{obstacle.label}:{branch.label}:{index}", "wall")
                    for index, value in enumerate(branch.rows)]
                admitted = bool(len(feasible_polygon(box, [*prefix, *rows])))
                choice = static_rectangle_period(self, state, self.shape, drive, obstacle, net_box,
                                                box, [*prefix, *rows], margin)
                admitted = admitted and choice.admitted
                score = (admitted, self.method.get("prefer_sat", True) and branch.label == "sat",
                         min(value.drift for value in branch.rows), min(value.psi1 for value in branch.rows))
                scored.append((score, branch, [*rows, *choice.rows], choice))
                if admitted and self.method.get("prefer_sat", True) and branch.label == "sat":
                    break
        if (not any(item[0][0] for item in scored) and self.method.get("static_frozen_axis_recovery", True)
                and self.method.get("nonrotating_braking_candidates", True)):
            for number, axis in enumerate(cycle_axes(states, shapes)):
                branch = frozen_static_vertex_branch(state, self.shape, drive, obstacle, axis,
                    self.geometry, self.braking, label=f"frozen_axis:{number}")
                if not all(value.h >= 0 and value.psi1 >= 0 for value in branch.rows):
                    continue
                rows = [AffineConstraint(value.gains[0], value.drift - margin -
                    abs(value.gains[0] / drive.parameters.gains) @ drive.parameters.residual_bounds,
                    f"{obstacle.label}:{branch.label}:corner:{index}", "wall")
                    for index, value in enumerate(branch.rows)]
                if not len(feasible_polygon(box, [*prefix, *rows])):
                    continue
                period = frozen_axis_cycle_rows(states, shapes, drives, axis,
                    self.geometry.wall_clearance - self.wall_sampling.reserve, self.stopping.dt,
                    [net_box, None], static_second=True)
                choice = static_period_rows(period, box, [*prefix, *rows], margin, obstacle.label)
                if choice.admitted:
                    return [*rows, *choice.rows], choice
        if scored:
            _, _, rows, choice = max(scored, key=lambda item: item[0])
            return rows, choice
        value = braking_hocbf(pair_geometry(state.q, static.q, *shapes, obstacle_geometry), states, drives, self.braking)
        rows = [AffineConstraint(value.gains[0], value.drift - margin, obstacle.label, "wall")]
        choice = static_rectangle_period(self, state, self.shape, drive, obstacle, net_box,
                                        box, [*prefix, *rows], margin)
        return [*rows, *choice.rows], choice

    def _static(self, states, net_boxes, boxes):
        """Build every static entity from source/world, before reading emitted A/b."""
        all_rows, proofs = [], []
        _require(self.method.get("sampled_separation", True),
                 "native_full_static_audit_requires_original_sampled_separation")
        for robot, (state, drive, net_box, box) in enumerate(zip(states, self.drives, net_boxes, boxes, strict=True)):
            rows, periods, inactive = [], [], []
            margin = self.robustness.margin(box, self.stopping.dt, fixed_k2=self.braking.k2, share=1.0)
            cycle_lower, start_budget = math.inf, math.inf
            for wall in self.world.walls:
                if self.method.get("corner_wall_cbf", True):
                    group, initial_h, initial_psi, *_ = corner_wall_constraints(state, drive, wall, self.shape, self.geometry,
                        self.braking, margin, self.wall_sampling, net_box,
                        four_vertex_braking=self.method.get("four_vertex_wall_braking", True))
                    if self.method.get("sampled_wall_braking", False):
                        group = []
                        if initial_h < 0 or initial_psi < 0:
                            rows.append(AffineConstraint([0., 0.], min(initial_h / self.stopping.dt**2,
                                initial_psi / self.stopping.dt), wall.label + ":initial_braking", "wall"))
                    else:
                        group = group[:4 if self.method.get("four_vertex_wall_braking", True) else 1]
                    for value in group:
                        rows.append(AffineConstraint(value.normal, value.offset, f"wall:c{len(rows)}", "wall"))
                    lower = wall_interval_bounds(state, drive, wall, self.shape, self.geometry,
                                                 self.wall_sampling, net_box)[3]
                    cycle_lower = min(cycle_lower, float(np.min(lower)))
                else:
                    geometry = wall_geometry(state.q, wall, self.shape, self.geometry)
                    value = braking_hocbf(geometry, [state], [drive], self.braking)
                    rows.append(AffineConstraint(value.gains[0], value.drift - margin, wall.label, "wall"))
                    if self.method.get("enforce_parallel", True):
                        rows.extend(parallel_wall_constraints(state, drive, wall, geometry, self.shape,
                                                              self.geometry, self.braking, self.parallel))
            if self.method.get("corner_wall_cbf", True):
                start_budget = 2 * (self.wall_sampling.reserve + cycle_lower) / self.wall_sampling.dt_sub - abs(state.v) - self.shape.radius * abs(state.omega)
            for wall in self.world.walls:
                period = wall_cycle_rows(state, self.shape, drive, wall,
                    self.geometry.wall_clearance - self.wall_sampling.reserve, self.stopping.dt, net_box,
                    yaw_error_bound=self.pose_error[1])
                if self.method.get("sampled_wall_braking", False):
                    ending = wall_endpoint_certificate(period, state, self.shape, drive, net_box,
                        self.wall_sampling.reserve, self.braking, self.pose_error)
                    choice = static_wall_endpoint_rows(period, ending, box, rows, margin, wall.label)
                else:
                    choice = static_period_rows(period, box, rows, margin, wall.label)
                _require(len(period.rows) == 4 and [list(value.corners) for value in period.rows] ==
                         [[corner, -1] for corner in range(4)], "native_original_wall_plane_corner_coverage_invalid")
                periods.append((wall.label, choice))
                rows.extend(choice.rows)
            for obstacle in self.world.obstacles:
                exclusion = self._inactive_static(state, drive, net_box, obstacle)
                if exclusion is not None:
                    inactive.append(exclusion)
                    continue
                obstacle_rows, choice = self._static_rectangle(state, drive, net_box, box, obstacle, rows, margin)
                rows.extend(obstacle_rows)
                periods.append((obstacle.label, choice))
            _require(len(periods) + len(inactive) == len(self.world.walls) + len(self.world.obstacles),
                     "native_original_static_entity_coverage_incomplete")
            all_rows.append(rows)
            proofs.append({"robot_id": robot, "static_rows_reconstructed": len(rows),
                "wall_cycle_lower_bound": cycle_lower, "wall_start_budget": start_budget,
                "static_periods": periods, "inactive_static_certificates": inactive, "margin": margin})
        return all_rows, proofs

    def _static_qualified(self, proofs, row, boxes):
        checks = []
        dt, gap_tol = self.stopping.dt, 1e-12
        residual_tol = 2e-12 / dt**2
        for robot, proof in enumerate(proofs):
            control = np.asarray(row["robots"][robot]["raw_control"], dtype=float)
            _require(control.shape == (2,) and np.isfinite(control).all() and boxes[robot].contains(control, 2e-10),
                     "native_actual_raw_control_outside_original_input_box")
            for key in ("wall_cycle_lower_bound", "wall_start_budget"):
                _match(row["robots"][robot][key], proof[key], f"robot[{robot}].{key}")
            details = []
            for entity, choice in proof["static_periods"]:
                period = choice.certificate
                gain = np.vstack((control, np.zeros(2)))
                endpoint = choice.endpoint_certificate
                evaluations = period.rows if endpoint is None else [value.allocation_row for value in endpoint.rows]
                residual = min(value.residual(gain) - proof["margin"] for value in evaluations)
                lower = period.minimum_cycle_lower_bound(gain)
                _require(choice.admitted and period.admissible and lower >= -gap_tol and residual >= -residual_tol,
                         "native_actual_control_failed_original_complete_static_period:" + entity)
                if endpoint is not None:
                    ending = endpoint.minimum_endpoint_lower(gain, self.braking)
                    psi_tol = dt * residual_tol + gap_tol * self.braking.slope_at_zero
                    _require(endpoint.admissible and ending[0] >= -gap_tol and ending[2] >= -psi_tol,
                             "native_actual_control_failed_original_wall_endpoint:" + entity)
                details.append({"entity": entity, "geometric_rows_checked": len(period.rows),
                    "retained_rows": len(choice.rows), "legally_redundant_rows": choice.redundant_rows,
                    "minimum_period_gap_m": lower, "minimum_allocation_residual_mps2": residual})
            checks.append({key: value for key, value in proof.items() if key not in ("static_periods", "margin")})
            checks[-1]["entities"] = details
        return checks

    def _ordinary(self, pair, states):
        first, second = pair["pair"]
        bodies, shapes = [states[first], states[second]], [self.shape, self.shape]
        drives = [self.drives[first], self.drives[second]]
        branch = pair["selected_branch"]
        if branch == "outside_radius":
            return ()
        if branch in ("sat", "sat_recovery"):
            return (braking_hocbf(pair_geometry(bodies[0].q, bodies[1].q, *shapes, self.geometry),
                                  bodies, drives, self.braking),)
        if branch == "route_transverse":
            axis = self._route_axis(first, second, states)
            phase = math.atan2(axis[1], axis[0])
            rotated = [State(axis @ body.q[:2], -axis[1] * body.x + axis[0] * body.y,
                             body.theta - phase, body.v, body.omega) for body in bodies]
            return (fixed_axis_smooth_evaluation(rotated, shapes, self.geometry, drives, self.braking, axis=0),)
        if branch.startswith("frozen_axis:") or branch == "frozen_history":
            return frozen_pair_vertex_branch(bodies, shapes, drives, pair["axis"], self.geometry,
                                              self.braking).rows
        walls = list(self.world.walls)
        for body in bodies:
            walls.extend(wall for wall, active in self.world.parallel_face_masks(body.q) if active)
        branches = certified_pair_branches(bodies, shapes, drives, self.geometry, self.braking,
            walls=walls, include_nonrotating=self.method.get("nonrotating_braking_candidates", True),
            activation_distance=self.method.get("branch_activation_distance", 1.0))
        selected = next((candidate for candidate in branches if candidate.label == branch), None)
        _require(selected is not None, "native_original_braking_branch_missing")
        return selected.rows

    def _route_axis(self, first, second, states):
        scene = self.config["scenario"]
        starts, goals = np.asarray(scene["initial_states"]), np.asarray(scene["goals"])
        delta = goals[[first, second], :2] - starts[[first, second], :2]
        lengths = np.sqrt(np.sum(delta * delta, axis=1))
        _require(self.method.get("preserve_straight_lane_separation", False) and
                 self.method.get("nonrotating_braking_candidates", True) and not scene.get("routes") and
                 not self.world.obstacles and np.all(lengths > 0), "native_original_straight_route_axis_missing")
        across = np.array([-delta[0, 1], delta[0, 0]]) / lengths[0]
        _require(abs(across @ delta[1]) <= 1e-10 * lengths[1] and
                 abs(across @ (starts[second, :2] - starts[first, :2])) >=
                 2 * self.shape.half_width + self.geometry.pair_clearance, "native_original_route_strips_not_separated")
        for robot, direction in zip((first, second), delta, strict=True):
            yaw = math.atan2(direction[1], direction[0])
            for position in (starts[robot, :2], goals[robot, :2]):
                corners = self.shape.corners([*position, yaw])
                _require(all(wall.offset - np.max(corners @ wall.normal) >= self.geometry.wall_clearance
                             for wall in self.world.walls), "native_original_straight_route_wall_clearance_failed")
        if across @ (states[second].q[:2] - states[first].q[:2]) < 0:
            across = -across
        return across

    def _group(self, evaluations, records, boxes, prefixes, pair, *, label, order=None,
               residual=False, extras=None, witness=None):
        first, second = pair["pair"]
        options = dict(static_i=prefixes[0], static_j=prefixes[1],
            priority=pair["_priority"], fixed_k2=self.braking.k2, dt=self.stopping.dt,
            bounds_i=self.robustness, bounds_j=self.robustness,
            input_gains_i=self.drives[first].parameters.gains,
            input_gains_j=self.drives[second].parameters.gains,
            project=self.method.get("capability_projection", True), label=label, row_order=order,
            extra_margins=extras, shared_raw_control=witness)
        if residual:
            options.update(residual_i=self.drives[first].parameters.residual_bounds,
                           residual_j=self.drives[second].parameters.residual_bounds)
        if not self.method.get("static_capability_domain", True):
            options["capability_i"] = [row for row in prefixes[0] if row.family != "wall"]
            options["capability_j"] = [row for row in prefixes[1] if row.family != "wall"]
        # Use the validated emitted scalar coefficients for the allocator's
        # exact D sign, retaining C++ binary64 evaluation order at D=0.
        raw_evaluations = [SimpleNamespace(**{**record, "gains": np.asarray(record["gains"])})
                           for record in evaluations]
        expected, admitted, _, _ = allocate_row_group(raw_evaluations, *boxes, **options)
        _require(admitted and len(expected) == len(records), "native_original_complete_prefix_not_accepted")
        for index, (actual, allocation) in enumerate(zip(records, expected, strict=True)):
            for key, value in (("gamma_i", allocation.gamma_i), ("capacity", [allocation.capacity_i, allocation.capacity_j]),
                               ("margins", [allocation.margin_i, allocation.margin_j]),
                               ("raw_gain_i", allocation.row_i.normal), ("raw_gain_j", allocation.row_j.normal),
                               ("offset_i", allocation.row_i.offset), ("offset_j", allocation.row_j.offset)):
                _match(actual[key], value, f"allocation[{index}].{key}")
            for side, bound in enumerate((allocation.interval.lower, allocation.interval.upper)):
                _match(actual["interval"][side], bound, f"allocation[{index}].interval[{side}]")
            for side, row in (("i", allocation.row_i), ("j", allocation.row_j)):
                _require(actual["label_" + side] == row.label and actual["family_" + side] == row.family,
                         "native_allocation_label_or_family_mismatch")
            _require(actual["parallel_box_fallback_i"] == allocation.parallel_box_fallback_i and
                     actual["parallel_box_fallback_j"] == allocation.parallel_box_fallback_j,
                     "native_capability_fallback_mismatch")
        return expected

    def _witness(self, pair, evaluations, boxes, prefixes, allocations):
        proof = pair["prefix_acceptance"]
        witness = np.asarray(proof["shared_raw_witness"], dtype=float)
        _require(witness.shape == (2, 2) and np.isfinite(witness).all() and proof["witness_status"] == 7,
                 "native_shared_raw_witness_missing_or_rejected")
        signed, scales = [], []
        for side in range(2):
            _require(boxes[side].contains(witness[side], 0.0), "native_witness_outside_original_raw_box")
            actual = list(prefixes[side])
            if not self.method.get("static_capability_domain", True):
                actual.extend(row for row in prefixes[side] if row.family != "wall")
            for row in actual:
                signed.append(row.residual(witness[side]))
                scales.append(1 + abs(row.offset) + np.linalg.norm(row.normal) * np.max(abs(witness)))
        zero_count = 0
        for evaluation, allocation in zip(evaluations, allocations, strict=True):
            gains = np.asarray(evaluation["gains"])
            margins = np.asarray(allocation["margins"])
            if evaluation["drift"] == 0.0:
                zero_count += 1
                for side in range(2):
                    signed.append(float(gains[side] @ witness[side] - margins[side]))
                    scales.append(1 + abs(margins[side]) + np.linalg.norm(gains[side]) * np.max(abs(witness)))
            else:
                offset = evaluation["drift"] - sum(margins)
                signed.append(float(np.sum(gains * witness) + offset))
                scales.append(1 + abs(offset) + np.linalg.norm(gains) * np.max(abs(witness)))
        _require(proof["witness_affine_rows"] == len(signed) and proof["witness_zero_drift_rows"] == zero_count,
                 "native_witness_original_joint_row_count_mismatch")
        _require(np.all(np.asarray(signed) >= -2e-13 * np.asarray(scales)),
                 "native_witness_original_joint_residual_rejected")
        _match(proof["witness_minimum_residual"], min(signed), "witness_minimum_residual")
        return witness

    def _pair(self, pair, row, states, net_boxes, boxes, prefixes):
        first, second = pair["pair"]
        bodies, shapes = [states[first], states[second]], [self.shape, self.shape]
        drives = [self.drives[first], self.drives[second]]
        raw_boxes, nets = [boxes[first], boxes[second]], [net_boxes[first], net_boxes[second]]
        certificate, endpoint, proof = (pair["period_certificate"], pair["endpoint_certificate"],
                                         pair["prefix_acceptance"])
        _require(pair["admitted"] is True and pair["period_rows"] == pair["endpoint_rows"] == 16 and
                 certificate["admissible"] is True and endpoint["admissible"] is True,
                 "native_complete_pair_certificate_not_admitted")
        _match(pair["axis"], certificate["axis"], "pair_axis")
        if pair["history_axis"]:
            historical = next((entry["axis"] for entry in row["history_input_entries"]
                               if entry["pair"] == pair["pair"]), None)
            _require(historical is not None and np.array_equal(pair["axis"], historical),
                     "native_selected_axis_not_exact_committed_history")
        else:
            axes = list(cycle_axes(bodies, shapes))
            if pair["selected_branch"] == "route_transverse":
                axes.append(self._route_axis(first, second, states))
            _require(any(_numeric_match(pair["axis"], axis) for axis in axes),
                     "native_selected_axis_not_original_current_candidate")
        period = frozen_axis_cycle_rows(bodies, shapes, drives, certificate["axis"],
            self.geometry.pair_clearance - self.reserve, self.stopping.dt, nets)
        ending = pair_endpoint_certificate(period, bodies, shapes, drives, nets, self.reserve, self.braking, self.pose_error)
        _require(period.admissible and ending.admissible and len(certificate["rows"]) == len(endpoint["rows"]) == 16,
                 "native_original_period_or_endpoint_geometry_not_qualified")
        for key in ("axis", "dt", "minimum_h", "jerk_bounds", "residual_transport_rates", "acceleration_error"):
            _match(certificate[key], getattr(period, key), "period." + key)
        _require(certificate["static_second"] is False, "native_pair_replaced_by_static_certificate")
        for key in ("numerical_reserve", "minimum_initial_h", "minimum_initial_psi", "velocity_remainder_rate"):
            _match(endpoint[key], getattr(ending, key), "endpoint." + key)
        _require(endpoint["reason"] == 0, "native_endpoint_failure_reason_present")
        for index in range(16):
            _match_cycle(certificate["rows"][index], period.rows[index], f"period[{index}]")
            value, original = endpoint["rows"][index], ending.rows[index]
            _match_cycle(value["period_row"], original.period_row, f"endpoint[{index}].period")
            _match_cycle(value["allocation_row"], original.allocation_row, f"endpoint[{index}].allocation")
            for key in ("h_braking", "psi_initial", "ch", "cd", "velocity_remainder_rate",
                        "terminal_required_nominal_acceleration"):
                _match(value[key], getattr(original, key), f"endpoint[{index}].{key}")
        ordinary = self._ordinary(pair, states)
        count = proof["ordinary_count"]
        _require(type(count) is int and count == len(ordinary), "native_original_braking_row_count_mismatch")
        evaluations, allocations = pair["evaluations"], pair["allocations"]
        _require(len(evaluations) == len(allocations) and len(evaluations) >= count,
                 "native_evaluation_allocation_mapping_incomplete")
        for index, value in enumerate(ordinary):
            _match_evaluation(evaluations[index], value, f"ordinary[{index}]")
        _require(len(proof["row_proofs"]) == 16 and
                 [entry["row_index"] for entry in proof["row_proofs"]] == list(range(16)) and
                 [entry["corners"] for entry in proof["row_proofs"]] == CORNER_PAIRS,
                 "native_complete_redundancy_partition_missing")
        pair = {**pair, "_priority": row["effective_priorities"][first][second]}
        complete = proof["complete_group"]
        retained = []
        if complete:
            _require(proof["period_prefix_counts"] == proof["original_prefix_counts"],
                     "native_complete_group_prefix_boundary_mismatch")
            for entry in proof["row_proofs"]:
                _require(entry["redundant"] is False and entry["support_available"] is False and
                         entry["minimum_support"] == entry["maximum_support"] == [0.0, 0.0] and
                         entry["offset"] == entry["guard"] == 0.0,
                         "native_complete_group_cannot_omit_endpoint_row")
            retained = list(range(16))
        else:
            _require(proof["shared_witness_available"] is False and proof["allocation_order"] == list(range(len(allocations))),
                     "native_split_group_order_or_witness_mismatch")
            label = f"pair:{first}:{second}"
            if pair["selected_branch"].startswith("frozen_axis:") or pair["selected_branch"] in ("frozen_history", "route_transverse"):
                label += ":" + pair["selected_branch"]
            ordinary_allocations = self._group(evaluations[:count], allocations[:count], raw_boxes, prefixes,
                                                pair, label=label, residual=True)
            prefixes = [list(prefixes[0]) + [item.row_i for item in ordinary_allocations],
                        list(prefixes[1]) + [item.row_j for item in ordinary_allocations]]
            _require(proof["period_prefix_counts"] == [value + count for value in proof["original_prefix_counts"]],
                     "native_period_prefix_boundary_mismatch")
            polygons = [feasible_polygon(box, prefix) for box, prefix in zip(raw_boxes, prefixes, strict=True)]
            _require(all(len(polygon) for polygon in polygons), "native_original_period_prefix_empty")
            margin = sum(self.robustness.margin(box, self.stopping.dt, fixed_k2=self.braking.k2) for box in raw_boxes)
            for index, entry in enumerate(proof["row_proofs"]):
                original = ending.rows[index].allocation_row
                low = [float(np.min(polygon @ gain)) for polygon, gain in zip(polygons, original.gains, strict=True)]
                high = [float(np.max(polygon @ gain)) for polygon, gain in zip(polygons, original.gains, strict=True)]
                offset = original.drift - margin
                guard = 32 * EPSILON * (1 + abs(offset) + sum(max(abs(lo), abs(hi)) for lo, hi in zip(low, high, strict=True)))
                redundant = offset + sum(low) >= guard
                _require(entry["support_available"] is True and entry["redundant"] is bool(redundant),
                         "native_row_omission_not_legal_on_original_prefix")
                for key, value in (("minimum_support", low), ("maximum_support", high), ("offset", offset)):
                    _match(entry[key], value, f"row_proof[{index}].{key}")
                _match(entry["guard"], guard, f"row_proof[{index}].guard", floor=0.0)
                if not redundant:
                    retained.append(index)
        _require(len(evaluations) == count + len(retained), "native_retained_endpoint_partition_mismatch")
        for index, original in enumerate(retained, count):
            _match_evaluation(evaluations[index], ending.rows[original].allocation_row, f"retained[{original}]", cycle=True)
        if complete:
            order = proof["allocation_order"]
            _require(all(type(index) is int for index in order) and sorted(order) == list(range(len(evaluations))),
                     "native_complete_group_order_not_original_permutation")
            extras = np.zeros((len(evaluations), 2))
            for index in range(count):
                for side in range(2):
                    extras[index, side] = abs(np.asarray(evaluations[index]["gains"])[side] /
                        drives[side].parameters.gains) @ drives[side].parameters.residual_bounds
            witness = self._witness(pair, evaluations, raw_boxes, prefixes, allocations) if proof["shared_witness_available"] else None
            self._group(evaluations, allocations, raw_boxes, prefixes, pair,
                        label=f"pair:{first}:{second}:complete_order", order=order, extras=extras, witness=witness)
        else:
            self._group(evaluations[count:], allocations[count:], raw_boxes, prefixes, pair,
                        label=f"pair:{first}:{second}:cycle")
        controls = np.asarray([row["robots"][first]["raw_control"], row["robots"][second]["raw_control"]])
        margin = sum(self.robustness.margin(box, self.stopping.dt, fixed_k2=self.braking.k2) for box in raw_boxes)
        residual = min(item.allocation_row.residual(controls) - margin for item in ending.rows)
        lower = ending.minimum_endpoint_lower(controls, self.braking)
        gap_tol, residual_tol = 1e-12, 2e-12 / self.stopping.dt**2
        psi_tol = self.stopping.dt * residual_tol + gap_tol * self.braking.slope_at_zero
        _require(period.minimum_cycle_lower_bound(controls) >= -gap_tol and residual >= -residual_tol and
                 lower[0] >= -gap_tol and lower[2] >= -psi_tol,
                 "native_actual_control_failed_original_complete_period_or_endpoint")
        for key, value in zip(("endpoint_h", "endpoint_d", "endpoint_psi"), lower, strict=True):
            _match(pair[key], value, key)
        _match(pair["minimum_residual"], residual, "minimum_residual")
        return {"pair": pair["pair"], "period_rows_checked": 16, "endpoint_rows_checked": 16,
                "ordinary_rows_checked": count, "retained_endpoint_rows": len(retained),
                "legally_redundant_rows": 16 - len(retained), "complete_group": complete,
                "shared_raw_witness_checked": proof["shared_witness_available"],
                "minimum_period_gap_m": period.minimum_cycle_lower_bound(controls),
                "minimum_endpoint_h_m": lower[0], "minimum_endpoint_psi_mps": lower[2],
                "minimum_endpoint_allocation_residual_mps2": residual}

    def audit(self, row, *, shared_states, configuration_version, previous_applied=None):
        checks, errors, static_checks = [], [], []
        try:
            _require(row["configuration_version"] == configuration_version and configuration_version is not None,
                     "native_candidate_model_not_bound_to_original_config")
            _require(row["count"] == self.count and row["epoch_ns"] == row["source_epoch_ns"] and
                     row["sequence"] == row["source_epoch_ns"] // round(self.stopping.dt * 1e9) + 1,
                     "native_candidate_common_source_or_sequence_mismatch")
            _require(np.array_equal(row["source_states"], shared_states),
                     "native_candidate_states_not_original_common_observation")
            states = [State(*body) for body in row["source_states"]]
            _require([tuple(pair["pair"]) for pair in row["pairs"]] == self.pairs,
                     "native_complete_fleet_pair_coverage_missing")
            boxes, nets = [], []
            for index, body in enumerate(states):
                previous = None if previous_applied is None else previous_applied[index]
                net = self._net_box(body, MotionMode(row["effective_modes"][index]), self.drives[index], previous)
                for axis, key in enumerate(("linear_slew_anchor", "angular_slew_anchor")):
                    if self.slew[axis] > 0:
                        _match(row["robots"][index][key], previous[axis], f"robot[{index}].{key}")
                box = self.drives[index].actuator_box_for_net(body, net)
                for prefix, expected in (("input_box", box), ("net_box", net)):
                    _match(row["robots"][index][prefix + "_lower"], expected.lower, f"robot[{index}].{prefix}_lower")
                    _match(row["robots"][index][prefix + "_upper"], expected.upper, f"robot[{index}].{prefix}_upper")
                nets.append(net); boxes.append(box)
            static_rows, static_proofs = self._static(states, nets, boxes)
            prefix_counts = [len(rows) for rows in static_rows]
            prefix_rows = [list(rows) for rows in static_rows]
            for robot, rows in enumerate(static_rows):
                _require(len(row["robots"][robot]["rows"]) >= len(rows),
                         "native_original_mandatory_static_prefix_missing")
                for index, expected in enumerate(rows):
                    _match_affine(row["robots"][robot]["rows"][index], expected,
                                  f"robot[{robot}].original_static[{index}]")
            for pair in row["pairs"]:
                first, second = pair["pair"]
                original = pair["prefix_acceptance"]["original_prefix_counts"]
                _require(original == [prefix_counts[first], prefix_counts[second]],
                         "native_original_prefix_count_not_stable_entity_order")
                prefixes = [prefix_rows[robot] for robot in (first, second)]
                for index, allocation in enumerate(pair["allocations"]):
                    for side, robot in (("i", first), ("j", second)):
                        expected = AffineConstraint(allocation["raw_gain_" + side], allocation["offset_" + side],
                                                   allocation["label_" + side], allocation["family_" + side])
                        _match_affine(row["robots"][robot]["rows"][prefix_counts[robot] + index], expected,
                                      f"pair{first},{second}.final_row[{index}].{side}")
                checks.append(self._pair(pair, row, states, nets, boxes, prefixes))
                for side, robot in (("i", first), ("j", second)):
                    prefix_rows[robot].extend(AffineConstraint(allocation["raw_gain_" + side],
                        allocation["offset_" + side], allocation["label_" + side], allocation["family_" + side])
                        for allocation in pair["allocations"])
                prefix_counts[first] += len(pair["allocations"])
                prefix_counts[second] += len(pair["allocations"])
            _require(prefix_counts == [len(robot["rows"]) for robot in row["robots"]],
                     "native_complete_original_static_and_pair_row_coverage_mismatch")
            static_checks = self._static_qualified(static_proofs, row, boxes)
            residual_tol = 2e-12 / self.stopping.dt**2
            for robot, rows in enumerate(prefix_rows):
                control = row["robots"][robot]["raw_control"]
                _require(all(value.residual(control) >= -residual_tol for value in rows),
                         "native_actual_control_failed_reconstructed_complete_original_rows")
            _require(row["qualified"] is True, "native_full_candidate_not_execution_qualified")
            _require(row["history_pending_epoch"] == row["source_epoch_ns"] + round(self.stopping.dt * 1e9) and
                     row["history_pending_entries"] == [{"pair": pair["pair"], "axis": pair["axis"]}
                                                          for pair in row["pairs"]],
                     "native_pending_history_not_complete_original_pair_axes_and_next_epoch")
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as error:
            errors.append(str(error))
        return {"passed": not errors, "static": static_checks, "pairs": checks, "failures": errors}
