"""Fixed Exp 1 task and timing diagnostics for the real native fleet entry."""

from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy

from python_sim.core.types import configuration_version as checked_version

METHODS = {"full": "full_local_static_core", "poly": "poly_cbf_shared_reference_stop_terminal", "dmpc": "dmpc_core",
           "poly_robust": "poly_robust"}
DEADLINE_S = 0.02
DEFAULT_SPEED_TUBE_V = 0.03000001
STEP_NS = 1_000_000
HORIZON_NS = 90_000_000_000
SCENE = {"name": "exp1", "world": {"x_min": -4.0, "x_max": 4.0, "width": 1.38},
    "initial_states": [[-3, -0.345, 0, 0, 0], [3, 0.345, math.pi, 0, 0]],
    "goals": [[3.2, -0.345, 0], [-3.2, 0.345, math.pi]], "max_time": 90.0,
    "cruise_speed": 0.35, "passing_lane_offset": 0.38}
SCOPE = "Exp1_native_fleet_actual_task_and_timing_diagnostic_v1"
DIAGNOSTIC_RUNTIME = {"implementation": "cpp", "execution_protocol": "synchronous", "fleet_owner": True,
    "diagnostic_execution": True, "main_actuator_metadata": True, "dispatch_delay_s": 0.0}
AUDIT_COMMON = {"clearance_budget": {"delta_req_m": .02, "delta_num_wall_m": .0005,
    "delta_num_pair_m": .0005, "rho_m": 0.0}, "required_clearance_m": .02}


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_task(config):
    scene, common = config["scenario"], config["common"]
    if (
        any(scene.get(key) != value for key, value in SCENE.items())
        or common.get("shape") != {"half_length": 0.5, "half_width": 0.3}
        or scene.get("circulation") is not False
        or scene.get("routes")
        or scene.get("route_lanes")
    ):
        raise ValueError(
            "Diagnostic task must retain the original Exp1 geometry, rest start, goals and90s horizon"
        )
    if any(
        not finite_number(value)
        for row in scene["initial_states"] + scene["goals"]
        for value in row
    ):
        raise ValueError("Fixed physical states/goals require finite real values")
    plant = config.get("plant", {})
    if (
        {key: plant.get(key) for key in ("motor_time_constant", "execution_delay")}
        != {"motor_time_constant": 0.02, "execution_delay": 0.0}
        or set(plant) - {"motor_time_constant", "execution_delay", "plant_model_version"}
        or config.get("observation")
        != {"position_error_m": 0.0, "yaw_error_rad": 0.0, "bias_y_m": 0.0, "delay_s": 0.0}
    ):
        raise ValueError(
            "This fixed diagnostic entry requires the original clean physical input conditions"
        )
    if not all(
        finite_number(value)
        for value in [
            plant["motor_time_constant"],
            plant["execution_delay"],
            *config["observation"].values(),
        ]
    ):
        raise ValueError("Diagnostic physical parameters must be finite real numbers")
    checked_version(plant.get("plant_model_version", 0))
    if (
        common["stopping"]["dt"] != DEADLINE_S
        or config["runtime"]["stop_tolerance"] != 0.001
        or config["runtime"]["max_observation_age_s"] != 0.1
        or common["nominal"]["goal_position_tolerance"] != 0.08
        or common["nominal"]["goal_heading_tolerance"] != math.radians(5)
    ):
        raise ValueError("Diagnostic entry cannot change the original period or goal acceptance")
    checked_version(common.get("configuration_version", 0))
    if (
        common["geometry"]["pair_clearance"] != 0.0205
        or common["geometry"]["wall_clearance"] != 0.0205
    ):
        raise ValueError(
            "Diagnostic geometry must preserve the20mm line and0.5mm numerical reserves"
        )
    for key, expected in AUDIT_COMMON.items():
        if key in common and common[key] != expected:
            raise ValueError(
                "Diagnostic clearance declaration must use the fixed physical and numerical reserves"
            )
    return config


def diagnostic_config(original, method):
    if method not in METHODS:
        raise ValueError("Choose one fixed method: " + ", ".join(METHODS))
    config = deepcopy(validate_task(original))
    config["common"].update(deepcopy(AUDIT_COMMON))
    config["runtime"].update(DIAGNOSTIC_RUNTIME)
    config["method"] = method_declaration(method)
    config["diagnostic"] = diagnostic_declaration(
        method, config["common"].get("configuration_version", 0)
    )
    return config


def diagnostic_declaration(method, configuration_version=0):
    return {
        "schema_version": 2,
        "scope": SCOPE,
        "method_alias": method,
        "configuration_version": checked_version(configuration_version),
        "common_differences_from_original_exp1": deepcopy(AUDIT_COMMON),
        "comparison_method_source": "python_sim.benchmarks.methods",
        "dmpc_extra_pair_margin_m": 0.0,
        "dmpc_extra_static_margin_m": 0.0,
        "actual_task_horizon_s": 90.0,
        "deadline_statistics_threshold_s": DEADLINE_S,
        "certification_failures_retained": True,
        "certification_failure_stops_runner": False,
        "real_physical_fault_stops_runner": True,
        "automatic_batch_execution": False,
        "shared_auxiliaries": [
            "original_right_hand_rest_starts",
            "original_straight_goals_and90s",
            "shared_native_task_guidance_and_signed_goal_stop",
            "same_inputs_and_physical_wheel_domain",
            "one_native_fleet_owner",
            "same_epoch_real_synchronous_physics_execution",
        ],
        "main_actuator_metadata": True,
        "within_step_pointwise_authority_granted": False,
        "finite_model_authority_granted": False,
        "main_history_authority_granted_by_runner": False,
    }


def method_declaration(method):
    from python_sim.benchmarks.fleet import METHODS as NUMERICAL_METHODS
    source = METHODS["poly"] if method == "poly_robust" else METHODS[method]
    return {"name": METHODS[method], **deepcopy(NUMERICAL_METHODS[source])}


def validate_diagnostic_config(config):
    if "experiment" in config:
        return validate_experiment_config(config)
    validate_task(config)
    runtime, declaration = config["runtime"], config.get("diagnostic", {})
    method = declaration.get("method_alias")
    if (
        method not in METHODS
        or config.get("method") != method_declaration(method)
        or any(config["common"].get(key) != value for key, value in AUDIT_COMMON.items())
        or any(
            runtime.get(key) != value or type(runtime.get(key)) is not type(value)
            for key, value in DIAGNOSTIC_RUNTIME.items()
        )
        or declaration
        != diagnostic_declaration(method, config["common"].get("configuration_version", 0))
    ):
        raise ValueError("Use the explicit fixed native fleet diagnostic configuration")
    return config


def experiment_config(original, method, *, seed, rho=0.0, position_error=0.0, yaw_error=0.0,
                      motor_time_constant=.02, phase="development", residual_v_bound=1.1,
                      residual_omega_bound=.3, barrier_gain=2.0, speed_tube_v=DEFAULT_SPEED_TUBE_V, speed_tube_w=.01,
                      circulation=False, sampled_wall_braking=False, angular_slew_limit=0.0,
                      linear_slew_limit=0.0, preserve_straight_lanes=False, slew_aware_capture=False,
                      pose_delay=0.0):
    """Prepare a common physical task with fixed disturbance and tube parameters."""
    config = deepcopy(original)
    config["method"] = method_declaration(method)
    if type(sampled_wall_braking) is not bool:
        raise ValueError("Sampled wall braking must be an explicit boolean")
    if sampled_wall_braking:
        config["method"]["sampled_wall_braking"] = True
    if type(preserve_straight_lanes) is not bool:
        raise ValueError("Straight lane separation must be an explicit boolean")
    if preserve_straight_lanes:
        config["method"]["preserve_straight_lane_separation"] = True
    if type(slew_aware_capture) is not bool:
        raise ValueError("Slew capture must be an explicit boolean")
    if slew_aware_capture:
        config["method"]["slew_aware_capture"] = True
    if type(circulation) is not bool:
        raise ValueError("Circulation must be an explicit boolean")
    config["scenario"]["circulation"] = circulation
    config["common"].update(deepcopy(AUDIT_COMMON))
    config["common"]["clearance_budget"]["rho_m"] = rho
    config["common"]["geometry"].update(wall_clearance=.0205 + rho, pair_clearance=.0205 + 2 * rho)
    config["common"].setdefault("drive", {}).update(
        residual_v_bound=residual_v_bound, residual_omega_bound=residual_omega_bound)
    config["common"]["braking"]["k2"] = config["common"]["robustness"]["k2"] = barrier_gain
    config["runtime"].update(DIAGNOSTIC_RUNTIME)
    config["runtime"]["robust_control"] = {"speed_tube_v": speed_tube_v, "speed_tube_w": speed_tube_w,
        "reserve_residual_in_raw_authority": False}
    if angular_slew_limit != 0.0:
        config["runtime"]["robust_control"]["angular_slew_limit_radps2"] = angular_slew_limit
    if linear_slew_limit != 0.0:
        config["runtime"]["robust_control"]["linear_slew_limit_mps2"] = linear_slew_limit
    config["plant"].update(motor_time_constant=motor_time_constant, plant_model_version=1)
    config["observation"] = {"position_error_m": position_error, "yaw_error_rad": yaw_error,
        "bias_y_m": 0.0, "delay_s": 0.0, "noise_mode": "source_epoch_v1",
        "source_clock_origin_ns": 0, "seed": seed}
    if pose_delay:
        config["observation"]["pose_delay_s"] = pose_delay
    config["diagnostic"] = {"method_alias": method}
    config["experiment"] = {"schema_version": 1, "scope": "Exp1_gazebo_bounded_disturbance_v1",
        "seed": seed, "phase": phase, "disturbance_bounds": [residual_v_bound, residual_omega_bound],
        "disturbance_units": ["m/s²", "rad/s²"]}
    return validate_experiment_config(config)


def validate_experiment_config(config):
    if "stage_c" in config:
        from distributed_controller.stage_c_protocol import validate_configuration
        return validate_configuration(config)
    declaration = config["experiment"]
    method = config.get("diagnostic", {}).get("method_alias")
    expected_method = method_declaration(method) if method in METHODS else None
    sampled_wall_braking = config["method"].get("sampled_wall_braking", False)
    if "sampled_wall_braking" in config["method"] and expected_method is not None:
        expected_method["sampled_wall_braking"] = sampled_wall_braking
    preserve_lanes = config["method"].get("preserve_straight_lane_separation", False)
    if "preserve_straight_lane_separation" in config["method"] and expected_method is not None:
        expected_method["preserve_straight_lane_separation"] = preserve_lanes
    if type(preserve_lanes) is not bool or preserve_lanes and method != "full":
        raise ValueError("Straight lane separation requires the complete Full pair filter")
    capture = config["method"].get("slew_aware_capture", False)
    if "slew_aware_capture" in config["method"] and expected_method is not None:
        expected_method["slew_aware_capture"] = capture
    if type(capture) is not bool or capture and (
            config["runtime"]["robust_control"].get("linear_slew_limit_mps2", 0) <= 0 or
            config["runtime"]["robust_control"].get("angular_slew_limit_radps2", 0) <= 0):
        raise ValueError("Slew capture requires both actual-request limits")
    if (type(sampled_wall_braking) is not bool or sampled_wall_braking and
            (method != "full" or any(config["observation"].get(key, 0) != 0 for key in
                ("bias_y_m", "delay_s")))):
        raise ValueError("Sampled wall braking requires the full method and undelayed synchronous observations")
    if (declaration.get("scope") != "Exp1_gazebo_bounded_disturbance_v1" or method not in METHODS
            or config["method"] != expected_method
            or type(declaration.get("seed")) is not int or not 0 <= declaration["seed"] < 2**32
            or declaration.get("phase") not in ("development", "confirmation")):
        raise ValueError("Invalid physical experiment method, phase or seed")
    if any(config["scenario"].get(key) != value for key, value in SCENE.items()):
        raise ValueError("The experiment retains the original Exp1 task, geometry and horizon")
    if type(config["scenario"].get("circulation")) is not bool:
        raise ValueError("Circulation must be an explicit boolean")
    if config["common"]["shape"] != {"half_length": .5, "half_width": .3} or config["common"]["stopping"]["dt"] != .02:
        raise ValueError("The physical shape and control hold differ from Exp1")
    for key in ("position_error_m", "yaw_error_rad", "delay_s"):
        value = config["observation"][key]
        if not finite_number(value) or value < 0:
            raise ValueError("Observation error and delay must be finite and nonnegative")
    if config["observation"].get("pose_delay_s", 0.0) not in (0.0, .02, .04):
        raise ValueError("Pose sensor delay must be zero, one or two original control periods")
    if config["observation"].get("noise_mode") != "source_epoch_v1" or config["observation"].get("seed") != declaration["seed"]:
        raise ValueError("Use the shared source epoch noise seed")
    rho = config["common"]["clearance_budget"]["rho_m"]
    if not finite_number(rho) or rho < 0:
        raise ValueError("Geometric inflation must be finite and nonnegative")
    if sampled_wall_braking:
        radius = math.hypot(.5, .3)
        pose = config["observation"]
        from python_sim.core.clearance_budget import delayed_pose_error_bounds
        position, heading = delayed_pose_error_bounds(pose, config["common"]["stopping"], declaration["disturbance_bounds"])
        required = (position + 2 * radius * math.sin(min(heading, math.pi) / 2)
                    + max(config["common"]["stopping"]["v_max"], abs(config["common"]["stopping"]["v_min"]))
                    * heading * DEADLINE_S)
        if rho < required:
            raise ValueError("Sampled wall braking rho must cover initial pose over the synchronous NET hold")
    if config["common"]["clearance_budget"]["delta_req_m"] != .02 or config["common"]["required_clearance_m"] != .02:
        raise ValueError("The physical clearance line is 20 mm")
    if any(config["runtime"].get(key) != value for key, value in DIAGNOSTIC_RUNTIME.items()):
        raise ValueError("Use the native fleet owner and synchronous 20 ms execution")
    drive = config["common"]["drive"]
    bounds = declaration["disturbance_bounds"]
    if (len(bounds) != 2 or not all(finite_number(value) and value >= 0 for value in bounds)
            or not finite_number(config["plant"]["motor_time_constant"])
            or config["plant"]["motor_time_constant"] <= 0):
        raise ValueError("Drive bounds must be nonnegative and the motor time constant must be positive")
    if [drive["residual_v_bound"], drive["residual_omega_bound"]] != declaration["disturbance_bounds"]:
        raise ValueError("The declared drive bounds differ from the controller configuration")
    gain = config["common"]["braking"]["k2"]
    if not finite_number(gain) or gain <= 0 or config["common"]["robustness"]["k2"] != gain:
        raise ValueError("Use one finite positive pre-fixed barrier gain and matching robust margins")
    robust = config["runtime"]["robust_control"]
    slew = robust.get("angular_slew_limit_radps2", 0.0)
    if not finite_number(slew) or slew < 0:
        raise ValueError("Angular slew must be finite nonnegative")
    slew = robust.get("linear_slew_limit_mps2", 0.0)
    if not finite_number(slew) or slew < 0:
        raise ValueError("Linear slew must be finite nonnegative")
    if (robust["reserve_residual_in_raw_authority"] is not False or
            not all(finite_number(robust[key]) and robust[key] >= .02 * bound
                    for key, bound in zip(("speed_tube_v", "speed_tube_w"), declaration["disturbance_bounds"], strict=True))):
        raise ValueError("Use disturbance-sized speed tubes and the physical raw authority")
    return config


def percentiles(values):
    if not values:
        return None
    if any(not finite_number(value) or value < 0 for value in values):
        raise ValueError("Timing values must be finite nonnegative measurements")
    ordered = sorted(values)
    result = {}
    for name, q in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.0)):
        offset = (len(ordered) - 1) * q
        low, high = math.floor(offset), math.ceil(offset)
        result[name] = ordered[low] + (ordered[high] - ordered[low]) * (offset - low)
    return result


def timing_summary(values, total=None):
    total = len(values) if total is None else total
    if type(total) is not int or total < len(values):
        raise ValueError("Timing denominator must include every recorded cycle")
    missing = total - len(values)
    over = sum(value > DEADLINE_S for value in values)
    return {"samples": len(values), "recorded_cycle_denominator": total, "missing_measurements": missing,
        "milliseconds": percentiles([value * 1000 for value in values]),
        "over20ms": sum(value > DEADLINE_S for value in values),
        "over20ms_fraction": over / total if total and missing == 0 else None,
        "over20ms_fraction_bounds": [over / total, (over + missing) / total] if total else None,
        "threshold_ms": 20.0}


class TimingRecords:
    """Count failed and late real frames too; shared fleet computation is counted once."""

    def __init__(self):
        self.robots = {0: [], 1: []}
        self.fleet = {}
        self.unidentified_fleet = []
        self.unidentified_robot_frames = 0
        self.integrity_errors = []
        self.contract_failures = Counter()
        self.reported_commands = 0
        self.reports = []
        self.first_source_ns = None

    def add(self, row):
        kind = row.get("kind")
        if kind == "observation" and type(row.get("stamp_ns")) is int and self.first_source_ns is None:
            self.first_source_ns = row["stamp_ns"]
        if kind == "controller_metrics":
            robot = row.get("robot_id")
            view = {key: row[key] for key in ("robot_id", "fleet_compute_identity", "full_online_chain_s",
                "all_publish_done_steady_ns", "cold_start", "receipt_to_command_s", "qualified", "tier", "slack",
                "dmpc_replanning", "dmpc_single_car_ocp_s", "dmpc_replan_round_s") if key in row}
            if robot not in self.robots:
                self.integrity_errors.append("controller_metrics_robot_identity")
                self.unidentified_robot_frames += 1
            else:
                self.robots[robot].append(view)
            if row.get("diagnostic_execution") is not True:
                self.integrity_errors.append("controller_metrics_missing_explicit_diagnostic_execution")
            for key in ("qualified", "has_result", "original_candidate_qualified", "actual_command_qualified",
                    "finite_target_valid", "execution_contract_passed", "original_recorder_publication_gate_passed"):
                if row.get(key) is False:
                    self.contract_failures[key] += 1
            if row.get("pair_continuation_history_committed") is False:
                self.contract_failures["history_not_committed"] += 1
            if row.get("deadline_missed") is True:
                self.contract_failures["deadline_missed"] += 1
            if row.get("tier") == 2:
                self.contract_failures["Tier2"] += 1
            if row.get("slack", 0) and finite_number(row["slack"]):
                self.contract_failures["safety_slack_nonzero"] += 1
            if row.get("error"):
                self.contract_failures["error:" + str(row["error"])] += 1
            fault = row.get("fault_reason")
            if fault and fault not in ("None", "none", "", "accepted"):
                self.contract_failures["fault_reason:" + str(fault)] += 1
            identity = row.get("fleet_compute_identity", {})
            key = (identity.get("session_generation"), identity.get("source_epoch_ns"))
            if row.get("fleet_owner") is not True or any(type(value) is not int or value < 0 for value in key):
                self.integrity_errors.append("missing_shared_fleet_compute_identity")
                self.unidentified_fleet.append(view)
                return
            previous = self.fleet.get(key)
            if previous is None:
                self.fleet[key] = view
            elif previous.get("full_online_chain_s") != row.get("full_online_chain_s") or \
                    previous.get("all_publish_done_steady_ns") != row.get("all_publish_done_steady_ns"):
                self.integrity_errors.append("shared_fleet_timing_disagrees_between_robot_records")
        elif kind == "command":
            self.reported_commands += 1
        elif kind == "execution_report":
            self.reports.append({key: row[key] for key in ("phase", "source_steady_ns",
                "publish_steady_ns", "command_receipt_steady_ns", "apply_steady_ns", "hold_end_steady_ns") if key in row})

    def result(self):
        def measured(rows, field):
            return [row[field] for row in rows if finite_number(row.get(field)) and row[field] >= 0]
        unique = list(self.fleet.values()) + self.unidentified_fleet
        result = {"fleet_shared_span_count": len(self.fleet), "unidentified_fleet_frames_retained": len(self.unidentified_fleet),
            "unidentified_robot_frames_retained": self.unidentified_robot_frames,
            "shared_compute_counting": "one session/source identity once; identity-missing real frames remain unmerged in the denominator",
            "all_online_samples": timing_summary(measured(unique, "full_online_chain_s"), len(unique)),
            "cold": timing_summary(measured([row for row in unique if row.get("cold_start") is True], "full_online_chain_s"),
                sum(row.get("cold_start") is True for row in unique)),
            "warm": timing_summary(measured([row for row in unique if row.get("cold_start") is False], "full_online_chain_s"),
                sum(row.get("cold_start") is False for row in unique)),
            "temperature_unclassified": timing_summary(measured([row for row in unique if type(row.get("cold_start")) is not bool],
                "full_online_chain_s"), sum(type(row.get("cold_start")) is not bool for row in unique)),
            "robots": {}, "missing_full_online_chain_measurements": sum(not finite_number(row.get("full_online_chain_s")) for row in unique),
            "integrity_errors": self.integrity_errors, "original_contract_failures": dict(self.contract_failures),
            "dmpc_algorithm_timing_is_separate": True,
            "dmpc_single_car_ocp_ms": {}, "dmpc_whole_replan_round_ms": None,
            "dmpc_replanning_cycles": sum(row.get("dmpc_replanning") is True for row in unique),
            "declared_dmpc_replan_period_s": .1, "actual_command_hold_s": .02}
        for robot, rows in self.robots.items():
            result["robots"][str(robot)] = {"recorded_frames": len(rows),
                "full_online_chain": timing_summary(measured(rows, "full_online_chain_s"), len(rows)),
                "receipt_to_publish": timing_summary(measured(rows, "receipt_to_command_s"), len(rows)),
                "original_qualified_frames": sum(row.get("qualified") is True for row in rows),
                "unqualified_frames": sum(row.get("qualified") is False for row in rows),
                "Tier2_frames": sum(row.get("tier") == 2 for row in rows),
                "maximum_safety_slack": max(measured(rows, "slack"), default=None)}
            ocp = measured([row for row in rows if row.get("dmpc_replanning") is True], "dmpc_single_car_ocp_s")
            result["dmpc_single_car_ocp_ms"][str(robot)] = percentiles([value * 1000 for value in ocp])
        rounds = measured([row for row in unique if row.get("dmpc_replanning") is True], "dmpc_replan_round_s")
        result["dmpc_whole_replan_round_ms"] = percentiles([value * 1000 for value in rounds])
        durations = {name: [] for name in ("source_to_publish_ms", "source_to_command_receipt_ms",
            "publish_to_command_receipt_ms", "command_receipt_to_apply_ms", "publish_to_apply_ms", "apply_to_hold_end_ms")}
        for report in self.reports:
            for name, first, last in (("source_to_publish_ms", "source_steady_ns", "publish_steady_ns"),
                    ("source_to_command_receipt_ms", "source_steady_ns", "command_receipt_steady_ns"),
                    ("publish_to_command_receipt_ms", "publish_steady_ns", "command_receipt_steady_ns"),
                    ("command_receipt_to_apply_ms", "command_receipt_steady_ns", "apply_steady_ns"),
                    ("publish_to_apply_ms", "publish_steady_ns", "apply_steady_ns"),
                    ("apply_to_hold_end_ms", "apply_steady_ns", "hold_end_steady_ns")):
                if type(report.get(first)) is int and type(report.get(last)) is int and 0 <= report[first] <= report[last]:
                    durations[name].append((report[last] - report[first]) * 1e-6)
        result["source_apply_hold"] = {name: {"milliseconds": percentiles(values), "samples": len(values),
            "recorded_report_denominator": len(self.reports), "missing_or_invalid_intervals": len(self.reports) - len(values)}
            for name, values in durations.items()}
        result["reported_commands"] = self.reported_commands
        result["reported_execution_phases"] = dict(Counter(str(row.get("phase")) for row in self.reports))
        result["report_timing_scope"] = "all recorded real report phases; raw apply/hold rows retained for independent joins"
        return result


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError("nonfinite physical value: " + key)
    return value


def epoch(row):
    value = row["stamp_ns"]
    if isinstance(value, str):
        if not value.isdecimal():
            raise ValueError("physical epoch is not an integer")
        return int(value)
    if type(value) is not int or value < 0:
        raise ValueError("physical epoch is not a nonnegative integer")
    return value


def physical_stop_reason(row):
    try:
        for key in ("x", "y", "z", "qx", "qy", "qz", "qw", "v", "omega", "vx", "vy", "vz", "wx", "wy", "wz",
                    "requested_torque_l", "requested_torque_r", "motor_torque_l", "motor_torque_r",
                    "joint_torque_l", "joint_torque_r", "wheel_velocity_l", "wheel_velocity_r"):
            number(row, key)
        if sum(number(row, key) for key in ("body_contacts", "peer_contacts", "wall_contacts")) > 0:
            return "actual_physical_contact"
        for side in ("l", "r"):
            limit = number(row, "effort_limit_" + side)
            if limit != 20.0 or abs(number(row, "joint_torque_" + side)) > limit + 1e-9:
                return "actual_joint_effort_domain_failure"
        code = number(row, "fault_code")
        if code == 5:
            return "actual_motor_nonfinite_fault"
        physical_codes = {7: "actual_plugin_physical_fault:7", 8: "actual_motor_nonfinite_fault",
            9: "actual_physical_overturn", 10: "actual_missing_1ms_physics_sample"}
        if code in physical_codes:
            return physical_codes[code]
        if any(abs(number(row, key)) >= math.pi / 2 for key in ("roll", "pitch")):
            return "actual_physical_overturn"
        return None
    except (ValueError, KeyError, TypeError) as error:
        return "actual_physics_record_invalid:" + str(error)


def heading(row):
    x, y, z, w = (number(row, key) for key in ("qx", "qy", "qz", "qw"))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def goal_satisfied(row, goal):
    angle = math.remainder(heading(row) - goal[2], 2 * math.pi)
    return math.hypot(number(row, "x") - goal[0], number(row, "y") - goal[1]) <= .08 and \
        abs(angle) <= math.radians(5) and abs(number(row, "v")) <= .001 and abs(number(row, "omega")) <= .001


class PhysicsRecords:
    """Read actual direct plugin records. A contract refusal does not stop the task."""

    def __init__(self, goals=None):
        self.goals = SCENE["goals"] if goals is None else goals
        self.pending = {0: {}, 1: {}}
        self.last_epochs = {0: None, 1: None}
        self.counts = {0: 0, 1: 0}
        self.gaps, self.duplicates = {0: 0, 1: 0}, {0: 0, 1: 0}
        self.unpaired_discarded = {0: 0, 1: 0}
        self.maximum_physics_gap_ns = {0: None, 1: None}
        self.latest = None
        self.task_latest = None
        self.common_samples = 0
        self.start_ns = None
        self.start_source = None
        self.complete_ns = None
        self.timeout = False
        self.fault = None
        self.goal_first = {0: None, 1: None}
        self.slip = [0.0, 0.0]
        self.wheel_saturations = 0
        self.raw_saturations = 0
        self.watchdogs = 0
        self.rejected_commands = 0
        self.last_progress = None
        self.stall = False
        self.first_task_physics_steady_ns = None
        self.last_task_physics_steady_ns = None
        self.previous_common_steady_ns = None
        self.physics_step_wall_s = []

    def task_start(self, stamp, source="first_actual_fleet_observation"):
        if type(stamp) is int and stamp >= 0 and (self.start_ns is None or stamp < self.start_ns or
                (stamp == self.start_ns and source == "first_actual_fleet_observation")):
            self.start_ns, self.start_source = stamp, source
            if self.complete_ns is not None and self.complete_ns > stamp + HORIZON_NS:
                self.complete_ns = None
            self.timeout = bool(self.latest and self.latest[0] - stamp >= HORIZON_NS and self.complete_ns is None)

    def add_batch(self, robot, rows):
        for row in rows:
            stamp = epoch(row)
            last = self.last_epochs[robot]
            if last is not None:
                if stamp <= last:
                    self.duplicates[robot] += 1
                elif stamp - last != STEP_NS:
                    self.gaps[robot] += max(1, (stamp - last) // STEP_NS - 1)
                if stamp > last:
                    self.maximum_physics_gap_ns[robot] = max(self.maximum_physics_gap_ns[robot] or 0, stamp - last)
            self.last_epochs[robot], self.counts[robot] = max(last or 0, stamp), self.counts[robot] + 1
            stop = physical_stop_reason(row)
            if stop and self.fault is None:
                self.fault = {"reason": stop, "robot_id": robot, "epoch_ns": stamp, "raw_row": row}
            self.pending[robot][stamp] = row
        common = sorted(set(self.pending[0]) & set(self.pending[1]))
        for stamp in common:
            rows = [self.pending[robot].pop(stamp) for robot in (0, 1)]
            self.latest = (stamp, rows)
            self.common_samples += 1
            if self.fault and stamp >= self.fault["epoch_ns"]:
                continue
            if self.start_ns is None and all(number(row, "applied_ns") >= 0 and number(row, "sequence") > 0 for row in rows):
                self.task_start(min(int(row["source_epoch_ns"]) for row in rows), "first_actual_applied_command_source")
            for robot, row in enumerate(rows):
                if goal_satisfied(row, self.goals[robot]) and self.goal_first[robot] is None:
                    self.goal_first[robot] = stamp
                self.wheel_saturations += any(number(row, "wheel_saturated_" + side) != 0 for side in ("l", "r"))
                self.raw_saturations += any(number(row, "raw_saturated_" + axis) != 0 for axis in ("v", "w"))
                self.watchdogs += number(row, "watchdog") != 0
                self.rejected_commands = max(self.rejected_commands, int(row["rejected_commands"]))
                for index, side in enumerate(("l", "r")):
                    self.slip[index] = max(self.slip[index], abs(number(row, "slip_" + side)))
            if self.start_ns is not None and stamp >= self.start_ns:
                within_task = stamp <= self.start_ns + HORIZON_NS
                if within_task:
                    self.task_latest = (stamp, rows)
                steady = [int(row["physics_steady_ns"]) for row in rows if str(row.get("physics_steady_ns", "")).isdecimal()]
                if within_task and len(steady) == 2:
                    current = max(steady)
                    if self.first_task_physics_steady_ns is None:
                        self.first_task_physics_steady_ns = current
                    self.last_task_physics_steady_ns = current
                    if self.previous_common_steady_ns is not None and current >= self.previous_common_steady_ns:
                        self.physics_step_wall_s.append((current - self.previous_common_steady_ns) * 1e-9)
                    self.previous_common_steady_ns = current
                if self.complete_ns is None and stamp <= self.start_ns + HORIZON_NS and \
                        all(goal_satisfied(row, goal) for row, goal in zip(rows, self.goals, strict=True)):
                    self.complete_ns = stamp
                if stamp - self.start_ns >= HORIZON_NS and self.complete_ns is None:
                    self.timeout = True
                positions = [(number(row, "x"), number(row, "y")) for row in rows]
                if self.last_progress is None:
                    self.last_progress = (stamp, positions)
                elif max(math.dist(before, after) for before, after in zip(self.last_progress[1], positions, strict=True)) >= .01:
                    self.last_progress, self.stall = (stamp, positions), False
                elif stamp - self.last_progress[0] >= 5_000_000_000 and self.complete_ns is None:
                    self.stall = True
        watermark = min(self.last_epochs.values()) if all(value is not None for value in self.last_epochs.values()) else None
        for robot in (0, 1):
            stale = [stamp for stamp in self.pending[robot] if watermark is not None and stamp <= watermark]
            excess = max(0, len(self.pending[robot]) - len(stale) - 4096)
            stale.extend(sorted(set(self.pending[robot]) - set(stale))[:excess])
            for stamp in stale:
                self.pending[robot].pop(stamp)
            self.unpaired_discarded[robot] += len(stale)

    def result(self):
        last_ns, rows = self.latest if self.latest else (None, [])
        task_last_ns, task_rows = self.task_latest if self.task_latest else (None, [])
        observed_s = (last_ns - self.start_ns) * 1e-9 if last_ns is not None and self.start_ns is not None else None
        return {"actual_task_complete": self.complete_ns is not None, "actual_completion_epoch_ns": self.complete_ns,
            "completion_time_s": (self.complete_ns - self.start_ns) * 1e-9 if self.complete_ns is not None and self.start_ns is not None else None,
            "task_horizon_s": 90.0, "task_start_epoch_ns": self.start_ns, "task_start_source": self.start_source,
            "last_common_physics_epoch_ns": last_ns,
            "elapsed_simulation_s": min(90.0, max(0.0, observed_s)) if observed_s is not None else None,
            "observed_simulation_since_task_start_s": observed_s,
            "observed_after_original_endpoint_s": max(0.0, observed_s - 90) if observed_s is not None else None,
            "last_original_task_physics_epoch_ns": task_last_ns,
            "last_original_task_actual_rows": task_rows,
            "task_timeout": self.timeout, "stall_observed": self.stall, "stall_stops_runner": False,
            "stall_definition": "whole fleet moved less than10mm since last progress for5s simulation time",
            "physical_fault": self.fault, "common1ms_samples": self.common_samples,
            "robot1ms_samples": self.counts, "missing1ms_samples": self.gaps, "duplicate_or_reordered_rows": self.duplicates,
            "unpaired_rows_discarded_from_bounded_observer": self.unpaired_discarded,
            "unpaired_rows_still_pending": {robot: len(rows) for robot, rows in self.pending.items()},
            "maximum_physics_gap_ns": self.maximum_physics_gap_ns,
            "task_physics_steady_start_ns": self.first_task_physics_steady_ns,
            "task_physics_steady_last_ns": self.last_task_physics_steady_ns,
            "physics_step_wall_ms": percentiles([value * 1000 for value in self.physics_step_wall_s]),
            "physics_step_wall_samples": len(self.physics_step_wall_s),
            "physics_step_wall_scope": "wall intervals for successive recorded common1ms epochs, including real synchronous calculation waits",
            "original_goal_first_satisfied_epoch_ns": {robot: stamp if self.start_ns is not None and stamp is not None and
                self.start_ns <= stamp <= self.start_ns + HORIZON_NS else None for robot, stamp in self.goal_first.items()},
            "goal_first_satisfied_epoch_ns_including_raw_tail": self.goal_first,
            "original_goal_tolerances": {"position_m": .08, "heading_rad": math.radians(5), "v_mps": .001, "omega_radps": .001},
            "latest_actual_rows": rows, "maximum_abs_slip_mps": self.slip,
            "wheel_saturated1ms_rows": self.wheel_saturations, "raw_saturated1ms_rows": self.raw_saturations,
            "watchdog1ms_rows": self.watchdogs, "maximum_recorded_rejected_commands": self.rejected_commands,
            "continuous20mm_audit": "independent swept audit required; full original raw records retained"}
