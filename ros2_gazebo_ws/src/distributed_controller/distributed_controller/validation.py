"""Acceptance gates for native physics, every controller cycle and fault responses."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from pathlib import Path

import numpy as np

from python_sim.core.smooth_sat_cbf import BrakingParameters, Rectangle, alpha_brk, alpha_brk_prime
from python_sim.core.sqrt_stopping_automaton import PocketBudget, StoppingParameters

from .calibration import (
    check_physical_envelope,
    constraint_error_measurements,
    physical_measurements,
    reserve_stopping_budget,
    telemetry_rows,
)
from .physical_audit import (
    audit_physics,
    columns,
    load_physics,
    pose_envelope,
    resolve_audit_clearance,
    verify_swept_requirement,
)
from .world_assets import world_xml
from .native_execution_audit import NATIVE_VALIDATION_GATES, audit_native_execution, is_native_manifest
from .timing import controller_timing_summary

BASE_VALIDATION_GATES = frozenset(
    {
        "continuous_clearance_positive",
        "independent_clearance_requirement_declared",
        "continuous_required_wall_clearance",
        "continuous_required_pair_clearance",
        "all_cycles_algebraic_feasible",
        "all_cycle_metrics_recorded",
        "controllers_deactivated_before_shutdown",
        "no_scenario_fault",
        "callback_p99_below_20ms",
        "deadline_misses_brake",
        "watchdog_contract",
        "terminal_sustained_rest",
        "position_noise_bound",
        "yaw_noise_bound",
        "extended_braking_finite",
        "no_uncaught_process_exception",
        "physical_assets_match_manifest",
        "late_cycles_physically_braked",
    }
)
RUN_VALIDATION_GATES = frozenset(
    {
        "launch_exit_success",
        "requested_run_duration_reached",
        "fleet_quiesced_before_shutdown",
    }
)
CASCADE_VALIDATION_GATES = frozenset(
    {
        "cascade:both_retreats_and_holds",
        "cascade:rear_opens_front_retreat",
        "cascade:passer_waited_for_both_holds",
        "cascade:both_true_capture_poses_within_budget",
        "cascade:rear_waited_for_front_exit",
        "cascade:four_routes_certified",
    }
)
POCKET_VALIDATION_GATES = frozenset(
    {
        "pocket:calibrated_budget_fits",
        "pocket:all_yielders_captured_and_released",
        "pocket:trigger_to_release_inside_budget",
        "pocket:physical_hold_confirmed",
    }
)


def resolve_validation_requirements(config):
    """Resolve the independent frozen validation declaration, never report gates."""
    validation = config.get("validation", {})
    if not isinstance(validation, Mapping):
        raise ValueError("The frozen validation declaration must be an object")
    outcome = validation.get("outcome", "mission_complete")
    if outcome not in ("mission_complete", "safety_hold"):
        raise ValueError("The frozen validation outcome must be mission_complete or safety_hold")
    requirements = {"require_complete": outcome == "mission_complete"}
    for key in (
        "require_negative",
        "require_watchdog",
        "require_deadline",
        "require_moving_noise_trigger",
        "require_pocket",
        "cascade",
    ):
        value = validation.get(key, False)
        if type(value) is not bool:
            raise ValueError(f"The frozen validation.{key} must be a boolean")
        requirements[key] = value
    return requirements


def native_metrics_failure(row):
    """Keep the first rejected control visible for both passage and fault runs."""
    slack = row.get("slack", 0.0)
    return bool(
        row.get("command_brake")
        or row.get("safety_hold")
        or row.get("tier") == 2
        or not isinstance(slack, Real)
        or not math.isfinite(slack)
        or slack > 0
        or row.get("error")
        or row.get("deadline_missed")
        or row.get("algebraic_feasible") is False
        or row.get("execution_qualified") is False
    )


class FaultProbeProgress:
    """Bounded progress derived from the frozen probe and original telemetry.

    A first failure does not finish a probe with later scheduled injections.
    Completion requires every declared trigger and three seconds of every
    robot's physics after the last required trigger. Physical rest, clearance
    and execution qualifications remain independent acceptance gates.
    """

    REQUIRED_POST_TRIGGER_NS = 3_000_000_000

    def __init__(self, config):
        self.requirements = resolve_validation_requirements(config)
        self.count = len(config["scenario"]["initial_states"])
        self.blackout = config.get("runtime", {}).get("observation_blackout", {})
        self.deadline_probe = config.get("runtime", {}).get("deadline_probe", {})
        self.first_source = None
        self.failure_epoch = None
        self.negative_epoch = None
        self.tier2_epoch = None
        self.noise_epoch = None
        self.deadline_epochs = [None] * self.count
        self.negative_epochs = [None] * self.count
        self.tier2_epochs = [None] * self.count
        self.blackout_start = None
        self.blackout_end = None

    def observe(self, row):
        stamp = row.get("stamp_ns")
        if not isinstance(stamp, int) or isinstance(stamp, bool):
            return
        kind = row.get("kind")
        if kind == "observation":
            if self.first_source is None:
                self.first_source = stamp
            if row.get("noise_active") is True and self.noise_epoch is None:
                self.noise_epoch = stamp
        if (kind == "event" and "fault" in row) or (
            kind == "controller_metrics" and native_metrics_failure(row)
        ):
            self.failure_epoch = stamp if self.failure_epoch is None else min(self.failure_epoch, stamp)
        if kind == "controller_metrics":
            robot = row.get("robot_id")
            valid_robot = type(robot) is int and 0 <= robot < self.count
            wall_h = row.get("wall_h")
            if isinstance(wall_h, Real) and wall_h < 0 and self.negative_epoch is None:
                self.negative_epoch = stamp
            if (valid_robot and isinstance(wall_h, Real) and wall_h < 0
                    and self.negative_epochs[robot] is None):
                self.negative_epochs[robot] = stamp
            if row.get("tier") == 2 and self.tier2_epoch is None:
                self.tier2_epoch = stamp
            if valid_robot and row.get("tier") == 2 and self.tier2_epochs[robot] is None:
                self.tier2_epochs[robot] = stamp
            if (row.get("injected_deadline_probe") is True and valid_robot
                    and self.deadline_epochs[robot] is None):
                self.deadline_epochs[robot] = stamp
        if kind == "event":
            if row.get("observation_blackout") is True and self.blackout_start is None:
                self.blackout_start = stamp
            if (row.get("observation_blackout") is False and self.blackout_start is not None
                    and stamp > self.blackout_start and self.blackout_end is None):
                self.blackout_end = stamp

    def report(self, complete_fleet_physics_epoch):
        requirements = self.requirements
        gates = {"first_failure_recorded": self.failure_epoch is not None}
        anchors = [self.failure_epoch]
        if requirements["require_negative"]:
            gates["negative_wall_exercised"] = self.negative_epoch is not None
            gates["tier2_exercised"] = self.tier2_epoch is not None
            anchors.extend((self.negative_epoch, self.tier2_epoch))
        if requirements["require_moving_noise_trigger"]:
            gates["noisy_source_observed"] = self.noise_epoch is not None
            anchors.append(self.noise_epoch)
        if requirements["require_deadline"]:
            gates["every_robot_deadline_probe_observed"] = bool(
                self.deadline_epochs and all(stamp is not None for stamp in self.deadline_epochs)
            )
            anchors.extend(self.deadline_epochs)
        if requirements["require_watchdog"]:
            after, duration = self.blackout.get("after_s"), self.blackout.get("duration_s")
            schedule = bool(
                isinstance(after, Real) and math.isfinite(after) and after >= 0
                and isinstance(duration, Real) and math.isfinite(duration) and duration > 0
            )
            expected_start = (self.first_source + round(after * 1e9)
                              if schedule and self.first_source is not None else None)
            gates["configured_blackout_finished"] = bool(
                expected_start is not None and self.blackout_start is not None
                and self.blackout_end is not None and self.blackout_start >= expected_start
                and self.blackout_end >= expected_start + round(duration * 1e9)
            )
            anchors.append(self.blackout_end)
        anchor = max((stamp for stamp in anchors if stamp is not None), default=None)
        observed_ns = (None if anchor is None or complete_fleet_physics_epoch is None else
                       complete_fleet_physics_epoch - anchor)
        gates["all_robots_post_trigger_physics_covered"] = bool(
            observed_ns is not None and observed_ns >= self.REQUIRED_POST_TRIGGER_NS
        )
        return {
            "scope": "Frozen probe triggers and all robots' original complete physics ticks; no passage completion credit",
            "required_simulation_s": self.REQUIRED_POST_TRIGGER_NS * 1e-9,
            "first_failure_epoch_ns": self.failure_epoch,
            "completion_anchor_epoch_ns": anchor,
            "last_complete_fleet_physics_epoch_ns": complete_fleet_physics_epoch,
            "observed_simulation_s": None if observed_ns is None else observed_ns * 1e-9,
            "negative_wall_epoch_ns": self.negative_epoch,
            "tier2_epoch_ns": self.tier2_epoch,
            "noise_source_epoch_ns": self.noise_epoch,
            "deadline_probe_epochs_ns": self.deadline_epochs,
            "blackout_start_epoch_ns": self.blackout_start,
            "blackout_end_epoch_ns": self.blackout_end,
            "gates": gates,
            "complete": not requirements["require_complete"] and all(gates.values()),
        }

    def failure_is_declared_probe_response(self, row):
        """Continue scheduled probes only after their declared trigger.

        A motor/model, physical, task, publication or audit failure is an
        independent stop condition even when the same frame carries a probe
        flag. Such a failure cannot be used to wait for later injections.
        """
        reason, stamp, robot = row.get("fault_reason"), row.get("stamp_ns"), row.get("robot_id")
        if type(stamp) is not int or type(robot) is not int or not 0 <= robot < self.count:
            return False
        if row.get("task_fault") or (row.get("error") and row["error"] != reason):
            return False
        if row.get("algebraic_feasible") is False:
            return False
        slack = row.get("slack", 0.0)
        if not isinstance(slack, Real) or not math.isfinite(slack):
            return False
        if reason != "unqualified_actual_command" and (
            row.get("execution_qualified") is False or row.get("tier") == 2 or slack > 0
        ):
            return False
        if reason == "control_deadline" and self.requirements["require_deadline"]:
            work = self.deadline_probe.get("work_s")
            declared = (isinstance(work, Real) and not isinstance(work, bool)
                        and math.isfinite(work) and work > 0)
            trigger = self.deadline_epochs[robot]
            return bool(declared and trigger is not None and trigger <= stamp)
        if reason == "expired_observation" and self.requirements["require_watchdog"]:
            after = self.blackout.get("after_s")
            duration = self.blackout.get("duration_s")
            declared = (isinstance(after, Real) and not isinstance(after, bool)
                        and math.isfinite(after) and after >= 0
                        and isinstance(duration, Real) and not isinstance(duration, bool)
                        and math.isfinite(duration) and duration > 0 and self.first_source is not None)
            return bool(declared and self.blackout_start is not None
                        and self.blackout_start >= self.first_source + round(after * 1e9)
                        and stamp >= self.blackout_start)
        if reason == "unqualified_actual_command" and self.requirements["require_negative"]:
            negative, tier2 = self.negative_epochs[robot], self.tier2_epochs[robot]
            return bool(self.noise_epoch is not None and negative is not None and tier2 is not None
                        and stamp >= max(self.noise_epoch, negative, tier2))
        return False


def required_validation_gates(config, *, require_run_gates=False):
    """Derive mandatory and conditional gates from the frozen config and caller.

    Physical batch collectors explicitly require the run wrapper's launch,
    duration and quiescence gates. A report cannot reduce either this contract
    or the frozen task/fault requirements by omitting a gate or gate manifest.
    """
    if type(require_run_gates) is not bool:
        raise ValueError("require_run_gates must be a boolean")
    requirements = resolve_validation_requirements(config)
    gates = set(BASE_VALIDATION_GATES)
    if requirements["require_complete"]:
        gates.update(("mission_complete", "true_goal_poses_reached"))
    else:
        gates.add("fault_probe_observation_complete")
    if requirements["require_negative"]:
        gates.update(("negative_wall_exercised", "tier2_exercised"))
        if config["common"]["robustness"]["drift_error"] > 0:
            gates.add("reserved_primitive_row_errors_respected")
    if requirements["require_watchdog"]:
        gates.update(("watchdog_exercised", "moving_blackout_stopped_by_watchdog"))
    if requirements["require_deadline"]:
        gates.add("deadline_fault_exercised")
    if requirements["require_moving_noise_trigger"]:
        gates.update(("noise_injected_while_moving", "noisy_phase_uses_fixed_calibrated_filter"))
    if "calibration" in config:
        gates.update(("physical_envelope_respected", "fixed_identification_matches"))
    if config["plant"]["execution_delay"] > 0:
        gates.add("execution_delay_respected")
    scene = config["scenario"]
    if requirements["cascade"] or scene.get("yielders"):
        gates.update(CASCADE_VALIDATION_GATES)
    if requirements["require_pocket"] or scene.get("pocket_pose") or scene.get("yielders"):
        gates.update(POCKET_VALIDATION_GATES)
    if require_run_gates:
        gates.update(RUN_VALIDATION_GATES)
        if not requirements["require_complete"]:
            gates.remove("requested_run_duration_reached")
    if config.get("runtime", {}).get("implementation") == "cpp":
        gates.update(NATIVE_VALIDATION_GATES)
    return frozenset(gates)


def percentiles(values):
    if not values:
        return None
    return dict(
        zip(
            ("p50", "p95", "p99", "max"),
            np.percentile(values, [50, 95, 99, 100]).tolist(),
            strict=True,
        )
    )


def verify_frozen_profile(recorded, declared, *, seed):
    """Compare source settings after checking, then removing derived metadata."""
    observed, expected = deepcopy(recorded), deepcopy(declared)
    for config in (observed, expected):
        requirement = resolve_audit_clearance(config)
        if "clearance_budget" in config["common"]:
            # Fill omitted defaults in a comparison copy only. Validation above
            # rejects conflicting explicit settings in either frozen source.
            budget = requirement["resolved_clearance_budget"]
            common = config["common"]
            common["clearance_budget"] = {
                "delta_req_m": budget["required_wall_m"],
                "delta_num_wall_m": budget["wall_sampling_reserve_m"],
                "delta_num_pair_m": budget["pair_sampling_reserve_m"],
                "rho_m": budget["rho_m"],
            }
            common.setdefault("geometry", {}).setdefault(
                "wall_clearance", budget["wall_clearance_m"]
            )
            common["geometry"].setdefault("pair_clearance", budget["pair_clearance_m"])
            if common.get("required_clearance_m") is None:
                common["required_clearance_m"] = budget["required_wall_m"]
        config.pop("resolved_clearance_budget", None)
        if "resolved_method_options" in config:
            from python_sim.benchmarks.fleet import method_options

            if "method" not in config or config["resolved_method_options"] != method_options(
                config["method"]
            ):
                raise ValueError("The frozen resolved_method_options conflict with method")
            config.pop("resolved_method_options")
    recorded_seed = observed["observation"].pop("seed", None)
    expected_seed = expected["observation"].pop("seed", None)
    if recorded_seed != seed or (expected_seed is not None and expected_seed != seed):
        raise ValueError("The physical observation seed differs from the predeclared plan")
    if observed != expected:
        raise ValueError("The physical profile differs from the predeclared plan")




def clearance_acceptance(report, config, *, historical_required_m=0.02, require_run_gates=False):
    """Consume explicit required-line outcomes; retain legacy diagnostics separately."""
    sweep = report.get("swept")
    requirement = resolve_audit_clearance(config)
    diagnostic = {
        "clearance_evidence_schema": "missing_physical_evidence",
        "required_pair_m": requirement["required_pair_m"],
        "required_wall_m": requirement["required_wall_m"],
        "clearance_requirement_source": requirement["clearance_requirement_source"],
        "clearance_requirement_declared": requirement["clearance_requirement_declared"],
        "clearance_requirement_is_20mm": requirement["clearance_requirement_is_20mm"],
        "required_clearance_passed": False,
        "required_20mm_clearance": False,
        "current_validation_passed": False,
        "passed_20mm_protocol": False,
    }
    if not sweep:
        return diagnostic
    report_version, sweep_version = report.get("schema_version", 1), sweep.get("schema_version", 1)
    if report_version == sweep_version == 1:
        lower = sweep.get("minimum_swept_clearance_lower_bound_m")
        if lower is not None and (
            isinstance(lower, bool) or not isinstance(lower, Real) or not math.isfinite(lower)
        ):
            raise ValueError("The legacy swept minimum must be finite")
        return {
            **diagnostic,
            "clearance_evidence_schema": "legacy",
            "historical_continuous_clearance_positive": sweep.get("strictly_positive"),
            "historical_required_clearance_m": historical_required_m,
            "historical_required_clearance_passed": lower is not None
            and lower >= historical_required_m,
        }
    if report_version != 2 or sweep_version != 2:
        raise ValueError("Unsupported or mixed physical validation/clearance schemas")
    if type(require_run_gates) is not bool:
        raise ValueError("require_run_gates must be a boolean")
    verified = verify_swept_requirement(sweep, config)
    expected_gates = {
        "continuous_clearance_positive": verified["strictly_positive"],
        "independent_clearance_requirement_declared": verified["clearance_requirement_declared"],
        "continuous_required_wall_clearance": verified["required_wall_clearance_passed"],
        "continuous_required_pair_clearance": verified["required_pair_clearance_passed"],
    }
    gates = report.get("gates")
    if (
        not isinstance(gates, Mapping)
        or not gates
        or any(type(v) is not bool for v in gates.values())
    ):
        raise ValueError("The validation gates must contain explicit boolean outcomes")
    required = required_validation_gates(
        config,
        require_run_gates=require_run_gates or bool(RUN_VALIDATION_GATES.intersection(gates)),
    )
    missing = required.difference(gates)
    if missing:
        raise ValueError(
            f"The validation report omits required gates: {', '.join(sorted(missing))}"
        )
    for key, value in expected_gates.items():
        if gates.get(key) is not value:
            raise ValueError(f"The validation gate {key} conflicts with swept clearance")
    expected_protocol = {"clearance_requirement_is_20mm": verified["clearance_requirement_is_20mm"]}
    protocol = report.get("protocol_gates")
    if (
        not isinstance(protocol, Mapping)
        or any(type(v) is not bool for v in protocol.values())
        or (protocol != expected_protocol)
    ):
        raise ValueError("The validation protocol gates conflict with the frozen clearance line")
    for key in (
        "required_pair_m",
        "required_wall_m",
        "clearance_requirement_source",
        "clearance_requirement_declared",
        "clearance_requirement_is_20mm",
        "declared_20mm_clearance_passed",
    ):
        actual, expected = report.get(key), verified[key]
        matches = actual is expected if isinstance(expected, bool) else actual == expected
        if isinstance(expected, Real) and not isinstance(expected, bool):
            matches = (
                not isinstance(actual, bool) and isinstance(actual, Real) and actual == expected
            )
        if not matches:
            raise ValueError(f"The validation {key} conflicts with swept clearance")
    passed = all(gates.values())
    passed_protocol = passed and all(expected_protocol.values())
    if (
        report.get("passed") is not passed
        or report.get("passed_20mm_protocol") is not passed_protocol
    ):
        raise ValueError("The validation pass fields conflict with its final gates")
    return {
        **diagnostic,
        "clearance_evidence_schema": "explicit_required_line",
        "required_clearance_passed": verified["required_clearance_passed"],
        "required_20mm_clearance": verified["declared_20mm_clearance_passed"],
        "current_validation_passed": passed,
        "passed_20mm_protocol": passed_protocol,
    }


def audit_validation(
    directory,
    *,
    require_negative=None,
    require_complete=None,
    require_watchdog=None,
    require_deadline=None,
):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = manifest["config"]
    expected_control_hold_s = StoppingParameters(**config["common"].get("stopping", {})).dt
    native = audit_native_execution(directory) if is_native_manifest(manifest) else None
    requirements = resolve_validation_requirements(config)
    invocation = {
        "require_negative": require_negative,
        "require_complete": require_complete,
        "require_watchdog": require_watchdog,
        "require_deadline": require_deadline,
    }
    for key, value in invocation.items():
        if value is not None:
            if type(value) is not bool or (requirements[key] and not value):
                raise ValueError(f"The validation invocation weakens or malforms frozen {key}")
            requirements[key] = value
    require_negative, require_complete, require_watchdog, require_deadline = (
        requirements[key] for key in invocation
    )
    count = len(config["scenario"]["initial_states"])
    records = list(telemetry_rows(directory))
    observations = [r for r in records if r["kind"] == "observation"]
    events = [r for r in records if r["kind"] == "event"]
    metrics = [r for r in records if r["kind"] == "controller_metrics"]
    if native is not None:
        # Audit C++ effective modes against the original source observations.
        # The native observation message's reference/mode fields are placeholders.
        by_robot = [{r["stamp_ns"]: r for r in metrics if r["robot_id"] == i}
                    for i in range(count)]
        observations = [
            {**row, "modes": [by_robot[i][row["stamp_ns"]]["mode"] for i in range(count)],
             "mission_complete": all(by_robot[i][row["stamp_ns"]].get("mission_complete", False)
                                     for i in range(count))}
            if all(row["stamp_ns"] in by_robot[i] and "mode" in by_robot[i][row["stamp_ns"]]
                   for i in range(count)) else row
            for row in observations
        ]
    sweep = audit_physics(directory)
    measurements = physical_measurements(directory)
    timing, execution, terminal, mode_sequences = {}, {}, {}, {}
    traces = []
    for i in range(count):
        rows = [r for r in metrics if r["robot_id"] == i]
        success = [r for r in rows if "error" not in r]
        evaluated = [r for r in rows if "tier" in r]
        barrier_rows = [r for r in success if isinstance(r.get("wall_h"), Real)
                        and math.isfinite(r["wall_h"])]
        phase_timing = controller_timing_summary(
            rows, expected_dmpc_control_hold_s=expected_control_hold_s,
        )
        misses = [r for r in rows if r.get("deadline_missed")]
        braking = BrakingParameters(**config["common"]["braking"])
        barrier = [
            [alpha_brk(r["wall_h"], braking), alpha_brk_prime(r["wall_h"], braking)]
            for r in barrier_rows
        ]
        timing[str(i)] = {
            "cycles": len(rows),
            "successful_qps": len(success),
            "algebraic_feasible_cycles": sum(r.get("algebraic_feasible", False) for r in rows),
            "algebraic_feasible_fraction": sum(r.get("algebraic_feasible", False) for r in rows)
            / len(rows)
            if rows
            else 0,
            "errors": dict(Counter(r["error"] for r in rows if "error" in r)),
            "tier2_cycles": sum(r["tier"] == 2 for r in evaluated),
            "negative_wall_cycles": sum(r["wall_h"] < 0 for r in barrier_rows),
            "max_slack": max((r["slack"] for r in evaluated), default=None),
            "minimum_observed_wall_h": min((r["wall_h"] for r in barrier_rows), default=None),
            "extended_braking_values_finite": bool(barrier and np.isfinite(barrier).all()),
            "extended_braking_derivative_max": max((r[1] for r in barrier), default=None),
            "deadline_misses": len(misses),
            "deadline_braking_cycles": sum(r.get("command_brake", False) for r in misses),
            "deadline_fault_injections": sum(r.get("injected_deadline_probe", False) for r in rows),
            "stale_observation_cycles": sum(r.get("stale_observation", False) for r in rows),
            "expired_motion_rejected_cycles": sum(
                r.get("expired_motion_rejected", False) for r in rows
            ),
            "noisy_cycles": sum(r.get("noise_active", False) for r in rows),
            "filter_phases": dict(Counter(r.get("filter_phase", "unspecified") for r in rows)),
            **phase_timing["phases"],
            "timing_sample_counts": phase_timing["sample_counts"],
            "dmpc_control_hold_summary": phase_timing["dmpc_control_hold_summary"],
        }
        status_path = directory / f"amr_{i}_controller_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        timing[str(i)]["cycle_accounting"] = status
        timing[str(i)]["all_cycle_metrics_recorded"] = bool(
            rows
            and [r.get("cycle_index") for r in rows] == list(range(1, len(rows) + 1))
            and status.get("cycles") == len(rows)
            and status.get("unpublished_metrics") == 0
            and phase_timing["valid"]
        )
        modes = []
        for row in observations:
            if not modes or modes[-1]["mode"] != row["modes"][i]:
                modes.append({"stamp_ns": row["stamp_ns"], "mode": row["modes"][i]})
        mode_sequences[str(i)] = modes
        trace = load_physics(directory / f"amr_{i}_physics.csv")
        traces.append(trace)
        active = trace["command_stamp_ns"] >= 0
        watchdog = active & (trace["watchdog"] == 1)
        execution[str(i)] = {
            "watchdog_epochs_after_first_command": int(sum(watchdog)),
            "watchdog_brake_all": bool(np.all(trace["brake"][watchdog] == 1)),
            "watchdog_zero_reference_all": bool(
                np.all(columns(trace, "ref_v ref_w")[watchdog] == 0)
            ),
            "watchdog_never_integrates": bool(np.all(trace["integrating"][watchdog] == 0)),
        }
        if "receipt_ns" in trace.dtype.names:
            apply_delay = (trace["applied_ns"][active] - trace["receipt_ns"][active]) * 1e-9
            execution[str(i)]["receipt_to_application_s"] = [
                float(min(apply_delay)),
                float(max(apply_delay)),
            ]
            execution[str(i)]["injected_delay_respected"] = bool(
                np.all(apply_delay >= config["plant"]["execution_delay"] - 1e-9)
            )
        last = trace[trace["stamp_ns"] >= trace["stamp_ns"][-1] - 2_000_000_000]
        drift = np.linalg.norm(columns(last, "x y") - [last["x"][0], last["y"][0]], axis=1)
        terminal[str(i)] = {
            "duration_s": float((last["stamp_ns"][-1] - last["stamp_ns"][0]) * 1e-9),
            "speed_max": np.max(abs(columns(last, "v omega")), axis=0).tolist(),
            "position_drift_m": float(max(drift)),
            "sustained_rest": bool(
                last["stamp_ns"][-1] - last["stamp_ns"][0] >= 1_990_000_000
                and np.max(abs(columns(last, "v omega"))) <= 0.001
                and max(drift) < 0.001
            ),
        }
        shape = Rectangle(**config["common"]["shape"])
        final_pose = pose_envelope(last, shape)[0][-1]
        goal = config["scenario"]["goals"][i]
        terminal[str(i)]["goal_position_error_m"] = float(np.linalg.norm(final_pose[:2] - goal[:2]))
        terminal[str(i)]["goal_heading_error_rad"] = float(
            abs(np.arctan2(np.sin(final_pose[2] - goal[2]), np.cos(final_pose[2] - goal[2])))
        )
    complete = [r for r in observations if r["mission_complete"]]
    gates = {
        "continuous_clearance_positive": sweep["strictly_positive"],
        "independent_clearance_requirement_declared": sweep["clearance_requirement_declared"],
        "continuous_required_wall_clearance": sweep["required_wall_clearance_passed"],
        "continuous_required_pair_clearance": sweep["required_pair_clearance_passed"],
        "all_cycles_algebraic_feasible": all(
            t["cycles"] > 0 and t["algebraic_feasible_fraction"] == 1 for t in timing.values()
        ),
        "all_cycle_metrics_recorded": all(t["all_cycle_metrics_recorded"] for t in timing.values()),
        "controllers_deactivated_before_shutdown": all(
            t["cycle_accounting"].get("deactivated_before_shutdown", False) for t in timing.values()
        ),
        "no_scenario_fault": not any("fault" in r for r in events),
        "callback_p99_below_20ms": all(
            t["callback_ms"] is not None and
            (t["callback_ms"]["p99"] <= 20 if native is not None else t["callback_ms"]["p99"] < 20)
            for t in timing.values()
        ),
        "deadline_misses_brake": all(
            t["deadline_misses"] == t["deadline_braking_cycles"] for t in timing.values()
        ),
        "watchdog_contract": all(
            all(
                e[k]
                for k in (
                    "watchdog_brake_all",
                    "watchdog_zero_reference_all",
                    "watchdog_never_integrates",
                )
            )
            for e in execution.values()
        ),
        "terminal_sustained_rest": all(t["sustained_rest"] for t in terminal.values()),
        "position_noise_bound": measurements["observation_error_max"]["position_m"]
        <= config["observation"]["position_error_m"] + 1e-12,
        "yaw_noise_bound": measurements["observation_error_max"]["yaw_rad"]
        <= config["observation"]["yaw_error_rad"] + 1e-12,
        "extended_braking_finite": all(
            t["extended_braking_values_finite"] for t in timing.values()
        ),
    }
    if (directory / "launch.log").exists():
        launch_log = (directory / "launch.log").read_text()
        gates["no_uncaught_process_exception"] = not any(
            token in launch_log
            for token in (
                "Traceback (most recent call last)",
                "process has died",
                "terminate called",
            )
        )
    else:
        gates["no_uncaught_process_exception"] = False
    assets = manifest.get("robot_descriptions", [])
    gates["physical_assets_match_manifest"] = bool(
        len(assets) == count
        and all(
            (directory / name).is_file()
            for name in assets
        )
        and (directory / "generated.world").exists()
        and (directory / "generated.world").read_text()
        == world_xml(config["scenario"]["world"], config["scenario"]["name"])
        and config["common"]["shape"] == {"half_length": 0.5, "half_width": 0.3}
    )
    if require_complete:
        gates["mission_complete"] = bool(complete)
        nominal = config["common"]["nominal"]
        gates["true_goal_poses_reached"] = all(
            t["goal_position_error_m"] <= nominal["goal_position_tolerance"]
            and t["goal_heading_error_rad"] <= nominal["goal_heading_tolerance"]
            for t in terminal.values()
        )
    if require_negative:
        gates["negative_wall_exercised"] = (
            sum(t["negative_wall_cycles"] for t in timing.values()) > 0
        )
        gates["tier2_exercised"] = sum(t["tier2_cycles"] for t in timing.values()) > 0
    noise_trigger = None
    if requirements["require_moving_noise_trigger"]:
        onset = next((r["stamp_ns"] for r in observations if r.get("noise_active")), None)
        noise_trigger = {"source_stamp_ns": onset, "robots": {}}
        for i, trace in enumerate(traces):
            if onset is None:
                continue
            index = int(np.searchsorted(trace["stamp_ns"], onset))
            noise_trigger["robots"][str(i)] = {
                "true_speed_at_onset": float(trace["v"][index]),
                "travel_before_onset_m": float(
                    np.sum(
                        np.linalg.norm(np.diff(columns(trace[: index + 1], "x y"), axis=0), axis=1)
                    )
                ),
            }
        gates["noise_injected_while_moving"] = bool(
            onset is not None
            and len(noise_trigger["robots"]) == count
            and all(
                r["true_speed_at_onset"] > 0.1 and r["travel_before_onset_m"] > 0.2
                for r in noise_trigger["robots"].values()
            )
        )
        gates["noisy_phase_uses_fixed_calibrated_filter"] = bool(
            sum(t["noisy_cycles"] for t in timing.values()) > 0
            and all(
                (r.get("backend") == "amr_control_core_cpp17_double" if native is not None else
                 r.get("filter_phase") == "bounded_error")
                for r in metrics if r.get("noise_active")
            )
        )
    if require_watchdog:
        gates["watchdog_exercised"] = all(
            e["watchdog_epochs_after_first_command"] >= 100 for e in execution.values()
        )
    if require_deadline:
        gates["deadline_fault_exercised"] = all(
            t["deadline_fault_injections"] > 0 for t in timing.values()
        )
    fault_response = audit_fault_responses(config, traces, events, metrics, records=records)
    gates["late_cycles_physically_braked"] = fault_response["all_late_cycles_braked"]
    if require_watchdog:
        gates["moving_blackout_stopped_by_watchdog"] = fault_response["moving_blackout_stopped"]
    envelope = None
    if "calibration" in config:
        envelope = check_physical_envelope(measurements, config["calibration"]["envelope"])
        gates["physical_envelope_respected"] = envelope["passed"]
        identification = Path(config["calibration"]["identification_path"])
        identified = json.loads(identification.read_text()) if identification.is_file() else {}
        gates["fixed_identification_matches"] = bool(
            identification.exists()
            and isinstance(identified.get("envelope"), dict)
            and identified["envelope"] == config["calibration"]["envelope"]
        )
    if config["plant"]["execution_delay"] > 0:
        gates["execution_delay_respected"] = all(
            e.get("injected_delay_respected", False) for e in execution.values()
        )
    cascade = None
    if requirements["cascade"] or config["scenario"].get("yielders"):
        cascade = audit_cascade(config, traces, events)
        gates.update({f"cascade:{k}": v for k, v in cascade["gates"].items()})
    pocket = None
    if (
        requirements["require_pocket"]
        or config["scenario"].get("pocket_pose")
        or config["scenario"].get("yielders")
    ):
        pocket = audit_pocket_stopping(config, traces, observations)
        gates.update({f"pocket:{k}": v for k, v in pocket["gates"].items()})
    row_bounds = None
    robustness = config["common"]["robustness"]
    if require_negative and robustness["drift_error"] > 0:
        row_bounds = constraint_error_measurements(directory, recorded=True)
        gates["reserved_primitive_row_errors_respected"] = bool(
            np.all(np.asarray(row_bounds["gain_error"]) <= robustness["gain_error"])
            and row_bounds["drift_error"] + 2 * row_bounds["projected_model_error"]
            <= robustness["drift_error"]
            and row_bounds["temporal_lipschitz"] <= robustness["temporal_lipschitz"]
        )
    protocol_gates = {"clearance_requirement_is_20mm": sweep["clearance_requirement_is_20mm"]}
    probe_observation = None
    if not requirements["require_complete"]:
        progress = FaultProbeProgress(config)
        for row in records:
            progress.observe(row)
        probe_observation = progress.report(min(int(trace["stamp_ns"][-1]) for trace in traces))
        gates["fault_probe_observation_complete"] = probe_observation["complete"]
    if native is not None:
        gates.update(native["gates"])
    missing = required_validation_gates(config).difference(gates)
    if missing:
        raise ValueError(
            f"The validation audit omitted required gates: {', '.join(sorted(missing))}"
        )
    passed = all(gates.values())
    result = {
        "schema_version": 2,
        "directory": str(directory),
        "platform": manifest["platform"],
        "robot_count": count,
        "required_pair_m": sweep["required_pair_m"],
        "required_wall_m": sweep["required_wall_m"],
        "clearance_requirement_source": sweep["clearance_requirement_source"],
        "clearance_requirement_declared": sweep["clearance_requirement_declared"],
        "clearance_requirement_is_20mm": sweep["clearance_requirement_is_20mm"],
        "declared_20mm_clearance_passed": sweep["declared_20mm_clearance_passed"],
        "gates": gates,
        "passed": passed,
        "protocol_gates": protocol_gates,
        "passed_20mm_protocol": passed and all(protocol_gates.values()),
        "timing": timing,
        "execution": execution,
        "fault_response": fault_response,
        "fault_probe_observation": probe_observation,
        "terminal": terminal,
        "mode_sequences": mode_sequences,
        "policy_ms": percentiles([r["policy_s"] * 1000 for r in events if "policy_s" in r]),
        "completion_time_s": (complete[0]["stamp_ns"] - observations[0]["stamp_ns"]) * 1e-9
        if complete
        else None,
        "swept": sweep,
        "measurements": measurements,
        "envelope": envelope,
        "cascade": cascade,
        "pocket": pocket,
        "noise_trigger": noise_trigger,
        "primitive_row_error_validation": row_bounds,
        "native_execution_audit": native,
    }
    (directory / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def _native_applied_brake(row, trace, records, age):
    """Bind a recorded brake publication to its actual report and physics row.

    The CSV command_stamp_ns is the source epoch, including for an emergency
    brake. The brake's publication time is a separate timestamp. A late cycle
    can publish a brake that still carries the previous observation's source.
    """
    target = row.get("command_stamp_ns")
    receipt = row.get("receipt_steady_ns")
    published = row.get("publish_steady_ns")
    robot = row.get("robot_id")
    if (any(type(value) is not int for value in (target, receipt, published, robot))
            or min(target, receipt, published, robot) < 0 or receipt > published):
        return None
    required_columns = {"stamp_ns", "command_stamp_ns", "sequence", "receipt_ns",
                        "applied_ns", "brake", "integrating", "ref_v", "ref_w"}
    if not required_columns.issubset(trace.dtype.names or ()):
        return None
    commands = [record for record in records
                if record.get("kind") == "command" and record.get("robot_id") == robot
                and record.get("topic") == "emergency_stop"]
    reports = [record for record in records
               if record.get("kind") == "execution_report" and record.get("robot_id") == robot]
    for command in commands:
        command_publish = command.get("publish_ns")
        command_steady = command.get("publish_steady_ns")
        source, sequence = command.get("source_epoch_ns"), command.get("sequence")
        if (any(type(value) is not int for value in (command_publish, command_steady, source, sequence))
                or min(command_publish, command_steady, source) < 0 or sequence <= 0
                or not target <= command_publish < target + age * 1e9
                or command_steady < receipt
                or (command_publish == target and command_steady > published)
                or (command_publish > target and command_steady < published)
                or command.get("stamp_ns") != command_publish
                or command.get("not_before_ns") != command_publish
                or type(command.get("not_after_ns")) is not int
                or command["not_after_ns"] < command_publish
                or command.get("hold_until_ns") != command_publish + 20_000_000
                or command.get("brake") is not True or command.get("qualified") is not False
                or command.get("history_epoch") != -1
                or command.get("raw_control") != [0.0, 0.0] or command.get("net") != [0.0, 0.0]):
            continue
        for report in reports:
            apply, received = report.get("apply_ns"), report.get("receipt_ns")
            receipt_steady, apply_steady = report.get("command_receipt_steady_ns"), report.get("apply_steady_ns")
            if (any(type(value) is not int for value in (apply, received, receipt_steady, apply_steady))
                    or not command_publish <= received <= apply < target + age * 1e9
                    or not command_steady <= receipt_steady <= apply_steady
                    or report.get("stamp_ns") != apply or report.get("publish_ns") != command_publish
                    or report.get("publish_steady_ns") != command_steady
                    or report.get("planned_apply_ns") != command["not_before_ns"]
                    or report.get("hold_until_ns") != command["hold_until_ns"]
                    or report.get("source_epoch_ns") != source or report.get("sequence") != sequence
                    or report.get("phase") != 4 or report.get("valid") is not True
                    or report.get("brake") is not True or report.get("history_epoch") != -1
                    or report.get("reason") != "explicit_emergency_brake"
                    or report.get("raw_control") != command["raw_control"]
                    or report.get("requested_net") != command["net"]):
                continue
            sample = trace[trace["stamp_ns"] == apply]
            if len(sample) != 1:
                continue
            sample = sample[0]
            if not (sample["command_stamp_ns"] == source and sample["sequence"] == sequence
                    and sample["receipt_ns"] == received and sample["applied_ns"] == apply
                    and sample["brake"] == 1 and sample["integrating"] == 0
                    and sample["ref_v"] == sample["ref_w"] == 0):
                continue
            return {"physical_brake_stamp_ns": apply,
                    "brake_source_epoch_ns": source, "brake_sequence": sequence,
                    "brake_publish_ns": command_publish,
                    "brake_publish_steady_ns": command_steady}
    return None


def audit_fault_responses(config, traces, events, metrics, *, records=None):
    """Check applied physics commands as well as the controller's brake flag."""
    age = config.get("calibration", {}).get("envelope", {}).get("source_to_execution_age_s", 0.16)
    late, blackouts = [], []
    for row in metrics:
        if not row.get("deadline_missed"):
            continue
        trace = traces[row["robot_id"]]
        target = row.get("command_stamp_ns", -1)
        begin, end = np.searchsorted(trace["stamp_ns"], [target, target + age * 1e9])
        segment = trace[begin:end]
        # A newer brake can supersede an older queued brake. In both cases a
        # true physical braking epoch must occur inside the fixed age budget.
        native = row.get("backend") == "amr_control_core_cpp17_double"
        bound_brake = _native_applied_brake(row, trace, records or (), age) if native else None
        applied = segment[(segment["brake"] == 1) & (segment["command_stamp_ns"] >= target)] if not native else ()
        # In a cold first cycle the physical watchdog may already hold the
        # robot stopped before any command exists. Credit that response only
        # when the whole source-age window is present and physically braking,
        # with zero references and no integration, rather than relabelling a
        # missing command as delivered.
        watchdog_hold = bool(
            len(segment)
            and segment["stamp_ns"][0] <= target + 1_000_000
            and segment["stamp_ns"][-1] >= target + age * 1e9 - 2_000_000
            and np.all(np.diff(segment["stamp_ns"]) <= 2_000_000)
            and np.all(segment["watchdog"] == 1)
            and np.all(segment["brake"] == 1)
            and np.all(columns(segment, "ref_v ref_w") == 0)
            and np.all(segment["integrating"] == 0)
        )
        late.append(
            {
                "robot": row["robot_id"],
                "cycle_index": row.get("cycle_index"),
                "command_stamp_ns": target,
                "physical_brake_stamp_ns": bound_brake["physical_brake_stamp_ns"]
                if bound_brake is not None
                else int(applied["stamp_ns"][0])
                if len(applied)
                else int(segment["stamp_ns"][0])
                if watchdog_hold
                else None,
                "response_source": "bound_native_controller_command"
                if bound_brake is not None
                else "controller_command"
                if len(applied)
                else "continuous_watchdog_braking"
                if watchdog_hold
                else "missing",
                "braked": bool(target >= 0 and (bound_brake is not None or len(applied) or watchdog_hold)),
                **(bound_brake or {}),
            }
        )
    starts = [r["stamp_ns"] for r in events if r.get("observation_blackout") is True]
    ends = [r["stamp_ns"] for r in events if r.get("observation_blackout") is False]
    for start in starts:
        finish = next((end for end in ends if end > start), None)
        for i, trace in enumerate(traces):
            if finish is None:
                blackouts.append({"robot": i, "start_ns": start, "stopped": False})
                continue
            segment = trace[(trace["stamp_ns"] >= start) & (trace["stamp_ns"] < finish)]
            triggered = np.flatnonzero(segment["watchdog"] == 1)
            rest = np.max(abs(columns(segment, "v omega")), axis=1) <= 0.001
            captures = (
                np.flatnonzero(np.convolve(rest.astype(int), np.ones(100, int), "valid") == 100)
                if len(rest) >= 100
                else []
            )
            blackouts.append(
                {
                    "robot": i,
                    "start_ns": start,
                    "end_ns": finish,
                    "speed_at_blackout": float(segment["v"][0]) if len(segment) else None,
                    "watchdog_start_ns": int(segment["stamp_ns"][triggered[0]])
                    if len(triggered)
                    else None,
                    "rest_start_ns": int(segment["stamp_ns"][captures[0]])
                    if len(captures)
                    else None,
                    "stopped": bool(
                        len(triggered)
                        and len(captures)
                        and captures[0] >= triggered[0]
                        and abs(segment["v"][0]) > 0.1
                    ),
                }
            )
    return {
        "late_cycles": late,
        "all_late_cycles_braked": all(r["braked"] for r in late),
        "blackouts": blackouts,
        "moving_blackout_stopped": len(blackouts) >= len(traces)
        and all(r["stopped"] for r in blackouts),
    }


def audit_pocket_stopping(config, traces, observations):
    """Verify the full trigger-to-release physical tube, including quantized HOLD."""
    scene = config["scenario"]
    specs = scene.get("yielders", [{"robot": 0, "pocket_pose": scene.get("pocket_pose")}])
    budget = PocketBudget(**config["common"]["pocket_budget"])
    envelope = config.get("calibration", {}).get("envelope")
    reserve = (
        reserve_stopping_budget(
            config,
            position_bound=envelope["position_m"],
            yaw_bound=envelope["yaw_rad"],
            age_bound=envelope["source_to_execution_age_s"],
            overrun=envelope["stop_overrun"],
        )
        if envelope is not None
        else None
    )
    captures = {}
    for spec in specs:
        i, target = spec["robot"], spec["pocket_pose"]
        trigger = next(
            (r["stamp_ns"] for r in observations if r["modes"][i] == "YIELD_REV_STOP"), None
        )
        hold = next(
            (
                r["stamp_ns"]
                for r in observations
                if trigger is not None
                and r["stamp_ns"] >= trigger
                and r["modes"][i] == "YIELD_HOLD"
            ),
            None,
        )
        release = next(
            (
                r["stamp_ns"]
                for r in observations
                if hold is not None and r["stamp_ns"] > hold and r["modes"][i] == "CRUISE"
            ),
            None,
        )
        if trigger is None or hold is None or release is None:
            captures[str(i)] = {"captured_and_released": False}
            continue
        trace = traces[i]
        segment = trace[(trace["stamp_ns"] >= trigger) & (trace["stamp_ns"] < release)]
        pose = pose_envelope(segment, Rectangle(**config["common"]["shape"]))[0]
        position = np.linalg.norm(pose[:, :2] - target[:2], axis=1)
        heading = abs(np.arctan2(np.sin(pose[:, 2] - target[2]), np.cos(pose[:, 2] - target[2])))
        held = segment[segment["stamp_ns"] >= hold]
        rest = np.max(abs(columns(held, "v omega")), axis=1) <= 0.001
        sustained = len(rest) >= 100 and bool(
            np.any(np.convolve(rest.astype(int), np.ones(100, int), "valid") == 100)
        )
        captures[str(i)] = {
            "trigger_ns": trigger,
            "hold_ns": hold,
            "release_ns": release,
            "captured_and_released": True,
            "maximum_position_error_m": float(max(position)),
            "maximum_heading_error_rad": float(max(heading)),
            "within_dual_budget": bool(
                max(position) <= budget.position_tolerance
                and max(heading) <= budget.heading_tolerance
            ),
            "hold_duration_s": (release - hold) * 1e-9,
            "sustained_unquantized_rest": sustained,
        }
    gates = {
        "calibrated_budget_fits": reserve is not None and reserve["fits_configured_budget"],
        "all_yielders_captured_and_released": all(
            r["captured_and_released"] for r in captures.values()
        ),
        "trigger_to_release_inside_budget": all(
            r.get("within_dual_budget", False) for r in captures.values()
        ),
        "physical_hold_confirmed": all(
            r.get("sustained_unquantized_rest", False)
            and r.get("hold_duration_s", 0) >= budget.dwell_time
            for r in captures.values()
        ),
    }
    return {"gates": gates, "budget": reserve, "captures": captures}


def audit_cascade(config, traces, events):
    """Verify the physical pocket order independently of the mission-complete flag."""
    scene, budget = config["scenario"], PocketBudget(**config["common"]["pocket_budget"])
    specs = sorted(scene["yielders"], key=lambda r: -r["pocket_pose"][0])
    front, rear = (s["robot"] for s in specs)
    events = [{"stamp_ns": r["stamp_ns"], **r["cascade"]} for r in events if "cascade" in r]

    def first(robot, mode, previous=None):
        return next(
            (
                r["stamp_ns"]
                for r in events
                if r["robot"] == robot
                and r["mode"] == mode
                and (previous is None or r.get("previous") == previous)
            ),
            None,
        )

    hold_stamps = {s["robot"]: first(s["robot"], "YIELD_HOLD") for s in specs}
    retreat = {s["robot"]: first(s["robot"], "YIELD_REV_CRUISE") for s in specs}
    release = {s["robot"]: first(s["robot"], "CRUISE", "YIELD_HOLD") for s in specs}
    passer = traces[scene["passer"]]
    moving = np.flatnonzero(abs(passer["v"]) > 0.03)
    pass_begin = int(passer["stamp_ns"][moving[0]]) if len(moving) else None
    captured = {}
    for spec in specs:
        i, stamp = spec["robot"], hold_stamps[spec["robot"]]
        if stamp is None:
            continue
        native = traces[i]
        index = int(np.searchsorted(native["stamp_ns"], stamp))
        q = pose_envelope(native[index : index + 1], Rectangle(**config["common"]["shape"]))[0][0]
        target = spec["pocket_pose"]
        captured[str(i)] = {
            "position_error_m": float(np.linalg.norm(q[:2] - target[:2])),
            "heading_error_rad": float(
                abs(np.arctan2(np.sin(q[2] - target[2]), np.cos(q[2] - target[2])))
            ),
        }
    front_exit = first(front, "EXIT_ROUTE_CLEAR")
    routes = [
        r
        for r in events
        if r.get("route") is not None and r["mode"] in ("YIELD_REV_CRUISE", "CRUISE")
    ]
    gates = {
        "both_retreats_and_holds": all(
            v is not None for v in [*retreat.values(), *hold_stamps.values()]
        ),
        "rear_opens_front_retreat": retreat[rear] is not None
        and retreat[front] is not None
        and retreat[rear] < retreat[front],
        "passer_waited_for_both_holds": pass_begin is not None
        and all(t is not None and t < pass_begin for t in hold_stamps.values()),
        "both_true_capture_poses_within_budget": len(captured) == 2
        and all(
            r["position_error_m"] <= budget.position_tolerance
            and r["heading_error_rad"] <= budget.heading_tolerance
            for r in captured.values()
        ),
        "rear_waited_for_front_exit": front_exit is not None
        and release[rear] is not None
        and front_exit < release[rear],
        "four_routes_certified": len(routes) == 4 and all(r["route"]["clear"] for r in routes),
    }
    return {
        "gates": gates,
        "events": events,
        "capture_poses": captured,
        "passer_motion_start_ns": pass_begin,
        "retreat_stamps": retreat,
        "hold_stamps": hold_stamps,
        "release_stamps": release,
    }
