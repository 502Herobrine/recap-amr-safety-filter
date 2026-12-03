"""Strict native candidate records; physical acceptance requires another protocol."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace

import numpy as np

from python_sim.controller import tracking_clf
from python_sim.core._constraint_rows import row_arrays, row_families, row_labels
from python_sim.core.lexicographic_hocbf_qp import QPParameters
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from python_sim.core.types import configuration_version as checked_version

from .fleet_policy import FleetTaskPolicy, NominalContext, TaskView
from .native_runtime import (
    CONTROL_NS,
    PLANNING_NS,
    SourceEpochError,
    StrictSourceGrid,
    build_native_runtime,
    resolve_native_config,
)
from .runtime import BoundedNoise, quantize_rest

SCHEMA = "native_candidate_v2"
_TRANSPORT_FIELDS = (
    "command_topic",
    "issued_epoch_ns",
    "published_epoch_ns",
    "transport_received_epoch_ns",
    "applied_epoch_ns",
    "hold_end_epoch_ns",
    "published_net_controls",
    "actual_net_controls",
    "physical_raw_controls",
    "geometry_audit",
    "watchdog_event",
    "cold_start_evidence",
    "deactivation_evidence",
    "run_wrapper_evidence",
)
_PHYSICAL_GATES = (
    "continuous_geometric_clearance_verified",
    "true_goal_completion_verified",
    "actual_input_hold_verified",
    "physical_deadlines_verified",
    "watchdog_verified",
    "cold_start_deactivation_verified",
    "run_wrapper_verified",
)


def _json_value(value):
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _finite_array(value, shape):
    if value is None:
        raise ValueError("A required finite native array is missing")
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"A finite native array of shape {shape} is required")
    return array


def _equal_array(actual, expected, *, atol=1e-12):
    expected = np.asarray(expected, dtype=float)
    return bool(np.allclose(_finite_array(actual, expected.shape), expected, rtol=0, atol=atol))


def _bool(value):
    if type(value) is not bool:
        raise ValueError("Native gate and decision fields must be boolean")
    return value


def _epoch(value):
    if type(value) is not int or value < 0:
        raise ValueError("Native epochs must be nonnegative integer nanoseconds")
    return value


def _seconds(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Native durations must be finite nonnegative seconds")
    return float(value)


def native_binding(config, task, *, seed):
    """Describe the configured task, version and numerical budgets."""
    config = resolve_native_config(config)
    if (
        not isinstance(task, TaskView)
        or TaskView.from_config(config, source_clock_origin_ns=task.source_clock_origin_ns) != task
    ):
        raise ValueError("Native validation must bind the exact configured task")
    seed = BoundedNoise._index(seed, "seed")
    if config.get("observation", {}).get("noise_mode") != BoundedNoise.INDEXED:
        raise ValueError("Native validation requires the explicit source_epoch_v1 noise protocol")
    kind = config["resolved_method_options"].get("controller", "rectangle")
    protocol = {
        "required_clearance_m": 0.020,
        "source_clock_origin_ns": task.source_clock_origin_ns,
        "control_period_ns": CONTROL_NS,
        "task_timeout_epoch_ns": task.source_clock_origin_ns + task.max_time_ns,
        "physical_execution_supported": False,
        "timing_scope": "source validation, noise, policy, native control and candidate preparation",
        "transport_and_execution_included": False,
        "noise_mode": BoundedNoise.INDEXED,
        "noise_seed": seed,
    }
    if kind == "dmpc":
        from python_sim.baselines.dmpc import DMPCParameters, residual_tolerances

        native = asdict(DMPCParameters(**config["resolved_method_options"]["dmpc"]))
        protocol.update(
            {
                "planning_period_ns": PLANNING_NS,
                "planning_budget_s": PLANNING_NS / 1e9,
                "hold_budget_s": CONTROL_NS / 1e9,
                "sequential_ocp_order": [0, 1],
                "native_parameters": native,
                "residual_tolerances": residual_tolerances(DMPCParameters(**native)),
            }
        )
    else:
        protocol["control_budget_s"] = CONTROL_NS / 1e9
        protocol["qp_parameters"] = asdict(QPParameters(**config["common"].get("qp", {})))
    return {
        "method": deepcopy(config["method"]),
        "method_options": deepcopy(config["resolved_method_options"]),
        "backend": "native_dmpc_owner" if kind == "dmpc" else "native_local_qp",
        "config": config,
        "configuration_version": checked_version(config["common"].get("configuration_version", 0)),
        "task": task.to_dict(),
        "protocol": protocol,
    }


def required_native_gates(binding):
    gates = {
        "binding_retained",
        "source_clock_replay_retained",
        "source_and_noise_recorded",
        "policy_inputs_retained",
        "finite_native_controls",
        "native_boxes_respected",
        "raw_net_mapping_retained",
        "candidate_timing_recorded",
        "candidate_only_execution_separation",
    }
    if binding["backend"] == "native_dmpc_owner":
        gates.update(
            {
                "native_planning_budget_retained",
                "native_hold_budget_retained",
                "dmpc_residual_categories_retained",
                "dmpc_applied_residuals_respected",
            }
        )
    else:
        gates.add("qp_relaxed_rows_and_clf_retained")
        if binding["method_options"].get("controller", "rectangle") == "rectangle":
            gates.add("full_braking_fields_finite")
            if binding["method_options"].get("sampled_separation", False):
                gates.add("full_sampled_cycle_fields_retained")
    return frozenset(gates)


def _snapshot_fields(snapshot, index):
    return _json_value(
        {
            "barrier_fields": {
                "minimum_wall_h": snapshot.minimum_wall_h[index],
                "minimum_wall_psi1": snapshot.minimum_wall_psi1[index],
                "minimum_wall_drift": snapshot.minimum_wall_drift[index],
                "pair_evaluations": {
                    str(pair): {
                        key: getattr(value, key, None) for key in ("h", "hdot", "psi1", "drift")
                    }
                    for pair, value in snapshot.pairs.items()
                },
            },
            "snapshot_interfaces": {
                "active_pairs": snapshot.active_pairs,
                "branch_admitted": snapshot.branch_admitted,
                "selected_branches": snapshot.selected_branches,
                "pair_cycle_certificates": snapshot.pair_cycle_certificates,
                "static_cycle_certificates": snapshot.static_cycle_certificates,
                "common_feasible": None
                if snapshot.common_feasible is None
                else snapshot.common_feasible[index],
                "static_support_nonempty": None
                if snapshot.static_support_nonempty is None
                else snapshot.static_support_nonempty[index],
                "wall_cycle_lower_bound": None
                if snapshot.wall_cycle_lower_bound is None
                else snapshot.wall_cycle_lower_bound[index],
                "wall_start_budget": None
                if snapshot.wall_start_budget is None
                else snapshot.wall_start_budget[index],
            },
        }
    )


class _NativeContractReplay:
    """Offline native constraint/box reconstruction; never solve a QP or OCP.

    The session candidate duration ends before collector append/report/audit.
    Reconstructing these records is separate evidence-validation work, not a
    measured callback or the DMPC planning/holding duration.
    """

    def __init__(self, binding):
        self.binding = binding
        self.context = NominalContext.from_common(binding["config"]["common"])
        self.local_controllers = None
        stop = self.context.stopping
        self.dmpc_box_context = SimpleNamespace(
            stopping=stop,
            velocity=(stop.v_min, stop.v_max, stop.omega_max),
            limits=tuple(self.context.drives[0].parameters.net_limits),
        )

    def local_snapshot(self, states, policy, index, branches):
        if self.local_controllers is None:
            self.local_controllers = tuple(
                build_native_runtime(self.binding["config"], robot_id=i).controller
                for i in range(2)
            )
        controller = self.local_controllers[index]
        if self.binding["method_options"].get("controller") == "poly_cbf":
            return controller.constraints(states, policy.effective_modes, policy.priorities)
        return controller.constraints(
            states, policy.effective_modes, policy.priorities, local_index=index,
            pair_branch_replay={(0, 1): branches[str((0, 1))]} if str((0, 1)) in branches else {},
        )

    def dmpc_raw_box(self, state, mode, index):
        from python_sim.baselines.dmpc import DMPC

        drive = self.context.drives[index]
        # Invoke the original numeric applied-box method with its exact three
        # constructor fields; no DMPC instance, plan or OCP is built here.
        net_box = DMPC.applied_box(self.dmpc_box_context, state, mode, drive)
        return drive.actuator_box_for_net(state, net_box)


def _solution_record(solution, snapshot, index, state, drive, reference, *, planner):
    raw = np.array(solution.control, dtype=float)
    net = drive.net_acceleration(state, raw)
    box = snapshot.boxes[index]
    drift, gains = drive.damping(state.nu), drive.parameters.gains
    record = {
        "robot_id": index,
        "computed_raw_control": raw,
        "computed_net_control": net,
        "raw_box": {"lower": box.lower, "upper": box.upper},
        "net_box": {"lower": box.lower * gains + drift, "upper": box.upper * gains + drift},
        "native_tier": solution.tier,
        "native_maximum_slack": solution.maximum_slack,
        "native_maximum_slack_unit": "mixed_native_residual_units"
        if planner
        else "native_row_units",
    }
    if planner:
        return _json_value(record)
    normals, offsets = row_arrays(snapshot.rows[index])
    labels, families = row_labels(snapshot.rows[index]), row_families(snapshot.rows[index])
    residuals = normals @ raw + offsets
    if not len(residuals) == len(solution.residuals) == len(solution.safety_slack) == len(labels):
        raise ValueError("QP output must retain every row residual and slack")
    clf = tracking_clf(state, drive, reference)
    record.update(
        {
            "native_status": solution.status,
            "native_row_count": len(residuals),
            "native_solution_labels": list(solution.labels),
            "rows": [
                {
                    "row_index": j,
                    "label": label,
                    "family": family,
                    "normal": normal,
                    "offset": offset,
                    "residual": residual,
                    "solver_residual": solution.residuals[j],
                    "slack": solution.safety_slack[j],
                    "unit": "rad/s^2" if family == "parallel" else "m/s^2",
                }
                for j, (normal, offset, label, family, residual) in enumerate(
                    zip(normals, offsets, labels, families, residuals, strict=True)
                )
            ],
            "clf": {
                "normal": clf.normal,
                "offset": clf.offset,
                "residual": float(clf.normal @ raw + clf.offset),
                "slack": solution.clf_slack,
            },
            **_snapshot_fields(snapshot, index),
        }
    )
    return _json_value(record)


def collect_native_record(step, binding):
    if checked_version(step.configuration_version) != binding["configuration_version"]:
        raise ValueError("A native session step does not match the collector configuration version")
    context = NominalContext.from_common(binding["config"]["common"])
    observation = None if step.observation is None else step.observation.to_dict()
    policy = None if step.policy is None else step.policy.to_dict()
    robots, native = [], None
    if observation is not None and policy is not None:
        states = step.observation.observed_states
        if binding["backend"] == "native_local_qp":
            for i, local in enumerate(step.local_steps):
                record = _solution_record(
                    local.solution,
                    local.snapshot,
                    i,
                    states[i],
                    context.drives[i],
                    step.policy.references[i],
                    planner=False,
                )
                record["native_metrics"] = deepcopy(local.metrics)
                robots.append(record)
            native = {"robots": robots, "backend": "native_local_qp"}
        elif step.fleet_step is not None:
            fleet = step.fleet_step
            if fleet.result is not None:
                robots = [
                    _solution_record(
                        solution,
                        fleet.result,
                        i,
                        states[i],
                        context.drives[i],
                        step.policy.references[i],
                        planner=True,
                    )
                    for i, solution in enumerate(fleet.result.solutions)
                ]
            native = {
                "robots": robots,
                "backend": "native_dmpc_owner",
                "native_metrics": deepcopy(fleet.metrics),
            }
    record = _json_value(
        {
            "status": step.status,
            "reason": step.reason,
            "source_epoch_ns": step.source_epoch_ns,
            "received_epoch_ns": step.received_epoch_ns,
            "rejected_source_epoch_repr": step.rejected_source_epoch_repr,
            "rejected_received_epoch_repr": step.rejected_received_epoch_repr,
            "configuration_version": step.configuration_version,
            "observation": observation,
            "source_snapshot": step.source_snapshot,
            "clock": None if step.clock is None else step.clock.to_dict(),
            "policy": policy,
            "native": native,
            "candidate_net_controls": step.candidate_net_controls,
            "transport_brake_required": step.transport_brake_required,
            "timing": {
                "policy_seconds": step.policy_seconds,
                "complete_candidate_seconds": step.complete_seconds,
                "scope": binding["protocol"]["timing_scope"],
                "transport_and_execution_included": False,
            },
            "transport": dict.fromkeys(_TRANSPORT_FIELDS),
            "physical_execution_verified": False,
        }
    )
    return record


def _observation_and_policy(record, binding, replay_policy):
    observation, policy = record["observation"], record["policy"]
    epoch = _epoch(record["source_epoch_ns"])
    received = _epoch(record["received_epoch_ns"])
    origin = binding["protocol"]["source_clock_origin_ns"]
    config, task = binding["config"], replay_policy.task
    if epoch < origin or (epoch - origin) % CONTROL_NS or received < epoch:
        raise ValueError("A native observation must use the original source grid and valid receipt")
    if epoch >= origin + task.max_time_ns or received - epoch > round(
        config["runtime"]["max_observation_age_s"] * 1e9
    ):
        raise ValueError("An expired native observation cannot produce a native candidate")
    source = _finite_array(observation["source_states"], (2, 5))
    noise = BoundedNoise(
        binding["protocol"]["noise_seed"],
        config["observation"].get("position_error_m", 0.0),
        config["observation"].get("yaw_error_rad", 0.0),
        config["observation"].get("bias_y_m", 0.0),
        mode=BoundedNoise.INDEXED,
    )
    onset = origin + round(config["observation"].get("start_after_s", 0.0) * 1e9)
    active = epoch >= onset
    expected_injected = [State(*row) for row in source]
    if active:
        expected_injected = noise.apply(expected_injected, source_epoch_ns=epoch, robot_ids=(0, 1))
    expected_observed = tuple(quantize_rest(expected_injected, task.rest_quantization_tolerance))
    from .native_session import ObservationRecord

    expected = ObservationRecord(
        epoch,
        received,
        (epoch - origin) // CONTROL_NS,
        tuple(State(*row) for row in source),
        tuple(expected_injected),
        expected_observed,
        active,
        noise.seed,
        onset,
        task.rest_quantization_tolerance,
    ).to_dict()
    if observation != expected or type(observation["noise_active"]) is not bool:
        raise ValueError("Recorded noise, source/observed states or quantization changed")
    expected_policy = replay_policy.step(expected_observed, epoch)
    if policy != expected_policy.to_dict():
        raise ValueError("Native policy inputs or progress differ from the existing shared policy")
    return expected_observed, expected_policy


def _native_robots(record, binding, states, policy, replay, gates):
    native = record["native"]
    complete = record["status"] == "native"
    if native["backend"] != binding["backend"] or (
        len(native["robots"]) != 2 if complete else len(native["robots"]) > 2
    ):
        raise ValueError("A native candidate must retain the exact backend and both robots")
    context = replay.context
    candidate = _finite_array(record["candidate_net_controls"], (2, 2)) if complete else None
    local_seconds = 0.0
    for i, robot in enumerate(native["robots"]):
        if type(robot["robot_id"]) is not int or robot["robot_id"] != i:
            raise ValueError("Native robot records must retain the configured ordering")
        raw = _finite_array(robot["computed_raw_control"], (2,))
        net = _finite_array(robot["computed_net_control"], (2,))
        lower, upper = (_finite_array(robot["raw_box"][key], (2,)) for key in ("lower", "upper"))
        if np.any(lower > upper):
            raise ValueError("A native input box must retain its nonempty bounds")
        drive, state = context.drives[i], states[i]
        snapshot = None
        if binding["backend"] == "native_local_qp":
            branches = robot["snapshot_interfaces"]["selected_branches"]
            if branches != native["robots"][0]["snapshot_interfaces"]["selected_branches"]:
                raise ValueError("Local native endpoints selected different pair branches")
            snapshot = replay.local_snapshot(states, policy, i, branches)
            expected_box = snapshot.boxes[i]
        else:
            expected_box = replay.dmpc_raw_box(state, policy.effective_modes[i], i)
        if not _equal_array(lower, expected_box.lower) or not _equal_array(
            upper, expected_box.upper
        ):
            raise ValueError(
                "Recorded raw input box differs from the configured native inputs, "
                "observed velocity and effective mode"
            )
        gates["native_boxes_respected"] &= bool(
            np.all(raw >= lower - 1e-10) and np.all(raw <= upper + 1e-10)
        )
        gates["raw_net_mapping_retained"] &= _equal_array(net, drive.net_acceleration(state, raw))
        if candidate is not None:
            gates["raw_net_mapping_retained"] &= _equal_array(candidate[i], net)
        drift, gains = drive.damping(state.nu), drive.parameters.gains
        for key, bound in (("lower", lower), ("upper", upper)):
            gates["raw_net_mapping_retained"] &= _equal_array(
                robot["net_box"][key], bound * gains + drift
            )
        if type(robot["native_tier"]) is not int or robot["native_tier"] not in (1, 2):
            raise ValueError("Native tier must be retained as an integer diagnostic")
        if (
            not isinstance(robot["native_maximum_slack"], (int, float))
            or not math.isfinite(robot["native_maximum_slack"])
            or isinstance(robot["native_maximum_slack"], bool)
            or robot["native_maximum_slack"] < 0
        ):
            raise ValueError("Native maximum residual/slack must remain finite")
        expected_unit = (
            "mixed_native_residual_units"
            if binding["backend"] == "native_dmpc_owner"
            else "native_row_units"
        )
        if robot["native_maximum_slack_unit"] != expected_unit:
            raise ValueError("Native maximum residual/slack units changed")
        if binding["backend"] == "native_local_qp":
            metrics = robot["native_metrics"]
            if (
                metrics["method"] != binding["method"]["name"]
                or metrics["backend"] != binding["backend"]
                or metrics["robot_id"] != i
                or metrics["method_options"] != binding["method_options"]
                or metrics["implemented_upstream_auxiliaries"] != []
            ):
                raise ValueError("Local native method, backend or auxiliary provenance changed")
            times = [
                metrics[key] for key in ("constraints_seconds", "qp_seconds", "complete_seconds")
            ]
            if (
                any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                    for value in times
                )
                or times[2] + 1e-12 < times[0] + times[1]
            ):
                raise ValueError("Every local native preparation and QP timing must be retained")
            local_seconds += times[2]
            expected_normals, expected_offsets = row_arrays(snapshot.rows[i])
            expected_labels = list(row_labels(snapshot.rows[i]))
            expected_families = row_families(snapshot.rows[i])
            if (
                type(robot["native_row_count"]) is not int
                or robot["native_row_count"] != len(robot["rows"])
                or robot["native_row_count"] != len(expected_labels)
                or robot["native_solution_labels"] != expected_labels
                or [row["label"] for row in robot["rows"]] != expected_labels
            ):
                raise ValueError("The report changed the complete reconstructed native QP rows")
            expected_fields = _snapshot_fields(snapshot, i)
            if any(
                _json_value(robot[key]) != _json_value(value)
                for key, value in expected_fields.items()
            ):
                raise ValueError("Recorded native barrier or snapshot interfaces changed")
            tolerance = binding["protocol"]["qp_parameters"]["feasibility_tolerance"]
            slacks = []
            for j, row in enumerate(robot["rows"]):
                if (
                    type(row["row_index"]) is not int
                    or row["row_index"] != j
                    or not isinstance(row["label"], str)
                    or row["family"] != expected_families[j]
                    or not _equal_array(row["normal"], expected_normals[j])
                    or abs(row["offset"] - expected_offsets[j]) > 1e-12
                ):
                    raise ValueError(
                        "QP rows must retain reconstructed native coefficients, families and ordering"
                    )
                unit = "rad/s^2" if row["family"] == "parallel" else "m/s^2"
                if row["unit"] != unit:
                    raise ValueError("QP row units changed")
                residual = float(_finite_array(row["normal"], (2,)) @ raw + row["offset"])
                values = [row["residual"], row["solver_residual"], row["slack"], row["offset"]]
                if not np.isfinite(values).all() or row["slack"] < 0:
                    raise ValueError("QP residuals and nonnegative slack must be finite")
                gates["qp_relaxed_rows_and_clf_retained"] &= (
                    abs(residual - row["residual"]) <= 1e-12
                )
                gates["qp_relaxed_rows_and_clf_retained"] &= (
                    abs(residual - row["solver_residual"]) <= 1e-12
                )
                gates["qp_relaxed_rows_and_clf_retained"] &= residual + row["slack"] >= -tolerance
                slacks.append(row["slack"])
            gates["qp_relaxed_rows_and_clf_retained"] &= (
                abs(max(slacks, default=0) - robot["native_maximum_slack"]) <= 1e-12
            )
            clf = tracking_clf(state, drive, record["policy"]["references"][i])
            saved = robot["clf"]
            gates["qp_relaxed_rows_and_clf_retained"] &= _equal_array(saved["normal"], clf.normal)
            gates["qp_relaxed_rows_and_clf_retained"] &= abs(saved["offset"] - clf.offset) <= 1e-12
            residual = float(clf.normal @ raw + clf.offset)
            gates["qp_relaxed_rows_and_clf_retained"] &= (
                abs(saved["residual"] - residual) <= 1e-12
                and saved["slack"] >= max(0.0, residual) - tolerance
            )
            if "full_braking_fields_finite" in gates:
                fields = robot["barrier_fields"]
                values = [
                    fields[key]
                    for key in ("minimum_wall_h", "minimum_wall_psi1", "minimum_wall_drift")
                ]
                values += [v for pair in fields["pair_evaluations"].values() for v in pair.values()]
                gates["full_braking_fields_finite"] &= all(
                    v is not None and math.isfinite(v) for v in values
                )
            if "full_sampled_cycle_fields_retained" in gates:
                interfaces = robot["snapshot_interfaces"]
                if not isinstance(interfaces["pair_cycle_certificates"], dict) or not isinstance(
                    interfaces["static_cycle_certificates"], dict
                ):
                    raise ValueError("Full sampled records must retain native cycle interfaces")
                gates["full_sampled_cycle_fields_retained"] &= all(
                    str(tuple(pair)) in interfaces["pair_cycle_certificates"]
                    for pair in interfaces["active_pairs"]
                )
    if binding["backend"] == "native_local_qp" and (
        local_seconds + _seconds(record["timing"]["policy_seconds"])
        > _seconds(record["timing"]["complete_candidate_seconds"]) + 1e-12
    ):
        raise ValueError(
            "Sequential local native durations plus policy exceed the complete candidate session"
        )


def _dmpc_metrics(record, binding, gates):
    from python_sim.baselines.dmpc import RESIDUAL_CATEGORIES

    metrics, protocol = record["native"]["native_metrics"], binding["protocol"]
    for key in ("backend", "method", "method_options"):
        expected = binding["method"]["name"] if key == "method" else binding[key]
        if metrics[key] != expected:
            raise ValueError("DMPC native method/backend provenance changed")
    if (
        metrics["native_parameters"] != protocol["native_parameters"]
        or metrics["residual_tolerances"] != protocol["residual_tolerances"]
    ):
        raise ValueError("DMPC native parameters or categorized tolerances changed")
    phase = ((record["source_epoch_ns"] - protocol["source_clock_origin_ns"]) // CONTROL_NS) % 5
    index = (record["source_epoch_ns"] - protocol["source_clock_origin_ns"]) // CONTROL_NS
    for key, expected in (
        ("source_clock_origin_ns", protocol["source_clock_origin_ns"]),
        ("source_epoch_ns", record["source_epoch_ns"]),
        ("holding_snapshot_source_epoch_ns", record["source_epoch_ns"]),
        ("source_index", index),
        ("source_phase", phase),
        ("native_calls", record["clock"]["after"]["owner_calls"]),
        ("owner_generation", record["clock"]["after"]["owner_generation"]),
    ):
        if type(metrics[key]) is not int or metrics[key] != expected:
            raise ValueError("DMPC source phase, owner generation or native call count changed")
    if (
        metrics["requested_modes"] != record["policy"]["requested_modes"]
        or metrics["effective_modes"] != record["policy"]["effective_modes"]
        or metrics["owner_valid"] is not True
        or metrics["native_filter_called"] is not True
    ):
        raise ValueError("DMPC native modes or active owner status changed")
    replanning = _bool(metrics["replanning"])
    if (
        replanning != (phase == 0)
        or metrics["source_phase"] != phase
        or len(metrics["ocp_seconds"]) != 2
    ):
        raise ValueError("DMPC native source phase or OCP ordering changed")
    gates["native_planning_budget_retained"] &= metrics["native_round_deadline_s"] == 0.1
    gates["native_hold_budget_retained"] &= metrics["hold_deadline_s"] == 0.02
    if replanning:
        if metrics["hold_seconds"] is not None or metrics["complete_round_seconds"] is None:
            raise ValueError("DMPC round timing must remain separate from hold timing")
        complete = _seconds(metrics["complete_round_seconds"])
        if (
            _seconds(metrics["native_round_seconds"]) > complete + 1e-12
            or metrics["hold_within_budget"] is not None
            or _bool(metrics["round_within_budget"]) != (complete <= 0.1)
        ):
            raise ValueError("DMPC native round duration or deadline diagnostic changed")
    else:
        if (
            metrics["complete_round_seconds"] is not None
            or metrics["hold_seconds"] is None
            or metrics["ocp_seconds"] != [None, None]
        ):
            raise ValueError("A native hold cannot be relabelled as an OCP round")
        complete = _seconds(metrics["hold_seconds"])
        if (
            metrics["native_round_seconds"] is not None
            or metrics["round_within_budget"] is not None
            or _bool(metrics["hold_within_budget"]) != (complete <= 0.02)
        ):
            raise ValueError("DMPC native hold duration or deadline diagnostic changed")
    if (
        _bool(metrics["synchronous_call_within_20ms"]) != (complete <= 0.02)
        or complete > record["timing"]["complete_candidate_seconds"] + 1e-12
    ):
        raise ValueError("DMPC numerical call duration cannot omit or relabel synchronous work")
    if (
        metrics["physical_execution_verified"] is not False
        or metrics["transport_and_execution_included"] is not False
    ):
        raise ValueError("Native numerical metrics cannot claim physical execution")
    plan_source = _epoch(metrics["plan_source_epoch_ns"])
    if plan_source != protocol["source_clock_origin_ns"] + (index // 5) * PLANNING_NS:
        raise ValueError("DMPC plan provenance must retain the native original-grid round")
    if type(metrics["owner_generation"]) is not int or metrics["owner_generation"] < 0:
        raise ValueError("Native owner generation must be a nonnegative integer")
    if len(metrics["diagnostics"]) != 2:
        raise ValueError("DMPC must retain one native diagnostic per robot")
    for i, (mode, diagnostic) in enumerate(
        zip(metrics["effective_modes"], metrics["diagnostics"], strict=True)
    ):
        stopped = MotionMode(mode) in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD)
        if replanning and not stopped:
            _seconds(metrics["ocp_seconds"][i])
        if diagnostic is None:
            if not stopped:
                raise ValueError("An active DMPC plan is missing its native residual evidence")
            continue
        accepted = _bool(diagnostic["accepted"])
        if not isinstance(diagnostic["status"], str):
            raise ValueError("The native OCP status is required")
        for branch in ("attempted", "applied"):
            values = diagnostic[branch]
            if set(values) != set(RESIDUAL_CATEGORIES):
                raise ValueError("DMPC must retain all eleven residual categories in native units")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
                for v in values.values()
            ):
                raise ValueError("DMPC categorized violations must be finite and nonnegative")
        if accepted and diagnostic["attempted"] != diagnostic["applied"]:
            raise ValueError("An accepted candidate must retain its actual applied residuals")
        if accepted != all(
            value <= protocol["residual_tolerances"][key]
            for key, value in diagnostic["attempted"].items()
        ):
            raise ValueError("DMPC accepted status must use its eleven native tolerances")
        if not stopped:
            gates["dmpc_applied_residuals_respected"] &= all(
                value <= protocol["residual_tolerances"][key]
                for key, value in diagnostic["applied"].items()
            )
            robot = record["native"]["robots"][i]
            if (
                robot["native_tier"] != (1 if accepted else 2)
                or abs(robot["native_maximum_slack"] - max(diagnostic["applied"].values())) > 1e-12
            ):
                raise ValueError("DMPC fallback tier and applied maximum residual changed")


def _clock_transition(record, binding, state, last_recovery):
    """Replay every accepted, ignored and rejected source epoch, including recovery."""
    clock, protocol = record["clock"], binding["protocol"]
    origin = protocol["source_clock_origin_ns"]
    if _epoch(clock["source_clock_origin_ns"]) != origin:
        raise ValueError("A saved session changed its source clock origin")
    for branch in (clock["before"], clock["after"]):
        if set(branch) != set(state):
            raise ValueError("Saved source clock fields are missing or unrecognized")
        _epoch(branch["expected_ns"])
        if branch["last_seen_ns"] is not None:
            _epoch(branch["last_seen_ns"])
        _bool(branch["session_valid"])
        _epoch(branch["policy_steps"])
        if len(branch["local_qp_calls"]) != 2:
            raise ValueError("Saved clocks need both local native call counters")
        for calls in branch["local_qp_calls"]:
            _epoch(calls)
        for key in ("owner_generation", "owner_calls"):
            if binding["backend"] == "native_dmpc_owner":
                _epoch(branch[key])
            elif branch[key] is not None:
                raise ValueError("A local QP clock cannot invent a DMPC owner")
    grid = StrictSourceGrid(origin)
    grid.expected_ns, grid.last_seen_ns = state["expected_ns"], state["last_seen_ns"]
    recovery = clock["recovery_epoch_ns"]
    if recovery != last_recovery:
        epoch = _epoch(recovery)
        if state["session_valid"] or (last_recovery is not None and epoch <= last_recovery):
            raise ValueError("Saved recovery must follow a fault at a later original boundary")
        grid.check(epoch, consecutive=False)
        if epoch >= protocol["task_timeout_epoch_ns"]:
            raise ValueError("Saved recovery cannot extend the original task timeout")
        blackout = binding["config"]["runtime"].get("observation_blackout")
        if blackout:
            after = origin + round(blackout["after_s"] * 1e9)
            end = after + round(blackout["duration_s"] * 1e9)
            if after <= epoch < end:
                raise ValueError("Saved recovery cannot occur during the source blackout")
        if binding["backend"] == "native_dmpc_owner":
            if (epoch - origin) % PLANNING_NS:
                raise ValueError("Saved DMPC recovery must retain the original 100 ms boundary")
            state["owner_generation"] += 1
            state["owner_calls"] = 0
        state["expected_ns"], state["session_valid"] = epoch, True
        grid.expected_ns = epoch
        last_recovery = epoch
    if clock["before"] != state or type(clock["before"]["session_valid"]) is not bool:
        raise ValueError("Saved source records omit or change a session clock transition")
    source = record["source_epoch_ns"]
    grid_reason = None
    try:
        grid.check(source, consecutive=state["session_valid"])
    except SourceEpochError as error:
        grid_reason = error.reason
    status = record["status"]
    ignored = grid_reason in ("duplicate", "out_of_order")
    if grid_reason is not None:
        expected = ("ignored_" if ignored else "rejected_") + grid_reason
        if status != expected or record["reason"] != grid_reason:
            raise ValueError("Saved source fault response disagrees with the original grid")
    else:
        source = _epoch(source)
        received = record["received_epoch_ns"]
        reason = None
        if received is None:
            reason = "invalid_received_epoch"
        elif _epoch(received) < source:
            reason = "received_before_source"
        elif received - source > round(binding["config"]["runtime"]["max_observation_age_s"] * 1e9):
            reason = "observation_expired"
        relative = source - origin
        if source >= protocol["task_timeout_epoch_ns"]:
            reason = "original_task_timeout"
        else:
            blackout = binding["config"]["runtime"].get("observation_blackout")
            if blackout and round(blackout["after_s"] * 1e9) <= relative < (
                round(blackout["after_s"] * 1e9) + round(blackout["duration_s"] * 1e9)
            ):
                reason = "observation_blackout"
            elif not state["session_valid"] and reason is None:
                reason = "session_invalid_requires_recovery"
        if reason is not None and (status != "rejected_" + reason or record["reason"] != reason):
            raise ValueError("Saved receipt, blackout or task timeout response changed")
        if reason is None and status not in (
            "native",
            "native_call_failed",
            "rejected_observation_or_policy",
            "braking_invalid_owner",
            "no_command_invalid_state",
            "no_command_native_brake_unavailable",
        ):
            raise ValueError("The saved record has an unsupported session outcome")
    next_state = deepcopy(state)
    if not ignored:
        grid.record(source)
        next_state["expected_ns"], next_state["last_seen_ns"] = grid.expected_ns, grid.last_seen_ns
        next_state["session_valid"] = status == "native"
    observation, policy = record["observation"], record["policy"]
    if (observation is None) != (policy is None):
        raise ValueError("Source preprocessing and policy evidence must form one atomic record")
    if observation is not None:
        next_state["policy_steps"] += 1
        if ignored or status.startswith("rejected_"):
            raise ValueError("A rejected source cannot advance the common policy")
        if binding["backend"] == "native_dmpc_owner":
            if status == "native":
                next_state["owner_calls"] += 1
            else:
                after_calls = clock["after"]["owner_calls"]
                if (
                    type(after_calls) is not int
                    or not state["owner_calls"] <= after_calls <= state["owner_calls"] + 1
                ):
                    raise ValueError(
                        "Failed native owner calls cannot replay missing source epochs"
                    )
                next_state["owner_calls"] = after_calls
        else:
            if status == "native":
                next_state["local_qp_calls"] = [value + 1 for value in state["local_qp_calls"]]
            else:
                after_calls = clock["after"]["local_qp_calls"]
                if len(after_calls) != 2 or any(
                    type(a) is not int or a - b not in (0, 1)
                    for a, b in zip(after_calls, state["local_qp_calls"], strict=True)
                ):
                    raise ValueError("Failed local calls must retain both original call counts")
                next_state["local_qp_calls"] = list(after_calls)
    elif status == "native":
        raise ValueError("A native candidate is missing its source snapshot and policy")
    if clock["after"] != next_state or type(clock["after"]["session_valid"]) is not bool:
        raise ValueError("Saved session policy/call counters or source memory changed")
    if record["source_snapshot"] is None:
        raise ValueError("Rejected and accepted records must retain their source snapshot evidence")
    if observation is not None and record["source_snapshot"] != observation["source_states"]:
        raise ValueError("Source snapshot changed between clock checking and noise injection")
    if ignored and (
        record["candidate_net_controls"] is not None or record["transport_brake_required"]
    ):
        raise ValueError("Ignored epochs cannot issue a new candidate or a new brake request")
    if status.startswith("rejected_") and (
        record["candidate_net_controls"] is not None or not record["transport_brake_required"]
    ):
        raise ValueError("A rejected observation must require the transport fault path")
    if status == "native" and (record["reason"] is not None or record["transport_brake_required"]):
        raise ValueError("A native candidate cannot conceal a session failure")
    return next_state, last_recovery


def _derive_gates(records, binding):
    gates = dict.fromkeys(required_native_gates(binding), True)
    task = TaskView.from_config(
        binding["config"], source_clock_origin_ns=binding["protocol"]["source_clock_origin_ns"]
    )
    policy = FleetTaskPolicy(binding["config"], task)
    state = {
        "expected_ns": task.source_clock_origin_ns,
        "last_seen_ns": None,
        "session_valid": True,
        "policy_steps": 0,
        "owner_generation": 0 if binding["backend"] == "native_dmpc_owner" else None,
        "owner_calls": 0 if binding["backend"] == "native_dmpc_owner" else None,
        "local_qp_calls": [0, 0],
    }
    replay = _NativeContractReplay(binding)
    last_recovery, candidate_count = None, 0
    if not records:
        return dict.fromkeys(gates, False)
    for record in records:
        if (type(record.get("configuration_version")) is not int
                or record["configuration_version"] != binding["configuration_version"]):
            raise ValueError("A native candidate has a different configuration version")
        if (
            set(record["transport"]) != set(_TRANSPORT_FIELDS)
            or any(v is not None for v in record["transport"].values())
            or record["physical_execution_verified"] is not False
        ):
            raise ValueError(
                "Candidate-only reports cannot contain claimed transport or physical evidence"
            )
        _bool(record["transport_brake_required"])
        state, last_recovery = _clock_transition(record, binding, state, last_recovery)
        timing = record["timing"]
        if (
            timing["scope"] != binding["protocol"]["timing_scope"]
            or timing["transport_and_execution_included"] is not False
        ):
            raise ValueError("Candidate timing cannot be relabelled as a published/executed chain")
        seconds = timing["complete_candidate_seconds"]
        _seconds(seconds)
        if record["policy"] is not None:
            if _seconds(timing["policy_seconds"]) > seconds + 1e-12:
                raise ValueError("The complete candidate duration must include policy work")
        elif timing["policy_seconds"] is not None:
            raise ValueError("A rejected source cannot invent a policy duration")
        states, expected_policy = None, None
        if record["observation"] is not None:
            states, expected_policy = _observation_and_policy(record, binding, policy)
        if record["status"] != "native":
            if not record["status"].startswith("ignored_"):
                gates["finite_native_controls"] = False
            if record["status"].startswith("ignored_") and (
                record["candidate_net_controls"] is not None or record["policy"] is not None
            ):
                raise ValueError("Ignored source epochs must not produce a new policy or command")
            if (
                record["status"] == "native_call_failed"
                and binding["backend"] == "native_local_qp"
                and record["native"] is not None
            ):
                _native_robots(record, binding, states, expected_policy, replay, gates)
            continue
        candidate_count += 1
        _native_robots(record, binding, states, expected_policy, replay, gates)
        if binding["backend"] == "native_dmpc_owner":
            _dmpc_metrics(record, binding, gates)
    if not candidate_count:
        gates["finite_native_controls"] = False
    return {key: bool(value) for key, value in gates.items()}


class NativeCandidateCollector:
    """Collect native results and check them against the configured numerical task."""

    def __init__(self, session):
        self._binding = native_binding(session.config, session.task, seed=session.noise.seed)
        self._records = []

    @property
    def binding(self):
        return deepcopy(self._binding)

    def append(self, step):
        record = collect_native_record(step, self._binding)
        self._records.append(record)
        return deepcopy(record)

    def report(self):
        """Replay records offline; its work is outside all recorded candidate timings."""
        gates = _derive_gates(self._records, self._binding)
        return {
            "schema": SCHEMA,
            "binding": self.binding,
            "records": deepcopy(self._records),
            "required_gates": sorted(required_native_gates(self._binding)),
            "gates": gates,
            "candidate_contract_passed": bool(all(gates.values())),
            "physical_gates": dict.fromkeys(_PHYSICAL_GATES, False),
            "physical_execution_verified": False,
            "physical_passed": False,
        }


def audit_native_report(report, binding):
    """Check saved values against the configured task without solving a QP/OCP."""
    try:
        task = TaskView.from_config(
            binding["config"],
            source_clock_origin_ns=binding["protocol"]["source_clock_origin_ns"],
        )
        expected = native_binding(
            binding["config"],
            task,
            seed=binding["protocol"]["noise_seed"],
        )
        if (
            binding != expected
            or report["schema"] != SCHEMA
            or report["binding"] != expected
        ):
            raise ValueError(
                "Native report schema, method, task or protocol differs"
            )
        required = required_native_gates(expected)
        if report["required_gates"] != sorted(required) or set(report["gates"]) != required:
            raise ValueError("Native report omitted or changed required method gates")
        gates = _derive_gates(report["records"], expected)
        if (
            any(type(value) is not bool for value in report["gates"].values())
            or report["gates"] != gates
        ):
            raise ValueError("Native report gates do not match the recorded candidate evidence")
        passed = all(gates.values())
        if _bool(report["candidate_contract_passed"]) != passed:
            raise ValueError("Native candidate acceptance changed")
        if (
            report["physical_execution_verified"] is not False
            or report["physical_passed"] is not False
            or report["physical_gates"] != dict.fromkeys(_PHYSICAL_GATES, False)
            or any(type(v) is not bool for v in report["physical_gates"].values())
        ):
            raise ValueError("A numerical candidate report cannot pass physical acceptance")
        return {
            "schema_valid": True,
            "candidate_contract_passed": passed,
            "physical_passed": False,
            "error": None,
        }
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return {
            "schema_valid": False,
            "candidate_contract_passed": False,
            "physical_passed": False,
            "error": f"{type(error).__name__}:{error}",
        }
