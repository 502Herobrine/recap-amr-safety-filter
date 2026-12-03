"""Pure Python native control adapters for a static two-robot corridor task.

The QP caller supplies raw nominal inputs and velocity references explicitly.
The DMPC owner consumes a fixed task and one consecutive 20 ms source epoch per
native call. This module does not publish commands or implement a task policy,
an asynchronous planner worker, physical fault handling, or a collector.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np

from python_sim.benchmarks.world import CorridorWorld
from python_sim.controller import ConstraintSnapshot, FilterResult, tracking_clf
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State

from .runtime import declared_method_options, resolve_config

CONTROL_NS = 20_000_000
PLANNING_NS = 100_000_000
_UNSUPPORTED_POLICY = (
    "route_tangent_circulation",
    "terminal_capture",
    "terminal_recovery",
    "terminal_drift_share",
    "terminal_feasible_braking",
)


def _integer_epoch(value, name="source_epoch_ns"):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a nonnegative integer")
    if value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _finite_array(value, shape, name):
    try:
        array = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite array of shape {shape}") from error
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite array of shape {shape}")
    return array


def resolve_native_config(config):
    """Validate the native declaration and reject unimplemented upstream policy."""
    if not isinstance(config, Mapping) or "method" not in config:
        raise ValueError("The native adapter requires an exact named method")
    config = deepcopy(dict(config))
    method = config.pop("method")
    options = declared_method_options(method)
    if options.get("pair_braking_continuation", False):
        raise ValueError(
            "Native control adapter does not implement pair_braking_continuation "
            "history, observation epoch and execution contract"
        )
    unsupported = [key for key in _UNSUPPORTED_POLICY if options.get(key, False)]
    if "admission" in options or options.get("motion_coordination", False):
        unsupported.append("admission/motion_coordination")
    if unsupported:
        raise ValueError(
            "Native control adapter has no upstream policy for: " + ", ".join(unsupported)
        )
    if options.get("controller", "rectangle") not in ("rectangle", "poly_cbf", "dmpc"):
        raise ValueError("Native adapter supports rectangle, poly_cbf and dmpc only")
    scene = config["scenario"]
    if len(scene["initial_states"]) != 2:
        raise ValueError("The native adapter supports a static two-robot task only")
    if scene.get("yielders") or "pocket_pose" in scene:
        raise ValueError("The native adapter does not implement dynamic pocket backtracking")
    world = dict(scene["world"])
    if world.pop("type", "corridor") != "corridor":
        raise ValueError("The native adapter supports CorridorWorld only")
    if any(world.get(key) is not None for key in ("pocket_x_min", "pocket_x_max", "pocket_top")):
        raise ValueError("The native adapter does not implement pocket tasks")
    scene["world"] = world
    _finite_array(scene["initial_states"], (2, 5), "initial_states")
    _finite_array(scene["goals"], (2, 3), "goals")
    config = resolve_config(config)
    config["method"] = deepcopy(dict(method))
    config["resolved_method_options"] = options
    return config


def _controller(config):
    from python_sim.benchmarks.fleet import make_controller

    return make_controller(
        config["common"],
        CorridorWorld(**config["scenario"]["world"]),
        2,
        config["resolved_method_options"],
    )


def _states(states):
    states = tuple(states)
    if len(states) != 2 or any(not isinstance(s, State) for s in states):
        raise ValueError("states must contain two finite State values")
    _finite_array([s.as_array() for s in states], (2, 5), "states")
    return states


def _inputs(states, modes, nominal_controls, references, priorities):
    states = _states(states)
    modes = tuple(MotionMode(mode) for mode in modes)
    if len(modes) != 2 or MotionMode.YIELD_REV_CRUISE in modes:
        raise ValueError("Native corridor adapter does not support reverse-cruise task modes")
    nominal = _finite_array(nominal_controls, (2, 2), "raw nominal controls")
    refs = None if references is None else _finite_array(references, (2, 2), "references")
    if priorities is not None:
        if not isinstance(priorities, Mapping) or set(priorities) - {(0, 1)}:
            raise ValueError("priorities must contain only the configured pair (0, 1)")
        priorities = dict(priorities)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in priorities.values()):
            raise ValueError("Raw pair priorities must lie in [0, 1]")
    return states, modes, nominal, refs, priorities


@dataclass(frozen=True)
class NativeLocalStep:
    net_control: np.ndarray
    solution: object
    snapshot: ConstraintSnapshot
    metrics: dict


class NativeLocalFilter:
    """Select native rows with common targets, then solve the original local QP."""

    def __init__(self, config, robot_id):
        self.config = resolve_native_config(config)
        if self.config["resolved_method_options"].get("controller", "rectangle") == "dmpc":
            raise ValueError("DMPC requires one fleet owner, not one owner per robot")
        if type(robot_id) is not int or robot_id not in (0, 1):
            raise ValueError("robot_id must be 0 or 1")
        self.index = robot_id
        self.controller = _controller(self.config)

    def solve(self, states, modes, nominal_controls, references=None, priorities=None):
        start = time.perf_counter()
        states, modes, nominal, refs, priorities = _inputs(
            states, modes, nominal_controls, references, priorities
        )
        c, i = self.controller, self.index
        # Poly-CBF has no local_index argument. Preserve its full native rows;
        # Full uses its own local preparation, with the same local QP inputs.
        if self.config["resolved_method_options"].get("controller") == "poly_cbf":
            snapshot = c.constraints(states, modes, priorities)
        else:
            snapshot = c.constraints(states, modes, priorities, local_index=i,
                                     nominal_controls=nominal, references=refs)
        constraints_seconds = time.perf_counter() - start
        clf = None if refs is None else tracking_clf(states[i], c.drives[i], refs[i])
        qp_start = time.perf_counter()
        solution = c.solver.solve(
            nominal[i],
            snapshot.boxes[i],
            snapshot.rows[i],
            clf=clf,
            brake=snapshot.brake_inputs[i],
        )
        qp_seconds = time.perf_counter() - qp_start
        net = c.drives[i].net_acceleration(states[i], solution.control)
        return NativeLocalStep(
            net,
            solution,
            snapshot,
            {
                "backend": "native_local_qp",
                "robot_id": i,
                "method": self.config["method"]["name"],
                "method_options": deepcopy(self.config["resolved_method_options"]),
                "upstream_inputs": "explicit_raw_nominal_and_velocity_reference",
                "implemented_upstream_auxiliaries": [],
                "constraints_seconds": constraints_seconds,
                "qp_seconds": qp_seconds,
                "complete_seconds": time.perf_counter() - start,
            },
        )


class SourceEpochError(ValueError):
    def __init__(self, reason, epoch, expected):
        self.reason, self.epoch, self.expected = reason, epoch, expected
        super().__init__(f"{reason}: source epoch {epoch!r}, expected {expected}")


class StrictSourceGrid:
    """One observation per integer 20 ms epoch relative to a common origin."""

    def __init__(self, origin_ns):
        self.origin_ns = _integer_epoch(origin_ns, "source_clock_origin_ns")
        self.last_seen_ns = None
        self.expected_ns = self.origin_ns

    def check(self, epoch_ns, *, consecutive=True):
        try:
            epoch_ns = _integer_epoch(epoch_ns)
        except ValueError as error:
            raise SourceEpochError("invalid_epoch", epoch_ns, self.expected_ns) from error
        if self.last_seen_ns is not None and epoch_ns <= self.last_seen_ns:
            reason = "duplicate" if epoch_ns == self.last_seen_ns else "out_of_order"
            raise SourceEpochError(reason, epoch_ns, self.expected_ns)
        if epoch_ns < self.origin_ns:
            raise SourceEpochError("before_origin", epoch_ns, self.expected_ns)
        index, remainder = divmod(epoch_ns - self.origin_ns, CONTROL_NS)
        if remainder:
            raise SourceEpochError("off_grid", epoch_ns, self.expected_ns)
        if consecutive and epoch_ns != self.expected_ns:
            raise SourceEpochError("gap", epoch_ns, self.expected_ns)
        return index

    def record(self, epoch_ns):
        """Record an observed fault epoch too; this never calls a native planner."""
        try:
            epoch_ns = _integer_epoch(epoch_ns)
        except ValueError:
            return
        if epoch_ns >= self.origin_ns and (
            self.last_seen_ns is None or epoch_ns > self.last_seen_ns
        ):
            self.last_seen_ns = epoch_ns
            self.expected_ns = epoch_ns + CONTROL_NS


@dataclass(frozen=True)
class NativeFleetStep:
    status: str
    net_controls: np.ndarray | None
    result: FilterResult | None
    metrics: dict


def _task(task, config):
    if not isinstance(task, Mapping):
        raise ValueError("DMPC requires an explicit fixed native task")
    required = {"starts", "goals", "routes", "route_classes", "lanes", "switch_m", "cruise_speed"}
    if set(task) != required:
        raise ValueError("DMPC task must declare exactly: " + ", ".join(sorted(required)))
    task = deepcopy(dict(task))
    starts = _finite_array(task["starts"], (2, 2), "task starts")
    goals = _finite_array(task["goals"], (2, 3), "task goals")
    scene = config["scenario"]
    if not np.array_equal(starts, np.asarray(scene["initial_states"])[:, :2]):
        raise ValueError("DMPC task starts must match the configured common task")
    if not np.array_equal(goals, np.asarray(scene["goals"])):
        raise ValueError("DMPC task goals must match the configured common task")
    if (
        not math.isfinite(task["cruise_speed"])
        or task["cruise_speed"] <= 0
        or task["cruise_speed"] != scene["cruise_speed"]
        or not math.isfinite(task["switch_m"])
        or task["switch_m"] <= 0
    ):
        raise ValueError("DMPC needs the common positive cruise speed and waypoint switch")
    routes, classes, lanes = task["routes"], task["route_classes"], task["lanes"]
    if routes is not None and len(routes) != 2:
        raise ValueError("DMPC routes must contain one route per robot")
    if classes is not None and len(classes) != 2:
        raise ValueError("DMPC route classes must contain one sequence per robot")
    for i in range(2):
        route = [] if routes is None else routes[i]
        _finite_array(np.asarray(route).reshape(-1, 2), (len(route), 2), "route waypoints")
        if classes is not None and (
            len(classes[i]) != len(route) + 1
            or any(k not in ("narrow", "wide") for k in classes[i])
        ):
            raise ValueError("DMPC route classes must label every route segment")
    if lanes is not None:
        if classes is None or not isinstance(lanes, Mapping):
            raise ValueError("DMPC lane information requires explicit route classes")
        for key in ("narrow_offset", "wide_offset", "ramp_m"):
            if key not in lanes or not math.isfinite(lanes[key]) or lanes[key] < 0:
                raise ValueError("DMPC lane offsets/ramp must be finite and nonnegative")
        if lanes["ramp_m"] <= 0 or not config["resolved_method_options"].get("route_lanes", True):
            raise ValueError("DMPC lane ramp must be positive and enabled by the declaration")
    # Validate the exact native geometry without advancing progress or solving.
    from python_sim.baselines.dmpc import lane_path

    for i in range(2):
        lane_path(
            starts[i],
            [] if routes is None else routes[i],
            goals[i],
            None if classes is None else classes[i],
            lanes,
            task["switch_m"],
        )
    return task


class NativeDMPCOwner:
    """One synchronous native fleet planner with a strict common source clock."""

    def __init__(self, config, *, task, source_clock_origin_ns):
        self.config = resolve_native_config(config)
        if self.config["resolved_method_options"].get("controller") != "dmpc":
            raise ValueError("A DMPC owner requires an exact native DMPC declaration")
        self.grid = StrictSourceGrid(source_clock_origin_ns)
        self._task = _task(task, self.config)
        self.controller = self._new_controller()
        self.valid, self.failure_reason = True, None
        self.generation, self.plan_source_epoch_ns = 0, None
        self.recovery_epoch_ns = None

    def _new_controller(self):
        controller = _controller(self.config)
        if (
            not math.isclose(controller.stopping.dt, CONTROL_NS / 1e9, rel_tol=0, abs_tol=1e-15)
            or not math.isclose(
                controller.dmpc.planning_step, PLANNING_NS / 1e9, rel_tol=0, abs_tol=1e-15
            )
            or controller.replan_steps != 5
        ):
            raise ValueError("Native DMPC adapter requires the original 20/100 ms clock")
        controller.observe_task(deepcopy(self._task))
        return controller

    def invalidate(self, reason):
        self.valid, self.failure_reason = False, str(reason)
        self.plan_source_epoch_ns = None
        self.controller.plans = None
        self.controller.applied = None
        self.controller.diagnostics = [None, None]

    def recover(self, source_epoch_ns):
        """Rebuild memory at a future 100 ms boundary; no past calls are replayed."""
        if self.valid:
            raise ValueError("An active owner does not need recovery")
        index = self.grid.check(source_epoch_ns, consecutive=False)
        if index % 5:
            raise ValueError("DMPC recovery must be on the original 100 ms source boundary")
        self.controller = self._new_controller()
        self.generation += 1
        self.recovery_epoch_ns = _integer_epoch(source_epoch_ns)
        self.grid.expected_ns = self.recovery_epoch_ns
        self.valid, self.failure_reason = True, None

    def _metadata(self, epoch_ns):
        try:
            epoch = _integer_epoch(epoch_ns)
            rejected_epoch = None
        except ValueError:
            epoch, rejected_epoch = None, repr(epoch_ns)
        return {
            "backend": "native_dmpc_owner",
            "method": self.config["method"]["name"],
            "method_options": deepcopy(self.config["resolved_method_options"]),
            "native_parameters": asdict(self.controller.dmpc),
            "source_clock_origin_ns": self.grid.origin_ns,
            "source_epoch_ns": epoch,
            "rejected_source_epoch_repr": rejected_epoch,
            "plan_source_epoch_ns": self.plan_source_epoch_ns,
            "holding_snapshot_source_epoch_ns": epoch,
            "owner_generation": self.generation,
            "recovery_epoch_ns": self.recovery_epoch_ns,
            "owner_valid": self.valid,
            "failure_reason": self.failure_reason,
            "native_calls": self.controller.calls,
            "implemented_upstream_auxiliaries": [],
            "physical_execution_verified": False,
        }

    def _brake(self, epoch_ns, states, reason):
        metrics = self._metadata(epoch_ns)
        metrics.update({"reason": reason, "replanning": False, "native_filter_called": False})
        try:
            states = _states(states)
        except (TypeError, ValueError):
            metrics["command_semantics"] = "none_requires_transport_brake"
            metrics["transport_brake_required"] = True
            return NativeFleetStep("no_command_invalid_state", None, None, metrics)
        c = self.controller
        boxes, commands = [], []
        brake_robot_id = None
        try:
            for robot_id, (state, drive) in enumerate(zip(states, c.drives, strict=True)):
                brake_robot_id = robot_id
                box = c.applied_box(state, MotionMode.YIELD_BRAKE, drive)
                boxes.append(box)
                commands.append(box.clip(-state.nu / c.stopping.dt))
            net = _finite_array(commands, (2, 2), "native brake commands")
        except (TypeError, ValueError) as error:
            # The original stop box is conditional on its velocity/residual
            # domain. Preserve that refusal and require the transport fault
            # path; do not synthesize another box or return a partial fleet.
            metrics["command_semantics"] = "none_requires_transport_brake"
            metrics["transport_brake_required"] = True
            metrics["native_brake_error"] = f"{type(error).__name__}:{error}"
            metrics["native_brake_robot_id"] = brake_robot_id
            return NativeFleetStep("no_command_native_brake_unavailable", None, None, metrics)
        metrics["command_semantics"] = "native_stopping_box_brake"
        metrics["transport_brake_required"] = False
        metrics["net_boxes"] = [
            {"lower": b.lower.tolist(), "upper": b.upper.tolist()} for b in boxes
        ]
        # These are the original STOPPED branch's numerical brake commands.
        # They carry no new OCP record, geometry certificate or physical claim.
        return NativeFleetStep("braking_invalid_owner", net, None, metrics)

    def step(
        self, source_epoch_ns, states, modes, nominal_controls, references=None, priorities=None
    ):
        start = time.perf_counter()
        try:
            index = self.grid.check(source_epoch_ns, consecutive=self.valid)
        except SourceEpochError as error:
            if error.reason in ("duplicate", "out_of_order"):
                metrics = self._metadata(source_epoch_ns)
                metrics.update({"reason": error.reason, "native_filter_called": False})
                return NativeFleetStep("ignored_" + error.reason, None, None, metrics)
            self.invalidate(error.reason)
            self.grid.record(source_epoch_ns)
            return self._brake(source_epoch_ns, states, error.reason)
        if not self.valid:
            self.grid.record(source_epoch_ns)
            return self._brake(source_epoch_ns, states, self.failure_reason)
        try:
            states, requested, nominal, refs, priorities = _inputs(
                states, modes, nominal_controls, references, priorities
            )
            effective = tuple(
                MotionMode.YIELD_BRAKE if m == MotionMode.YIELD_REV_STOP else m for m in requested
            )
            c = self.controller
            if c.calls % c.replan_steps != index % 5:
                raise ValueError("Native DMPC counter disagrees with the common source phase")
            result = c.filter(states, effective, nominal, refs, priorities)
            net = _finite_array(
                [
                    d.net_acceleration(s, solution.control)
                    for d, s, solution in zip(c.drives, states, result.solutions, strict=True)
                ],
                (2, 2),
                "DMPC net controls",
            )
        except Exception as error:
            self.invalidate(f"native_call_failed:{type(error).__name__}:{error}")
            self.grid.record(source_epoch_ns)
            return self._brake(source_epoch_ns, states, self.failure_reason)
        self.grid.record(source_epoch_ns)
        if c.replanning:
            self.plan_source_epoch_ns = int(source_epoch_ns)
        from python_sim.baselines.dmpc import residual_tolerances

        metrics = self._metadata(int(source_epoch_ns))
        metrics.update(
            {
                "source_index": index,
                "source_phase": index % 5,
                "native_filter_called": True,
                "requested_modes": [m.value for m in requested],
                "effective_modes": [m.value for m in effective],
                "replanning": bool(c.replanning),
                "ocp_seconds": [
                    float(s) if math.isfinite(s) else None for s in result.solve_seconds
                ],
                "native_round_seconds": float(c.replanning_seconds) if c.replanning else None,
                "diagnostics": deepcopy(c.diagnostics),
                "residual_tolerances": residual_tolerances(c.dmpc),
                "timing_scope": "input validation, native control, NET conversion and metadata preparation",
                "transport_and_execution_included": False,
            }
        )
        complete_seconds = time.perf_counter() - start
        metrics.update(
            {
                "complete_round_seconds": complete_seconds if c.replanning else None,
                "hold_seconds": None if c.replanning else complete_seconds,
                "native_round_deadline_s": PLANNING_NS / 1e9,
                "hold_deadline_s": CONTROL_NS / 1e9,
                "round_within_budget": complete_seconds <= PLANNING_NS / 1e9
                if c.replanning
                else None,
                "hold_within_budget": None
                if c.replanning
                else complete_seconds <= CONTROL_NS / 1e9,
                "synchronous_call_within_20ms": complete_seconds <= CONTROL_NS / 1e9,
            }
        )
        return NativeFleetStep("native", net, result, metrics)


def build_native_runtime(config, *, robot_id=None, task=None, source_clock_origin_ns=None):
    """Choose the original controller's local QP or its sole DMPC fleet owner."""
    config = resolve_native_config(config)
    if config["resolved_method_options"].get("controller") == "dmpc":
        if robot_id is not None:
            raise ValueError("DMPC has one fleet owner; robot_id must be absent")
        return NativeDMPCOwner(config, task=task, source_clock_origin_ns=source_clock_origin_ns)
    if task is not None or source_clock_origin_ns is not None:
        raise ValueError("The local QP adapter consumes explicit nominal/reference inputs only")
    return NativeLocalFilter(config, robot_id)
