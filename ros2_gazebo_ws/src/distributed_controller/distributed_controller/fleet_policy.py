"""A fixed fleet task and its existing nominal policy, without a safety solver."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np

from python_sim.benchmarks.fleet import fleet_nominal, resolve_priorities, stop_tolerance
from python_sim.benchmarks.nominal import (
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    lane_directions,
    route_targets,
    straight_lane_guidance,
)
from python_sim.core.clearance_budget import resolve_clearance_budget
from python_sim.core.smooth_sat_cbf import GeometryParameters, Rectangle
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

from .native_runtime import CONTROL_NS, StrictSourceGrid, resolve_native_config

TASK_PROTOCOL = "fleet_task_v1"




def _number(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _rows(value, shape, name):
    try:
        array = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain finite rows of shape {shape}") from error
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite rows of shape {shape}")
    return tuple(tuple(float(v) for v in row) for row in array)


@dataclass(frozen=True)
class TaskView:
    initial_states: tuple
    goals: tuple
    routes: tuple | None
    route_classes: tuple | None
    lane_items: tuple | None
    switch_m: float
    cruise_speed: float
    max_time_ns: int
    source_clock_origin_ns: int
    nominal: NominalParameters
    priority_items: tuple
    peer_circulation: bool
    rest_quantization_tolerance: float

    @classmethod
    def from_config(cls, config, *, source_clock_origin_ns):
        config = resolve_native_config(config)
        scene, common = config["scenario"], config["common"]
        origin = StrictSourceGrid(source_clock_origin_ns).origin_ns
        if scene.get("task_protocol") != TASK_PROTOCOL:
            raise ValueError(f"Native fleet tasks require task_protocol={TASK_PROTOCOL!r}")
        required = {
            "initial_states",
            "goals",
            "cruise_speed",
            "max_time",
            "waypoint_switch_m",
            "priorities",
            "routes",
            "route_classes",
            "route_lanes",
        }
        if not required <= set(scene):
            raise ValueError(
                f"The fixed fleet task is missing fields: {sorted(required - set(scene))}"
            )
        if set(scene) & {"passing_lane_offset", "circulation", "drive_overrides"}:
            raise ValueError("Native fleet tasks cannot consume legacy lanes or drive overrides")
        if any(
            scene.get(key)
            for key in (
                "route_tangent_circulation",
                "terminal_capture",
                "terminal_recovery",
                "terminal_drift_share",
                "terminal_feasible_braking",
            )
        ):
            raise ValueError("The basic fleet policy does not implement terminal auxiliaries")
        for section in (scene, config.get("runtime", {}), config.get("observation", {})):
            if "source_clock_origin_ns" in section:
                declared = StrictSourceGrid(section["source_clock_origin_ns"]).origin_ns
                if declared != origin:
                    raise ValueError("Task clock origins must match the common source origin")
        stop = StoppingParameters(**common.get("stopping", {}))
        if not math.isclose(stop.dt, CONTROL_NS / 1e9, rel_tol=0, abs_tol=1e-15):
            raise ValueError("The native fleet task retains the original 20 ms control period")
        clearance = resolve_clearance_budget(common)
        if clearance.required_pair_m != 0.020 or clearance.required_wall_m != 0.020:
            raise ValueError("Native fleet task requires an explicit 20 mm physical audit line")
        initial = _rows(scene["initial_states"], (2, 5), "initial_states")
        goals = _rows(scene["goals"], (2, 3), "goals")
        starts = tuple(row[:2] for row in initial)
        if "starts" in scene and _rows(scene["starts"], (2, 2), "starts") != starts:
            raise ValueError("Explicit starts must equal the common initial positions")
        cruise = _number(scene["cruise_speed"], "cruise_speed", positive=True)
        if cruise > stop.v_max:
            raise ValueError("Cruise speed exceeds the unchanged native velocity bound")
        duration = _number(scene["max_time"], "max_time", positive=True)
        intervals = duration / stop.dt
        if abs(intervals - round(intervals)) > 1e-8:
            raise ValueError("The original task horizon must contain whole control intervals")
        switch = _number(scene["waypoint_switch_m"], "waypoint_switch_m", positive=True)
        routes, classes, lane_items = scene.get("routes"), scene.get("route_classes"), None
        if routes is not None:
            if len(routes) != 2:
                raise ValueError("Routes must contain one waypoint list per robot")
            routes = tuple(
                _rows(np.asarray(route).reshape(-1, 2), (len(route), 2), "route waypoints")
                for route in routes
            )
            for start, route, goal in zip(starts, routes, goals, strict=True):
                points = (start, *route, goal[:2])
                if any(a == b for a, b in zip(points[:-1], points[1:], strict=True)):
                    raise ValueError("Declared route segments must have positive length")
        if classes is not None:
            if routes is None or len(classes) != 2:
                raise ValueError("Route classes require one explicit route per robot")
            classes = tuple(tuple(row) for row in classes)
            if any(
                len(row) != len(route) + 1 or not set(row) <= {"narrow", "wide"}
                for row, route in zip(classes, routes, strict=True)
            ):
                raise ValueError("Route classes must label every segment as narrow or wide")
        lanes = scene.get("route_lanes")
        if lanes is not None:
            keys = {"narrow_offset", "wide_offset", "ramp_m", "wide_circulation"}
            if not isinstance(lanes, Mapping) or set(lanes) != keys or classes is None:
                raise ValueError("Route lanes require explicit classes and the four lane fields")
            if type(lanes["wide_circulation"]) is not bool:
                raise ValueError("wide_circulation must be boolean")
            lane_items = tuple(
                (
                    key,
                    lanes[key]
                    if key == "wide_circulation"
                    else _number(lanes[key], f"route_lanes.{key}", positive=key == "ramp_m"),
                )
                for key in sorted(keys)
            )
        peer = scene.get("peer_circulation", True)
        if type(peer) is not bool:
            raise ValueError("peer_circulation must be boolean")
        priorities = resolve_priorities(scene["priorities"], 2)
        tolerance = _number(config["runtime"]["stop_tolerance"], "stop_tolerance")
        if tolerance > 0.001:
            raise ValueError("Rest quantization must retain the declared bound of at most 1e-3")
        return cls(
            initial,
            goals,
            routes,
            classes,
            lane_items,
            switch,
            cruise,
            round(intervals) * CONTROL_NS,
            origin,
            NominalParameters(**common.get("nominal", {})),
            tuple(sorted(priorities.items())),
            peer,
            tolerance,
        )

    @property
    def starts(self):
        return tuple(row[:2] for row in self.initial_states)

    @property
    def lanes(self):
        return None if self.lane_items is None else dict(self.lane_items)

    @property
    def priorities(self):
        return dict(self.priority_items)

    def to_dmpc_task(self):
        return {
            "starts": [list(row) for row in self.starts],
            "goals": [list(row) for row in self.goals],
            "routes": None if self.routes is None else [[list(p) for p in r] for r in self.routes],
            "route_classes": None
            if self.route_classes is None
            else [list(r) for r in self.route_classes],
            "lanes": self.lanes,
            "switch_m": self.switch_m,
            "cruise_speed": self.cruise_speed,
        }

    def to_dict(self):
        return {
            "task_protocol": TASK_PROTOCOL,
            "initial_states": [list(row) for row in self.initial_states],
            **self.to_dmpc_task(),
            "max_time_ns": self.max_time_ns,
            "source_clock_origin_ns": self.source_clock_origin_ns,
            "nominal": asdict(self.nominal),
            "priorities": [list(pair) + [value] for pair, value in self.priority_items],
            "peer_circulation": self.peer_circulation,
            "rest_quantization_tolerance": self.rest_quantization_tolerance,
            "required_clearance_m": 0.020,
            "control_period_ns": CONTROL_NS,
        }


@dataclass(frozen=True)
class NominalContext:
    """The four fields read by fleet_nominal; no QP, OCP, or plant is constructed."""

    shapes: tuple
    drives: tuple
    geometry: GeometryParameters
    stopping: StoppingParameters

    @classmethod
    def from_common(cls, common):
        return cls(
            (Rectangle(**common.get("shape", {})),) * 2,
            tuple(DifferentialDrive(DriveParameters(**common.get("drive", {}))) for _ in range(2)),
            GeometryParameters(**common.get("geometry", {})),
            StoppingParameters(**common.get("stopping", {})),
        )


@dataclass(frozen=True)
class PolicyStep:
    source_epoch_ns: int
    raw_nominal_controls: tuple
    references: tuple
    requested_modes: tuple
    effective_modes: tuple
    priority_items: tuple
    route_indices: tuple
    terminal_eligible: tuple
    completed: tuple
    target_poses: tuple
    task_events: tuple

    @property
    def priorities(self):
        return dict(self.priority_items)

    def to_dict(self):
        return {
            "source_epoch_ns": self.source_epoch_ns,
            "raw_nominal_controls": [list(row) for row in self.raw_nominal_controls],
            "references": [list(row) for row in self.references],
            "requested_modes": [m.value for m in self.requested_modes],
            "effective_modes": [m.value for m in self.effective_modes],
            "priorities": [list(pair) + [value] for pair, value in self.priority_items],
            "route_indices": list(self.route_indices),
            "terminal_eligible": list(self.terminal_eligible),
            "completed_from_observation": list(self.completed),
            "target_poses": [list(row) for row in self.target_poses],
            "task_events": [dict(row) for row in self.task_events],
            "implemented_auxiliaries": [],
        }


class FleetTaskPolicy:
    """Preserve the fleet runner's basic route, goal brake, lane, and nominal order."""

    def __init__(self, config, task):
        config = resolve_native_config(config)
        if (
            not isinstance(task, TaskView)
            or TaskView.from_config(config, source_clock_origin_ns=task.source_clock_origin_ns)
            != task
        ):
            raise ValueError("The policy must consume exactly the configured common task")
        self.task = task
        self.context = NominalContext.from_common(config["common"])
        options = config["resolved_method_options"]
        values = asdict(task.nominal)
        if not options["circulation"] or not task.peer_circulation:
            values["circulation_gain"] = 0.0
        elif values["circulation_gain"] <= 0:
            raise ValueError("Circulation methods require the declared positive circulation gain")
        self.parameters = NominalParameters(**values)
        self._lanes = task.lanes if options.get("route_lanes", True) else None
        self._stop_tolerance = stop_tolerance(config["method"])
        self.grid = StrictSourceGrid(task.source_clock_origin_ns)
        self.route_indices, self.braking, self.completed = (0, 0), (False, False), (False, False)
        self.steps = 0

    def step(self, observed_states, source_epoch_ns):
        self.grid.check(source_epoch_ns, consecutive=False)
        states = tuple(observed_states)
        if len(states) != 2 or any(not isinstance(s, State) for s in states):
            raise ValueError("The basic policy consumes two finite observed states")
        task, indices = self.task, self.route_indices
        targets = task.goals
        if task.routes is not None:
            targets, indices = route_targets(
                states, task.goals, task.routes, indices, task.starts, task.switch_m
            )
        eligible, braking, complete, modes, events = [], [], [], [], []
        for i, state in enumerate(states):
            done = task.routes is None or indices[i] == len(task.routes[i])
            ready = done and goal_brake_ready(
                state, task.goals[i], self.parameters, self.context.stopping
            )
            brake = self.braking[i] or ready
            reached = goal_satisfied(
                state, task.goals[i], self.parameters, stop_tolerance=self._stop_tolerance
            )
            eligible.append(done)
            braking.append(brake)
            complete.append(bool(done and reached))
            modes.append(
                MotionMode.YIELD_HOLD
                if brake and reached
                else (MotionMode.YIELD_BRAKE if brake else MotionMode.CRUISE)
            )
            if brake and not self.braking[i]:
                events.append(tuple(sorted({"kind": "goal_brake_started", "robot_id": i}.items())))
            if complete[i] and not self.completed[i]:
                events.append(
                    tuple(sorted({"kind": "observed_goal_completed", "robot_id": i}.items()))
                )
        guidance = None
        if self._lanes is not None:
            guidance = lane_directions(
                states,
                task.goals,
                task.routes,
                task.route_classes,
                indices,
                task.starts,
                self._lanes,
                self.parameters.lane_tracking_gain,
            )
        elif task.routes is None:
            guidance = straight_lane_guidance(states, task.goals, self.parameters)
        raw, refs = fleet_nominal(
            self.context,
            states,
            targets,
            modes,
            self.parameters,
            task.cruise_speed,
            ((0, 1),),
            guidance,
        )
        result = PolicyStep(
            int(source_epoch_ns),
            _rows(raw, (2, 2), "raw nominal controls"),
            _rows(refs, (2, 2), "references"),
            tuple(modes),
            tuple(modes),
            task.priority_items,
            tuple(indices),
            tuple(eligible),
            tuple(complete),
            _rows(targets, (2, 3), "target poses"),
            tuple(events),
        )
        self.route_indices, self.braking, self.completed = (
            result.route_indices,
            tuple(braking),
            result.completed,
        )
        self.steps += 1
        self.grid.record(source_epoch_ns)
        return result
