"""Shared physical Exp 1 task source, without a numerical safety controller.

All three native methods receive the same task, states, targets, nominal
references and stopping requests. Geometry, CBF rows, QP/OCP and command
qualification belong to amr_control_core; this source only advances the fixed
task. Exp 3 retains its separate engineering protocol.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from python_sim.benchmarks.nominal import (
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    nominal_reference,
    route_targets,
)
from python_sim.core.clearance_budget import apply_clearance_budget, resolve_clearance_budget
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters

from .runtime import declared_method_options


def resolve_physical_config(config):
    """Load a native physical declaration without the legacy LocalFilter gate."""
    if not isinstance(config, Mapping):
        raise ValueError("The physical task configuration must be an object")
    config = deepcopy(dict(config))
    config["common"] = apply_clearance_budget(config["common"])
    count = len(config["scenario"]["initial_states"])
    if count not in (2, 3):
        raise ValueError("The physical task source supports two or three robots")
    if count == 3 and not config["scenario"].get("yielders"):
        raise ValueError("A three-robot extension requires explicit yielding roles")
    config["resolved_clearance_budget"] = asdict(resolve_clearance_budget(config["common"]))
    config.pop("resolved_method_options", None)
    if "method" in config:
        declaration = deepcopy(config["method"])
        # Scenario and telemetry only resolve metadata for this native-only
        # candidate. The original declaration is passed intact to C++.
        native_lane_option = declaration.pop("preserve_straight_lane_separation", None)
        native_capture_option = declaration.pop("slew_aware_capture", None)
        options = declared_method_options(declaration)
        if "preserve_straight_lane_separation" in config["method"]:
            if type(native_lane_option) is not bool or native_lane_option and (
                not config["runtime"].get("fleet_owner", False)
                or options.get("controller", "rectangle") != "rectangle"
                or not options.get("sampled_separation", False)
                or not options.get("pair_braking_continuation", False)
            ):
                raise ValueError("Straight lane separation requires the native complete Full fleet filter")
            options["preserve_straight_lane_separation"] = native_lane_option
        if "slew_aware_capture" in config["method"]:
            robust = config["runtime"].get("robust_control", {})
            if type(native_capture_option) is not bool or native_capture_option and (
                not config["runtime"].get("fleet_owner", False)
                or robust.get("linear_slew_limit_mps2", 0) <= 0
                or robust.get("angular_slew_limit_radps2", 0) <= 0
            ):
                raise ValueError("Slew capture requires both actual-request limits and a native fleet")
            options["slew_aware_capture"] = native_capture_option
        config["resolved_method_options"] = options
    return config


def load_physical_config(path):
    return resolve_physical_config(json.loads(Path(path).read_text(encoding="utf-8")))


class SharedPhysicalTaskPolicy:
    """Original Exp 1 goal and signed stop order on fixed right-hand initial lanes."""

    def __init__(self, config):
        self.config = resolve_physical_config(config)
        scene, common = self.config["scenario"], self.config["common"]
        if scene["name"] != "exp1" or len(scene["initial_states"]) != 2:
            raise ValueError("The common native task source currently implements Exp 1")
        if scene.get("circulation", False) or scene.get("route_lanes"):
            raise ValueError("Native shared guidance requires explicit straight task lanes")
        self.nominal = NominalParameters(**common.get("nominal", {}))
        self.stopping = StoppingParameters(**common.get("stopping", {}))
        if self.stopping.dt != 0.02:
            raise ValueError("The native physical task retains the 20 ms period")
        self.goals = np.asarray(scene["goals"], dtype=float)
        self.starts = np.asarray(scene["initial_states"], dtype=float)[:, :2]
        self.routes = scene.get("routes")
        self.switch_m = scene.get("waypoint_switch_m", 0.2)
        self.route_indices = [0, 0]
        self.cruise_speed = float(scene["cruise_speed"])
        self.stop_tolerance = float(self.config["runtime"]["stop_tolerance"])
        if (
            self.goals.shape != (2, 3)
            or not np.isfinite(self.goals).all()
            or not 0 < self.cruise_speed <= self.stopping.v_max
            or not 0 <= self.stop_tolerance <= 0.001
        ):
            raise ValueError("Invalid common physical targets, speed or rest resolution")
        self.completed, self.braking = [False, False], [False, False]
        self.automaton = None
        self.shared_auxiliaries = (
            "fixed_task_and_right_hand_initial_lanes",
            "original_straight_routes_without_circulation",
            "shared_nominal_goal_reference",
            "shared_signed_goal_stop_request",
        )

    def step(self, states, stamp):
        if len(states) != 2 or not math.isfinite(stamp):
            raise ValueError("Shared physical guidance requires two states and a finite source time")
        targets = self.goals
        if self.routes is not None:
            targets, self.route_indices = route_targets(
                states, self.goals, self.routes, self.route_indices, self.starts, self.switch_m
            )
        modes, references = [], []
        for i, state in enumerate(states):
            route_done = self.routes is None or self.route_indices[i] == len(self.routes[i])
            if self.completed[i] or (
                self.braking[i]
                and goal_satisfied(
                    state, self.goals[i], self.nominal, stop_tolerance=self.stop_tolerance
                )
            ):
                self.completed[i], mode = True, MotionMode.YIELD_HOLD
            elif self.braking[i]:
                mode = MotionMode.YIELD_BRAKE
            elif route_done and goal_brake_ready(state, self.goals[i], self.nominal, self.stopping):
                self.braking[i], mode = True, MotionMode.YIELD_BRAKE
            else:
                mode = MotionMode.CRUISE
            reference = nominal_reference(
                state, targets[i], self.cruise_speed, self.nominal, self.stopping,
                neighbors=None, circulate=False,
            )
            if mode in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD):
                reference = np.zeros(2)
            # A motor lag can leave a signed residual after a mission HOLD.
            # Use the original signed stop domain until that residual ends.
            # Forward NET boxes already accept [-1e-12, 0) at zero speed;
            # retain the request/reference and the complete measured state.
            forward_numeric_domain = (
                mode in (MotionMode.CRUISE, MotionMode.PASS) and state.v >= -1e-12
            )
            if (mode == MotionMode.YIELD_HOLD and np.any(state.nu != 0)) or (
                state.v < 0 and not forward_numeric_domain
            ):
                mode = MotionMode.YIELD_REV_STOP if state.v < 0 else MotionMode.YIELD_BRAKE
                reference = np.zeros(2)
            modes.append(mode)
            references.append(reference)
        return modes, np.asarray(references), all(self.completed)


def make_physical_policy(config):
    if config["scenario"]["name"] == "exp1":
        return SharedPhysicalTaskPolicy(config)
    # Pocket planning is recorded as a separate engineering extension; it does
    # not define the common paper task or contribute to its speed comparison.
    from .runtime import make_policy

    extension = deepcopy(config)
    extension.pop("method", None)
    extension.pop("resolved_method_options", None)
    return make_policy(extension)
