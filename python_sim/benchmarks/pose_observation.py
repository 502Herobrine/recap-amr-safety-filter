"""Shared bounded pose observations for an exact, synchronous numerical plant.

The original ROS transport-independent BoundedNoise implements the draws.
This module supplies typed source records and a one-hold inflation check; it
does not select modes, qualify HOLD, construct B rows, or integrate a plant.
"""

from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from python_sim.core.clearance_budget import ClearanceBudget, body_initial_error_hold_bound
from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle

INDEXED_NOISE_MODE = "source_epoch_v1"
ROOT = Path(__file__).resolve().parents[2]
ROS_PACKAGE_ROOT = ROOT / "ros2_gazebo_ws/src/distributed_controller"
ROS_NOISE_SOURCE = ROS_PACKAGE_ROOT / "distributed_controller/runtime.py"
UNSUPPORTED_OBSERVATION_FIELDS = frozenset(
    (
        "velocity_error_mps", "omega_error_radps", "rest_quantization_tolerance",
        "delay_s", "motor_lag_s", "residual_v_bound", "residual_omega_bound",
        "map_error_m", "gain_error", "tracking_error",
    )
)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _index(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _readonly(value):
    result = np.array(value, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PoseObservationParameters:
    position_error_m: float = 0.0
    yaw_error_rad: float = 0.0
    bias_y_m: float = 0.0
    start_after_s: float = 0.0
    source_clock_origin_ns: int = 0
    noise_mode: str = INDEXED_NOISE_MODE

    def __post_init__(self):
        for name in ("position_error_m", "yaw_error_rad", "bias_y_m", "start_after_s"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if min(self.position_error_m, self.yaw_error_rad, self.start_after_s) < 0:
            raise ValueError("Pose bounds and noise onset must be nonnegative")
        if abs(self.bias_y_m) > self.position_error_m:
            raise ValueError("bias_y_m must lie inside the Euclidean position bound")
        object.__setattr__(self, "source_clock_origin_ns", _index(self.source_clock_origin_ns, "source_clock_origin_ns"))
        if self.noise_mode != INDEXED_NOISE_MODE:
            raise ValueError("Pose observations require explicit source_epoch_v1 noise")
        if not math.isfinite(self.start_after_s * 1e9):
            raise ValueError("Noise onset in nanoseconds must be finite")

    @classmethod
    def from_mapping(cls, value):
        if not isinstance(value, dict):
            raise ValueError("observation must be a parameter object")
        unsupported = sorted(set(value) & UNSUPPORTED_OBSERVATION_FIELDS)
        if unsupported:
            raise ValueError("Pose-only observation does not implement: " + ", ".join(unsupported))
        unknown = set(value) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError("Unknown pose-observation fields: " + ", ".join(sorted(unknown)))
        return cls(**value)

    @property
    def onset_epoch_ns(self):
        return self.source_clock_origin_ns + round(self.start_after_s * 1e9)


def noise_source_binding():
    """Describe the shared noise implementation and indexed protocol."""
    return {
        "module": "distributed_controller.runtime",
        "relative_source": str(ROS_NOISE_SOURCE.relative_to(ROOT).as_posix()),
        "noise_class": "BoundedNoise",
        "noise_mode": INDEXED_NOISE_MODE,
    }


def _original_noise_class():
    package_path = str(ROS_PACKAGE_ROOT)
    inserted = package_path not in sys.path
    if inserted:
        sys.path.insert(0, package_path)
    try:
        module = importlib.import_module("distributed_controller.runtime")
    finally:
        if inserted:
            sys.path.remove(package_path)
    return module.BoundedNoise


def effective_pose_bounds(parameters, states):
    """Include ordinary addition/wrapping roundoff in the declared draw bounds."""
    if type(parameters) is not PoseObservationParameters:
        raise ValueError("Typed pose-observation parameters are required")
    epsilon = np.finfo(float).eps
    position = np.array([
        parameters.position_error_m + 4 * epsilon * (
            1 + abs(state.x) + abs(state.y) + parameters.position_error_m
        ) if parameters.position_error_m else 0.0
        for state in states
    ])
    yaw = np.array([
        parameters.yaw_error_rad + 8 * epsilon * (
            1 + abs(state.theta) + parameters.yaw_error_rad
        ) if parameters.position_error_m or parameters.yaw_error_rad else 0.0
        for state in states
    ])
    if not np.isfinite(position).all() or not np.isfinite(yaw).all():
        raise ValueError("Effective pose bounds are not finite")
    return position, yaw


@dataclass(frozen=True)
class PoseObservationLedger:
    seed: int
    source_epoch_ns: int
    source_clock_origin_ns: int
    noise_onset_epoch_ns: int
    robot_ids: tuple[int, ...]
    active: bool
    noise_mode: str
    source_module: str
    source_states: np.ndarray
    observed_states: np.ndarray
    pose_noise_increments: np.ndarray
    effective_position_bounds_m: np.ndarray
    effective_yaw_bounds_rad: np.ndarray
    velocity_errors_mps_radps: np.ndarray
    required_hold_rho_m: np.ndarray
    configured_rho_m: float
    hold_time_s: float
    nominal_speed_bounds_mps: np.ndarray
    static_far_uncovered_position_error_m: float = 0.0
    qualification_frame: str = "observed_nominal_current_epoch"
    exact_plant_hold_qualification: bool = False

    def __post_init__(self):
        for name in (
            "source_states", "observed_states", "pose_noise_increments",
            "effective_position_bounds_m", "effective_yaw_bounds_rad",
            "velocity_errors_mps_radps", "required_hold_rho_m", "nominal_speed_bounds_mps",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))

    @property
    def noise_keys(self):
        return tuple(
            f"amr-bounded-noise/source_epoch_v1/{self.seed}/{robot}/{self.source_epoch_ns}"
            for robot in self.robot_ids
        ) if self.active else ()


def observe_pose_states(states, parameters, *, seed, robot_ids, source_epoch_ns,
                        clearances, shape_radii_m, nominal_speed_bounds_mps, hold_time_s):
    """Return observed states and a recorder-only source/hold ledger.

    The caller supplies exact physical velocities and the same held NET plant
    model. The returned source ledger is for the external recorder; controllers
    receive only observed_states. rho covers initial-state error over this hold,
    so this error is not also entered in the static selector position budget.
    """
    if type(parameters) is not PoseObservationParameters or type(clearances) is not ClearanceBudget:
        raise ValueError("Typed observation parameters and an explicit ClearanceBudget are required")
    states = tuple(states)
    if not states or any(type(state) is not State for state in states):
        raise ValueError("One or more immutable built-in source states are required")
    seed = _index(seed, "seed")
    epoch = _index(source_epoch_ns, "source_epoch_ns")
    if epoch < parameters.source_clock_origin_ns:
        raise ValueError("Source epoch precedes the declared source-clock origin")
    ids = tuple(_index(value, "robot_id") for value in robot_ids)
    if len(ids) != len(states) or len(set(ids)) != len(ids):
        raise ValueError("One distinct robot ID is required per source state")
    radii, speeds = np.asarray(shape_radii_m, dtype=float), np.asarray(nominal_speed_bounds_mps, dtype=float)
    if radii.shape != (len(states),) or speeds.shape != (len(states),):
        raise ValueError("Radius and nominal-speed bounds must cover every robot")
    if not np.isfinite(radii).all() or not np.isfinite(speeds).all() or np.any(radii <= 0) or np.any(speeds < 0):
        raise ValueError("Body radii and nominal-speed bounds must be finite and legal")
    if np.any(speeds < np.array([abs(state.v) for state in states])):
        raise ValueError("Nominal hold speed bounds must cover the source velocities")
    duration = _number(hold_time_s, "hold_time_s")
    if duration <= 0:
        raise ValueError("The held NET period must be positive")
    active = epoch >= parameters.onset_epoch_ns and bool(parameters.position_error_m or parameters.yaw_error_rad)
    ep, et = effective_pose_bounds(parameters, states) if active else (np.zeros(len(states)), np.zeros(len(states)))
    required = np.array([
        body_initial_error_hold_bound(
            e_p_m=p, e_theta_rad=t, e_v_mps=0.0, e_omega_radps=0.0,
            radius_m=radius, nominal_speed_bound_mps=speed, hold_time_s=duration,
        )
        for p, t, radius, speed in zip(ep, et, radii, speeds, strict=True)
    ])
    if np.any(required > clearances.rho_m):
        raise ValueError("Explicit rho is insufficient for the pose-error bound over this NET hold")
    if active:
        original = _original_noise_class()
        observed = tuple(original(
            seed, parameters.position_error_m, parameters.yaw_error_rad, parameters.bias_y_m,
            mode=original.INDEXED,
        ).apply(states, source_epoch_ns=epoch, robot_ids=ids))
    else:
        # BoundedNoise wraps heading even for zero draws; the absent/zero path
        # keeps the original State objects and unwrapped heading bytes instead.
        observed = states
    source_array = np.array([state.as_array() for state in states])
    observed_array = np.array([state.as_array() for state in observed])
    delta = observed_array - source_array
    delta[:, 2] = [wrap_angle(value.theta - source.theta) for source, value in zip(states, observed, strict=True)]
    if not np.array_equal(source_array[:, 3:], observed_array[:, 3:]):
        raise ValueError("The pose-only source modified a velocity channel")
    if np.any(np.linalg.norm(delta[:, :2], axis=1) > ep) or np.any(abs(delta[:, 2]) > et):
        raise ValueError("The actual pose increment exceeded its declared effective bound")
    return observed, PoseObservationLedger(
        seed, epoch, parameters.source_clock_origin_ns, parameters.onset_epoch_ns, ids,
        active, INDEXED_NOISE_MODE, ROS_NOISE_SOURCE.relative_to(ROOT).as_posix(),
        source_array, observed_array, delta[:, :3], ep, et, delta[:, 3:], required,
        clearances.rho_m, duration, speeds,
    )


def _terminal_only_policy_states(trial, parameters, seed, clearances, stopping, shapes):
    """Audit a fresh endpoint without inventing an applied control interval."""
    from .fleet import stop_tolerance

    arrays, config = trial.arrays, trial.configuration
    truth = np.asarray(arrays["states"])
    robots = len(shapes)
    specifications = {
        "pose_source_states": ((0, robots, 5), "f"),
        "observed_states": ((0, robots, 5), "f"),
        "pose_noise_increments": ((0, robots, 3), "f"),
        "pose_velocity_errors_mps_radps": ((0, robots, 2), "f"),
        "pose_source_robot_ids": ((0, robots), "iu"),
        "pose_nominal_speed_bounds_mps": ((0, robots), "f"),
        "pose_actual_net_matches_nominal": ((0, robots), "b"),
        "exact_hold_qualified": ((0, robots), "b"),
    }
    for key in ("controls", "net_accelerations", "pose_nominal_net_accelerations"):
        specifications[key] = ((0, robots, 2), "f")
    for key in ("pose_effective_position_bounds_m", "pose_effective_yaw_bounds_rad",
                "pose_required_hold_rho_m"):
        specifications[key] = ((0, robots), "f")
    for key in ("pose_source_epoch_ns", "pose_source_clock_origin_ns", "pose_noise_onset_epoch_ns",
                "pose_source_seed"):
        specifications[key] = ((0,), "iu")
    for key in ("pose_source_age_s", "pose_configured_rho_m", "pose_hold_time_s",
                "pose_static_far_uncovered_position_error_m"):
        specifications[key] = ((0,), "f")
    for key in ("pose_source_fresh", "pose_noise_active", "pose_exact_plant_hold_provenance_available"):
        specifications[key] = ((0,), "b")
    specifications["pair_continuation_history_committed"] = ((0,), "b")
    for key in ("pair_cycle_execution_certified", "pair_continuation_execution_certified"):
        specifications[key] = ((0, robots * (robots - 1) // 2), "b")
    for key in ("common_feasible", "static_support_nonempty", "static_cycle_execution_certified"):
        specifications[key] = ((0, robots), "b")
    specifications["pose_qualification_frame"] = ((0,), "US")
    for key, (shape, kinds) in specifications.items():
        if key in arrays:
            value = np.asarray(arrays[key])
            if value.shape != shape or value.dtype.kind not in kinds:
                raise ValueError(f"A terminal-only source cannot contain an applied hold: {key}")

    states = tuple(State(*row) for row in truth[-1])
    epoch = parameters.source_clock_origin_ns
    measured, ledger = observe_pose_states(
        states, parameters, seed=seed, robot_ids=tuple(range(robots)), source_epoch_ns=epoch,
        clearances=clearances, shape_radii_m=[shape.radius for shape in shapes],
        nominal_speed_bounds_mps=[max(stopping.v_max, abs(stopping.v_min))] * robots,
        hold_time_s=stopping.dt,
    )
    for key, expected in (
        ("pose_terminal_source_states", ledger.source_states),
        ("pose_terminal_observed_states", ledger.observed_states),
        ("pose_terminal_noise_increments", ledger.pose_noise_increments),
    ):
        value = np.asarray(arrays.get(key, []))
        if value.shape != expected.shape or value.dtype.kind != "f" or not np.array_equal(value, expected):
            raise ValueError(f"The terminal fresh pose source differs: {key}")
    value = np.asarray(arrays.get("pose_terminal_source_epoch_ns", []))
    if value.shape != () or value.dtype.kind not in "iu" or value.item() != epoch:
        raise ValueError("The terminal fresh pose source epoch differs")
    summary = trial.summary.get("pose_observation", {})
    for key, expected in (("source_seed", seed), ("source_clock_origin_ns", epoch),
                          ("terminal_source_epoch_ns", epoch), ("active_source_steps", 0),
                          ("terminal_observation_policy_calls", 0)):
        if _index(summary.get(key), key) != expected:
            raise ValueError(f"The terminal-only pose summary differs: {key}")
    if (summary.get("noise_mode") != parameters.noise_mode
            or _number(summary.get("position_error_bound_m"), "position_error_bound_m") != parameters.position_error_m
            or _number(summary.get("yaw_error_bound_rad"), "yaw_error_bound_rad") != parameters.yaw_error_rad):
        raise ValueError("The terminal-only pose summary changed its declared source")
    nominal, tolerance = config["common"]["nominal"], stop_tolerance(config["method"])

    def reached(positions):
        return [bool(
            np.linalg.norm(state.q[:2] - np.asarray(goal[:2])) <= nominal["goal_position_tolerance"]
            and abs(wrap_angle(state.theta - goal[2])) <= nominal["goal_heading_tolerance"]
            and abs(state.v) <= tolerance and abs(state.omega) <= tolerance
        ) for state, goal in zip(positions, config["scenario"]["goals"], strict=True)]

    true_reached, observed_reached = reached(states), reached(measured)
    for owner, key, expected in (
        (trial.summary, "goals_reached", true_reached),
        (summary, "terminal_true_goals_reached", true_reached),
        (summary, "terminal_observed_goals_reached", observed_reached),
    ):
        value = np.asarray(owner.get(key, []))
        if value.shape != (robots,) or value.dtype.kind != "b" or value.tolist() != expected:
            raise ValueError(f"The independently checked terminal goal outcome differs: {key}")
    agreement = summary.get("true_observed_terminal_goal_agreement")
    if type(agreement) is not bool or agreement != (true_reached == observed_reached):
        raise ValueError("The terminal true/observed goal agreement differs")
    return _readonly(truth[:-1]), {
        "declared": True, "validated": True, "terminal_only": True,
        "policy_frame": "observed_nominal_current_epoch", "source_steps": 0, "robot_holds": 0,
        "active_source_steps": 0, "source_seed": seed, "source_epoch_robot_indexed": True,
        "terminal_fresh_source_epoch_ns": epoch, "terminal_true_goals_reached": true_reached,
        "terminal_observed_goals_reached": observed_reached,
    }


def policy_states_for_saved_trial(trial, *, controller=None):
    """Validate a declared dual stream before auditing observation-space rows.

    Re-index the original bounded source, check every source ledger and actual
    held NET, then return policy states. A bare ``observed_states`` array does
    not authorize a frame change. No filter, QP, plant step or trial is run.
    """
    arrays, config = trial.arrays, trial.configuration
    cycles = _index(trial.summary["control_steps"], "control_steps")
    robots = _index(trial.summary["robot_count"], "robot_count")
    truth = np.asarray(arrays.get("states", []))
    if truth.shape != (cycles + 1, robots, 5) or truth.dtype.kind != "f" or not np.isfinite(truth).all():
        raise ValueError("Saved policy validation requires a complete finite typed true trajectory")
    if "observation" not in config:
        if "observation_seed" in config or "observed_states" in arrays or "pose_source_states" in arrays:
            raise ValueError("Observed policy states require an explicit pose-source declaration")
        return truth[:-1], {"declared": False, "policy_frame": "original_true_state"}
    parameters = PoseObservationParameters.from_mapping(config["observation"])
    seed = _index(config.get("observation_seed"), "observation_seed")
    common = config["common"]
    if "clearance_budget" not in common:
        raise ValueError("A declared pose source requires explicit rho and numerical reserves")
    from python_sim.core.clearance_budget import resolve_clearance_budget
    from python_sim.core.smooth_sat_cbf import Rectangle
    from python_sim.core.sqrt_stopping_automaton import StoppingParameters
    from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters

    resolved = resolve_clearance_budget(common)
    if min(resolved.required_pair_m, resolved.required_wall_m) < 0.020:
        raise ValueError("The declared pose stream lost the 20 mm true physical audit line")
    clearances = ClearanceBudget(**common["clearance_budget"])
    if controller is None:
        stopping = StoppingParameters(**common.get("stopping", {}))
        shapes = [Rectangle(**common.get("shape", {}))] * robots
        overrides = config["scenario"].get("drive_overrides") or [None] * robots
        if len(overrides) != robots:
            raise ValueError("Pose trace drive overrides must cover every robot")
        drives = [DifferentialDrive(DriveParameters(**{**common.get("drive", {}), **(override or {})})) for override in overrides]
    else:
        stopping, shapes, drives = controller.stopping, controller.shapes, controller.drives
    if len(shapes) != robots or len(drives) != robots or any(
        type(drive) is not DifferentialDrive or drive._custom_damping is not None
        or np.any(drive.parameters.residual_bounds != 0.0) for drive in drives
    ):
        raise ValueError("Pose trace validation requires the declared exact compensated NET plant")
    if cycles == 0:
        return _terminal_only_policy_states(trial, parameters, seed, clearances, stopping, shapes)
    observed = np.asarray(arrays.get("observed_states", []))
    if observed.shape != (cycles, robots, 5) or observed.dtype.kind != "f" or not np.isfinite(observed).all():
        raise ValueError("The declared observed policy stream does not cover every applied hold")
    for key in ("controls", "net_accelerations", "pose_nominal_net_accelerations"):
        values = np.asarray(arrays.get(key, []))
        if values.shape != (cycles, robots, 2) or values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"Pose trace validation requires complete finite {key}")
    if not np.array_equal(observed[:, :, 3:], truth[:-1, :, 3:]):
        raise ValueError("The pose-only policy stream changed a physical velocity channel")
    radii, speed = [shape.radius for shape in shapes], max(stopping.v_max, abs(stopping.v_min))
    ledgers = []
    expected_observed = []
    for k in range(cycles):
        states = tuple(State(*row) for row in truth[k])
        measured, ledger = observe_pose_states(
            states, parameters, seed=seed, robot_ids=tuple(range(robots)),
            source_epoch_ns=parameters.source_clock_origin_ns + round(k * stopping.dt * 1e9),
            clearances=clearances, shape_radii_m=radii,
            nominal_speed_bounds_mps=[speed] * robots, hold_time_s=stopping.dt,
        )
        expected_observed.append([state.as_array() for state in measured])
        ledgers.append(ledger)
    if not np.array_equal(observed, np.asarray(expected_observed).reshape(cycles, robots, 5)):
        raise ValueError("The policy stream differs from its declared seed/robot/source-epoch pose draws")
    fields_by_key = {
        "pose_source_states": "source_states", "pose_noise_increments": "pose_noise_increments",
        "pose_source_epoch_ns": "source_epoch_ns", "pose_source_clock_origin_ns": "source_clock_origin_ns",
        "pose_noise_onset_epoch_ns": "noise_onset_epoch_ns", "pose_source_seed": "seed",
        "pose_source_robot_ids": "robot_ids", "pose_noise_active": "active",
        "pose_effective_position_bounds_m": "effective_position_bounds_m",
        "pose_effective_yaw_bounds_rad": "effective_yaw_bounds_rad",
        "pose_velocity_errors_mps_radps": "velocity_errors_mps_radps",
        "pose_required_hold_rho_m": "required_hold_rho_m", "pose_configured_rho_m": "configured_rho_m",
        "pose_hold_time_s": "hold_time_s", "pose_nominal_speed_bounds_mps": "nominal_speed_bounds_mps",
        "pose_static_far_uncovered_position_error_m": "static_far_uncovered_position_error_m",
        "pose_qualification_frame": "qualification_frame",
    }
    for key, field_name in fields_by_key.items():
        expected = np.asarray([getattr(ledger, field_name) for ledger in ledgers])
        values = np.asarray(arrays.get(key, []))
        kinds = "iu" if expected.dtype.kind in "iu" else expected.dtype.kind
        if values.shape != expected.shape or values.dtype.kind not in kinds or not np.array_equal(values, expected):
            raise ValueError(f"Declared pose-source ledger differs: {key}")
    for key, expected in (
        ("pose_source_age_s", np.zeros(cycles)),
        ("pose_source_fresh", np.ones(cycles, dtype=bool)),
        ("pose_actual_net_matches_nominal", np.ones((cycles, robots), dtype=bool)),
    ):
        values = np.asarray(arrays.get(key, []))
        if values.shape != expected.shape or values.dtype.kind != expected.dtype.kind or not np.array_equal(values, expected):
            raise ValueError(f"Declared pose-source execution ledger differs: {key}")
    provenance = np.asarray(arrays.get("pose_exact_plant_hold_provenance_available", []))
    if provenance.shape != (cycles,) or provenance.dtype.kind != "b":
        raise ValueError("Pose-source HOLD provenance availability must cover every hold")
    active = np.asarray([ledger.active for ledger in ledgers], dtype=bool)
    if np.any(provenance[active]):
        raise ValueError("An active noisy source claimed exact deterministic F1 plant provenance")
    if "exact_hold_qualified" in arrays:
        qualified = np.asarray(arrays["exact_hold_qualified"])
        if qualified.shape != (cycles, robots) or qualified.dtype.kind != "b" or np.any(qualified[active]):
            raise ValueError("An active noisy source qualified an exact deterministic F1 HOLD")
    for k in range(cycles):
        for i, drive in enumerate(drives):
            command = arrays["controls"][k, i]
            nominal_net = drive.net_acceleration(State(*observed[k, i]), command)
            actual_net = drive.net_acceleration(State(*truth[k, i]), command)
            if not (
                np.array_equal(nominal_net, actual_net)
                and np.array_equal(actual_net, arrays["net_accelerations"][k, i])
                and np.array_equal(nominal_net, arrays["pose_nominal_net_accelerations"][k, i])
            ):
                raise ValueError(f"The actual raw/NET does not match the observed nominal hold at {(k, i)}")
    return _readonly(observed), {
        "declared": True, "validated": True, "policy_frame": "observed_nominal_current_epoch",
        "source_steps": cycles, "robot_holds": cycles * robots, "active_source_steps": int(active.sum()),
        "source_seed": seed, "source_epoch_robot_indexed": True, "actual_NET_matches_nominal": True,
    }
