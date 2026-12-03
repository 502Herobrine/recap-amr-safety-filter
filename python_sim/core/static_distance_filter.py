"""Local static-obstacle selection with independent complete-hold bounds.

The nominal circle test matches DMPC. Far rectangles receive a distance and
gap-rate certificate, rather than fabricated affine or four-vertex rows.
Position/map/age parameters cover only uncertainty not already covered by the
controller's inflated static clearance. No selection survives an observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from .smooth_sat_cbf import LinearBarrierParameters
from .sqrt_stopping_automaton import MotionMode, net_input_box
from .types import InputBox

# Match the actual-command engineering containment allowance used by the
# existing complete-domain check, and cover it in the physical motion bound.
_NET_CONTAINMENT_TOLERANCE = 2e-10


def _readonly(values, dtype=float):
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class StaticDistanceParameters:
    range_m: float = 2.5
    position_error_m: float = 0.0
    velocity_error_mps: float = 0.0
    omega_error_radps: float = 0.0
    observation_age_s: float = 0.0
    map_error_m: float = 0.0

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.floating)
            ):
                raise ValueError(f"{item.name} must be a finite number")
            if not math.isfinite(value) or value < 0 or (item.name == "range_m" and value == 0):
                raise ValueError(f"Invalid static distance parameter {item.name}")
            object.__setattr__(self, item.name, float(value))


def braking_gap_for_speed(speed, braking):
    """Inverse of the actual nonnegative alpha map, in metres."""
    if not math.isfinite(speed) or speed < 0:
        raise ValueError("Corner speed bound must be finite and nonnegative")
    if isinstance(braking, LinearBarrierParameters):
        result = speed / braking.k1
    else:
        scale = math.sqrt(2 * braking.eta * braking.a_eff)
        ratio = speed / scale
        result = ratio * ratio + 2 * ratio * math.sqrt(braking.epsilon_h)
    if not math.isfinite(result):
        raise ValueError("Braking gap bound is not representable")
    return float(result)


@dataclass(frozen=True)
class StaticMotionBudget:
    observation: tuple
    mode: MotionMode
    shape_dimensions: tuple
    drive_parameters: tuple
    linear_stopping: tuple | None
    dt: float
    clearance_m: float
    radius_m: float
    net_lower: tuple
    net_upper: tuple
    raw_lower: tuple
    raw_upper: tuple
    position_transport_bound_m: float
    held_center_motion_bound_m: float
    speed_bound_mps: float
    omega_bound_radps: float
    corner_speed_bound_mps: float
    braking_gap_bound_m: float
    effective_range_m: float


@dataclass(frozen=True)
class InactiveStaticCertificate:
    robot: int
    label: str
    obstacle_pose: tuple
    obstacle_dimensions: tuple
    obstacle_radius_m: float
    center_distance_m: float
    axis: np.ndarray
    gap_lower_m: float
    minimum_cycle_lower_bound_m: float
    minimum_psi_lower_bound_mps: float
    roundoff_guard_m: float
    budget: StaticMotionBudget

    def __post_init__(self):
        axis = _readonly(self.axis)
        if (
            axis.shape != (2,)
            or not np.isfinite(axis).all()
            or abs(np.linalg.norm(axis) - 1) > 1e-10
        ):
            raise ValueError("A finite unit static separating axis is required")
        object.__setattr__(self, "axis", axis)
        values = (
            self.obstacle_radius_m,
            self.center_distance_m,
            self.gap_lower_m,
            self.minimum_cycle_lower_bound_m,
            self.minimum_psi_lower_bound_mps,
            self.roundoff_guard_m,
        )
        if not all(math.isfinite(value) for value in values) or min(values) < 0:
            raise ValueError("Inactive static bounds must be finite and nonnegative")

    @property
    def dt(self):
        return self.budget.dt

    @property
    def admissible(self):
        return (
            self.gap_lower_m > 0
            and self.minimum_cycle_lower_bound_m > 0
            and self.minimum_psi_lower_bound_mps > 0
            and self.budget.dt > 0
            and all(
                math.isfinite(value)
                for value in (
                    self.gap_lower_m,
                    self.minimum_cycle_lower_bound_m,
                    self.minimum_psi_lower_bound_mps,
                    self.budget.dt,
                    self.budget.corner_speed_bound_mps,
                    self.budget.position_transport_bound_m,
                    self.budget.held_center_motion_bound_m,
                )
            )
        )


@dataclass(frozen=True)
class StaticDistanceSelection:
    parameters: StaticDistanceParameters
    observation_epoch: int | None
    active_mask: np.ndarray
    obstacle_labels: tuple
    center_distances_m: np.ndarray
    effective_ranges_m: np.ndarray
    net_boxes: tuple[InputBox, ...]
    budgets: tuple[StaticMotionBudget, ...]
    inactive_certificates: dict
    position_transport_bounds_m: np.ndarray
    held_center_motion_bounds_m: np.ndarray
    speed_bounds_mps: np.ndarray
    omega_bounds_radps: np.ndarray
    corner_speed_bounds_mps: np.ndarray
    braking_gap_bounds_m: np.ndarray

    def __post_init__(self):
        for name in (
            "active_mask",
            "center_distances_m",
            "effective_ranges_m",
            "position_transport_bounds_m",
            "held_center_motion_bounds_m",
            "speed_bounds_mps",
            "omega_bounds_radps",
            "corner_speed_bounds_mps",
            "braking_gap_bounds_m",
        ):
            object.__setattr__(
                self, name, _readonly(getattr(self, name), bool if name == "active_mask" else float)
            )

    def active_obstacles(self, obstacles):
        if tuple(obstacle.label for obstacle in obstacles) != self.obstacle_labels:
            raise ValueError("Static selection belongs to a different obstacle list")
        return tuple(
            tuple(obstacle for obstacle, active in zip(obstacles, mask, strict=True) if active)
            for mask in self.active_mask
        )


def _motion_budget(controller, state, mode, shape, drive, parameters):
    stop, dt = controller.stopping, float(controller.stopping.dt)
    mode = MotionMode(mode)
    linear = getattr(controller, "linear_stopping", None)
    box = net_input_box(state, mode, drive, stop, linear_stopping=linear)
    raw_box = drive.actuator_box_for_net(state, box)
    residual = drive.parameters.residual_bounds + _NET_CONTAINMENT_TOLERANCE
    amplitude = np.maximum(abs(box.lower), abs(box.upper)) + residual
    global_amplitude = drive.parameters.net_limits + residual
    age = parameters.observation_age_s
    source_v = abs(state.v) + parameters.velocity_error_mps
    # Unpredicted age uses global physical authority; current hold uses the
    # actual mode's original box. This covers a velocity reversal during age.
    position_error = parameters.position_error_m + parameters.map_error_m
    position_error += source_v * age + 0.5 * global_amplitude[0] * age**2
    target_v = source_v + global_amplitude[0] * age
    travel = target_v * dt + 0.5 * amplitude[0] * dt**2
    end_abs = np.maximum(
        abs(state.nu), np.maximum(abs(state.nu + box.lower * dt), abs(state.nu + box.upper * dt))
    )
    speed = float(
        end_abs[0] + parameters.velocity_error_mps + global_amplitude[0] * age + residual[0] * dt
    )
    omega = float(
        end_abs[1] + parameters.omega_error_radps + global_amplitude[1] * age + residual[1] * dt
    )
    radius = float(shape.radius)
    corner_speed = speed + radius * omega
    braking_gap = braking_gap_for_speed(corner_speed, controller.braking)
    clearance = float(controller.geometry.wall_clearance)
    effective_range = max(
        parameters.range_m, radius + clearance + position_error + travel + braking_gap
    )
    values = (
        dt,
        radius,
        clearance,
        position_error,
        travel,
        speed,
        omega,
        corner_speed,
        braking_gap,
        effective_range,
    )
    if not all(math.isfinite(value) and value >= 0 for value in values) or dt == 0:
        raise ValueError("Static motion bounds must be finite and nonnegative")
    budget = StaticMotionBudget(
        tuple(float(value) for value in state.as_array()),
        mode,
        (float(shape.half_length), float(shape.half_width)),
        tuple(
            (item.name, getattr(drive.parameters, item.name)) for item in fields(drive.parameters)
        ),
        linear,
        dt,
        clearance,
        radius,
        tuple(box.lower),
        tuple(box.upper),
        tuple(raw_box.lower),
        tuple(raw_box.upper),
        float(position_error),
        float(travel),
        speed,
        omega,
        corner_speed,
        braking_gap,
        float(effective_range),
    )
    return budget, box


class _StaticDistanceValues(NamedTuple):
    parameters: StaticDistanceParameters
    observation_epoch: int | None
    active_mask: np.ndarray
    obstacle_labels: tuple
    center_distances_m: np.ndarray
    effective_ranges_m: np.ndarray
    net_boxes: tuple
    budgets: tuple
    inactive_certificates: dict
    position_transport_bounds_m: np.ndarray
    held_center_motion_bounds_m: np.ndarray
    speed_bounds_mps: np.ndarray
    omega_bounds_radps: np.ndarray
    corner_speed_bounds_mps: np.ndarray
    braking_gap_bounds_m: np.ndarray


def _workspace_parameters(controller, states, modes, observation_epoch):
    parameters = getattr(controller, "static_distance_parameters", None)
    if type(parameters) is not StaticDistanceParameters:
        raise ValueError("Static distance selection requires explicit parameters")
    if not getattr(controller, "sampled_separation", False) or not getattr(
        controller, "keep_separation_branch", False
    ):
        raise ValueError("Static distance selection requires complete sampled rectangles")
    if observation_epoch is not None and (
        type(observation_epoch) is not int or observation_epoch < 0
    ):
        raise ValueError("Static selection epoch must be a nonnegative integer")
    count = len(controller.drives)
    if len(states) != count or len(modes) != count or len(controller.shapes) != count:
        raise ValueError("Static selection needs one state, mode and shape per drive")
    return parameters


def _static_distance_workspace(controller):
    from ._static_distance_workspace import StaticDistanceWorkspace

    workspace = getattr(controller, "_static_distance_workspace", None)
    size = (len(controller.drives), len(controller.obstacles))
    if workspace is None or (workspace.count, workspace.obstacle_count) != size:
        workspace = StaticDistanceWorkspace(controller)
        controller._static_distance_workspace = workspace
    return workspace


def _static_distance_values(
    controller, states, modes, *, observation_epoch=None, certificates=False
):
    """Validate the selection interface, then recompute in controller-owned buffers."""
    parameters = _workspace_parameters(controller, states, modes, observation_epoch)
    return _static_distance_workspace(controller).calculate(
        controller,
        states,
        modes,
        parameters,
        observation_epoch=observation_epoch,
        certificates=certificates,
    )


def select_static_obstacles(controller, states, modes, *, observation_epoch=None):
    """Select finite obstacles before SAT; boundary planes remain active.

    Current map values and motion budgets are recomputed each call. Nonfinite
    distance arithmetic and adjacent threshold cases retain the obstacle.
    The public selection detaches its arrays from the reusable buffers.
    """
    return StaticDistanceSelection(
        *_static_distance_values(
            controller,
            states,
            modes,
            observation_epoch=observation_epoch,
            certificates=True,
        )
    )


def static_coverage_complete(controller, snapshot, count=None):
    """Require exact, disjoint near/far coverage of all original map labels."""
    count = len(controller.drives) if count is None else count
    try:
        walls = tuple(wall.label for wall in controller.walls)
        obstacles = tuple(obstacle.label for obstacle in controller.obstacles)
        labels = (*walls, *obstacles)
        if (
            len(set(labels)) != len(labels)
            or type(count) is not int
            or count != len(controller.drives)
        ):
            return False
        expected = {(robot, label) for robot in range(count) for label in labels}
        near = set(snapshot.static_cycle_certificates)
        inactive = getattr(snapshot, "inactive_static_certificates", {})
        far = set(inactive)
        selection = getattr(snapshot, "static_distance_selection", None)
        if getattr(controller, "static_distance_parameters", None) is None:
            return not far and selection is None and near == expected
        if not obstacles and selection is None:
            return not far and near == expected
        if (
            type(selection) is not StaticDistanceSelection
            or selection.parameters != controller.static_distance_parameters
        ):
            return False
        if (
            selection.obstacle_labels != obstacles
            or selection.active_mask.shape != (count, len(obstacles))
            or selection.active_mask.dtype.kind != "b"
        ):
            return False
        expected_far = {
            (robot, label)
            for robot in range(count)
            for position, label in enumerate(obstacles)
            if not selection.active_mask[robot, position]
        }
        return (
            not (near & far)
            and near | far == expected
            and far == expected_far == set(selection.inactive_certificates)
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _certificate_matches_values(certificate, expected):
    """Compare certificate values against the newly computed physical bounds."""
    if type(certificate) is not InactiveStaticCertificate:
        return False
    # Preserve the original equality order around the ndarray axis. Tuple
    # comparison avoids per-field reflection; no distance or tolerance changes.
    if (
        certificate.robot != expected.robot
        or certificate.label != expected.label
        or certificate.obstacle_pose != expected.obstacle_pose
        or certificate.obstacle_dimensions != expected.obstacle_dimensions
        or certificate.obstacle_radius_m != expected.obstacle_radius_m
        or certificate.center_distance_m != expected.center_distance_m
    ):
        return False
    if not np.array_equal(certificate.axis, expected.axis):
        return False
    if (
        certificate.gap_lower_m != expected.gap_lower_m
        or certificate.minimum_cycle_lower_bound_m != expected.minimum_cycle_lower_bound_m
        or certificate.minimum_psi_lower_bound_mps != expected.minimum_psi_lower_bound_mps
        or certificate.roundoff_guard_m != expected.roundoff_guard_m
    ):
        return False
    return certificate.budget == expected.budget


def certify_inactive_static(controller, snapshot, states, modes, actual_controls):
    """Bind independent far bounds to the original actual-command domain.

    Returns one boolean per robot. Complete coverage, observation/model/mode
    binding and recomputed bounds are required; no QP or plant is called.
    Distance and psi bounds retain m and m/s units, respectively.
    """
    count = len(controller.drives)
    accepted = np.zeros(count, dtype=bool)
    try:
        if not static_coverage_complete(controller, snapshot, count):
            return accepted
        if getattr(controller, "static_distance_parameters", None) is None:
            return np.ones(count, dtype=bool)
        if not controller.obstacles and snapshot.static_distance_selection is None:
            # There is no omitted static entity. The original complete-domain
            # checker still validates every wall and actual input separately.
            return np.ones(count, dtype=bool)
        selection = snapshot.static_distance_selection
        context = getattr(snapshot, "pair_observation_context", None)
        if context is not None:
            from .pair_braking_continuation import observation_values

            if (
                (context.state_values, context.mode_values) != observation_values(states, modes)
                or context.configuration_version != controller.configuration_version
                or (
                    selection.observation_epoch is not None
                    and context.observation_epoch != selection.observation_epoch
                )
            ):
                return accepted
        elif selection.observation_epoch is not None:
            return accepted
        controls = np.asarray(actual_controls, dtype=float)
        if (
            controls.shape != (count, 2)
            or not np.isfinite(controls).all()
            or len(snapshot.boxes) != count
        ):
            return accepted
        fresh = _static_distance_values(
            controller,
            states,
            modes,
            observation_epoch=selection.observation_epoch,
        )
        if fresh.budgets != selection.budgets or not np.array_equal(
            fresh.active_mask, selection.active_mask
        ):
            return accepted
        if len(selection.net_boxes) != count or any(
            not np.array_equal(first.lower, second.lower)
            or not np.array_equal(first.upper, second.upper)
            for first, second in zip(fresh.net_boxes, selection.net_boxes, strict=True)
        ):
            return accepted
        for name in (
            "center_distances_m",
            "effective_ranges_m",
            "position_transport_bounds_m",
            "held_center_motion_bounds_m",
            "speed_bounds_mps",
            "omega_bounds_radps",
            "corner_speed_bounds_mps",
            "braking_gap_bounds_m",
        ):
            if not np.array_equal(getattr(fresh, name), getattr(selection, name)):
                return accepted
        for robot in range(count):
            budget, box = fresh.budgets[robot], snapshot.boxes[robot]
            if not np.array_equal(box.lower, budget.raw_lower) or not np.array_equal(
                box.upper, budget.raw_upper
            ):
                continue
            if not box.contains(controls[robot], tolerance=_NET_CONTAINMENT_TOLERANCE):
                continue
            net = controller.drives[robot].net_acceleration(states[robot], controls[robot])
            if not fresh.net_boxes[robot].contains(net, tolerance=_NET_CONTAINMENT_TOLERANCE):
                continue
            valid = True
            for key, expected in fresh.inactive_certificates.items():
                if key[0] != robot:
                    continue
                stored = snapshot.inactive_static_certificates.get(key)
                selected = selection.inactive_certificates.get(key)
                if (
                    not _certificate_matches_values(stored, expected)
                    or not _certificate_matches_values(selected, expected)
                    or stored.minimum_cycle_lower_bound_m <= 0
                    or stored.minimum_psi_lower_bound_mps <= 0
                ):
                    valid = False
                    break
            accepted[robot] = valid
    except (ArithmeticError, AttributeError, TypeError, ValueError):
        return np.zeros(count, dtype=bool)
    return accepted
