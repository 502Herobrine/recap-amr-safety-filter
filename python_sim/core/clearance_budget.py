"""Separate the physical audit line, numerical reserve, and body inflation.

An explicit ``common["clearance_budget"]`` describes distances in metres. The
sampling reserve may return the numerical part of a controller clearance, but
never its pose-error inflation. Configurations without that field retain their
historical controller and audit clearances.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from numbers import Real


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite nonnegative number") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return result


@dataclass(frozen=True)
class ClearanceBudget:
    """Explicit clearance components for one inflated rectangular body."""

    delta_req_m: float = 0.020
    delta_num_wall_m: float = 0.0005
    delta_num_pair_m: float = 0.0005
    rho_m: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            object.__setattr__(self, name, _nonnegative(value, f"clearance_budget.{name}"))
        if not math.isfinite(self.wall_clearance_m + self.pair_clearance_m):
            raise ValueError("Derived controller clearances must be finite")

    @property
    def wall_clearance_m(self):
        return self.delta_req_m + self.delta_num_wall_m + self.rho_m

    @property
    def pair_clearance_m(self):
        return self.delta_req_m + self.delta_num_pair_m + 2 * self.rho_m


@dataclass(frozen=True)
class ResolvedClearanceBudget:
    """Controller distances and independently retained sampling allowances.

    ``required_pair_m`` and ``required_wall_m`` may differ in a historical
    configuration whose audit line defaults to each controller distance.
    ``explicit`` identifies the new, separately specified budget.
    """

    wall_clearance_m: float
    pair_clearance_m: float
    required_wall_m: float
    required_pair_m: float
    wall_sampling_reserve_m: float
    pair_sampling_reserve_m: float
    rho_m: float
    explicit: bool

    @property
    def required_clearance_m(self):
        """A shared audit line, or ``None`` when the legacy lines differ."""
        return self.required_wall_m if self.required_wall_m == self.required_pair_m else None

    def parallel_required_width_m(self, vehicle_width_m):
        return parallel_required_width(
            vehicle_width_m, self.wall_clearance_m, self.pair_clearance_m
        )


def _parse_budget(value):
    if not isinstance(value, Mapping):
        raise ValueError("clearance_budget must be a parameter object")
    unknown = set(value) - set(ClearanceBudget.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown clearance_budget fields: {sorted(unknown, key=str)}")
    return ClearanceBudget(**value)


def _resolve(common, *, override):
    if not isinstance(common, Mapping):
        raise ValueError("common must be a parameter object")
    geometry = common.get("geometry", {})
    if not isinstance(geometry, Mapping):
        raise ValueError("geometry must be a parameter object")
    wall = _nonnegative(geometry.get("wall_clearance", 0.02), "geometry.wall_clearance")
    pair = _nonnegative(geometry.get("pair_clearance", 0.02), "geometry.pair_clearance")
    required = common.get("required_clearance_m")
    if required is not None:
        required = _nonnegative(required, "required_clearance_m")
    if "clearance_budget" not in common:
        if required is not None and required > min(wall, pair):
            raise ValueError("required_clearance_m exceeds the controller clearance")
        required_wall, required_pair = (wall, pair) if required is None else (required, required)
        return ResolvedClearanceBudget(
            wall,
            pair,
            required_wall,
            required_pair,
            max(0.0, wall - required_wall),
            max(0.0, pair - required_pair),
            0.0,
            False,
        )
    budget = _parse_budget(common["clearance_budget"])
    if not override:
        for name, expected in (
            ("wall_clearance", budget.wall_clearance_m),
            ("pair_clearance", budget.pair_clearance_m),
        ):
            if name in geometry and not math.isclose(
                float(geometry[name]), expected, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(
                    f"geometry.{name} conflicts with clearance_budget; "
                    "use apply_clearance_budget to explicitly align the configuration"
                )
        if required is not None and not math.isclose(
            required, budget.delta_req_m, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("required_clearance_m conflicts with clearance_budget.delta_req_m")
    return ResolvedClearanceBudget(
        budget.wall_clearance_m,
        budget.pair_clearance_m,
        budget.delta_req_m,
        budget.delta_req_m,
        budget.delta_num_wall_m,
        budget.delta_num_pair_m,
        budget.rho_m,
        True,
    )


def resolve_clearance_budget(common: Mapping) -> ResolvedClearanceBudget:
    """Validate and resolve a budget without changing the supplied configuration.

    Explicit controller and audit distances must agree with the budget to
    numerical roundoff. Missing distance keys are resolved from the budget.
    Use :func:`apply_clearance_budget` when deliberately replacing old distances.
    """
    return _resolve(common, override=False)


def apply_clearance_budget(common: Mapping) -> dict:
    """Return a deep copy with explicit budget-derived distances written into it.

    This is the deliberate override operation: old, finite controller/audit
    distances are replaced. Without an explicit budget, the deep copy retains
    every historical key and value, including an absent shared audit line.
    """
    resolved = _resolve(common, override=True)
    result = deepcopy(dict(common))
    if resolved.explicit:
        result["clearance_budget"] = asdict(_parse_budget(common["clearance_budget"]))
        result["geometry"] = {
            **result.get("geometry", {}),
            "wall_clearance": resolved.wall_clearance_m,
            "pair_clearance": resolved.pair_clearance_m,
        }
        result["required_clearance_m"] = resolved.required_clearance_m
    return result


def body_pose_error_bound(e_p_m: float, e_theta_rad: float, radius_m: float) -> float:
    """Body-point error from a Euclidean position bound and wrapped yaw bound.

    A rotation by ``theta`` moves a point of radius at most ``R`` by at most
    ``2*R*sin(theta/2)``. A bound above pi uses the maximal diameter displacement.
    This geometric conversion does not include observation age or execution
    motion; those sources need their own declared position/heading bounds.
    """
    position = _nonnegative(e_p_m, "e_p_m")
    angle = _nonnegative(e_theta_rad, "e_theta_rad")
    radius = _nonnegative(radius_m, "radius_m")
    result = position + 2 * radius * math.sin(min(angle, math.pi) / 2)
    if not math.isfinite(result):
        raise ValueError("Derived body pose error must be finite")
    return result


def body_initial_error_hold_bound(
    *,
    e_p_m: float,
    e_theta_rad: float,
    e_v_mps: float,
    e_omega_radps: float,
    radius_m: float,
    nominal_speed_bound_mps: float,
    hold_time_s: float,
) -> float:
    """Bound body-point error from an uncertain initial state over one hold.

    The two compensated trajectories must use the same held net command.
    ``nominal_speed_bound_mps`` bounds the absolute nominal speed throughout
    the hold. Initial error bounds are Euclidean position, wrapped heading,
    signed-speed difference and yaw-rate difference, all in the named units.
    Zero hold time returns the instantaneous :func:`body_pose_error_bound`.

    Writing that initial pose bound as rho0, the returned bound is
    rho0 + e_v*T + V*e_theta*T + R*e_omega*T + V*e_omega*T*T/2.
    Initial yaw and yaw-rate errors rotate subsequent nominal translation,
    while yaw-rate error also rotates the body point. Nominal ZOH motion is
    not an error term. Additive acceleration residuals belong to the cycle
    certificate's E/Q budget; they are not included again here. Observation
    age, command delay and gain/tracking mismatch need separate contracts.
    """
    position = _nonnegative(e_p_m, "e_p_m")
    heading = _nonnegative(e_theta_rad, "e_theta_rad")
    velocity = _nonnegative(e_v_mps, "e_v_mps")
    yaw_rate = _nonnegative(e_omega_radps, "e_omega_radps")
    radius = _nonnegative(radius_m, "radius_m")
    speed = _nonnegative(nominal_speed_bound_mps, "nominal_speed_bound_mps")
    duration = _nonnegative(hold_time_s, "hold_time_s")
    initial = body_pose_error_bound(position, heading, radius)
    if duration == 0:
        return initial
    result = (
        initial
        + velocity * duration
        + speed * heading * duration
        + radius * yaw_rate * duration
        + 0.5 * speed * yaw_rate * duration * duration
    )
    if not math.isfinite(result):
        raise ValueError("Derived initial-state hold error must be finite")
    return result


def parallel_required_width(
    vehicle_width_m: float, wall_clearance_m: float, pair_clearance_m: float
) -> float:
    """Necessary width for two parallel equal-width vehicles, without turn budget.

    There are two wall gaps and one pair gap. An explicit per-body inflation
    therefore consumes ``4*rho`` of corridor width.
    """
    width = _nonnegative(vehicle_width_m, "vehicle_width_m")
    if width == 0:
        raise ValueError("vehicle_width_m must be positive")
    wall = _nonnegative(wall_clearance_m, "wall_clearance_m")
    pair = _nonnegative(pair_clearance_m, "pair_clearance_m")
    result = 2 * width + 2 * wall + pair
    if not math.isfinite(result):
        raise ValueError("Derived parallel width must be finite")
    return result


def body_pose_endpoint_error(state, shape, drive, net_box, dt, pose_error_bounds):
    """Extra h/d debit for initial pose error and the next fresh pose draw.

    Velocity observations are exact. The existing period/B already covers
    held acceleration residuals; only their growth of the physical velocity
    in the fresh heading-error term is included here. rho remains in the
    geometric clearance and is never credited against this endpoint debit.
    """
    ep, theta = pose_error_bounds
    chord = 2 * math.sin(min(theta, math.pi) / 2)
    v, w = (max(abs(state.nu[k]), abs(state.nu[k] + net_box.lower[k] * dt),
                abs(state.nu[k] + net_box.upper[k] * dt)) for k in range(2))
    radius = shape.radius
    da, db = drive.parameters.residual_bounds
    return (2 * ep + 2 * radius * chord + v * theta * dt,
            (2 * (v + radius * w) + (da + radius * db) * dt) * chord)


def delayed_pose_error_bounds(observation, stopping, disturbance_bounds):
    """Historical pose with current exact twist; include motion during sensor age.

    The stopping box bounds sampled speed/rate. Between samples, acceleration
    residuals add at most d*dt. Integrating those absolute bounds over the pose
    age gives a position norm and wrapped yaw error at the current control tick.
    Transport/command delay and delayed twist require a different contract.
    """
    age = _nonnegative(observation.get("pose_delay_s", 0.0), "pose_delay_s")
    position = _nonnegative(observation["position_error_m"], "position_error_m")
    heading = _nonnegative(observation["yaw_error_rad"], "yaw_error_rad")
    speed = max(stopping["v_max"], abs(stopping["v_min"]))
    rate = max(stopping["omega_max"], stopping["omega_max_reverse"])
    return (position + (speed + disturbance_bounds[0] * stopping["dt"]) * age,
            heading + (rate + disturbance_bounds[1] * stopping["dt"]) * age)
