"""Mode-dependent nominal references for the minimal two-robot experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python_sim.core.decoupled_responsibility import circulation_direction
from python_sim.core.sqrt_stopping_automaton import StoppingParameters, stopping_distance_sampled
from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle

from .paths import ReversePocketPath

TERMINAL_DISTANCE = 0.06  # final heading alignment at rest within this distance
APPROACH_GAIN = 1.5  # speed cap 1.5 * distance on the approach to a target


def straight_lane_targets(goals):
    """Distinct horizontal lanes for a two-robot straight head-on task."""
    if len(goals) != 2:
        return None
    headings = np.asarray(goals)[:, 2]
    if (
        np.any(np.abs(np.sin(headings)) > 1e-10)
        or np.cos(headings[0]) * np.cos(headings[1]) >= 0
        or abs(goals[0][1] - goals[1][1]) <= 1e-10
    ):
        return None
    return np.asarray(goals)[:, 1]


def lane_tracking_direction(state, goal, lane_target, gain):
    """Track the declared straight lane without a peer circulation component."""
    return np.array([math.cos(goal[2]), gain * (lane_target - state.y)])


def straight_lane_guidance(states, goals, parameters):
    """Use the existing fleet guidance interface for a straight lane task."""
    lanes = straight_lane_targets(goals) if parameters.circulation_gain != 0 else None
    if lanes is None:
        return None
    return (
        [lane_tracking_direction(s, g, y, parameters.lane_tracking_gain)
         for s, g, y in zip(states, goals, lanes, strict=True)],
        [False] * len(states),
    )


@dataclass(frozen=True)
class NominalParameters:
    speed_gain: float = 3.0
    heading_gain: float = 2.5
    omega_gain: float = 10.0
    circulation_gain: float = 1.6
    circulation_beta: float = 0.35
    lane_tracking_gain: float = 3.0
    goal_position_tolerance: float = 0.08
    goal_heading_tolerance: float = math.radians(5)

    def __post_init__(self):
        if (
            not all(math.isfinite(v) for v in vars(self).values())
            or self.circulation_gain < 0
            or self.circulation_beta < 0
            or any(
                v <= 0
                for key, v in vars(self).items()
                if key not in ("circulation_gain", "circulation_beta")
            )
        ):
            raise ValueError("Gains/tolerances must be positive; circulation gain/beta may be zero")


def nominal_reference(
    state: State,
    goal,
    cruise_speed: float,
    parameters: NominalParameters,
    stopping: StoppingParameters,
    *,
    neighbors=None,
    circulate: bool = False,
    path: ReversePocketPath | None = None,
    reverse: bool = False,
    waiting: bool = False,
    lane_target: float | None = None,
    align_initial_heading: bool = False,
    route_direction=None,
    route_tangent_circulation: bool = False,
) -> np.ndarray:
    """Track the target, optionally restricting circulation to the route's transverse line.

    With a nonzero route ray ``t`` the optional projection keeps
    ``t @ direction == t @ t``. The original route ray stays fixed while all
    peer contributions are accumulated. A zero ray retains the original
    circulation because it specifies no preferred longitudinal direction.
    """
    if type(route_tangent_circulation) is not bool:
        raise ValueError("route_tangent_circulation must be a bool")
    if path is not None:
        progress = path.progress(state)
        pose = path.evaluate(progress)
        dx, dy = np.asarray(path.finish) - path.start
        derivative = 30 * progress**2 * (1 - progress) ** 2
        second = 60 * progress * (1 - progress) * (1 - 2 * progress)
        slope = dy * derivative / dx
        theta_x = (dy * second / dx**2) / (1 + slope * slope)
        lateral_error = (state.y - pose[1]) * math.cos(pose[2])
        direction = -1 if reverse else 1
        heading_error = wrap_angle(pose[2] - state.theta)
        omega = (
            theta_x * state.v * math.cos(state.theta)
            + parameters.heading_gain * heading_error
            - direction * 1.5 * lateral_error
        )
        speed = direction * cruise_speed * max(0.1, math.cos(heading_error))
    else:
        delta = np.asarray(goal[:2]) - state.q[:2]
        distance = float(np.linalg.norm(delta))
        direction = delta / max(distance, 1e-12)
        if route_direction is not None:  # declared route-lane guidance replaces the goal ray
            direction = np.asarray(route_direction, dtype=float)
        if lane_target is not None:
            direction = lane_tracking_direction(
                state, goal, lane_target, parameters.lane_tracking_gain
            )
        elif circulate:
            if route_tangent_circulation and route_direction is not None:
                tangent = np.asarray(route_direction, dtype=float).copy()
                squared_norm = float(tangent @ tangent)
                for other, h in neighbors or []:
                    contribution = circulation_direction(
                        state.q[:2],
                        other.q[:2],
                        h,
                        gain=parameters.circulation_gain,
                        beta=parameters.circulation_beta,
                    )
                    if squared_norm > 0:
                        contribution = (
                            contribution - tangent * float(tangent @ contribution) / squared_norm
                        )
                    direction = direction + contribution
            else:
                for other, h in neighbors or []:
                    direction = direction + circulation_direction(
                        state.q[:2],
                        other.q[:2],
                        h,
                        gain=parameters.circulation_gain,
                        beta=parameters.circulation_beta,
                    )
        terminal = distance <= parameters.goal_position_tolerance
        heading = (
            float(goal[2])
            if terminal or align_initial_heading
            else math.atan2(direction[1], direction[0])
        )
        heading_error = wrap_angle(heading - state.theta)
        omega = parameters.heading_gain * heading_error
        speed = (
            0.0
            if terminal or align_initial_heading
            else min(cruise_speed, APPROACH_GAIN * distance) * max(0, math.cos(heading_error))
        )
    if waiting:
        speed, omega = 0.0, 0.0
    w_limit = stopping.omega_max_reverse if reverse else stopping.omega_max
    return np.array([speed, np.clip(omega, -w_limit, w_limit)])


def corridor_lane_reference(
    state: State, other: State, goal, side: float, offset: float = 0.38
) -> float:
    """Map a latched circulation side into a smooth corridor-specific reference.

    This is an explicit stage-one nominal planning choice, not an extra hard
    CBF or a proof that unconstrained circulation eliminates all equilibria.
    The lane is kept through full-body longitudinal overlap, then released.
    """
    ahead = math.cos(goal[2]) * (other.x - state.x)

    def blend(value):
        value = float(np.clip(value, 0, 1))
        return 10 * value**3 - 15 * value**4 + 6 * value**5

    approach = blend((5 - ahead) / 3)
    departure = 1 - blend((-ahead - 1.2) / 2)
    return float(goal[1] + side * offset * approach * departure)


def smoothstep(value: float) -> float:
    """Quintic 0-to-1 blend with zero slope and curvature at both ends."""
    value = float(np.clip(value, 0, 1))
    return 10 * value**3 - 15 * value**4 + 6 * value**5


def route_lane_direction(
    position,
    start,
    end,
    offset: float,
    lookahead: float,
    ramp: float,
    *,
    ramp_in: bool,
    ramp_out: bool,
) -> np.ndarray:
    """Unit ray to a lookahead point on the right-hand lane of one straight segment.

    The lane runs ``offset`` to the right of the segment ``start -> end``. On the
    first route segment the offset ramps in over ``ramp`` metres from the start,
    on the final one it ramps out over the last ``ramp`` metres, so a route
    starts and ends on the aisle centreline. The lookahead point never passes
    ``end``; on a final segment it is then the goal itself, exactly the plain
    goal ray. A nominal planning choice only: no hard constraint, no proof.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    position = np.asarray(position, dtype=float)
    segment = end - start
    length = float(np.linalg.norm(segment))
    if not length > 0:
        raise ValueError("Route segments need positive length")
    along = segment / length
    left = np.array([-along[1], along[0]])
    t = min(float((position - start) @ along) + lookahead, length)
    lateral = offset
    if ramp_in:
        lateral *= smoothstep(t / ramp)
    if ramp_out:
        lateral *= smoothstep((length - t) / ramp)
    delta = start + t * along - lateral * left - position
    distance = float(np.linalg.norm(delta))
    return delta / distance if distance > 0 else along


def nominal_net_acceleration(state: State, reference, parameters: NominalParameters) -> np.ndarray:
    return np.array([parameters.speed_gain, parameters.omega_gain]) * (
        np.asarray(reference) - state.nu
    )


def goal_brake_ready(
    state: State, goal, parameters: NominalParameters, stopping: StoppingParameters
) -> bool:
    distance_budget = stopping_distance_sampled(
        state.v, stopping.a_stop, stopping.gamma_v, stopping.dt
    )
    angle_budget = stopping_distance_sampled(
        state.omega, stopping.alpha_stop, stopping.gamma_omega, stopping.dt
    )
    return (
        np.linalg.norm(state.q[:2] - np.asarray(goal[:2])) + distance_budget
        <= parameters.goal_position_tolerance
        and abs(wrap_angle(state.theta - goal[2])) + angle_budget
        <= parameters.goal_heading_tolerance
    )


def terminal_capture_reference(state, goal, reference, parameters, stopping, *, radius):
    """Cap final approach by the same sampled stopping budget as goal capture."""
    distance = float(np.linalg.norm(state.q[:2] - np.asarray(goal[:2])))
    result = np.asarray(reference, dtype=float).copy()
    if distance > radius:
        return result

    def cap(speed, remaining, rate, gamma):
        low, high = 0.0, abs(speed)
        for _ in range(40):
            middle = (low + high) / 2
            if stopping_distance_sampled(middle, rate, gamma, stopping.dt) <= remaining:
                low = middle
            else:
                high = middle
        return math.copysign(low, speed)

    result[0] = cap(
        result[0],
        max(0.0, distance - parameters.goal_position_tolerance / 2),
        stopping.a_stop,
        stopping.gamma_v,
    )
    if distance <= parameters.goal_position_tolerance:
        error = abs(wrap_angle(state.theta - goal[2]))
        result[1] = cap(
            result[1],
            max(0.0, error - parameters.goal_heading_tolerance / 2),
            stopping.alpha_stop,
            stopping.gamma_omega,
        )
    return result


def goal_satisfied(
    state: State, goal, parameters: NominalParameters, *, stop_tolerance: float = 0.0
) -> bool:
    """Goal pose reached at rest; ``stop_tolerance`` > 0 only for Ablation-5."""
    return (
        np.linalg.norm(state.q[:2] - np.asarray(goal[:2])) <= parameters.goal_position_tolerance
        and abs(wrap_angle(state.theta - goal[2])) <= parameters.goal_heading_tolerance
        and abs(state.v) <= stop_tolerance
        and abs(state.omega) <= stop_tolerance
    )


def route_targets(states, goals, routes, indices, starts, switch):
    """Advance past every crossed waypoint; return target poses and new indices.

    A waypoint counts as passed once the body centre reaches the line through it
    normal to the incoming segment, minus ``switch``. Intermediate targets point
    at the next waypoint; after the last waypoint the target is the goal pose.
    """
    targets, updated = [], []
    for state, goal, route, index, start in zip(
        states, goals, routes, indices, starts, strict=True
    ):
        position = state.q[:2]
        while index < len(route):
            waypoint = np.asarray(route[index], dtype=float)
            previous = np.asarray(route[index - 1] if index else start, dtype=float)
            direction = waypoint - previous
            length = float(np.linalg.norm(direction))
            if length > 0 and (position - waypoint) @ direction / length < -switch:
                break
            index += 1
        if index < len(route):
            waypoint = np.asarray(route[index], dtype=float)
            following = np.asarray(route[index + 1] if index + 1 < len(route) else goal[:2])
            delta = following - waypoint
            targets.append([waypoint[0], waypoint[1], math.atan2(delta[1], delta[0])])
        else:
            targets.append(list(goal))
        updated.append(index)
    return np.asarray(targets, dtype=float), updated


def lane_directions(states, goals, routes, classes, indices, starts, lanes, gain):
    """Right-hand lane rays and circulation flags on each current route segment.

    A declared traffic rule shared by every method: the lane runs a fixed offset
    to the right of the aisle centreline, the side the position circulation
    selects in a head-on encounter. On narrow segments the ray replaces the
    circulation sum, as the latched lane reference does in Exp 1; on wide
    segments circulation is added when ``wide_circulation`` is declared.
    """
    rays, circulate = [], []
    for state, goal, route, kinds, index, start in zip(
        states, goals, routes, classes, indices, starts, strict=True
    ):
        begin = start if index == 0 else route[index - 1]
        end = goal[:2] if index == len(route) else route[index]
        if np.linalg.norm(np.asarray(end) - begin) == 0:
            rays.append(np.zeros(2))
            circulate.append(False)
            continue
        narrow = kinds[index] == "narrow"
        circulate.append(lanes["wide_circulation"] and not narrow)
        rays.append(
            route_lane_direction(
                state.q[:2],
                begin,
                end,
                lanes["narrow_offset"] if narrow else lanes["wide_offset"],
                1.0 / gain,
                lanes["ramp_m"],
                ramp_in=index == 0,
                ramp_out=index == len(route),
            )
        )
    return rays, circulate
