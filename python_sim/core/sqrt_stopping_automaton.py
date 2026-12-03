"""Six legal velocity boxes, sampled stopping budgets and guarded pocket yielding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State, wrap_angle

from .types import InputBox, finite_vector


class MotionMode(str, Enum):
    CRUISE = "CRUISE"
    PASS = "PASS"
    YIELD_BRAKE = "YIELD_BRAKE"
    YIELD_REV_CRUISE = "YIELD_REV_CRUISE"
    YIELD_REV_STOP = "YIELD_REV_STOP"
    YIELD_HOLD = "YIELD_HOLD"


@dataclass(frozen=True)
class StoppingParameters:
    dt: float = 0.02
    v_max: float = 0.6
    v_min: float = -0.1
    omega_max: float = 0.6
    omega_max_reverse: float = 0.5
    k_v: float = 2.0
    k_omega: float = 2.0
    a_stop: float = 0.5
    alpha_stop: float = 0.5
    gamma_v: float = 2.0
    gamma_omega: float = 2.0

    def __post_init__(self):
        values = vars(self)
        if not all(math.isfinite(v) for v in values.values()) or self.v_min >= 0:
            raise ValueError("Stopping parameters must be finite with v_min < 0")
        if any(v <= 0 for key, v in values.items() if key != "v_min"):
            raise ValueError("All remaining stopping parameters must be positive")

    def validate_drive(self, drive: DifferentialDrive):
        av, aw = drive.parameters.net_limits
        if self.a_stop > av / 2 + 1e-12 or self.alpha_stop > aw / 2 + 1e-12:
            raise ValueError("Lemma 3 requires stop rates <= half the guaranteed net rates")


def saturation_covering_gains(drive: DifferentialDrive, dt: float) -> tuple[float, float]:
    """Smallest square-root gains covering saturated one-step capture on both channels.

    min(A, gamma*sqrt(s), s/dt) equals min(A, s/dt) for every s >= 0
    iff gamma >= sqrt(A/dt). This concerns the maximal endpoint, not every
    control in the stopping box or the conservative sampled stopping budget.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    return tuple(float(math.sqrt(limit / dt)) for limit in drive.parameters.net_limits)


def stopping_magnitudes(
    speed: float,
    net_limit: float,
    stop_rate: float,
    gamma: float,
    dt: float,
    *,
    linear: bool = False,
) -> tuple[float, float]:
    """Forced and maximal stopping deceleration; ``linear`` is the Ablation-5 map.

    The frozen law uses the class-K shape gamma*sqrt(s). ``linear=True`` keeps the
    same a_stop cap and s/dt capture but uses gamma*s, so for gamma*dt/2 < 1 the
    forced deceleration never reaches s/dt and the speed only decays geometrically.
    """
    if (
        not all(math.isfinite(v) for v in (speed, net_limit, stop_rate, gamma, dt))
        or speed < 0
        or min(net_limit, stop_rate, gamma, dt) <= 0
        or stop_rate > net_limit / 2 + 1e-12
    ):
        raise ValueError("Invalid stopping magnitude parameters")
    shape = speed if linear else math.sqrt(speed)
    return (
        min(stop_rate, 0.5 * gamma * shape, speed / dt),
        min(net_limit, gamma * shape, speed / dt),
    )


def _signed_stopping_interval(speed, net_limit, stop_rate, gamma, dt, linear=False):
    low, high = stopping_magnitudes(abs(speed), net_limit, stop_rate, gamma, dt, linear=linear)
    return (-high, -low) if speed >= 0 else (low, high)


def linear_stopping_gains(value) -> tuple[float, float] | None:
    """Validate the Ablation-5 gains (k_v, k_omega); None keeps the frozen law."""
    if value is None:
        return None
    gains = finite_vector(value, 2, "linear_stopping")
    if np.any(gains <= 0):
        raise ValueError("Linear stopping gains must be positive")
    return float(gains[0]), float(gains[1])


def net_input_box(
    state: State,
    mode: MotionMode,
    drive: DifferentialDrive,
    parameters: StoppingParameters = StoppingParameters(),
    *,
    linear_stopping: tuple[float, float] | None = None,
) -> InputBox:
    """Return the exact two-channel legal box in *net acceleration* coordinates.

    Nonemptiness is conditional on the documented legal velocity domain; an
    invalid mode/velocity combination raises ValueError instead of inventing
    a replacement box and claiming a safety guarantee.

    ``linear_stopping=(k_v, k_omega)`` is Ablation-5: YIELD_BRAKE, YIELD_REV_STOP
    and YIELD_HOLD use the linear stopping map of :func:`stopping_magnitudes`.
    HOLD then keeps decaying the residual speed instead of requiring exact zero.
    """
    mode = MotionMode(mode)
    gains = linear_stopping_gains(linear_stopping)
    residual = drive.parameters.residual_bounds
    if np.any(residual) and mode not in (MotionMode.CRUISE, MotionMode.PASS):
        raise ValueError(
            "Exact stopping/HOLD requires zero residual acceleration; "
            "a nonzero-residual terminal set needs separate certification"
        )
    if not np.any(residual):
        parameters.validate_drive(drive)
    if mode == MotionMode.YIELD_HOLD and gains is None:
        if state.v != 0 or state.omega != 0:
            raise ValueError("YIELD_HOLD requires exact zero on both velocity channels")
        return InputBox([0, 0], [0, 0])
    reverse = mode in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP) or (
        mode == MotionMode.YIELD_HOLD and state.v < 0
    )
    v_low, v_high = (parameters.v_min, 0.0) if reverse else (0.0, parameters.v_max)
    w_limit = parameters.omega_max_reverse if reverse else parameters.omega_max
    if not v_low - 1e-12 <= state.v <= v_high + 1e-12 or abs(state.omega) > w_limit + 1e-12:
        raise ValueError(f"Velocity {state.nu} is outside the legal domain of {mode.value}")
    v = float(np.clip(state.v, v_low, v_high))
    w = float(np.clip(state.omega, -w_limit, w_limit))
    av, aw = drive.parameters.net_limits
    if gains is not None and mode in (
        MotionMode.YIELD_BRAKE,
        MotionMode.YIELD_REV_STOP,
        MotionMode.YIELD_HOLD,
    ):
        vi = _signed_stopping_interval(v, av, parameters.a_stop, gains[0], parameters.dt, True)
        wi = _signed_stopping_interval(w, aw, parameters.alpha_stop, gains[1], parameters.dt, True)
    elif mode in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP):
        vi = _signed_stopping_interval(v, av, parameters.a_stop, parameters.gamma_v, parameters.dt)
        wi = _signed_stopping_interval(
            w, aw, parameters.alpha_stop, parameters.gamma_omega, parameters.dt
        )
    else:
        vi = (
            -min(av, parameters.k_v * (v - v_low), (v - v_low) / parameters.dt),
            min(av, parameters.k_v * (v_high - v), (v_high - v) / parameters.dt),
        )
        wi = (
            -min(aw, parameters.k_omega * (w_limit + w), (w_limit + w) / parameters.dt),
            min(aw, parameters.k_omega * (w_limit - w), (w_limit - w) / parameters.dt),
        )
    lower, upper = np.array([vi[0], wi[0]]), np.array([vi[1], wi[1]])
    if np.any(residual):
        # True speed differs from the held-command affine prediction by at
        # most residual*t. These bounds cover the whole cycle, including rest.
        lower = np.maximum(lower, ([v_low, -w_limit] - state.nu) / parameters.dt + residual)
        upper = np.minimum(upper, ([v_high, w_limit] - state.nu) / parameters.dt - residual)
        if np.any(lower > upper):
            raise ValueError("Residual velocity budget has an empty command box")
    return InputBox(lower, upper)


def stopping_distance_continuous(speed: float, stop_rate: float, gamma: float) -> float:
    if not all(math.isfinite(v) for v in (speed, stop_rate, gamma)) or min(stop_rate, gamma) <= 0:
        raise ValueError("Invalid stopping distance parameters")
    speed = abs(speed)
    switch = (2 * stop_rate / gamma) ** 2
    if speed <= switch:
        return 4 * speed**1.5 / (3 * gamma)
    return speed**2 / (2 * stop_rate) + 8 * stop_rate**3 / (3 * gamma**4)


def stopping_distance_sampled(speed: float, stop_rate: float, gamma: float, dt: float) -> float:
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Sampling period must be positive")
    continuous = stopping_distance_continuous(speed, stop_rate, gamma)
    capture = min(stop_rate * dt, gamma**2 * dt**2 / 4)
    return continuous + 0.5 * min(abs(speed), capture) * dt


@dataclass(frozen=True)
class PocketBudget:
    position_tolerance: float = 0.05
    heading_tolerance: float = math.radians(5)
    position_trigger: float = 0.02
    heading_trigger: float = math.radians(2.5)
    omega_trigger: float = 0.15
    dwell_time: float = 0.5

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Pocket tolerances, rates and dwell time must be positive")

    def totals(self, parameters: StoppingParameters) -> tuple[float, float]:
        return (
            self.position_trigger
            + stopping_distance_sampled(
                abs(parameters.v_min), parameters.a_stop, parameters.gamma_v, parameters.dt
            ),
            self.heading_trigger
            + stopping_distance_sampled(
                self.omega_trigger, parameters.alpha_stop, parameters.gamma_omega, parameters.dt
            ),
        )

    def validate(self, parameters: StoppingParameters):
        distance, angle = self.totals(parameters)
        if (
            distance > self.position_tolerance
            or angle > self.heading_tolerance
            or self.omega_trigger > parameters.omega_max_reverse
        ):
            raise ValueError("Pocket trigger violates the sampled position/heading stopping budget")


@dataclass(frozen=True)
class ModeTransition:
    time: float
    previous: str
    current: str
    reason: str


class YieldAutomaton:
    """A single yielding cycle with exact stop guards and an external route-clear guard.

    The caller provides certified route availability and peer clearance. A
    blocked retreat stays stopped; it is not relabelled as successful yielding.
    """

    def __init__(
        self,
        pocket_pose,
        parameters: StoppingParameters = StoppingParameters(),
        budget: PocketBudget = PocketBudget(),
        *,
        stop_tolerance: float = 0.0,
    ):
        budget.validate(parameters)
        if not math.isfinite(stop_tolerance) or stop_tolerance < 0:
            raise ValueError("Stop tolerance must be finite and nonnegative")
        # Zero is the exact finite-step stop guard; Ablation-5 needs a positive
        # numeric threshold because its speed only decays asymptotically.
        self.stop_tolerance = stop_tolerance
        self.pocket_pose = finite_vector(pocket_pose, 3, "pocket_pose")
        self.parameters, self.budget = parameters, budget
        self.mode = MotionMode.CRUISE
        self.entered_at = 0.0
        self.last_release = -math.inf
        self.last_update = -math.inf
        self.events: list[ModeTransition] = []
        self.fault: str | None = None

    def pose_errors(self, state: State) -> tuple[float, float]:
        return (
            float(np.linalg.norm(state.q[:2] - self.pocket_pose[:2])),
            abs(wrap_angle(state.theta - self.pocket_pose[2])),
        )

    def _transition(self, mode: MotionMode, time: float, reason: str):
        self.events.append(ModeTransition(time, self.mode.value, mode.value, reason))
        self.mode, self.entered_at = mode, time

    def advance(
        self,
        state: State,
        time: float,
        *,
        yield_requested: bool = False,
        pass_requested: bool = False,
        route_clear: bool = True,
        peer_cleared: bool = False,
    ) -> MotionMode:
        if not math.isfinite(time) or time < self.last_update:
            raise ValueError("Automaton time must be finite and monotonic")
        self.last_update = time
        stopped = abs(state.v) <= self.stop_tolerance and abs(state.omega) <= self.stop_tolerance
        position_error, heading_error = self.pose_errors(state)
        if self.mode == MotionMode.CRUISE:
            if yield_requested and time - self.last_release >= self.budget.dwell_time:
                self._transition(MotionMode.YIELD_BRAKE, time, "single_lane_conflict")
            elif pass_requested:
                self._transition(MotionMode.PASS, time, "priority_granted")
        elif self.mode == MotionMode.PASS:
            if peer_cleared and time - self.entered_at >= self.budget.dwell_time:
                self._transition(MotionMode.CRUISE, time, "conflict_clear_and_dwell_elapsed")
        elif self.mode == MotionMode.YIELD_BRAKE:
            if stopped and route_clear:
                self._transition(
                    MotionMode.YIELD_REV_CRUISE, time, "both_channels_zero_and_route_clear"
                )
        elif self.mode == MotionMode.YIELD_REV_CRUISE:
            if (
                position_error <= self.budget.position_trigger
                and heading_error <= self.budget.heading_trigger
                and abs(state.omega) <= self.budget.omega_trigger
            ):
                self._transition(MotionMode.YIELD_REV_STOP, time, "sampled_dual_budget_trigger")
        elif self.mode == MotionMode.YIELD_REV_STOP:
            if stopped:
                if (
                    position_error <= self.budget.position_tolerance
                    and heading_error <= self.budget.heading_tolerance
                ):
                    self._transition(MotionMode.YIELD_HOLD, time, "zero_speed_and_certified_pose")
                else:
                    self.fault = "stopped_outside_certified_pocket_pose"
        elif self.mode == MotionMode.YIELD_HOLD:
            if peer_cleared and time - self.entered_at >= self.budget.dwell_time:
                self.last_release = time
                self._transition(MotionMode.CRUISE, time, "peer_clear_and_dwell_elapsed")
        return self.mode
