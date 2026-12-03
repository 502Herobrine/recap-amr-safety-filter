"""Second-order differential drive with a held *net* acceleration command.

The raw actuator input is recomputed from the current velocity throughout a
step. See appendix 2.2.1. No post-integration velocity clipping is used to hide
an overshoot; only roundoff in an exactly commanded zero is removed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from python_sim import acceleration as acceleration_backend
from python_sim.core.types import InputBox, finite_vector


def wrap_angle(theta: float) -> float:
    return float(np.arctan2(np.sin(theta), np.cos(theta)))


@dataclass(frozen=True)
class State:
    x: float
    y: float
    theta: float
    v: float = 0.0
    omega: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x, self.y, self.theta, self.v, self.omega)):
            raise ValueError("State must be finite")

    @property
    def q(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta])

    @property
    def nu(self) -> np.ndarray:
        return np.array([self.v, self.omega])

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta, self.v, self.omega], dtype=float)


@dataclass(frozen=True)
class DriveParameters:
    b_v: float = 1.0
    b_omega: float = 1.0
    a_min: float = -1.8
    a_max: float = 1.8
    alpha_max: float = 1.3
    damping_v_bound: float = 0.3
    damping_omega_bound: float = 0.3
    damping_v_slope: float = 0.25
    damping_omega_slope: float = 0.2
    residual_v_bound: float = 0.0
    residual_omega_bound: float = 0.0
    reserve_residual_in_raw_authority: bool = True

    def __post_init__(self):
        if type(self.reserve_residual_in_raw_authority) is not bool:
            raise ValueError("Residual raw-authority reservation must be boolean")
        if not all(np.isfinite(value) for value in vars(self).values()):
            raise ValueError("Drive parameters must be finite")
        if min(self.b_v, self.b_omega, self.a_max, self.alpha_max) <= 0 or self.a_min >= 0:
            raise ValueError("Actuator gains and signed input limits are invalid")
        if (
            min(
                self.damping_v_bound,
                self.damping_omega_bound,
                self.damping_v_slope,
                self.damping_omega_slope,
                self.residual_v_bound,
                self.residual_omega_bound,
            )
            < 0
        ):
            raise ValueError("Damping bounds and slopes must be nonnegative")
        if min(self.net_limits) <= 0:
            raise ValueError("Actuation must strictly exceed the worst-case damping")

    @cached_property
    def gains(self) -> np.ndarray:
        return finite_vector([self.b_v, self.b_omega], 2, "drive gains")

    @cached_property
    def damping_bounds(self) -> np.ndarray:
        return finite_vector([self.damping_v_bound, self.damping_omega_bound], 2, "damping bounds")

    @cached_property
    def damping_slopes(self) -> np.ndarray:
        return finite_vector([self.damping_v_slope, self.damping_omega_slope], 2, "damping slopes")

    @cached_property
    def damping_denominators(self) -> np.ndarray:
        return finite_vector(np.where(self.damping_bounds > 0, self.damping_bounds, 1), 2, "bounds")

    @cached_property
    def net_limits(self) -> np.ndarray:
        return finite_vector(
            [
                min(self.b_v * self.a_max, -self.b_v * self.a_min)
                - self.damping_v_bound
                - (self.residual_v_bound if self.reserve_residual_in_raw_authority else 0.0),
                self.b_omega * self.alpha_max
                - self.damping_omega_bound
                - (self.residual_omega_bound if self.reserve_residual_in_raw_authority else 0.0),
            ],
            2,
            "net limits",
        )

    @property
    def residual_bounds(self) -> np.ndarray:
        """Additive acceleration error after the nominal damping feedforward."""
        return np.array([self.residual_v_bound, self.residual_omega_bound])

    @cached_property
    def actuator_box(self) -> InputBox:
        return InputBox([self.a_min, -self.alpha_max], [self.a_max, self.alpha_max])


@dataclass(frozen=True)
class StepResult:
    state: State
    net_acceleration: np.ndarray
    times: np.ndarray
    states: np.ndarray
    actuator_inputs: np.ndarray


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(10)


class DifferentialDrive:
    def __init__(
        self,
        parameters: DriveParameters | None = None,
        damping: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.parameters = parameters or DriveParameters()
        self._custom_damping = damping

    def damping(self, nu) -> np.ndarray:
        nu = finite_vector(nu, 2, "velocity")
        if self._custom_damping is not None:
            value = finite_vector(self._custom_damping(nu), 2, "damping")
        else:
            p = self.parameters
            if acceleration_backend.ENABLED:
                from ._jit_drive import damping

                value = damping(nu.reshape(1, 2), p.damping_bounds, p.damping_slopes)[0]
            else:
                value = -p.damping_bounds * np.tanh(p.damping_slopes * nu / p.damping_denominators)
        if (
            abs(value[0]) > self.parameters.damping_v_bound + 1e-12
            or abs(value[1]) > self.parameters.damping_omega_bound + 1e-12
        ):
            raise ValueError("Damping function exceeds its declared bound")
        return value

    def damping_batch(self, velocities) -> np.ndarray:
        """Evaluate independent velocities, retaining validation for custom models."""
        velocities = np.asarray(velocities, dtype=float)
        if velocities.ndim < 2 or velocities.shape[-1] != 2 or not np.isfinite(velocities).all():
            raise ValueError("velocities must be a finite array with final dimension two")
        if self._custom_damping is not None:
            return np.array([self.damping(v) for v in velocities.reshape(-1, 2)]).reshape(
                velocities.shape
            )
        p = self.parameters
        if acceleration_backend.ENABLED:
            from ._jit_drive import damping

            return damping(velocities.reshape(-1, 2), p.damping_bounds, p.damping_slopes).reshape(
                velocities.shape
            )
        return -p.damping_bounds * np.tanh(p.damping_slopes * velocities / p.damping_denominators)

    def net_acceleration(self, state: State, control) -> np.ndarray:
        control = finite_vector(control, 2, "control")
        return self.parameters.gains * control + self.damping(state.nu)

    def raw_control(self, nu, net_acceleration) -> np.ndarray:
        net_acceleration = finite_vector(net_acceleration, 2, "net_acceleration")
        return (net_acceleration - self.damping(nu)) / self.parameters.gains

    def actuator_box_for_net(self, state: State, net_box: InputBox) -> InputBox:
        if np.any(net_box.lower < -self.parameters.net_limits - 1e-12) or np.any(
            net_box.upper > self.parameters.net_limits + 1e-12
        ):
            raise ValueError("Net box exceeds the guaranteed compensation budget")
        drift = self.damping(state.nu)
        return InputBox(
            (net_box.lower - drift) / self.parameters.gains,
            (net_box.upper - drift) / self.parameters.gains,
        )

    def kinematics(self, state: State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return qdot, drift in qddot, and the qddot input matrix."""
        c, s = np.cos(state.theta), np.sin(state.theta)
        fv, fw = self.damping(state.nu)
        qdot = np.array([state.v * c, state.v * s, state.omega])
        drift = np.array(
            [fv * c - state.v * state.omega * s, fv * s + state.v * state.omega * c, fw]
        )
        gains = np.array(
            [
                [self.parameters.b_v * c, 0.0],
                [self.parameters.b_v * s, 0.0],
                [0.0, self.parameters.b_omega],
            ]
        )
        return qdot, drift, gains

    @staticmethod
    def held_trajectory(state: State, acceleration, times) -> np.ndarray:
        """Exact speed/heading; Gauss quadrature for the planar position integral."""
        acceleration = finite_vector(acceleration, 2, "acceleration")
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or np.any(times < 0) or not np.all(np.isfinite(times)):
            raise ValueError("times must be a finite nonnegative one-dimensional array")
        if acceleration_backend.ENABLED:
            from ._jit_drive import held_rows

            return held_rows(state.as_array(), acceleration, times, _GAUSS_NODES, _GAUSS_WEIGHTS)
        t_quad = 0.5 * times[:, None] * (_GAUSS_NODES + 1)
        theta_quad = state.theta + state.omega * t_quad + 0.5 * acceleration[1] * t_quad**2
        v_quad = state.v + acceleration[0] * t_quad
        x = state.x + 0.5 * times * ((v_quad * np.cos(theta_quad)) @ _GAUSS_WEIGHTS)
        y = state.y + 0.5 * times * ((v_quad * np.sin(theta_quad)) @ _GAUSS_WEIGHTS)
        theta = state.theta + state.omega * times + 0.5 * acceleration[1] * times**2
        nu = state.nu + times[:, None] * acceleration
        # This is relative to the operands, not a physical velocity dead zone.
        cancellation_scale = abs(state.nu) + abs(times[:, None] * acceleration)
        nu[abs(nu) <= 8 * np.finfo(float).eps * cancellation_scale] = 0.0
        return np.column_stack((x, y, theta, nu))

    def step(self, state: State, control, dt: float, substeps: int = 10) -> StepResult:
        if not np.isfinite(dt) or dt <= 0 or substeps < 1:
            raise ValueError("dt and substeps must be positive")
        control = finite_vector(control, 2, "control")
        if (
            acceleration_backend.ENABLED
            and type(self) is DifferentialDrive
            and self._custom_damping is None
        ):
            from ._jit_drive import compensated_step

            p = self.parameters
            times = np.linspace(0, dt, substeps + 1)
            acceleration, trajectory, inputs = compensated_step(
                state.as_array(),
                control,
                times,
                _GAUSS_NODES,
                _GAUSS_WEIGHTS,
                p.gains,
                p.damping_bounds,
                p.damping_slopes,
                p.net_limits,
                p.actuator_box.lower,
                p.actuator_box.upper,
            )
            return StepResult(State(*trajectory[-1]), acceleration, times, trajectory, inputs)
        if not self.parameters.actuator_box.contains(control):
            raise ValueError("Initial raw input violates actuator limits")
        acceleration = self.net_acceleration(state, control)
        if np.any(abs(acceleration) > self.parameters.net_limits + 1e-10):
            raise ValueError("Held net command cannot guarantee unsaturated compensation")
        times = np.linspace(0, dt, substeps + 1)
        trajectory = self.held_trajectory(state, acceleration, times)
        inputs = (acceleration - self.damping_batch(trajectory[:, 3:])) / self.parameters.gains
        box = self.parameters.actuator_box
        if np.any(inputs < box.lower - 1e-10) or np.any(inputs > box.upper + 1e-10):
            raise ValueError("Compensated actuator input exceeds its physical box")
        return StepResult(State(*trajectory[-1]), acceleration, times, trajectory, inputs)
