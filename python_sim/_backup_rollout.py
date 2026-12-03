"""Batch the independent stopping prediction without changing the held plant.

Velocities and headings retain the original sample-by-sample recurrence. Only
the independent quadratures and dense actuator checks are evaluated together.
This module does not decide admission or omit any constraint/check sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python_sim import acceleration as acceleration_backend
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.dynamics.diff_drive_2nd_order import (
    _GAUSS_NODES,
    _GAUSS_WEIGHTS,
    DifferentialDrive,
)


@dataclass(frozen=True)
class StoppingRollout:
    states: np.ndarray
    modes: np.ndarray
    controls: np.ndarray
    box_lower: np.ndarray
    box_upper: np.ndarray
    dense: np.ndarray
    times: np.ndarray
    net_accelerations: np.ndarray


def stopping_rollout(controller, initial_states, max_time, substeps, braking_fraction=(1.0, 1.0)):
    """Return the complete nominal rollout, or None for the scalar fallback.

    Custom drive implementations and invalid/truncated domains retain their
    existing stepwise validation and rejection diagnostics in the caller.
    """
    drives, p = controller.drives, controller.stopping
    if any(type(d) is not DifferentialDrive or d._custom_damping is not None for d in drives):
        return None
    initial = np.array([s.as_array() for s in initial_states])
    count = len(initial)
    for state, drive in zip(initial_states, drives, strict=True):
        mode = MotionMode.YIELD_REV_STOP if state.v < 0 else MotionMode.YIELD_BRAKE
        try:
            net_input_box(state, mode, drive, p)
        except ValueError:
            return None
    limits = np.array([d.parameters.net_limits for d in drives])
    gains = np.array([d.parameters.gains for d in drives])
    bounds = np.array([d.parameters.damping_bounds for d in drives])
    slopes = np.array([d.parameters.damping_slopes for d in drives])
    denominators = np.array([d.parameters.damping_denominators for d in drives])
    stop_rates, gamma = np.array([p.a_stop, p.alpha_stop]), np.array([p.gamma_v, p.gamma_omega])
    fraction = np.asarray(braking_fraction)
    maximum_braking = bool(np.all(fraction == 1))
    maximum = math.floor(max_time / p.dt + 1e-12)
    if acceleration_backend.ENABLED:
        from python_sim.dynamics._jit_drive import stop_rollout

        times = np.linspace(0, p.dt, substeps + 1)
        valid, states, commands, lower, upper, dense, net_commands = stop_rollout(
            initial,
            maximum,
            times,
            _GAUSS_NODES,
            _GAUSS_WEIGHTS,
            gains,
            bounds,
            slopes,
            limits,
            np.array([d.parameters.actuator_box.lower for d in drives]),
            np.array([d.parameters.actuator_box.upper for d in drives]),
            stop_rates,
            gamma,
            fraction,
            np.array([p.v_min, p.v_max, p.omega_max, p.omega_max_reverse]),
        )
        if not valid:
            return None
        modes = np.where(
            np.all(states[:, :, 3:] == 0, axis=-1),
            MotionMode.YIELD_HOLD.value,
            np.where(
                states[:, :, 3] < 0, MotionMode.YIELD_REV_STOP.value, MotionMode.YIELD_BRAKE.value
            ),
        )
        return StoppingRollout(states, modes, commands, lower, upper, dense, times, net_commands)
    velocity = np.empty((maximum + 2, count, 2))
    controls = np.empty((maximum + 1, count, 2))
    acceleration, damping_history = (np.empty_like(controls) for _ in range(2))
    velocity[0] = initial[:, 3:]
    capture_roundoff = 8 * np.finfo(float).eps
    for k in range(maximum + 1):
        nu = velocity[k]
        # Only the initial legal-domain tolerance can require clipping.
        # Stopping intervals cannot increase speed or cross zero thereafter.
        clipped = nu
        if k == 0:
            reverse = nu[:, 0] < 0
            w_limit = np.where(reverse, p.omega_max_reverse, p.omega_max)
            clipped = np.column_stack(
                (
                    np.clip(nu[:, 0], np.where(reverse, p.v_min, 0), np.where(reverse, 0, p.v_max)),
                    np.clip(nu[:, 1], -w_limit, w_limit),
                )
            )
            initial_clipped = clipped
        speed = abs(clipped)
        high = np.minimum(np.minimum(limits, gamma * np.sqrt(speed)), speed / p.dt)
        if not maximum_braking:
            low = np.minimum(np.minimum(stop_rates, 0.5 * gamma * np.sqrt(speed)), speed / p.dt)
            high = np.where(fraction == 1, high, low + fraction * (high - low))
        damping = -bounds * np.tanh(slopes * nu / denominators)
        damping_history[k] = damping
        controls[k] = (np.where(clipped >= 0, -high, high) - damping) / gains
        acceleration[k] = gains * controls[k] + damping
        if not np.any(nu):
            break
        if k == maximum:
            return None
        delta = p.dt * acceleration[k]
        velocity[k + 1] = nu + delta
        scale = abs(nu) + abs(delta)
        velocity[k + 1][abs(velocity[k + 1]) <= capture_roundoff * scale] = 0
    length = k + 1  # includes a complete stationary hold interval
    velocity = velocity[:length]
    controls, acceleration, damping = (
        a[:length] for a in (controls, acceleration, damping_history)
    )
    # Interleave the two additions, starting with the initial heading. Summing
    # their combined increment would change roundoff and exact backup replay.
    increments = np.empty((2 * length - 1, count))
    increments[0] = initial[:, 2]
    increments[1::2] = velocity[:-1, :, 1] * p.dt
    increments[2::2] = 0.5 * acceleration[:-1, :, 1] * p.dt**2
    np.cumsum(increments, axis=0, out=increments)
    headings = increments[::2]
    clipped = velocity.copy()
    clipped[0] = initial_clipped
    speed, root = abs(clipped), np.sqrt(abs(clipped))
    low = np.minimum(np.minimum(stop_rates, 0.5 * gamma * root), speed / p.dt)
    high = np.minimum(np.minimum(limits, gamma * root), speed / p.dt)
    net_lower, net_upper = np.where(clipped >= 0, -high, low), np.where(clipped >= 0, -low, high)
    lower, upper = (net_lower - damping) / gains, (net_upper - damping) / gains
    times = np.linspace(0, p.dt, substeps + 1)
    tq = 0.5 * times[:, None] * (_GAUSS_NODES + 1)
    theta_q = (
        headings[:, :, None, None]
        + velocity[:, :, 1, None, None] * tq
        + 0.5 * acceleration[:, :, 1, None, None] * tq**2
    )
    vq = velocity[:, :, 0, None, None] + acceleration[:, :, 0, None, None] * tq
    # Reuse the large quadrature workspace; all nodes and dense samples remain.
    work = np.empty_like(theta_q)
    np.cos(theta_q, out=work)
    np.multiply(vq, work, out=work)
    dx = work @ _GAUSS_WEIGHTS
    dx *= 0.5 * times
    np.sin(theta_q, out=work)
    np.multiply(vq, work, out=work)
    dy = work @ _GAUSS_WEIGHTS
    dy *= 0.5 * times
    # Include the initial position in the sequential sum, so addition order
    # agrees with executing each original drive.step (including roundoff).
    x = np.concatenate((initial[None, :, 0], dx[:-1, :, -1])).cumsum(axis=0)
    y = np.concatenate((initial[None, :, 1], dy[:-1, :, -1])).cumsum(axis=0)
    history = np.stack((x, y, headings, velocity[:, :, 0], velocity[:, :, 1]), axis=-1)
    dense = np.empty((length, count, len(times), 5))
    dense[:, :, :, 0], dense[:, :, :, 1] = x[:, :, None] + dx, y[:, :, None] + dy
    dense[:, :, :, 2] = (
        headings[:, :, None]
        + velocity[:, :, 1, None] * times
        + 0.5 * acceleration[:, :, 1, None] * times**2
    )
    dense[:, :, :, 3:] = velocity[:, :, None, :] + times[:, None] * acceleration[:, :, None, :]
    scale = abs(velocity[:, :, None, :]) + abs(times[:, None] * acceleration[:, :, None, :])
    dense[:, :, :, 3:][abs(dense[:, :, :, 3:]) <= capture_roundoff * scale] = 0
    for i, drive in enumerate(drives):
        inputs = (acceleration[:, i, None] - drive.damping_batch(dense[:, i, :, 3:])) / gains[i]
        box = drive.parameters.actuator_box
        if (
            np.any(abs(acceleration[:, i]) > limits[i] + 1e-10)
            or np.any(controls[:, i] < box.lower - 1e-10)
            or np.any(controls[:, i] > box.upper + 1e-10)
            or np.any(inputs < box.lower - 1e-10)
            or np.any(inputs > box.upper + 1e-10)
        ):
            return None
    modes = np.where(
        np.all(velocity == 0, axis=-1),
        MotionMode.YIELD_HOLD.value,
        np.where(
            velocity[:, :, 0] < 0, MotionMode.YIELD_REV_STOP.value, MotionMode.YIELD_BRAKE.value
        ),
    )
    return StoppingRollout(history, modes, controls, lower, upper, dense, times, acceleration)
