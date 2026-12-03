"""Shared scalar arithmetic for the held plant and its complete stopping prediction."""

import math

import numpy as np
from numba import njit


@njit(cache=False, nogil=True)
def damping(velocities, bounds, slopes):
    result = np.empty_like(velocities)
    for k in range(len(velocities)):
        for j in range(2):
            denominator = bounds[j] if bounds[j] > 0 else 1.0
            result[k, j] = -bounds[j] * math.tanh(slopes[j] * velocities[k, j] / denominator)
    return result


@njit(cache=False, nogil=True)
def held_rows(state, acceleration, times, nodes, weights):
    result = np.empty((len(times), 5))
    if state[3] == 0.0 and state[4] == 0.0 and acceleration[0] == 0.0 and acceleration[1] == 0.0:
        # This is an exact rest state, not a tolerance or a physical dead zone.
        for k in range(len(times)):
            result[k, 0], result[k, 1] = state[0] + 0.0, state[1] + 0.0
            result[k, 2] = state[2] + state[4] * times[k] + 0.5 * acceleration[1] * times[k] ** 2
            result[k, 3], result[k, 4] = 0.0, 0.0
        return result
    for k in range(len(times)):
        t = times[k]
        x = y = 0.0
        for j in range(len(nodes)):
            tau = 0.5 * t * (nodes[j] + 1)
            theta = state[2] + state[4] * tau + 0.5 * acceleration[1] * tau**2
            v = state[3] + acceleration[0] * tau
            x += (v * math.cos(theta)) * weights[j]
            y += (v * math.sin(theta)) * weights[j]
        result[k, 0], result[k, 1] = state[0] + 0.5 * t * x, state[1] + 0.5 * t * y
        result[k, 2] = state[2] + state[4] * t + 0.5 * acceleration[1] * t**2
        for j in range(2):
            delta = t * acceleration[j]
            value = state[3 + j] + delta
            if abs(value) <= 8 * np.finfo(np.float64).eps * (abs(state[3 + j]) + abs(delta)):
                value = 0.0
            result[k, 3 + j] = value
    return result


@njit(cache=False, nogil=True)
def compensated_step(
    state, control, times, nodes, weights, gains, bounds, slopes, limits, lower, upper
):
    for j in range(2):
        if control[j] < lower[j] - 1e-10 or control[j] > upper[j] + 1e-10:
            raise ValueError("Initial raw input violates actuator limits")
    drift = damping(state[3:].reshape((1, 2)), bounds, slopes)[0]
    acceleration = gains * control + drift
    for j in range(2):
        if abs(acceleration[j]) > limits[j] + 1e-10:
            raise ValueError("Held net command cannot guarantee unsaturated compensation")
    trajectory = held_rows(state, acceleration, times, nodes, weights)
    inputs = np.empty((len(times), 2))
    for k in range(len(times)):
        for j in range(2):
            if not math.isfinite(trajectory[k, 3 + j]):
                raise ValueError("velocities must be a finite array with final dimension two")
            denominator = bounds[j] if bounds[j] > 0 else 1.0
            drift_j = -bounds[j] * math.tanh(slopes[j] * trajectory[k, 3 + j] / denominator)
            inputs[k, j] = (acceleration[j] - drift_j) / gains[j]
            if inputs[k, j] < lower[j] - 1e-10 or inputs[k, j] > upper[j] + 1e-10:
                raise ValueError("Compensated actuator input exceeds its physical box")
    return acceleration, trajectory, inputs


@njit(cache=False, nogil=True)
def stop_rollout(
    initial,
    maximum,
    times,
    nodes,
    weights,
    gains,
    bounds,
    slopes,
    limits,
    actuator_low,
    actuator_high,
    stop_rates,
    gamma,
    fraction,
    velocity_limits,
):
    count, dt = len(initial), times[-1]
    history = np.empty((maximum + 1, count, 5))
    controls = np.empty((maximum + 1, count, 2))
    net_commands = np.empty_like(controls)
    lower, upper = np.empty_like(controls), np.empty_like(controls)
    dense = np.empty((maximum + 1, count, len(times), 5))
    states = initial.copy()
    for k in range(maximum + 1):
        history[k] = states
        stopped = True
        for i in range(count):
            state = states[i].copy()
            acceleration = np.empty(2)
            for j in range(2):
                speed = state[3 + j]
                if speed != 0.0:
                    stopped = False
                clipped = speed
                if k == 0:
                    reverse = state[3] < 0
                    if j == 0:
                        clipped = min(
                            max(speed, velocity_limits[0] if reverse else 0),
                            0 if reverse else velocity_limits[1],
                        )
                    else:
                        wl = velocity_limits[3] if reverse else velocity_limits[2]
                        clipped = min(max(speed, -wl), wl)
                root, absolute = math.sqrt(abs(clipped)), abs(clipped)
                lo = min(stop_rates[j], 0.5 * gamma[j] * root, absolute / dt)
                hi = min(limits[i, j], gamma[j] * root, absolute / dt)
                net_lo, net_hi = (-hi, -lo) if clipped >= 0 else (lo, hi)
                magnitude = hi if fraction[j] == 1 else lo + fraction[j] * (hi - lo)
                net = -magnitude if clipped >= 0 else magnitude
                denominator = bounds[i, j] if bounds[i, j] > 0 else 1.0
                drift = -bounds[i, j] * math.tanh(slopes[i, j] * speed / denominator)
                lower[k, i, j], upper[k, i, j] = (
                    (net_lo - drift) / gains[i, j],
                    (net_hi - drift) / gains[i, j],
                )
                control = (net - drift) / gains[i, j]
                controls[k, i, j] = control
                acceleration[j] = gains[i, j] * control + drift
                if (
                    abs(acceleration[j]) > limits[i, j] + 1e-10
                    or control < actuator_low[i, j] - 1e-10
                    or control > actuator_high[i, j] + 1e-10
                ):
                    return False, history[:0], controls[:0], lower[:0], upper[:0], dense[:0], net_commands[:0]
            net_commands[k, i] = acceleration
            trajectory = held_rows(state, acceleration, times, nodes, weights)
            dense[k, i] = trajectory
            for t in range(len(times)):
                for j in range(2):
                    denominator = bounds[i, j] if bounds[i, j] > 0 else 1.0
                    drift = -bounds[i, j] * math.tanh(
                        slopes[i, j] * trajectory[t, 3 + j] / denominator
                    )
                    control = (acceleration[j] - drift) / gains[i, j]
                    if (
                        control < actuator_low[i, j] - 1e-10
                        or control > actuator_high[i, j] + 1e-10
                    ):
                        return False, history[:0], controls[:0], lower[:0], upper[:0], dense[:0], net_commands[:0]
            states[i] = trajectory[-1]
        if stopped:
            return (
                True,
                history[: k + 1].copy(),
                controls[: k + 1].copy(),
                lower[: k + 1].copy(),
                upper[: k + 1].copy(),
                dense[: k + 1].copy(),
                net_commands[: k + 1].copy(),
            )
    return False, history[:0], controls[:0], lower[:0], upper[:0], dense[:0], net_commands[:0]


@njit(cache=False, nogil=True)
def plan_held_state(state, acceleration, tau, nodes, weights):
    """DMPC's original quadrature order, without the plant's zero-capture rounding."""
    x = y = 0.0
    for k in range(len(nodes)):
        t = 0.5 * tau * (nodes[k] + 1)
        heading = state[2] + state[4] * t + 0.5 * acceleration[1] * t**2
        speed = state[3] + acceleration[0] * t
        x += weights[k] * speed * math.cos(heading)
        y += weights[k] * speed * math.sin(heading)
    return np.array(
        [
            state[0] + 0.5 * tau * x,
            state[1] + 0.5 * tau * y,
            state[2] + state[4] * tau + 0.5 * acceleration[1] * tau**2,
            state[3] + acceleration[0] * tau,
            state[4] + acceleration[1] * tau,
        ]
    )


@njit(cache=False, nogil=True)
def plan_timeline(states, inputs, step, nodes, weights):
    result = np.empty((2 * len(inputs), 3))
    for k in range(len(inputs)):
        result[2 * k] = plan_held_state(states[k], inputs[k], step / 2, nodes, weights)[:3]
        result[2 * k + 1] = states[k + 1, :3]
    return result
