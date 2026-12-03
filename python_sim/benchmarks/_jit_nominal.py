"""The fleet's existing goal/lane tracking and position circulation in one kernel."""

import math

import numpy as np
from numba import njit

from python_sim.core._jit_fixed_geometry import fixed_frames, fixed_value
from python_sim.core._jit_math import rounded_exp


@njit(cache=False, nogil=True)
def fleet_references(
    states,
    goals,
    halves,
    drives,
    circulate,
    directions,
    held,
    gains,
    geometry,
    cruise,
    omega_limit,
    route_tangent_circulation=False,
):
    """Optionally project every peer's circulation transverse to the fixed route ray."""
    count = len(states)
    gaps = np.zeros((count, count))
    for i in range(count):
        for j in range(i + 1, count):
            if not (circulate[i] or circulate[j]):
                continue
            frames = fixed_frames(
                states[i, 2],
                states[j, 2],
                halves[i, 0],
                halves[i, 1],
                halves[j, 0],
                halves[j, 1],
                geometry[1],
            )
            value = fixed_value(
                states[j, 0] - states[i, 0],
                states[j, 1] - states[i, 1],
                frames,
                geometry[0],
                geometry[2],
                geometry[3],
            )
            gaps[i, j], gaps[j, i] = value, value
    references, controls = np.empty((count, 2)), np.empty((count, 2))
    for i in range(count):
        delta = goals[i, :2] - states[i, :2]
        distance = np.linalg.norm(delta)
        direction = delta / max(distance, 1e-12)
        if len(directions):
            direction = directions[i].copy()
        if circulate[i]:
            squared_norm = 0.0
            if route_tangent_circulation and len(directions):
                squared_norm = direction @ direction
            if squared_norm > 0.0:
                # Freeze the original ray before accumulating any peer contribution.
                tangent_x, tangent_y = direction[0], direction[1]
                for j in range(count):
                    if i == j:
                        continue
                    difference = states[i, :2] - states[j, :2]
                    separation = np.linalg.norm(difference)
                    if separation == 0.0:
                        continue
                    factor = gains[3] * rounded_exp(-gains[4] * gaps[i, j] * gaps[i, j])
                    contribution_x = factor * (-difference[1]) / separation
                    contribution_y = factor * difference[0] / separation
                    along = tangent_x * contribution_x + tangent_y * contribution_y
                    direction[0] += contribution_x - tangent_x * along / squared_norm
                    direction[1] += contribution_y - tangent_y * along / squared_norm
            else:
                # The default, absent-route and zero-ray paths retain the original loop.
                for j in range(count):
                    if i == j:
                        continue
                    difference = states[i, :2] - states[j, :2]
                    separation = np.linalg.norm(difference)
                    if separation == 0.0:
                        continue
                    factor = gains[3] * rounded_exp(-gains[4] * gaps[i, j] * gaps[i, j])
                    direction[0] += factor * (-difference[1]) / separation
                    direction[1] += factor * difference[0] / separation
        terminal = distance <= gains[5]
        heading = goals[i, 2] if terminal else math.atan2(direction[1], direction[0])
        angle = heading - states[i, 2]
        error = math.atan2(math.sin(angle), math.cos(angle))
        speed = 0.0 if terminal else min(cruise, gains[6] * distance) * max(0.0, math.cos(error))
        omega = min(max(gains[1] * error, -omega_limit), omega_limit)
        if held[i]:
            speed, omega = 0.0, 0.0
        references[i, 0], references[i, 1] = speed, omega
        for axis in range(2):
            bound, slope = drives[i, 2 + axis], drives[i, 4 + axis]
            drift = -bound * math.tanh(slope * states[i, 3 + axis] / (bound if bound > 0 else 1.0))
            gain = gains[0] if axis == 0 else gains[2]
            acceleration = gain * (references[i, axis] - states[i, 3 + axis])
            controls[i, axis] = (acceleration - drift) / drives[i, axis]
    return controls, references
