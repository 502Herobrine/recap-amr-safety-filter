"""Dense physical checks and exact plant replay, without Python loops per sample.

The plant and the independent world-vertex oracle are the existing kernels.
All control intervals, all 2 ms samples, all pairs and the full map are retained.
"""

import math

import numpy as np
from numba import njit

from python_sim.core._jit_geometry import fleet_pair_minima, map_distances
from python_sim.dynamics._jit_drive import compensated_step


@njit(cache=False, nogil=True)
def interval_minima(dense, half_interval, halves, radii, map_arrays, oracle):
    """Return pair minima, wall minima and motion remainders for every interval."""
    intervals, count, samples = dense.shape[:3]
    normals, offsets, obstacles, obstacle_halves = map_arrays
    poses = np.empty((count, intervals, samples, 3))
    wall = np.empty((intervals, count))
    remainders = np.empty((intervals, count))
    for i in range(count):
        poses[i] = dense[:, i, :, :3]
        distances = map_distances(
            poses[i].reshape((-1, 3)),
            normals,
            offsets,
            obstacles,
            obstacle_halves,
            halves[i, 0],
            halves[i, 1],
            oracle,
        )
        for k in range(intervals):
            rate, minimum = 0.0, math.inf
            for s in range(samples):
                rate = np.maximum(rate, abs(dense[k, i, s, 3]) + radii[i] * abs(dense[k, i, s, 4]))
                minimum = np.minimum(minimum, distances[k * samples + s])
            remainders[k, i] = rate * half_interval
            wall[k, i] = minimum
    return fleet_pair_minima(poses, halves, oracle), wall, remainders


@njit(cache=False, nogil=True)
def replay_physical(
    states,
    controls,
    times,
    nodes,
    weights,
    gains,
    bounds,
    slopes,
    limits,
    lower,
    upper,
    halves,
    radii,
    map_arrays,
):
    """Replay sequentially from the initial state; saved future states are comparison only."""
    intervals, count = controls.shape[:2]
    dense = np.empty((intervals, count, len(times), 5))
    current = states[0].copy()
    for k in range(intervals):
        for i in range(count):
            _, trajectory, _ = compensated_step(
                current[i],
                controls[k, i],
                times,
                nodes,
                weights,
                gains[i],
                bounds[i],
                slopes[i],
                limits[i],
                lower[i],
                upper[i],
            )
            for axis in range(5):
                value = trajectory[-1, axis]
                if not math.isfinite(value) or value != states[k + 1, i, axis]:
                    raise ValueError("Plant replay differs at step " + str(k))
            current[i] = trajectory[-1]
            dense[k, i] = trajectory
    return interval_minima(dense, np.max(np.diff(times)) / 2, halves, radii, map_arrays, True)
