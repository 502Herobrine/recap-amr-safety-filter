"""Value-only diagnostics: the planner does not use CBF Hessians for its trace."""

import numpy as np

from python_sim.core._jit_fixed_geometry import planner_values


def geometry_values(controller, states):
    c, g = controller, controller.geometry
    walls = np.array([[*w.normal, w.offset] for w in c.walls], dtype=float).reshape(-1, 3)
    obstacles = np.array([o.pose for o in c.obstacles], dtype=float).reshape(-1, 3)
    obstacle_halves = np.array(
        [[o.shape.half_length, o.shape.half_width] for o in c.obstacles], dtype=float
    ).reshape(-1, 2)
    kinds, indices = np.unique(
        np.column_stack((obstacles[:, 2], obstacle_halves)), axis=0, return_inverse=True
    )
    poses = np.array([s.q for s in states])
    halves = np.array([[s.half_length, s.half_width] for s in c.shapes])
    values, static = planner_values(
        poses,
        halves,
        walls,
        obstacles,
        kinds,
        indices,
        np.array([g.epsilon_d, g.epsilon_s, g.kappa, g.pair_clearance, g.wall_clearance]),
    )
    pairs = [(i, j) for i in range(len(states)) for j in range(i + 1, len(states))]
    return dict(zip(pairs, map(float, values), strict=True)), static
