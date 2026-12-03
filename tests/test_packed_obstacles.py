"""Compare packed static-body derivatives with the independent full 6D formula."""

import numpy as np

from python_sim.benchmarks.world import (
    CorridorWorld,
    StaticRectangle,
    exact_wall_clearance,
    rectangle_distance,
)
from python_sim.core._batch_geometry import obstacle_geometries
from python_sim.core.smooth_sat_cbf import (
    GeometryEvaluation,
    GeometryParameters,
    Rectangle,
    braking_hocbf,
    pair_geometry,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def test_heterogeneous_obstacle_batches_preserve_every_moving_derivative():
    rng = np.random.default_rng(614)
    shapes = [Rectangle(0.4, 0.25), Rectangle(0.65, 0.32)]
    poses = [rng.uniform(-2, 2, (1, 3)), rng.uniform(-2, 2, (23, 3))]
    obstacles = [
        StaticRectangle((1, 0.7, 0.3), Rectangle(0.8, 0.2), "a"),
        StaticRectangle((-1, 0.2, -0.8), Rectangle(0.2, 0.8), "b"),
    ]
    parameters, drive = GeometryParameters(epsilon_s=0.02), DifferentialDrive()
    packed = obstacle_geometries(poses, shapes, obstacles, parameters)
    for qs, shape, group in zip(poses, shapes, packed, strict=True):
        for obstacle, geometry in zip(obstacles, group, strict=True):
            for k, q in enumerate(qs):
                full = pair_geometry(q, obstacle.pose, shape, obstacle.shape, parameters)
                restricted = GeometryEvaluation(geometry[0][k], geometry[1][k], geometry[2][k])
                np.testing.assert_allclose(restricted.value, full.value, atol=2e-14)
                np.testing.assert_allclose(restricted.gradient, full.gradient[:3], atol=3e-12)
                np.testing.assert_allclose(restricted.hessian, full.hessian[:3, :3], atol=3e-11)
                s, fixed = State(*q, 0.2, -0.1), State(*obstacle.pose)
                actual = braking_hocbf(restricted, [s], [drive])
                reference = braking_hocbf(full, [s, fixed], [drive, drive])
                np.testing.assert_allclose(actual.gains[0], reference.gains[0], atol=3e-12)
                np.testing.assert_allclose(actual.drift, reference.drift, atol=3e-11)


def test_wall_support_distance_matches_vertex_oracle_at_rotated_poses():
    world, shape = CorridorWorld(-4, 4, 1, -3.2, 0.8, 1.3), Rectangle(0.53, 0.31)
    poses = np.random.default_rng(415).uniform([-4, -1, -4], [4, 2, 4], (7, 31, 3))
    reference = [exact_wall_clearance(poses, w, shape) for w in world.walls]
    reference += [rectangle_distance(poses, o.pose, shape, o.shape) for o in world.obstacles]
    np.testing.assert_allclose(
        world.wall_clearances(poses, shape), np.min(reference, axis=0), atol=2e-15
    )
