"""Compare the directional kernel to independently assembled full Hessians."""

import math

import numpy as np
import pytest

from python_sim._backup_rollout import stopping_rollout
from python_sim._batch_constraints import stopping_constraints
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core import _batch_geometry as full
from python_sim.core import _directional_geometry as directional
from python_sim.core.smooth_sat_cbf import BrakingParameters, GeometryParameters, Rectangle, Wall
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def compare_geometry(actual, reference, velocity):
    h, gradient, hessian = reference
    expected = (velocity[:, None, :] @ hessian @ velocity[:, :, None])[:, 0, 0]
    np.testing.assert_array_equal(actual[0], np.broadcast_to(h, actual[0].shape))
    np.testing.assert_array_equal(actual[1], np.broadcast_to(gradient, velocity.shape))
    np.testing.assert_allclose(actual[2], expected, rtol=1e-11, atol=3e-11)


@pytest.mark.parametrize("fixed_second", [False, True])
@pytest.mark.parametrize("epsilon", [0.001, 0.02])
def test_all_axes_and_mixed_derivatives_match_full_hessian(fixed_second, epsilon):
    rng = np.random.default_rng(521)
    qi, qj = rng.uniform(-3, 3, (2, 257, 3))
    qi[:5, 2] = [0, math.pi / 2, math.pi, 1e-12, -1e-12]
    qj[:5, 2] = qi[:5, 2]
    # Coincident projections exercise the peak of the smooth absolute Hessian;
    # equal SAT gaps exercise nontrivial log-sum-exp covariance.
    qi[5:9] = [0, 0, 0]
    qj[5:9] = [[0, 0, 0], [1, 1, 0], [1, 0, math.pi / 2], [0, 1e-12, 1e-12]]
    velocity = rng.normal(size=(len(qi), 3 if fixed_second else 6))
    shapes = Rectangle(0.53, 0.29), Rectangle(0.72, 0.24)
    parameters = GeometryParameters(epsilon_s=epsilon, epsilon_d=epsilon)
    reference = full.pair_geometry(qi, qj, *shapes, parameters, fixed_second=fixed_second)
    actual = directional.pair_geometry(
        qi, qj, *shapes, parameters, velocity, fixed_second=fixed_second
    )
    compare_geometry(actual, reference, velocity)


def test_compressed_pose_uses_each_velocity_instead_of_assuming_rest():
    rng = np.random.default_rng(522)
    qi, qj = np.array([[0.0, 0.1, 1e-12]]), np.array([[1.2, -0.3, 0.1]])
    velocity = rng.normal(size=(67, 6))
    velocity[-2:], velocity[0] = 1e-20, 0
    args = qi, qj, Rectangle(), Rectangle(0.7, 0.2), GeometryParameters()
    reference = full.pair_geometry(*args)
    actual = directional.pair_geometry(*args, velocity)
    compare_geometry(actual, reference, velocity)
    assert actual[2][0] == 0 and np.any(actual[2][1:] != 0)


def test_packed_obstacles_keep_heterogeneous_shapes_and_mixed_pose_compression():
    rng = np.random.default_rng(523)
    world = CorridorWorld(-4, 4, 1.6, -3.2, 0.8, 1.5)
    poses = [rng.uniform(-2, 2, (31, 3)), np.array([[0.0, -0.1, 0.0]]), np.zeros((31, 3))]
    shapes = [Rectangle(0.45, 0.25), Rectangle(0.62, 0.31), Rectangle()]
    velocities = rng.normal(size=(3, 31, 3))
    parameters = GeometryParameters()
    actual = directional.obstacle_geometries(poses, shapes, world.obstacles, parameters, velocities)
    reference = full.obstacle_geometries(poses, shapes, world.obstacles, parameters)
    for robot, values in enumerate(actual):
        for result, expected in zip(values, reference[robot], strict=True):
            compare_geometry(result, expected, velocities[robot])
    assert directional.obstacle_geometries(poses, shapes, [], parameters, velocities) == [
        [],
        [],
        [],
    ]


def test_wall_and_braking_evaluation_preserve_negative_clearance_and_full_kinematics():
    rng = np.random.default_rng(524)
    states = rng.uniform(-1, 1, (2, 97, 5))
    parameters, braking, shape = GeometryParameters(), BrakingParameters(), Rectangle()
    kin = [full.kinematics(s, DifferentialDrive()) for s in states]
    for wall in (Wall([0, 1], 0.8), Wall([0.6, -0.8], 0.5)):
        reference = full.wall_geometry(states[0, :, :3], wall, shape, parameters)
        actual = directional.wall_geometry(states[0, :, :3], wall, shape, parameters, kin[0][0])
        assert np.any(actual[0] > 0) and np.any(actual[0] < 0)
        compare_geometry(actual, reference, kin[0][0])
        for a, b in zip(
            directional.braking_hocbf(actual, kin[:1], braking),
            full.braking_hocbf(reference, kin[:1], braking),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=3e-11)
    velocity = np.concatenate([k[0] for k in kin], axis=-1)
    args = states[0, :, :3], states[1, :, :3], shape, shape, parameters
    for a, b in zip(
        directional.braking_hocbf(directional.pair_geometry(*args, velocity), kin, braking),
        full.braking_hocbf(full.pair_geometry(*args), kin, braking),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=3e-11)


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("all_compressed", [False, True])
def test_fleet_pack_retains_each_shape_pose_and_nonzero_velocity(count, all_compressed):
    rng = np.random.default_rng(525)
    poses = [rng.uniform(-2, 2, (1 if i < 2 or all_compressed else 73, 3)) for i in range(count)]
    shapes = [Rectangle(0.4 + 0.1 * i, 0.21 + 0.02 * i) for i in range(count)]
    velocities = rng.normal(size=(count, 73, 3))
    parameters = GeometryParameters()
    values = directional.fleet_pair_geometries(poses, shapes, parameters, velocities)
    assert len(values) == count * (count - 1) // 2
    for (i, j), actual in values.items():
        reference = full.pair_geometry(
            np.broadcast_to(poses[i], (73, 3)),
            np.broadcast_to(poses[j], (73, 3)),
            shapes[i],
            shapes[j],
            parameters,
        )
        compare_geometry(actual, reference, np.concatenate((velocities[i], velocities[j]), axis=-1))


@pytest.mark.parametrize("priority", [0.0, 0.5, 1.0])
def test_sub_roundoff_motion_keeps_rows_and_responsibility_endpoints(priority):
    controller = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6, -3.2, 0.8, 1.5))
    states = [State(-1, 0.1, 0, 1e-20, 0), State(1, -0.1, math.pi, -1e-20, 1e-20)]
    priorities = {(0, 1): priority}
    rollout = stopping_rollout(controller, states, 10, 10)
    assert np.all(rollout.states[:, :, :3] == rollout.states[0, :, :3])
    assert np.any(rollout.states[0, :, 3:] != 0)
    actual = stopping_constraints(controller, rollout, priorities)
    for k, sample in enumerate(rollout.states):
        scalar = controller.constraints(
            [State(*s) for s in sample],
            [MotionMode(mode) for mode in rollout.modes[k]],
            priorities,
        )
        snapshot = actual.snapshot(k)
        for rows, expected in zip(snapshot.rows, scalar.rows, strict=True):
            assert [(r.label, r.family) for r in rows] == [(r.label, r.family) for r in expected]
            np.testing.assert_allclose(
                [r.normal for r in rows], [r.normal for r in expected], atol=3e-11, rtol=1e-11
            )
            np.testing.assert_allclose(
                [r.offset for r in rows], [r.offset for r in expected], atol=3e-11, rtol=1e-11
            )
        allocation, expected = snapshot.allocations[0, 1], scalar.allocations[0, 1]
        assert allocation.interval.feasible == expected.interval.feasible
        for name in ("gamma_i", "capacity_i", "capacity_j", "margin_i", "margin_j"):
            assert getattr(allocation, name) == pytest.approx(getattr(expected, name), abs=3e-11)
