"""Physical corner checks and scalar/batch agreement for the real cross map."""

import math

import numpy as np
import pytest

from python_sim.backup import BackupAdmissionChecker
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import IntersectionWorld, exact_wall_clearance
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.dynamics.diff_drive_2nd_order import State


def test_intersection_keeps_solid_corners_and_finite_arm_ends():
    world, shape = IntersectionWorld(4.0, 3.6), Rectangle()
    pose = np.array([1.65, 1.65, 0])
    assert min(exact_wall_clearance(pose, wall, shape) for wall in world.walls) > 0
    assert world.wall_clearances(pose, shape) < 0  # center is free, body hits NE corner
    assert world.wall_clearances([2.8, 0, 0], shape) == pytest.approx(0.7)
    assert world.wall_clearances([3.6, 0, 0], shape) < 0
    assert world.wall_clearances([0, 0, math.pi / 4], shape) > 1
    assert len(world.obstacles) == 4
    boundary = world.boundary_polygon()
    area = 0.5 * abs(
        np.dot(boundary[:-1, 0], boundary[1:, 1]) - np.dot(boundary[:-1, 1], boundary[1:, 0])
    )
    assert area == pytest.approx(2 * 8 * 3.6 - 3.6**2)


def test_physical_clearance_is_quarter_turn_invariant():
    world, shape = IntersectionWorld(4.0, 3.6), Rectangle()
    rng = np.random.default_rng(241)
    poses = rng.uniform([-4.2, -4.2, -math.pi], [4.2, 4.2, math.pi], (256, 3))
    rotated = np.column_stack((-poses[:, 1], poses[:, 0], poses[:, 2] + math.pi / 2))
    np.testing.assert_allclose(
        world.wall_clearances(poses, shape), world.wall_clearances(rotated, shape), atol=3e-15
    )


@pytest.mark.parametrize("omega", [0.0, 0.04, -0.04])
def test_four_car_backup_agrees_between_batch_and_scalar_at_all_arm_faces(omega):
    world = IntersectionWorld(4.0, 3.6)
    controller = make_filter(load_config()["common"], world, 4)
    states = []
    for index in range(4):
        theta = index * math.pi / 2
        x = 2.5 * math.cos(theta) - 1.44 * math.sin(theta)
        y = 2.5 * math.sin(theta) + 1.44 * math.cos(theta)
        states.append(State(x, y, theta, 0.15, omega))
    packed = BackupAdmissionChecker(controller).assess(states)
    scalar = BackupAdmissionChecker(controller, batch=False).assess(states)
    assert packed.accepted == scalar.accepted
    assert {(r.code, r.robot, r.label) for r in packed.issues} == {
        (r.code, r.robot, r.label) for r in scalar.issues
    }
    np.testing.assert_array_equal(packed.arrays["states"], scalar.arrays["states"])
    np.testing.assert_array_equal(packed.arrays["controls"], scalar.arrays["controls"])
    active_parallel = set()
    for k, rows in enumerate(packed.arrays["states"]):
        snapshot = packed._checked[k]
        original = controller.constraints([State(*row) for row in rows], packed.arrays["modes"][k])
        assert len(snapshot.pairs) == 6
        for first, second in zip(snapshot.rows, original.rows, strict=True):
            assert [(r.label, r.family) for r in first] == [(r.label, r.family) for r in second]
            active_parallel.update(r.label for r in first if r.family == "parallel")
            np.testing.assert_allclose(
                [r.normal for r in first], [r.normal for r in second], atol=1e-10
            )
            np.testing.assert_allclose(
                [r.offset for r in first], [r.offset for r in second], atol=1e-10
            )
    assert any("vertical_face" in name for name in active_parallel)
    assert any("horizontal_face" in name for name in active_parallel)


@pytest.mark.parametrize("extent,width", [(0, 3.6), (1.8, 3.6), (4, 0), (math.inf, 3.6)])
def test_invalid_cross_geometry_is_rejected(extent, width):
    with pytest.raises(ValueError, match="Intersection"):
        IntersectionWorld(extent, width)
