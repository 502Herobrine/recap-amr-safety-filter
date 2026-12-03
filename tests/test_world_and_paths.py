import math

import numpy as np
import pytest

from python_sim.benchmarks.paths import ReversePocketPath, certify_pocket_pose
from python_sim.benchmarks.world import CorridorWorld, exact_sat_gap, rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.core.sqrt_stopping_automaton import PocketBudget
from python_sim.dynamics.diff_drive_2nd_order import State


def test_true_rectangle_distance_differs_from_sat_gap_at_diagonal_corners():
    # Independent 3-4-5 triangle between two nearest corners.
    shape = Rectangle()
    assert exact_sat_gap([0, 0, 0], [1.3, 1.0, 0], shape, shape) == pytest.approx(0.4)
    assert rectangle_distance([0, 0, 0], [1.3, 1.0, 0], shape, shape) == pytest.approx(0.5)
    assert rectangle_distance([0, 0, 0], [1, 0, 0], shape, shape) == pytest.approx(0)
    assert rectangle_distance([0, 0, 0], [0, 0, math.pi / 2], shape, shape) < 0


def test_finite_pocket_shoulders_cannot_be_replaced_by_a_wide_corridor():
    world = CorridorWorld(-4, 4, 1, -3.2, 0.8, 1.3)
    pose, shape = [0.75, 0.65, 0], Rectangle()
    # Inside the outer wall box, but the vehicle's right corners hit the shoulder.
    assert all(wall.offset - np.dot(wall.normal, pose[:2]) > 0 for wall in world.walls)
    assert world.wall_clearances(pose, shape) < 0
    assert world.wall_clearances([-2, 0.8, 0], shape) == pytest.approx(0.2)
    assert world.wall_clearances([2, 0, 0], shape) == pytest.approx(0.2)


def test_swept_reverse_path_certificate_accounts_for_corners_tube_and_blocker():
    world, shape = CorridorWorld(-4, 4, 1, -3.2, 0.8, 1.3), Rectangle()
    path = ReversePocketPath((0.22, 0), (-2, 0.8))
    free = path.certify(world, shape, 0.02)
    blocked = path.certify(world, shape, 0.02, blockers=[(State(-1.1, 0.05, 0), shape)])
    assert free["clear"] and free["clearance_lower_bound_m"] > 0
    assert not blocked["clear"] and blocked["clearance_lower_bound_m"] < 0
    dense = path.evaluate(np.linspace(0, 1, 10001))
    assert world.wall_clearances(dense, shape).min() > free["clearance_lower_bound_m"] + 0.02
    # Reverse travel uses negative v and a forward-facing body, with C2 endpoint heading.
    np.testing.assert_allclose(dense[[0, -1], 2], 0, atol=1e-14)
    assert np.max(abs(dense[:, 2])) < math.pi / 2


def test_pocket_certificate_covers_the_whole_tolerance_ball_and_passing_envelope():
    world, shape = CorridorWorld(-4, 4, 1, -3.2, 0.8, 1.3), Rectangle()
    safe = certify_pocket_pose(world, [-2, 0.8, 0], shape, PocketBudget(), 0.02, 0.35)
    too_large = certify_pocket_pose(
        world, [-2, 0.8, 0], shape, PocketBudget(position_tolerance=0.2), 0.02, 0.35
    )
    assert safe["certified"]
    assert not too_large["certified"]
