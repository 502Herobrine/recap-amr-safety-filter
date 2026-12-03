"""Independent checks of the [R3] polygon baseline and the disk-to-box barrier."""

import math

import numpy as np
import pytest

from python_sim.baselines.disk_hocbf import (
    DiskHOCBF,
    LinearHOCBFParameters,
    disk_box_geometry,
    linear_hocbf,
)
from python_sim.baselines.poly_cbf import (
    PolyCBF,
    face_vertex_terms,
    polygon_obstacle_geometries,
    polygon_pair_geometry,
    polygon_wall_geometry,
)
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld, StaticRectangle, rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State

KAPPA = 100.0
BOX = StaticRectangle((0.3, -2.0, 0.4), Rectangle(1.3, 0.4), "box")


def face_separation(qi, qj, shape_i, shape_j):
    """Nonsmooth [R3] barrier h_a: best face normal of either body, worst vertex."""
    halves = [np.array([s.half_length, s.half_width]) for s in (shape_i, shape_j)]
    phi = face_vertex_terms(qi, halves[0], qj, halves[1])[0][0]
    psi = face_vertex_terms(qj, halves[1], qi, halves[0])[0][0]
    return max(np.max(np.min(phi, axis=1)), np.max(np.min(psi, axis=1)))


def random_pose(rng, spread):
    return np.array([*rng.uniform(-spread, spread, 2), rng.uniform(-math.pi, math.pi)])


def test_smooth_polygon_barrier_lies_between_the_declared_bounds_and_the_distance():
    rng = np.random.default_rng(1207)
    first, second = Rectangle(), Rectangle(0.7, 0.2)
    gap = (math.log(4) + math.log(8)) / KAPPA
    separated = 0
    for _ in range(2000):
        qi, qj = random_pose(rng, 1), random_pose(rng, 3)
        smooth = polygon_pair_geometry(qi, qj, first, second, KAPPA, 0.0).value
        exact = face_separation(qi, qj, first, second)
        assert exact - gap - 1e-12 <= smooth <= exact + 1e-12
        distance = rectangle_distance(qi, qj, first, second)
        if exact > 0:  # a separating face normal: disjoint, distance at least h_a
            separated += 1
            assert distance >= exact - 1e-12
        else:
            assert distance <= 1e-9 or exact <= 0
    assert separated > 500
    # Clearance shifts the value only; parallel faces give the gap exactly.
    side = polygon_pair_geometry([0, 0, 0], [0, 1.0, 0], first, first, KAPPA, 0.02)
    assert side.value == pytest.approx(0.4 - 0.02, abs=gap)
    assert side.value <= 0.4 - 0.02


@pytest.mark.parametrize("kind", ["pair", "obstacle", "wall"])
def test_polygon_derivatives_match_central_differences(kind):
    rng = np.random.default_rng({"pair": 3, "obstacle": 5, "wall": 7}[kind])
    shape, other, wall = Rectangle(), Rectangle(0.7, 0.2), Wall([0.6, -0.8], 3)

    def geometry(z):
        if kind == "pair":
            return polygon_pair_geometry(z[:3], z[3:], shape, other, 20.0, 0.02)
        if kind == "obstacle":
            return polygon_obstacle_geometries(z, shape, [BOX], 20.0, 0.02)[0]
        return polygon_wall_geometry(z, wall, shape, 20.0, 0.02)

    size, eps = (6 if kind == "pair" else 3), 1e-6
    for _ in range(25):
        z = np.concatenate([random_pose(rng, 1), random_pose(rng, 2)])[:size]
        value = geometry(z)
        basis = np.eye(size) * eps
        gradient = [(geometry(z + e).value - geometry(z - e).value) / (2 * eps) for e in basis]
        hessian = [(geometry(z + e).gradient - geometry(z - e).gradient) / (2 * eps) for e in basis]
        np.testing.assert_allclose(value.gradient, gradient, atol=1e-6)
        np.testing.assert_allclose(value.hessian, np.array(hessian), atol=1e-4)
        np.testing.assert_allclose(value.hessian, value.hessian.T, atol=1e-12)


def test_polygon_walls_and_boxes_never_exceed_the_true_clearance():
    rng = np.random.default_rng(41)
    shape, world = Rectangle(), CorridorWorld(-4, 4, 1.6)
    for _ in range(300):
        q = np.array([rng.uniform(-3, 3), rng.uniform(-0.6, 0.6), rng.uniform(-math.pi, math.pi)])
        smooth = min(polygon_wall_geometry(q, w, shape, KAPPA, 0.0).value for w in world.walls)
        assert smooth <= world.wall_clearances(q, shape) + 1e-12
        assert smooth >= world.wall_clearances(q, shape) - math.log(4) / KAPPA - 1e-12
        box = polygon_obstacle_geometries(q, shape, [BOX], KAPPA, 0.0)[0].value
        assert box <= rectangle_distance(q, BOX.pose, shape, BOX.shape) + 1e-12


def test_linear_hocbf_on_the_polygon_barrier_matches_plant_differences():
    rng = np.random.default_rng(97)
    shape, drive, k1, k2 = Rectangle(), DifferentialDrive(), 2.0, 2.0
    for _ in range(12):
        states = [State(*row) for row in rng.uniform(-0.5, 0.5, (2, 5))]
        states[1] = State(states[1].x + 1.6, *states[1].as_array()[1:])
        controls = rng.uniform(-0.2, 0.2, (2, 2))

        def barrier(poses):
            return polygon_pair_geometry(*poses, shape, shape, 30.0, 0.02)

        evaluation = linear_hocbf(barrier([s.q for s in states]), states, [drive] * 2, k1=k1, k2=k2)
        dt = 1e-4
        paths = [
            drive.held_trajectory(s, drive.net_acceleration(s, u), np.arange(4) * dt)
            for s, u in zip(states, controls, strict=True)
        ]
        h = [barrier([path[k, :3] for path in paths]).value for k in range(4)]
        hdot = (-3 * h[0] + 4 * h[1] - h[2]) / (2 * dt)
        hddot = (2 * h[0] - 5 * h[1] + 4 * h[2] - h[3]) / dt**2
        assert evaluation.hdot == pytest.approx(hdot, abs=1e-6)
        assert evaluation.residual(controls) == pytest.approx(
            hddot + (k1 + k2) * hdot + k1 * k2 * h[0], abs=5e-5
        )


def test_disk_box_barrier_is_the_squared_centre_distance_and_covers_the_body():
    rng = np.random.default_rng(23)
    shape = Rectangle()
    radius = shape.radius + 0.02
    for _ in range(400):
        q = np.array([rng.uniform(-3, 3), rng.uniform(-5, 1), rng.uniform(-math.pi, math.pi)])
        value = disk_box_geometry(q, BOX, shape, 0.02)
        point = Rectangle(1e-9, 1e-9)
        centre = rectangle_distance([*q[:2], 0.0], BOX.pose, point, BOX.shape)
        assert value.value == pytest.approx(max(centre, 0) ** 2 - radius**2, abs=1e-7)
        if value.value >= 0:
            assert rectangle_distance(q, BOX.pose, shape, BOX.shape) >= 0.02 - 1e-9
        assert value.gradient[2] == 0 and np.all(value.hessian[2] == 0)
        eps = 1e-7
        if centre > 1e-3:
            numeric = [
                (
                    disk_box_geometry(q + e, BOX, shape, 0.02).value
                    - disk_box_geometry(q - e, BOX, shape, 0.02).value
                )
                / (2 * eps)
                for e in np.eye(3) * eps
            ]
            np.testing.assert_allclose(value.gradient, numeric, atol=1e-5)
    inside = disk_box_geometry([*BOX.pose[:2], 0.0], BOX, shape, 0.02)
    assert inside.value == pytest.approx(-(radius**2)) and not np.any(inside.gradient)


def test_both_filters_add_one_static_row_per_wall_and_box():
    common = load_config()["common"]
    pocket = CorridorWorld(-4, 4, 1, -3.2, 0.8, 1.3)
    states = [State(-2, 0, 0), State(2, 0, math.pi)]
    expected = {w.label for w in pocket.walls} | {o.label for o in pocket.obstacles}
    assert pocket.obstacles
    for filter_type, extra in ((DiskHOCBF, {}), (PolyCBF, {"capability_projection": False})):
        c = make_filter(
            common, pocket, filter_type=filter_type, linear=LinearHOCBFParameters(), **extra
        )
        snapshot = c.constraints(states, [MotionMode.CRUISE] * 2)
        for rows in snapshot.rows:
            labels = [r.label for r in rows if r.family == "wall"]
            assert sorted(labels) == sorted(expected)
            assert {r.label for r in rows if r.family != "wall"} == {"pair:0:1"}
        assert snapshot.allocations[0, 1].gamma_i == 0.5
        assert c.capability_projection is (filter_type is DiskHOCBF)
    with pytest.raises(ValueError, match="separate calibration"):
        common["robustness"]["drift_error"] = 0.01
        make_filter(common, pocket, filter_type=PolyCBF)
