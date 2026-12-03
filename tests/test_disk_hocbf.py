"""Independent geometry/dynamics checks for the external disk baseline."""

import math

import numpy as np
import pytest

from python_sim.backup import BackupAdmissionChecker
from python_sim.baselines.disk_hocbf import (
    DiskHOCBF,
    LinearHOCBFParameters,
    disk_pair_geometry,
    disk_wall_geometry,
    linear_hocbf,
)
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld, rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def test_disk_pair_is_orientation_invariant_and_finite_at_coincidence():
    first, second = Rectangle(0.5, 0.3), Rectangle(0.7, 0.2)
    radius = first.radius + second.radius + 0.02
    for distance in (0.0, radius - 1e-4, radius, radius + 1e-4):
        for theta in (0.0, 0.71, math.pi):
            value = disk_pair_geometry([0, 0, theta], [distance, 0, -theta], first, second, 0.02)
            assert value.value == pytest.approx(distance**2 - radius**2, abs=1e-14)
            assert np.isfinite(value.hessian).all()
            assert np.all(value.gradient[[2, 5]] == 0)
            assert np.all(value.hessian[[2, 5]] == 0)
    contact = disk_pair_geometry([0, 0, 0], [radius, 0, 0], first, second, 0.02)
    assert rectangle_distance([0, 0, 0], [radius, 0, 0], first, second) >= 0.02
    assert contact.value == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("kind", ["pair", "wall"])
def test_hocbf_matches_finite_differences_along_accelerating_turning_plants(kind):
    rng = np.random.default_rng(631)
    shape, wall = Rectangle(), Wall([0.6, -0.8], 3)
    drive = DifferentialDrive()
    k1, k2 = 1.7, 2.3
    for _ in range(16):
        states = [State(*row) for row in rng.uniform(-0.5, 0.5, (2 if kind == "pair" else 1, 5))]
        controls = rng.uniform(-0.2, 0.2, (len(states), 2))

        def geometry(poses):
            return (
                disk_pair_geometry(*poses, shape, shape, 0.02)
                if kind == "pair"
                else disk_wall_geometry(poses[0], wall, shape, 0.02)
            )

        evaluation = linear_hocbf(
            geometry([s.q for s in states]), states, [drive] * len(states), k1=k1, k2=k2
        )
        dt = 1e-4
        trajectories = [
            drive.held_trajectory(s, drive.net_acceleration(s, u), np.arange(4) * dt)
            for s, u in zip(states, controls, strict=True)
        ]
        h = [geometry([trajectory[k, :3] for trajectory in trajectories]).value for k in range(4)]
        hdot = (-3 * h[0] + 4 * h[1] - h[2]) / (2 * dt)
        hddot = (2 * h[0] - 5 * h[1] + 4 * h[2] - h[3]) / dt**2
        assert evaluation.hdot == pytest.approx(hdot, abs=2e-7)
        assert evaluation.residual(controls) == pytest.approx(
            hddot + (k1 + k2) * hdot + k1 * k2 * h[0], abs=2e-6
        )


def test_disk_walls_cover_every_rectangle_vertex_and_show_the_passing_obstruction():
    shape, world = Rectangle(), CorridorWorld(-4, 4, 1.6)
    for theta in np.linspace(-math.pi, math.pi, 31):
        q = [0, 0.1, theta]
        disk = min(disk_wall_geometry(q, w, shape, 0).value for w in world.walls)
        assert disk <= world.wall_clearances(q, shape) + 1e-14
    # At equal x, opposite-wall disk centers cannot achieve the required separation.
    maximum_lateral = world.width - 2 * shape.radius - 2 * 0.02
    assert maximum_lateral < 2 * shape.radius + 0.02
    assert 4 * shape.half_width + 3 * 0.02 < world.width


def test_backup_checks_disk_rows_and_never_uses_full_sat_batch_for_subclass():
    c = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6), filter_type=DiskHOCBF)
    states = [State(-2, -0.3, 0), State(2, 0.3, math.pi)]
    snapshot = c.constraints(states, [MotionMode.YIELD_HOLD] * 2)
    assert np.all(snapshot.minimum_wall_h < 0) and np.all(snapshot.parallel_counts == 0)
    assert all(row.family != "parallel" for rows in snapshot.rows for row in rows)
    admission = BackupAdmissionChecker(c).assess(states)
    assert not admission.accepted
    assert any(issue.code == "sampled_wall_h" for issue in admission.issues)
    full = make_filter(load_config()["common"], c.world)
    assert BackupAdmissionChecker(full).assess(states).accepted


def test_uncalibrated_noise_is_explicit():
    # Finite boxes are supported (tests/test_poly_cbf.py); noise bounds are not.
    common = load_config()["common"]
    common["robustness"]["drift_error"] = 0.01
    with pytest.raises(ValueError, match="separate calibration"):
        make_filter(common, CorridorWorld(-4, 4, 1.6), filter_type=DiskHOCBF)
    with pytest.raises(ValueError):
        LinearHOCBFParameters(k1=0)
