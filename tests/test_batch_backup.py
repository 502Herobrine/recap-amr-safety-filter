"""Differential checks for packed prediction against independent scalar paths."""

import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim._backup_rollout import stopping_rollout
from python_sim._batch_constraints import stopping_constraints
from python_sim.backup import BackupAdmissionChecker, BackupSupervisor
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import (
    CorridorWorld,
    exact_sat_gap,
    rectangle_distance,
    rectangle_vertices,
)
from python_sim.core import _batch_geometry as batch
from python_sim.core._batch_support import box_support
from python_sim.core.decoupled_responsibility import control_support
from python_sim.core.smooth_sat_cbf import GeometryParameters, Rectangle, pair_geometry
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.core.types import AffineConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def edge_distance_reference(vertices, polygon):
    start = polygon[..., None, :, :]
    edges = (np.roll(polygon, -1, axis=-2) - polygon)[..., None, :, :]
    delta = vertices[..., :, None, :] - start
    fraction = np.clip(np.sum(delta * edges, axis=-1) / np.sum(edges * edges, axis=-1), 0, 1)
    return np.linalg.norm(delta - fraction[..., None] * edges, axis=-1).min(axis=(-2, -1))


def test_body_frame_distance_matches_edge_enumeration_for_rotated_and_touching_bodies():
    rng = np.random.default_rng(510)
    qi, qj = rng.uniform(-4, 4, (2, 9, 47, 3))
    for first, second in [(Rectangle(), Rectangle(0.8, 0.2)), (Rectangle(0.1, 0.7), Rectangle())]:
        vi, vj = rectangle_vertices(qi, first), rectangle_vertices(qj, second)
        sat = exact_sat_gap(qi, qj, first, second)
        reference = np.where(
            sat > 0,
            np.minimum(edge_distance_reference(vi, vj), edge_distance_reference(vj, vi)),
            sat,
        )
        np.testing.assert_allclose(rectangle_distance(qi, qj, first, second), reference, atol=4e-15)
    for offset, expected in [(1.0, 0), (1.0 - 1e-9, -1e-9), (1.0 + 1e-9, 1e-9)]:
        assert rectangle_distance(
            [0, 0, 0], [offset, 0, 0], Rectangle(), Rectangle()
        ) == pytest.approx(expected, abs=2e-16)


def test_batch_sat_keeps_all_moving_axis_gradient_and_hessian_terms():
    rng = np.random.default_rng(511)
    qi, qj = rng.uniform(-3, 3, (2, 120, 3))
    qi[:4, 2] = [0, math.pi / 2, math.pi, 1e-12]
    qj[:4, 2] = qi[:4, 2]
    shapes = Rectangle(0.53, 0.29), Rectangle(0.72, 0.24)
    for epsilon in (0.001, 0.02):
        p = GeometryParameters(epsilon_s=epsilon)
        values = batch.pair_geometry(qi, qj, *shapes, p)
        fixed = batch.pair_geometry(qi, qj, *shapes, p, fixed_second=True)
        for k in range(len(qi)):
            reference = pair_geometry(qi[k], qj[k], *shapes, p)
            for actual, expected in zip(
                values, (reference.value, reference.gradient, reference.hessian), strict=True
            ):
                np.testing.assert_allclose(actual[k], expected, rtol=1e-10, atol=3e-11)
            for actual, expected in zip(
                fixed,
                (reference.value, reference.gradient[:3], reference.hessian[:3, :3]),
                strict=True,
            ):
                np.testing.assert_allclose(actual[k], expected, rtol=1e-10, atol=3e-11)


def test_batch_support_matches_scalar_clipping_on_polygons_segments_points_and_boundaries():
    rng = np.random.default_rng(514)
    count = 400
    lower = rng.uniform(-2, 0, (count, 2))
    upper = lower + rng.uniform(0.1, 2, (count, 2))
    upper[::4] = lower[::4]
    upper[1::4, 0] = lower[1::4, 0]
    upper[2::4, 1] = lower[2::4, 1]
    gain = rng.normal(size=(count, 2))
    rows = []
    for _ in range(6):
        normal = rng.normal(size=(count, 2))
        offset = rng.normal(size=count)
        offset[::5] = -np.sum(normal[::5] * lower[::5], axis=-1) + rng.uniform(
            -1e-12, 1e-12, len(offset[::5])
        )
        rows.append((normal, offset, rng.uniform(size=count) > 0.2))
    support, fallback = box_support(gain, lower, upper, rows)
    for k in range(count):
        constraints = [
            AffineConstraint(n[k], b[k], str(j), "parallel")
            for j, (n, b, active) in enumerate(rows)
            if active[k]
        ]
        expected, empty = control_support(gain[k], InputBox(lower[k], upper[k]), constraints)
        assert bool(fallback[k]) == empty
        assert support[k] == pytest.approx(expected, abs=3e-12)


@pytest.mark.parametrize("dt,pocket", [(0.01, False), (0.02, True), (0.04, True)])
def test_heterogeneous_three_robot_rollout_rows_and_admission_match_scalar(dt, pocket):
    common = load_config()["common"]
    common["stopping"]["dt"] = dt
    common["robustness"].update(
        gain_error=[0.007, 0.009], drift_error=0.012, temporal_lipschitz=0.04
    )
    world = CorridorWorld(-4, 4, 1.6, -3.2, 0.8, 1.5) if pocket else CorridorWorld(-4, 4, 1.6)
    controller = make_filter(common, world, 3)
    controller.shapes = [Rectangle(0.45, 0.25), Rectangle(0.62, 0.31), Rectangle()]
    controller.drives[1] = DifferentialDrive(
        replace(controller.drives[1].parameters, b_v=0.8, b_omega=1.2)
    )
    priorities = {(0, 1): 0.1, (0, 2): 0.95, (1, 2): 0.7}
    rng = np.random.default_rng(512)
    for _ in range(4):
        states = [
            State(
                -1, rng.uniform(-0.5, 0.5), rng.uniform(-0.15, 0.15), 0.42, rng.uniform(-0.2, 0.2)
            ),
            State(1, rng.uniform(-0.5, 0.5), math.pi + 0.03, -0.08, 0.12),
            State(2.6, 0, math.pi, 0, 0),
        ]
        rollout = stopping_rollout(controller, states, 10, 7)
        packed = stopping_constraints(controller, rollout, priorities)
        plant = states
        for k, controls in enumerate(rollout.controls):
            np.testing.assert_array_equal([s.as_array() for s in plant], rollout.states[k])
            modes = [MotionMode(mode) for mode in rollout.modes[k]]
            scalar = controller.constraints(plant, modes, priorities)
            snapshot = packed.snapshot(k)
            for field in (
                "minimum_wall_h",
                "minimum_wall_psi1",
                "minimum_wall_drift",
                "parallel_counts",
                "brake_inputs",
            ):
                np.testing.assert_allclose(
                    getattr(snapshot, field), getattr(scalar, field), atol=3e-11
                )
            for actual, reference in zip(snapshot.rows, scalar.rows, strict=True):
                assert [(r.label, r.family) for r in actual] == [
                    (r.label, r.family) for r in reference
                ]
                np.testing.assert_allclose(
                    [r.normal for r in actual], [r.normal for r in reference], atol=3e-11
                )
                np.testing.assert_allclose(
                    [r.offset for r in actual], [r.offset for r in reference], atol=3e-11
                )
            for pair, allocation in snapshot.allocations.items():
                ref = scalar.allocations[pair]
                assert allocation.interval.feasible == ref.interval.feasible
                assert allocation.parallel_box_fallback_i == ref.parallel_box_fallback_i
                assert allocation.parallel_box_fallback_j == ref.parallel_box_fallback_j
                for field in ("gamma_i", "capacity_i", "capacity_j", "margin_i", "margin_j"):
                    assert getattr(allocation, field) == pytest.approx(
                        getattr(ref, field), abs=3e-11
                    )
            plant = [
                drive.step(s, u, dt, 7).state
                for drive, s, u in zip(controller.drives, plant, controls, strict=True)
            ]
        fast = BackupAdmissionChecker(controller, substeps=7).assess(states, priorities=priorities)
        slow = BackupAdmissionChecker(controller, substeps=7, batch=False).assess(
            states, priorities=priorities
        )
        assert fast.accepted == slow.accepted
        assert {(i.code, i.robot, i.label) for i in fast.issues} == {
            (i.code, i.robot, i.label) for i in slow.issues
        }
        for key, value in slow.arrays.items():
            if key in ("states", "controls", "modes"):
                np.testing.assert_array_equal(fast.arrays[key], value)
            else:
                np.testing.assert_allclose(fast.arrays[key], value, atol=3e-11)
        for key, value in slow.metrics.items():
            if isinstance(value, bool) or key == "backup_violated_rows":
                assert fast.metrics[key] == value, key


def test_custom_constraints_and_damping_keep_their_actual_contract(monkeypatch):
    controller = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    states = [State(-1, 0, 0, 0.15), State(1, 0, math.pi, 0.15)]
    original = controller.constraints
    with monkeypatch.context() as patch:
        def constrained(*args, **kwargs):
            snapshot = original(*args, **kwargs)
            rows = [list(local) for local in snapshot.rows]
            rows[0].append(AffineConstraint([0, 0], -1, "custom_required_row"))
            return replace(snapshot, rows=rows)

        patch.setattr(controller, "constraints", constrained)
        result = BackupAdmissionChecker(controller).assess(states)
        assert not result.accepted
        assert any(issue.label == "custom_required_row" for issue in result.issues)
    controller.drives[0] = DifferentialDrive(damping=lambda nu: -0.1 * nu)
    result = BackupAdmissionChecker(controller).assess(states)
    assert result.accepted and result.metrics["assessment_backend"] == "scalar"


def test_checked_constraint_cache_is_only_used_during_exact_backup_replay():
    controller = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    states = [State(-1, 0, 0, 0.15), State(1, 0, math.pi, 0.15)]
    supervisor = BackupSupervisor(controller)
    modes, nominal = [MotionMode.CRUISE] * 2, np.zeros((2, 2))
    first = supervisor.step(states, modes, nominal, request_backup=True)
    assert first.event["status"] == "accepted"
    states = [
        d.step(s, u, controller.stopping.dt).state
        for d, s, u in zip(controller.drives, states, first.controls, strict=True)
    ]
    next_step = supervisor.step(states, modes, nominal)
    assert next_step.source == "backup"
    expected = controller.constraints(states, next_step.modes)
    for retained, actual in zip(next_step.constraints.rows, expected.rows, strict=True):
        assert [(row.label, row.offset) for row in retained] == [(row.label, row.offset) for row in actual]
    states[1] = replace(states[1], y=states[1].y + 1e-10)
    changed = supervisor.step(states, modes, nominal)
    assert changed.source == "qp"
    assert changed.event["status"] == "invalidated"


def test_numpy_stopping_rows_preserve_feasible_negative_responsibility(monkeypatch):
    from python_sim import acceleration

    monkeypatch.setattr(acceleration, "ENABLED", False)
    controller = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    states = [State(-0.65, 0, 0, -0.1), State(0.65, 0, math.pi, 0.6)]
    priorities = {(0, 1): 0.5}
    rollout = stopping_rollout(controller, states, 1.0, 10)
    assert rollout is not None
    packed = stopping_constraints(controller, rollout, priorities)
    observed = packed.snapshot(0).allocations[(0, 1)]
    modes = [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_BRAKE]
    expected = controller.constraints(states, modes, priorities).allocations[(0, 1)]
    assert expected.interval.feasible and expected.interval.upper < 0
    assert observed.gamma_i == pytest.approx(expected.gamma_i, abs=3e-11)
    assert observed.interval.lower == pytest.approx(expected.interval.lower, abs=3e-11)
    assert observed.interval.upper == pytest.approx(expected.interval.upper, abs=3e-11)


def test_full_sampled_backup_keeps_the_controller_constraint_model():
    controller = make_filter(
        load_config()["common"], CorridorWorld(-4, 4, 1.6),
        sampled_separation=True, keep_separation_branch=True,
        static_capability_domain=True, corner_wall_cbf=True,
    )
    states = [State(-1, 0, 0, 0.15), State(1, 0, math.pi, 0.15)]
    requested = BackupAdmissionChecker(controller, batch=True).assess(states)
    reference = BackupAdmissionChecker(controller, batch=False).assess(states)
    assert requested.accepted == reference.accepted
    for key in ("states", "controls", "minimum_h", "minimum_residual"):
        np.testing.assert_array_equal(requested.arrays[key], reference.arrays[key])
