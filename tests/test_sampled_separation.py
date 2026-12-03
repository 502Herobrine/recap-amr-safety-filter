"""Independent all-time checks for affine frozen-axis period budgets."""

import math
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.core import sampled_separation
from python_sim.core.decoupled_responsibility import allocate_row_group
from python_sim.core.sampled_separation import (
    frozen_axis_cycle_rows,
    gap_acceleration_requirement,
    sat_axes,
    wall_cycle_rows,
)
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


def net_box(drive):
    return InputBox(-drive.parameters.net_limits, drive.parameters.net_limits)


def independent_held_points(state, shape, command, times):
    """Independent 24-node integration of a compensated hold."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    tau = 0.5 * times[:, None] * (nodes + 1)
    theta = state.theta + state.omega * tau + 0.5 * command[1] * tau**2
    velocity = state.v + command[0] * tau
    x = state.x + 0.5 * times * ((velocity * np.cos(theta)) @ weights)
    y = state.y + 0.5 * times * ((velocity * np.sin(theta)) @ weights)
    heading = state.theta + state.omega * times + 0.5 * command[1] * times**2
    local = np.array(
        [
            [shape.half_length * (1 if k & 1 else -1), shape.half_width * (1 if k & 2 else -1)]
            for k in range(4)
        ]
    )
    c, s = np.cos(heading), np.sin(heading)
    rotation = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)
    return np.einsum("tij,kj->tki", rotation, local) + np.column_stack((x, y))[:, None, :]


@pytest.mark.parametrize(
    "h,d,T,expected",
    [(0.01, -1.0, 0.1, 50.0), (0.01, -0.1, 0.1, 0.0), (0.0, 0.0, 0.02, 0.0), (0.0, 0.1, 0.1, -2.0)],
)
def test_gap_requirement_checks_the_interior_minimum(h, d, T, expected):
    needed = gap_acceleration_requirement(h, d, T)
    assert needed == pytest.approx(expected)
    times = np.linspace(0, T, 10001)
    assert np.min(h + d * times + 0.5 * needed * times**2) >= -1e-14
    if h > 0 and d < -2 * h / T:
        t = -2 * h / d
        assert h + d * t + 0.5 * (needed - 0.01) * t**2 < 0
        # Merely enforcing the endpoint would miss this unsafe interior.
        endpoint_only = -2 * (h + d * T) / T**2
        assert h + d * T + 0.5 * endpoint_only * T**2 == pytest.approx(0)
        assert np.min(h + d * times + 0.5 * endpoint_only * times**2) < 0


@pytest.mark.parametrize("h,d", [(-0.001, 1.0), (0.0, -0.001)])
def test_initially_inadmissible_gap_has_no_fabricated_hard_row(h, d):
    assert math.isinf(gap_acceleration_requirement(h, d, 0.02))
    shape, drive = Rectangle(), DifferentialDrive()
    # An exact binary clearance makes the zero-gap boundary exact in this fixture.
    clearance = 1 / 32
    states = [State(0, 0, 0), State(2 * shape.half_length + clearance + h, 0, 0, d)]
    group = frozen_axis_cycle_rows(
        states, [shape] * 2, [drive] * 2, [1, 0], clearance, 0.02, [net_box(drive)] * 2
    )
    assert not group.admissible and not group.rows and group.diagnostics


@pytest.mark.parametrize("dt", [0.02, 0.05, 0.1])
def test_every_vertex_lower_polynomial_bounds_independent_held_trajectories(dt):
    shapes = [Rectangle(), Rectangle(0.42, 0.26)]
    drives = [DifferentialDrive(), DifferentialDrive(DriveParameters(b_v=0.9, b_omega=1.1))]
    states = [State(-1.1, -0.2, 0.3, 0.35, -0.15), State(1.4, 0.7, -0.25, 0.28, 0.09)]
    boxes = [net_box(drive) for drive in drives]
    rng, times = np.random.default_rng(3107), np.linspace(0, dt, 1001)
    for axis in sat_axes(states):
        group = frozen_axis_cycle_rows(states, shapes, drives, axis, 0.02, dt, boxes)
        if not group.admissible:
            continue
        assert len(group.rows) == 16
        for _ in range(12):
            commands = [rng.uniform(box.lower, box.upper) for box in boxes]
            raw = [
                drive.raw_control(state.nu, cmd)
                for drive, state, cmd in zip(drives, states, commands, strict=True)
            ]
            points = [
                independent_held_points(state, shape, cmd, times)
                for state, shape, cmd in zip(states, shapes, commands, strict=True)
            ]
            for row in group.rows:
                i, j = row.corners
                actual = (points[1][:, j] - points[0][:, i]) @ group.axis - 0.02
                assert np.all(actual >= row.quadratic_lower(times, raw) - 2e-12)
                if row.residual(raw) >= 0:
                    assert row.minimum_cycle_lower_bound(raw) >= -1e-12
                    assert np.min(actual) >= -1e-12


def test_bounded_residual_includes_yaw_induced_translation_error():
    shape = Rectangle()
    drive = DifferentialDrive(DriveParameters(residual_v_bound=0.03, residual_omega_bound=0.08))
    state = State(-0.5, 0.2, 0.3, 0.5, -0.1)
    peer = State(2, 0.3, 0)
    group = frozen_axis_cycle_rows(
        [state, peer],
        [shape] * 2,
        [drive] * 2,
        [1, 0],
        0.02,
        0.12,
        [net_box(drive), None],
        static_second=True,
    )
    assert group.admissible
    assert group.residual_transport_rates[0] > 0
    assert group.acceleration_error == pytest.approx(0.03 + shape.radius * 0.08)
    times = np.linspace(0, group.dt, 1001)
    command = np.array([0.2, 0.15])
    raw = [drive.raw_control(state.nu, command), np.zeros(2)]
    static = shape.corners(peer.q)
    for rv in (-0.03, 0.03):
        for rw in (-0.08, 0.08):
            points = independent_held_points(state, shape, command + [rv, rw], times)
            for row in group.rows:
                i, j = row.corners
                actual = (static[j] - points[:, i]) @ group.axis - 0.02
                assert np.all(actual >= row.quadratic_lower(times, raw) - 2e-12)

    # The residual proof only needs a bound, including discontinuous changes.
    times = np.linspace(0, group.dt, 1201)
    for signs in ((1, -1, 1), (-1, 1, -1)):
        points, current = [], state
        for segment, sign in enumerate(signs):
            local_times = times[400 * segment : 400 * (segment + 1) + 1] - times[400 * segment]
            actual_command = command + np.array([sign * 0.03, -sign * 0.08])
            block = independent_held_points(current, shape, actual_command, local_times)
            points.append(block if segment == 0 else block[1:])
            T = local_times[-1]
            x, y = block[-1].mean(axis=0)
            current = State(
                x,
                y,
                current.theta + current.omega * T + 0.5 * actual_command[1] * T**2,
                current.v + actual_command[0] * T,
                current.omega + actual_command[1] * T,
            )
        points = np.concatenate(points)
        for row in group.rows:
            i, j = row.corners
            actual = (static[j] - points[:, i]) @ group.axis - 0.02
            assert np.all(actual >= row.quadratic_lower(times, raw) - 2e-12)


def test_fixed_input_hold_uses_its_own_local_bounds():
    shapes, drives = [Rectangle()] * 2, [DifferentialDrive()] * 2
    states = [State(-1.2, -0.3, 0.4, 0.3, -0.17), State(1.7, 0.8, -0.2, 0.25, 0.09)]
    commands = [np.array([0.2, -0.1]), np.array([-0.15, 0.08])]
    fixed = [InputBox(command, command) for command in commands]
    group = frozen_axis_cycle_rows(states, shapes, drives, [0.8, 0.6], 0.02, 0.06, fixed)
    larger = frozen_axis_cycle_rows(
        states, shapes, drives, [0.8, 0.6], 0.02, 0.06, [net_box(drives[0])] * 2
    )
    assert all(a <= b for a, b in zip(group.jerk_bounds, larger.jerk_bounds, strict=True))
    times = np.linspace(0, group.dt, 1001)
    points = [
        independent_held_points(state, shape, command, times)
        for state, shape, command in zip(states, shapes, commands, strict=True)
    ]
    raw = [
        drive.raw_control(state.nu, command)
        for drive, state, command in zip(drives, states, commands, strict=True)
    ]
    for row in group.rows:
        i, j = row.corners
        actual = (points[1][:, j] - points[0][:, i]) @ group.axis - 0.02
        assert np.all(actual >= row.quadratic_lower(times, raw) - 2e-12)


def test_static_corner_disjunction_covers_the_complete_rectangle():
    robot, rack = Rectangle(), Rectangle(1.0, 0.8)
    drive = DifferentialDrive()
    # The robot center faces a rack corner beyond both finite-face spans.
    states = [State(1.7, 1.6, 0.4, 0.1, 0.05), State(0, 0, 0)]
    groups = [
        frozen_axis_cycle_rows(
            states,
            [robot, rack],
            [drive] * 2,
            axis,
            0.02,
            0.02,
            [net_box(drive), None],
            static_second=True,
        )
        for axis in sat_axes(states)
    ]
    assert any(group.admissible for group in groups)
    raw = [drive.raw_control(states[0].nu, [0.0, 0.0]), np.zeros(2)]
    certified = [
        group
        for group in groups
        if group.admissible and min(row.residual(raw) for row in group.rows) >= 0
    ]
    assert certified
    times = np.linspace(0, 0.02, 1001)
    moving = independent_held_points(states[0], robot, [0, 0], times)
    fixed = rack.corners(states[1].q)
    for group in certified:
        assert len(group.rows) == 4 and all(np.all(row.gains[1] == 0) for row in group.rows)
        all_gaps = (fixed[None, None, :, :] - moving[:, :, None, :]) @ group.axis - 0.02
        assert all_gaps.min() >= -1e-12
        full = frozen_axis_cycle_rows(
            states,
            [robot, rack],
            [drive] * 2,
            group.axis,
            0.02,
            0.02,
            [net_box(drive), InputBox([0, 0], [0, 0])],
        )
        assert full.admissible
        for row in group.rows:
            equivalents = [
                candidate for candidate in full.rows if candidate.corners[0] == row.corners[0]
            ]
            assert row.h == pytest.approx(min(candidate.h for candidate in equivalents))


def test_frozen_axis_jets_match_python_and_jit_vertex_derivatives(monkeypatch):
    from python_sim.core._jit_vertex_rows import vertex_rows

    states = [State(-1.2, -0.3, 0.4, 0.3, -0.17), State(1.7, 0.8, -0.2, 0.25, 0.09)]
    shapes, drives = [Rectangle()] * 2, [DifferentialDrive()] * 2
    axis = np.array([0.8, 0.6])
    group = frozen_axis_cycle_rows(
        states, shapes, drives, axis, 0.02, 0.02, [net_box(drives[0])] * 2
    )
    assert group.admissible
    jets = [drive.kinematics(state) for drive, state in zip(drives, states, strict=True)]
    args = (
        np.array([state.q for state in states]),
        np.array([[shape.half_length, shape.half_width] for shape in shapes]),
        *[np.array([jet[k] for jet in jets]) for k in range(3)],
        axis,
        0.02,
        np.array([0.5, 0.9, 1e-4, 2.0, -1.0]),
    )
    python_vertex_rows = getattr(vertex_rows, "py_func", vertex_rows)
    implementations = [python_vertex_rows]
    if vertex_rows is not python_vertex_rows:
        implementations.append(vertex_rows)
    for implementation in implementations:
        reference = implementation(*args)
        for row, packed in zip(group.rows, reference, strict=True):
            np.testing.assert_allclose([row.h, row.hdot, row.lf2], packed[:3], atol=1e-12)
            np.testing.assert_allclose(row.gains.ravel(), packed[5:], atol=1e-12)


def test_rigid_transform_and_axis_flip_keep_rows_and_controls():
    states = [State(-1.2, -0.3, 0.4, 0.3, -0.17), State(1.7, 0.8, -0.2, 0.25, 0.09)]
    shapes, drives = [Rectangle()] * 2, [DifferentialDrive()] * 2
    boxes, axis = [net_box(drives[0])] * 2, np.array([0.8, 0.6])
    original = frozen_axis_cycle_rows(states, shapes, drives, axis, 0.02, 0.02, boxes)
    flipped = frozen_axis_cycle_rows(states, shapes, drives, -axis, 0.02, 0.02, boxes)
    for angle in (math.pi / 6, 1.2, -0.8):
        c, s = math.cos(angle), math.sin(angle)
        rotation, translation = np.array([[c, -s], [s, c]]), np.array([3.1, -1.9])
        moved = [
            replace(
                state,
                x=float((rotation @ state.q[:2] + translation)[0]),
                y=float((rotation @ state.q[:2] + translation)[1]),
                theta=state.theta + angle,
            )
            for state in states
        ]
        transformed = frozen_axis_cycle_rows(
            moved, shapes, drives, rotation @ axis, 0.02, 0.02, boxes
        )
        for candidate in (flipped, transformed):
            assert candidate.admissible == original.admissible
            for a, b in zip(original.rows, candidate.rows, strict=True):
                np.testing.assert_allclose(
                    [a.h, a.hdot, a.lf2, a.drift], [b.h, b.hdot, b.lf2, b.drift], atol=2e-10
                )
                np.testing.assert_allclose(a.gains, b.gains, atol=2e-12)


def test_period_rows_can_use_the_existing_full_real_group_allocator():
    shape, drive = Rectangle(), DifferentialDrive()
    states = [State(-1, -0.4, 0, 0.2), State(1, 0.4, math.pi, 0.2)]
    boxes = [net_box(drive)] * 2
    group = frozen_axis_cycle_rows(states, [shape] * 2, [drive] * 2, [0, 1], 0.02, 0.02, boxes)
    raw_boxes = [
        drive.actuator_box_for_net(state, box) for state, box in zip(states, boxes, strict=True)
    ]
    allocated, accepted, pi, pj = allocate_row_group(group.rows, *raw_boxes)
    assert accepted and len(allocated) == 16
    controls = [pi.mean(axis=0), pj.mean(axis=0)]
    assert group.minimum_cycle_lower_bound(controls) >= -1e-12


def test_inflation_is_never_refunded_by_the_period_module():
    shape, drive = Rectangle(), DifferentialDrive()
    states = [State(-1, -0.4, 0), State(1, 0.4, math.pi)]
    arguments = (states, [shape] * 2, [drive] * 2, [0, 1])
    nominal = frozen_axis_cycle_rows(*arguments, 0.02, 0.02, [net_box(drive)] * 2)
    inflated = frozen_axis_cycle_rows(*arguments, 0.02 + 2 * 0.01, 0.02, [net_box(drive)] * 2)
    for a, b in zip(nominal.rows, inflated.rows, strict=True):
        assert a.h - b.h == pytest.approx(0.02)
        assert b.drift <= a.drift


def row_numeric_values(row):
    return np.r_[
        row.h,
        row.hdot,
        row.lf2,
        row.drift,
        row.required_acceleration,
        row.gains.ravel(),
    ]


def assert_same_cycle_rows(first, second):
    assert first.admissible == second.admissible
    assert first.static_second == second.static_second
    assert first.minimum_h == pytest.approx(second.minimum_h, abs=2e-12)
    np.testing.assert_allclose(first.axis, second.axis, atol=1e-12)
    np.testing.assert_allclose(first.jerk_bounds, second.jerk_bounds, atol=1e-12)
    np.testing.assert_allclose(
        first.residual_transport_rates, second.residual_transport_rates, atol=1e-12
    )
    assert first.acceleration_error == pytest.approx(second.acceleration_error)
    assert len(first.rows) == len(second.rows)
    assert len(first.diagnostics) == len(second.diagnostics)
    for a, b in zip(first.rows, second.rows, strict=True):
        assert a.corners == b.corners
        np.testing.assert_allclose(row_numeric_values(a), row_numeric_values(b), atol=2e-10)
    for a, b in zip(first.diagnostics, second.diagnostics, strict=True):
        assert a.corners == b.corners and a.reason == b.reason
        np.testing.assert_allclose([a.h, a.hdot], [b.h, b.hdot], atol=1e-12)


@pytest.mark.skipif(not acceleration.AVAILABLE, reason="Optional Numba is unavailable")
@pytest.mark.parametrize("static_second", [False, True])
def test_batch_jit_jets_and_numeric_cycle_rows_match_independent_python_reference(
    monkeypatch, static_second
):
    from python_sim.core._jit_sampled_separation import cycle_rows, vertex_jets

    monkeypatch.setattr(sampled_separation, "SAMPLED_NUMBA_ENABLED", False)
    rng = np.random.default_rng(81931)
    for dt in (0.02, 0.05, 0.1):
        for _ in range(8):
            angle = rng.uniform(-math.pi, math.pi)
            axis = np.array([math.cos(angle), math.sin(angle)])
            centers = [rng.uniform(-1, 1, 2), None]
            centers[1] = centers[0] + 3 * axis
            states = [
                State(*center, rng.uniform(-math.pi, math.pi), *rng.uniform(-0.6, 0.6, 2))
                for center in centers
            ]
            if static_second:
                states[1] = replace(states[1], v=0.0, omega=0.0)
            shapes = [Rectangle(*rng.uniform(0.2, 0.65, 2)) for _ in range(2)]
            drives = [
                DifferentialDrive(
                    DriveParameters(
                        b_v=rng.uniform(0.9, 1.3),
                        b_omega=rng.uniform(0.9, 1.3),
                        residual_v_bound=0.03,
                        residual_omega_bound=0.08,
                    )
                )
                for _ in range(2)
            ]
            boxes = [net_box(drives[0]), None if static_second else net_box(drives[1])]
            original = frozen_axis_cycle_rows(
                states, shapes, drives, axis, 0.02, dt, boxes, static_second=static_second
            )
            assert original.admissible
            args = (
                np.array([state.as_array() for state in states]),
                np.array([[shape.half_length, shape.half_width] for shape in shapes]),
                np.array(
                    [drive.damping(state.nu) for drive, state in zip(drives, states, strict=True)]
                ),
                np.array([drive.parameters.gains for drive in drives]),
                original.axis,
            )
            independent_jets = np.array(
                [
                    [
                        np.r_[p, v, f, g]
                        for p, v, f, g in sampled_separation._vertex_jets(s, r, d, original.axis)
                    ]
                    for s, r, d in zip(states, shapes, drives, strict=True)
                ]
            )
            python_vertex_jets = getattr(vertex_jets, "py_func", vertex_jets)
            implementations = [python_vertex_jets]
            if vertex_jets is not python_vertex_jets:
                implementations.append(vertex_jets)
            for implementation in implementations:
                np.testing.assert_allclose(implementation(*args), independent_jets, atol=2e-12)
            packed, corners, codes, minimum_h = cycle_rows(
                *args,
                0.02,
                dt,
                original.acceleration_error,
                sum(original.jerk_bounds) + sum(original.residual_transport_rates),
                static_second,
            )
            assert not codes.any()
            assert minimum_h == pytest.approx(original.minimum_h, abs=2e-12)
            for row, values, pair in zip(original.rows, packed, corners, strict=True):
                assert tuple(pair) == row.corners
                np.testing.assert_allclose(values, row_numeric_values(row), atol=2e-10)
            monkeypatch.setattr(sampled_separation, "SAMPLED_NUMBA_ENABLED", True)
            compiled = frozen_axis_cycle_rows(
                states, shapes, drives, -axis, 0.02, dt, boxes, static_second=static_second
            )
            assert_same_cycle_rows(original, compiled)
            monkeypatch.setattr(sampled_separation, "SAMPLED_NUMBA_ENABLED", False)


@pytest.mark.skipif(not acceleration.AVAILABLE, reason="Optional Numba is unavailable")
@pytest.mark.parametrize("gap,velocity", [(-1 / 128, 0.0), (0.0, 0.5), (0.0, 0.0), (0.02, 0.5)])
def test_pair_and_plane_jit_dispatch_preserves_boundary_diagnostics(monkeypatch, gap, velocity):
    shape, drive, clearance = Rectangle(), DifferentialDrive(), 1 / 32
    states = [State(0, 0, 0, velocity), State(1 + clearance + gap, 0, 0)]
    wall = Wall([1, 0], shape.half_length + clearance + gap)
    arguments = (states, [shape] * 2, [drive] * 2, [1, 0], clearance, 0.02, [net_box(drive)] * 2)
    for enabled in (False, True):
        monkeypatch.setattr(sampled_separation, "SAMPLED_NUMBA_ENABLED", enabled)
        pair = frozen_axis_cycle_rows(*arguments)
        plane = wall_cycle_rows(states[0], shape, drive, wall, clearance, 0.02, net_box(drive))
        if not enabled:
            reference = pair, plane
        else:
            assert_same_cycle_rows(reference[0], pair)
            assert_same_cycle_rows(reference[1], plane)


@pytest.mark.parametrize("dt", [0.02, 0.05, 0.1])
def test_infinite_wall_cycle_covers_all_vertices_orientations_and_residuals(dt):
    shape = Rectangle(0.45, 0.27)
    drive = DifferentialDrive(DriveParameters(residual_v_bound=0.03, residual_omega_bound=0.08))
    rng, times = np.random.default_rng(18791), np.linspace(0, dt, 601)
    box = net_box(drive)
    for angle in (0.0, 0.3, math.pi / 2, -1.1):
        normal = np.array([math.cos(angle), math.sin(angle)])
        tangent = np.array([-normal[1], normal[0]])
        theta = angle + 0.37
        support = np.max(shape.corners([0, 0, theta]) @ normal)
        center = (2.2 - 0.02 - support - 0.018) * normal + 2.6 * tangent
        state = State(*center, theta, 0.35, -0.1)
        wall = Wall(normal, 2.2)
        group = wall_cycle_rows(state, shape, drive, wall, 0.02, dt, box)
        assert group.admissible and len(group.rows) == 4
        assert group.jerk_bounds[1] == group.residual_transport_rates[1] == 0.0
        assert group.acceleration_error <= 0.03 + shape.radius * 0.08
        assert group.acceleration_error == max(row.acceleration_error for row in group.rows)
        assert group.residual_transport_rates[0] > 0
        for _ in range(12):
            command = rng.uniform(box.lower, box.upper)
            raw = [drive.raw_control(state.nu, command), np.zeros(2)]
            for rv in (-0.03, 0.03):
                for rw in (-0.08, 0.08):
                    points = independent_held_points(state, shape, command + [rv, rw], times)
                    for row in group.rows:
                        assert row.corners == (row.corners[0], -1)
                        assert np.all(row.gains[1] == 0)
                        actual = (
                            wall.offset / np.linalg.norm(wall.normal)
                            - points[:, row.corners[0]] @ group.axis
                            - 0.02
                        )
                        assert np.all(actual >= row.quadratic_lower(times, raw) - 2e-12)
                        if row.residual(raw) >= 0:
                            assert row.minimum_cycle_lower_bound(raw) >= -1e-12
                            assert actual.min() >= -1e-12


def test_wall_cycle_rejects_endpoint_only_braking_with_an_unsafe_interior():
    shape = Rectangle()
    drive = DifferentialDrive(DriveParameters(a_min=-100.0, a_max=100.0))
    state, clearance, dt = State(0, 0, 0, 1), 0.02, 0.1
    wall = Wall([1, 0], shape.half_length + clearance + 0.01)
    endpoint_command = np.array([-18.0, 0.0])
    group = wall_cycle_rows(
        state, shape, drive, wall, clearance, dt, InputBox(endpoint_command, endpoint_command)
    )
    assert group.admissible
    leading = [row for row in group.rows if row.corners[0] & 1]
    assert all(row.required_acceleration == pytest.approx(50.0) for row in leading)
    raw = [drive.raw_control(state.nu, endpoint_command), np.zeros(2)]
    assert max(row.residual(raw) for row in leading) < -31.9
    times = np.linspace(0, dt, 10001)
    points = independent_held_points(state, shape, endpoint_command, times)
    actual = wall.offset - points[:, 1] @ wall.normal - clearance
    assert actual[-1] == pytest.approx(0.0, abs=1e-12)
    assert actual.min() < -0.017


def test_infinite_wall_certificate_respects_rigid_transforms_and_plane_normalization():
    state, shape, drive = State(0.2, -0.1, 0.4, 0.3, -0.17), Rectangle(), DifferentialDrive()
    wall, box = Wall([0.8, 0.6], 1.4), net_box(drive)
    original = wall_cycle_rows(state, shape, drive, wall, 0.02, 0.05, box)
    assert original.admissible
    for angle in (math.pi / 6, -1.2):
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        translation = np.array([3.1, -1.9])
        point, normal = rotation @ state.q[:2] + translation, rotation @ wall.normal
        moved = replace(state, x=point[0], y=point[1], theta=state.theta + angle)
        transformed = wall_cycle_rows(
            moved,
            shape,
            drive,
            Wall(normal, wall.offset + normal @ translation),
            0.02,
            0.05,
            box,
        )
        # The wall axis rotates, while all scalar rows remain unchanged.
        for first, second in zip(original.rows, transformed.rows, strict=True):
            np.testing.assert_allclose(
                row_numeric_values(first), row_numeric_values(second), atol=2e-10
            )
    scale = 1 + 5e-11
    equivalent = wall_cycle_rows(
        state, shape, drive, Wall(scale * wall.normal, scale * wall.offset), 0.02, 0.05, box
    )
    assert_same_cycle_rows(original, equivalent)


@pytest.mark.parametrize("e_v,e_omega", [(0.0, 0.0), (0.02, 0.03)])
def test_initial_observation_error_needs_a_full_hold_transport_envelope(e_v, e_omega):
    shape, dt, e_theta = Rectangle(), 0.02, math.radians(1.5)
    nominal = State(0, 0, 0, 0.6, 0.0)
    actual = replace(nominal, theta=e_theta, v=nominal.v + e_v, omega=e_omega)
    command, times = np.array([0.0, 0.0]), np.linspace(0, dt, 1001)
    nominal_points = independent_held_points(nominal, shape, command, times)
    actual_points = independent_held_points(actual, shape, command, times)
    error = np.linalg.norm(actual_points - nominal_points, axis=-1)
    rho_initial = 2 * shape.radius * math.sin(e_theta / 2)
    rho_hold = (
        rho_initial
        + e_v * dt
        + nominal.v * e_theta * dt
        + shape.radius * e_omega * dt
        + 0.5 * nominal.v * e_omega * dt**2
    )
    assert error[0].max() == pytest.approx(rho_initial)
    assert error[-1].max() > rho_initial
    assert error.max() <= rho_hold + 1e-12
    assert nominal.v * e_theta * dt == pytest.approx(0.0003141592653589793)


@pytest.mark.parametrize("global_flag,sampled_flag", [("0", "1"), ("1", "0"), ("1", "1")])
def test_sampled_backend_requires_explicit_opt_in_and_respects_global_disable(
    global_flag, sampled_flag
):
    if global_flag == "1" and not acceleration.AVAILABLE:
        pytest.skip("Optional Numba is unavailable")
    env = os.environ.copy()
    env["AMR_NUMBA"], env["AMR_SAMPLED_NUMBA"] = global_flag, sampled_flag
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from python_sim.core.sampled_separation import environment; "
            "print(json.dumps(environment()))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    import json

    metadata = json.loads(result.stdout)
    enabled = global_flag == sampled_flag == "1" and os.environ.get("NUMBA_DISABLE_JIT") != "1"
    assert metadata == {
        "requested": sampled_flag,
        "enabled": enabled,
        "kernel_backend": "numba" if enabled else "python",
        "fastmath": False,
    }
