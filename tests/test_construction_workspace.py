"""Preserve original cycle numerics and retained snapshots across arena reuse."""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from python_sim.core._constraint_rows import ConstructionRows, row_arrays
from python_sim.core._construction_workspace import ConstructionWorkspace
from python_sim.core._polytope import feasible_polygon
from python_sim.core.sampled_separation import (
    CycleSeparationRow,
    frozen_axis_cycle_rows,
    wall_cycle_rows,
)
from python_sim.core.smooth_sat_cbf import Rectangle, Wall
from python_sim.core.types import AffineConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


def assert_exact_cycle(first, second):
    assert first.axis.tobytes() == second.axis.tobytes()
    assert first.admissible == second.admissible
    assert first.diagnostics == second.diagnostics
    assert first.minimum_h == second.minimum_h
    assert first.jerk_bounds == second.jerk_bounds
    assert first.residual_transport_rates == second.residual_transport_rates
    assert len(first.rows) == len(second.rows)
    for actual, expected in zip(first.rows, second.rows, strict=True):
        assert type(actual) is type(expected) is CycleSeparationRow
        for field in fields(CycleSeparationRow):
            a, b = getattr(actual, field.name), getattr(expected, field.name)
            if field.name == "gains":
                assert a.shape == b.shape and a.tobytes() == b.tobytes()
                assert not a.flags.writeable
            elif field.name == "corners":
                assert a == b
            else:
                assert np.float64(a).tobytes() == np.float64(b).tobytes(), field.name


def workspace_for(drives):
    return ConstructionWorkspace(SimpleNamespace(drives=drives, walls=(), obstacles=()))


@pytest.mark.parametrize("static_second", (False, True))
def test_preallocated_cycle_batches_preserve_original_binary64_rows(static_second):
    rng = np.random.default_rng(62037)
    shapes = [Rectangle(), Rectangle(0.7, 0.26)]
    drives = [DifferentialDrive(), DifferentialDrive(DriveParameters(b_v=0.8))]
    boxes = [
        InputBox(-drive.parameters.net_limits, drive.parameters.net_limits) for drive in drives
    ]
    workspace = workspace_for(drives)
    for _ in range(40):
        states = [
            State(*rng.normal(size=3), *rng.uniform(-0.8, 0.8, size=2)),
            State(5.0 + rng.normal(), rng.normal(), rng.normal(), 0.0, 0.0)
            if static_second
            else State(
                5.0 + rng.normal(), rng.normal(), rng.normal(), *rng.uniform(-0.8, 0.8, size=2)
            ),
        ]
        axis = rng.normal(size=2)
        axis /= np.linalg.norm(axis)
        expected = frozen_axis_cycle_rows(
            states,
            shapes,
            drives,
            axis,
            0.02,
            0.02,
            [boxes[0], None if static_second else boxes[1]],
            static_second,
        )
        workspace.begin()
        try:
            actual = frozen_axis_cycle_rows(
                states,
                shapes,
                drives,
                axis,
                0.02,
                0.02,
                [boxes[0], None if static_second else boxes[1]],
                static_second,
                workspace=workspace,
            )
        finally:
            workspace.end()
        assert_exact_cycle(actual, expected)


@pytest.mark.parametrize("gap,velocity", ((0.8, 0.3), (0.0, -0.2), (-0.1, 0.1)))
def test_preallocated_plane_rows_keep_original_boundary_diagnostics(gap, velocity):
    shape, drive = Rectangle(), DifferentialDrive()
    state = State(0.0, 0.0, 0.0, velocity, 0.0)
    wall = Wall([1, 0], shape.half_length + 0.02 + gap)
    box = InputBox(-drive.parameters.net_limits, drive.parameters.net_limits)
    expected = wall_cycle_rows(state, shape, drive, wall, 0.02, 0.02, box)
    workspace = workspace_for([drive])
    workspace.begin()
    try:
        actual = wall_cycle_rows(state, shape, drive, wall, 0.02, 0.02, box, workspace=workspace)
    finally:
        workspace.end()
    assert_exact_cycle(actual, expected)


def test_period_workspace_keeps_retained_certificates_and_distinct_period_bounds():
    drives, shapes = [DifferentialDrive()] * 2, [Rectangle()] * 2
    states = [State(0, 0, 0.4, 0.2, 0.3), State(3, 1, -0.2, 0.4, -0.1)]
    boxes = [
        InputBox(-drive.parameters.net_limits, drive.parameters.net_limits) for drive in drives
    ]
    workspace = workspace_for(drives)
    reference = frozen_axis_cycle_rows(states, shapes, drives, [1, 0], 0.02, 0.02, boxes)
    workspace.begin()
    try:
        retained = frozen_axis_cycle_rows(
            states, shapes, drives, [1, 0], 0.02, 0.02, boxes, workspace=workspace
        )
        later = frozen_axis_cycle_rows(
            states, shapes, drives, [1, 0], 0.02, 0.05, boxes, workspace=workspace
        )
        frozen_axis_cycle_rows(
            states, shapes, drives, [0, 1], 0.02, 0.02, boxes, workspace=workspace
        )
    finally:
        workspace.end()
    assert_exact_cycle(retained, reference)
    expected_later = frozen_axis_cycle_rows(states, shapes, drives, [1, 0], 0.02, 0.05, boxes)
    assert_exact_cycle(later, expected_later)


def test_preallocated_rows_keep_complete_candidate_prefix_and_detached_snapshot():
    initial = [
        AffineConstraint([1, 0], 0.3, "first", "wall"),
        AffineConstraint([0, 1], 0.4, "second", "wall"),
    ]
    branch = [AffineConstraint([-1, 0], 0.2, "branch")]
    endpoint = [AffineConstraint([0, -1], 0.1, "endpoint")]
    buffer = ConstructionRows(16)
    buffer.extend(initial)
    prefix = buffer.prefix()
    complete = buffer + branch + endpoint
    expected = [*initial, *branch, *endpoint]
    box = InputBox([-1, -1], [1, 1])
    assert np.array_equal(feasible_polygon(box, complete), feasible_polygon(box, expected))
    normals, offsets = row_arrays(complete)
    assert normals.tobytes() == np.asarray([row.normal for row in expected]).tobytes()
    assert offsets.tobytes() == np.asarray([row.offset for row in expected]).tobytes()
    buffer.extend(branch)
    snapshot = buffer.snapshot()
    saved = tuple(array.tobytes() for array in row_arrays(snapshot))
    assert len(prefix) == 2
    assert tuple(array.tobytes() for array in row_arrays(prefix)) == tuple(
        array.tobytes() for array in row_arrays(initial)
    )
    buffer.reset().extend(endpoint)
    assert tuple(array.tobytes() for array in row_arrays(snapshot)) == saved
    assert buffer.growth_count == 0


def test_saved_prefix_candidates_never_overwrite_later_accepted_rows():
    first, second = AffineConstraint([1, 0], 0.4, "first"), AffineConstraint([0, 1], 0.3, "second")
    accepted, candidate = (
        AffineConstraint([-1, 0], 0.2, "accepted"),
        AffineConstraint([0, -1], 0.1, "candidate"),
    )
    buffer = ConstructionRows(8)
    buffer.extend([first, second])
    prefix, early = buffer.prefix(), buffer + [candidate]
    buffer.append(accepted)
    candidate_normals, candidate_offsets = row_arrays(prefix + [candidate])
    assert np.array_equal(candidate_normals, [first.normal, second.normal, candidate.normal])
    assert np.array_equal(candidate_offsets, [first.offset, second.offset, candidate.offset])
    assert [row.label for row in early] == ["first", "second", "candidate"]
    snapshot = buffer.snapshot()
    actual_normals, actual_offsets = row_arrays(snapshot)
    assert np.array_equal(actual_normals, [row.normal for row in snapshot])
    assert np.array_equal(actual_offsets, [row.offset for row in snapshot])
    assert snapshot[-1].label == "accepted"
    buffer.reset()
    with pytest.raises(RuntimeError, match="prefix expired"):
        row_arrays(early)


def test_custom_damping_retains_original_period_generation():
    shape = Rectangle()
    drive = DifferentialDrive(damping=lambda nu: np.array([-0.1 * nu[0], -0.2 * nu[1]]))
    states = [State(0, 0, 0.2, 0.3, 0.1), State(3, 1, -0.1, 0.2, 0.4)]
    box = InputBox(-drive.parameters.net_limits, drive.parameters.net_limits)
    expected = frozen_axis_cycle_rows(
        states, [shape] * 2, [drive] * 2, [1, 0], 0.02, 0.02, [box] * 2
    )
    workspace = workspace_for([drive] * 2)
    workspace.begin()
    try:
        actual = frozen_axis_cycle_rows(
            states, [shape] * 2, [drive] * 2, [1, 0], 0.02, 0.02, [box] * 2, workspace=workspace
        )
    finally:
        workspace.end()
    assert_exact_cycle(actual, expected)
