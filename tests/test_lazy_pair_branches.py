"""Lazy construction preserves the existing certificates and selection conditions."""

import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.core import smooth_sat_cbf as cbf
from python_sim.core.decoupled_responsibility import allocate_row_group
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def _fixture():
    states = [State(-1, -0.35, 0.02, 0.2, 0.03), State(1, 0.35, math.pi + 0.02, 0.2, -0.02)]
    shapes, drives = [cbf.Rectangle()] * 2, [DifferentialDrive()] * 2
    walls = [cbf.Wall([0, 1], 0.8, "north"), cbf.Wall([0, -1], 0.8, "south")]
    return states, shapes, drives, walls


def _pack(row):
    return np.r_[row.h, row.hdot, row.lf2, row.psi1, row.drift, row.gains.ravel()]


def _assert_same_groups(expected, actual, *, atol=2e-11):
    assert [branch.label for branch in actual] == [branch.label for branch in expected]
    for first, second in zip(expected, actual, strict=True):
        assert len(first.rows) == len(second.rows) == (1 if first.label == "sat" else 16)
        for row_first, row_second in zip(first.rows, second.rows, strict=True):
            np.testing.assert_allclose(_pack(row_first), _pack(row_second), atol=atol, rtol=1e-10)


def _sat(states, shapes, drives, *, braking=cbf.BrakingParameters(), kinematics=None):
    return cbf.braking_hocbf(
        cbf.pair_geometry(states[0].q, states[1].q, *shapes),
        states,
        drives,
        braking,
        kinematics=kinematics,
    )


def _unexpected(*args, **kwargs):
    raise AssertionError("Unrequested numerical construction")


def _scores(branches, boxes, *, prefer_sat):
    """Evaluate the established controller's lexicographic ranking in full."""
    result = []
    for branch in branches:
        group, admitted, _, _ = allocate_row_group(branch.rows, *boxes)
        score = (
            admitted,
            prefer_sat and branch.label == "sat",
            min(row.drift for row in branch.rows),
            min(row.psi1 for row in branch.rows),
            min(item.interval.upper - item.interval.lower for item in group),
        )
        result.append((score, branch, group))
    return result


def test_cached_sat_is_first_without_constructing_basis_rows_or_kinematics(monkeypatch):
    states, shapes, drives, walls = _fixture()
    sat = _sat(states, shapes, drives)
    assert sat.h > 0 and sat.psi1 > 0
    for name in ("pair_geometry", "braking_hocbf", "active_wall_basis"):
        monkeypatch.setattr(cbf, name, _unexpected)
    monkeypatch.setattr(DifferentialDrive, "kinematics", _unexpected)
    candidates = cbf.iter_certified_pair_branches(
        states, shapes, drives, walls=walls, sat_evaluation=sat
    )
    first = next(candidates)
    assert first.label == "sat"
    assert first.rows == (sat,)
    assert first.rows[0] is sat
    candidates.close()


def test_uncached_sat_computes_once_and_defers_wall_basis_until_resume(monkeypatch):
    states, shapes, drives, walls = _fixture()
    original_geometry, original_basis = cbf.pair_geometry, cbf.active_wall_basis
    calls = {"geometry": 0, "basis": 0}

    def geometry(*args, **kwargs):
        calls["geometry"] += 1
        return original_geometry(*args, **kwargs)

    def basis(*args, **kwargs):
        calls["basis"] += 1
        return original_basis(*args, **kwargs)

    monkeypatch.setattr(cbf, "pair_geometry", geometry)
    monkeypatch.setattr(cbf, "active_wall_basis", basis)
    candidates = cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls)
    assert calls == {"geometry": 0, "basis": 0}
    assert next(candidates).label == "sat"
    assert calls == {"geometry": 1, "basis": 0}
    assert [branch.label for branch in candidates] == ["tangent", "normal"]
    assert calls == {"geometry": 1, "basis": 1}


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("linear", [False, True])
def test_full_groups_keep_order_and_all_existing_kernel_jets(monkeypatch, accelerated, linear):
    if accelerated and not acceleration.AVAILABLE:
        pytest.skip("Optional Numba backend unavailable")
    from python_sim.core._jit_vertex_rows import vertex_rows

    monkeypatch.setattr(acceleration, "ENABLED", accelerated)
    states, shapes, drives, walls = _fixture()
    braking = cbf.LinearBarrierParameters(k1=2.0) if linear else cbf.BrakingParameters()
    kinematics = [drive.kinematics(state) for drive, state in zip(drives, states, strict=True)]
    sat = _sat(states, shapes, drives, braking=braking, kinematics=kinematics)
    eager = cbf.certified_pair_branches(
        states, shapes, drives, braking=braking, walls=walls, kinematics=kinematics
    )
    lazy = list(
        cbf.iter_certified_pair_branches(
            states,
            shapes,
            drives,
            braking=braking,
            walls=walls,
            kinematics=kinematics,
            sat_evaluation=sat,
        )
    )
    assert isinstance(eager, list)
    assert [branch.label for branch in eager] == ["sat", "tangent", "normal"]
    _assert_same_groups(eager, lazy)
    np.testing.assert_allclose(_pack(lazy[0].rows[0]), _pack(sat), atol=1e-13)
    axes = cbf.active_wall_basis(states, shapes, walls)
    packed_braking = np.array(
        [braking.a_eff, braking.eta, braking.epsilon_h, braking.k2, braking.k1 if linear else -1]
    )
    qdot, drift, gains = (np.array([item[k] for item in kinematics]) for k in range(3))
    for branch, axis in zip(lazy[1:], axes, strict=True):
        expected = getattr(vertex_rows, "py_func", vertex_rows)(
            np.array([state.q for state in states]),
            np.array([[shape.half_length, shape.half_width] for shape in shapes]),
            qdot,
            drift,
            gains,
            axis,
            cbf.GeometryParameters().pair_clearance,
            packed_braking,
        )
        np.testing.assert_allclose(
            np.array([_pack(row) for row in branch.rows]), expected, atol=1e-12
        )


def test_resumed_cached_evaluation_reuses_sat_and_keeps_all_backup_rows(monkeypatch):
    states, shapes, drives, walls = _fixture()
    eager = cbf.certified_pair_branches(states, shapes, drives, walls=walls)
    sat = eager[0].rows[0]
    monkeypatch.setattr(cbf, "pair_geometry", _unexpected)
    _assert_same_groups(
        eager,
        list(
            cbf.iter_certified_pair_branches(
                states, shapes, drives, walls=walls, sat_evaluation=sat
            )
        ),
    )
    _assert_same_groups(
        eager, cbf.certified_pair_branches(states, shapes, drives, walls=walls, sat_evaluation=sat)
    )


@pytest.mark.parametrize("h,psi1,admitted", [(0, 0, True), (-1e-12, 0, False), (0, -1e-12, False)])
def test_cached_sat_keeps_the_original_geometric_admission(h, psi1, admitted):
    states, shapes, drives, walls = _fixture()
    sat = replace(_sat(states, shapes, drives), h=h, psi1=psi1)
    candidates = list(
        cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls, sat_evaluation=sat)
    )
    assert [branch.label for branch in candidates] == (
        ["sat", "tangent", "normal"] if admitted else ["tangent", "normal"]
    )


def test_include_sat_false_ignores_cached_sat_and_keeps_the_same_backups(monkeypatch):
    states, shapes, drives, walls = _fixture()
    sat = _sat(states, shapes, drives)
    monkeypatch.setattr(cbf, "pair_geometry", _unexpected)
    candidates = list(
        cbf.iter_certified_pair_branches(
            states, shapes, drives, walls=walls, include_sat=False, sat_evaluation=sat
        )
    )
    assert [branch.label for branch in candidates] == ["tangent", "normal"]
    assert all(len(branch.rows) == 16 for branch in candidates)


def test_backup_admission_requires_every_vertex_pair_and_both_state_conditions():
    shapes, drives = [cbf.Rectangle()] * 2, [DifferentialDrive()] * 2
    walls = [cbf.Wall([0, 1], 1.3, "north")]
    states = [State(0, 0, 0), State(0.5, 0.7, 0)]
    candidates = list(cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls))
    assert [branch.label for branch in candidates] == ["sat", "normal"]
    assert all(row.h >= 0 and row.psi1 >= 0 for row in candidates[-1].rows)
    approaching = [State(0, 0, math.pi / 2, 0.5), State(0.5, 1.1, -math.pi / 2, 0.5)]
    sat = _sat(approaching, shapes, drives)
    assert sat.h > 0 and sat.psi1 < 0
    assert list(cbf.iter_certified_pair_branches(approaching, shapes, drives, walls=walls)) == []


def test_no_active_wall_keeps_sat_only_and_no_world_axis_backup():
    states, shapes, drives, _ = _fixture()
    distant_wall = cbf.Wall([0, 1], 100, "distant")
    for walls in ((), (distant_wall,)):
        assert [
            branch.label
            for branch in cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls)
        ] == ["sat"]
        assert (
            list(
                cbf.iter_certified_pair_branches(
                    states, shapes, drives, walls=walls, include_sat=False
                )
            )
            == []
        )


def test_wall_basis_reuses_body_corners_and_keeps_semantic_ties(monkeypatch):
    states, shapes, _, walls = _fixture()
    walls += [cbf.Wall([1, 0], 100 + index, f"far_{index}") for index in range(20)]
    corners = cbf.Rectangle.corners
    count = 0

    def counted(shape, pose):
        nonlocal count
        count += 1
        return corners(shape, pose)

    monkeypatch.setattr(cbf.Rectangle, "corners", counted)
    np.testing.assert_array_equal(cbf.active_wall_basis(states, shapes, walls), [[-1, 0], [0, 1]])
    assert count == 2
    assert cbf.active_wall_basis(states, shapes, ()) is None
    assert count == 2


def test_only_complete_feasible_preferred_sat_dominates_the_original_ranking():
    states = [State(0, 0, 0), State(2, 1.2, math.pi)]
    shapes, drives = [cbf.Rectangle()] * 2, [DifferentialDrive()] * 2
    walls = [cbf.Wall([0, 1], 1.8, "north")]
    boxes = [InputBox([-1, -1], [1, 1])] * 2
    candidates = cbf.certified_pair_branches(states, shapes, drives, walls=walls)
    scored = _scores(candidates, boxes, prefer_sat=True)
    assert all(item[0][0] for item in scored)
    assert max(scored, key=lambda item: item[0])[1].label == "sat"
    first = next(cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls))
    _assert_same_groups([max(scored, key=lambda item: item[0])[1]], [first])
    unpreferred = _scores(candidates, boxes, prefer_sat=False)
    assert max(unpreferred, key=lambda item: item[0])[1].label == "tangent"


def test_geometrically_admitted_infeasible_sat_cannot_stop_backup_selection():
    states = [State(-1, -0.35, 0, 0.2), State(1, 0.35, math.pi, 0.2)]
    shapes, drives = [cbf.Rectangle()] * 2, [DifferentialDrive()] * 2
    walls = [cbf.Wall([0, 1], 0.8, "north"), cbf.Wall([0, -1], 0.8, "south")]
    boxes = [InputBox([1, 0], [1.1, 0.1])] * 2
    candidates = cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls)
    first = next(candidates)
    assert first.label == "sat" and first.rows[0].h > 0 and first.rows[0].psi1 > 0
    assert not _scores([first], boxes, prefer_sat=True)[0][0][0]
    scored = _scores([first, *candidates], boxes, prefer_sat=True)
    selected = max(scored, key=lambda item: item[0])
    assert selected[0][0]
    assert selected[1].label == "normal"


@pytest.mark.parametrize("angle", [0.3, math.pi / 6, math.pi / 2, -1.7])
@pytest.mark.parametrize("accelerated", [False, True])
def test_lazy_cached_groups_are_rigid_transform_equivariant(monkeypatch, angle, accelerated):
    if accelerated and not acceleration.AVAILABLE:
        pytest.skip("Optional Numba backend unavailable")
    monkeypatch.setattr(acceleration, "ENABLED", accelerated)
    states, shapes, drives, walls = _fixture()
    original = list(cbf.iter_certified_pair_branches(states, shapes, drives, walls=walls))
    c, s = math.cos(angle), math.sin(angle)
    rotation, translation = np.array([[c, -s], [s, c]]), np.array([2.3, -4.1])
    moved_states = [
        replace(
            state,
            x=float((rotation @ state.q[:2] + translation)[0]),
            y=float((rotation @ state.q[:2] + translation)[1]),
            theta=state.theta + angle,
        )
        for state in states
    ]
    moved_walls = [
        cbf.Wall(
            rotation @ wall.normal, wall.offset + (rotation @ wall.normal) @ translation, wall.label
        )
        for wall in reversed(walls)
    ]
    sat = _sat(moved_states, shapes, drives)
    moved = list(
        cbf.iter_certified_pair_branches(
            moved_states, shapes, drives, walls=moved_walls, sat_evaluation=sat
        )
    )
    _assert_same_groups(original, moved)
