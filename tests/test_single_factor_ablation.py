"""Independent factor activation, untouched domains and genuine rejection."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import linprog

import python_sim.controller as controller_module
from python_sim.benchmarks import fleet
from python_sim.benchmarks.terminal_soft_target import _wall_jets
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core import sampled_constraints
from python_sim.core.decoupled_responsibility import allocate_row_group
from python_sim.core.smooth_sat_cbf import (
    HOCBFEvaluation,
    Rectangle,
    Wall,
    WallSamplingParameters,
    braking_hocbf,
    corner_wall_constraints,
    iter_certified_pair_branches,
    wall_geometry,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.core.types import AffineConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State
from tests.method_fixtures import METHOD_FIXTURES

FACTORS = (
    ("nonrotating", "nonrotating_braking_candidates"),
    ("four_vertex", "four_vertex_wall_braking"),
    ("static_support", "static_capability_domain"),
)


def _controller(count=2, **changes):
    options = {**METHOD_FIXTURES["full_local_static_core"], **changes}
    return fleet.make_controller(
        {"clearance_budget": {}}, CorridorWorld(-5, 5, 1.6), count, options
    )


def _rows_equal(first, second):
    assert [row.label for row in first] == [row.label for row in second]
    assert [row.family for row in first] == [row.family for row in second]
    np.testing.assert_array_equal([row.normal for row in first], [row.normal for row in second])
    np.testing.assert_array_equal([row.offset for row in first], [row.offset for row in second])


@pytest.mark.parametrize("suffix", ["core", "local"])
@pytest.mark.parametrize("name,key", FACTORS)
def test_registered_factors_change_one_key_of_the_actual_final_child(name, key, suffix):
    parent = METHOD_FIXTURES[f"full_local_static_{suffix}"]
    child = METHOD_FIXTURES[f"local_static_without_{name}_{suffix}"]
    assert child == {**parent, key: False}
    assert {k for k in child if child[k] != parent.get(k)} == {key}
    controller = fleet.make_controller(
        {"clearance_budget": {}}, CorridorWorld(-5, 5, 1.6), 2, child
    )
    assert getattr(controller, key) is False
    assert controller.sampled_separation and controller.keep_separation_branch
    assert controller.pair_braking_continuation and controller.exact_hold_responsibility
    assert controller.static_distance_parameters is not None
    assert controller.geometry.wall_clearance >= 0.02


@pytest.mark.parametrize("key", ["nonrotating_braking_candidates", "four_vertex_wall_braking"])
def test_braking_factor_rejects_nonboolean_parameters(key):
    with pytest.raises(ValueError, match=f"{key} must be (?:a )?boolean"):
        _controller(**{key: 0})




def test_nonrotating_iterator_does_not_construct_wall_basis_or_remove_sat(monkeypatch):
    import python_sim.core.smooth_sat_cbf as geometry_module

    sat = HOCBFEvaluation(0.2, 0.0, 0.0, 0.1, 0.2, np.zeros((2, 2)))

    def forbidden(*_args, **_kwargs):
        pytest.fail("disabled nonrotating braking candidate was constructed")

    monkeypatch.setattr(geometry_module, "active_wall_basis", forbidden)
    branches = list(
        iter_certified_pair_branches(
            [], [], [], sat_evaluation=sat, include_nonrotating=False
        )
    )
    assert [branch.label for branch in branches] == ["sat"]
    assert branches[0].rows == (sat,)


def test_disabled_frozen_recovery_is_skipped_before_geometry_and_keeps_period_and_b():
    controller = _controller(nonrotating_braking_candidates=False)
    static = sampled_constraints.recover_static_rectangle(
        controller, None, None, None, None, None, None, None, None
    )
    pair = sampled_constraints.recover_pair_rectangle(
        controller, None, None, None, None, None, None, None
    )
    assert static.axis_trials == pair.axis_trials == 0
    assert static.skip_reason == pair.skip_reason == "nonrotating_braking_candidates_disabled"
    assert not static.admitted and not pair.admitted
    states = [State(-1, -0.2, 0, 0.1), State(1, 0.2, math.pi, 0.1)]
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 2, observation_epoch=0)
    assert snapshot.selected_branches[0, 1] == "sat"
    choice = snapshot.pair_cycle_certificates[0, 1]
    assert len(choice.certificate.rows) == len(choice.endpoint_certificate.rows) == 16
    assert snapshot.pair_observation_context.history_status == "initial"
    assert set(snapshot.static_cycle_certificates) == {
        (robot, wall.label) for robot in range(2) for wall in controller.walls
    }


def test_saved_recovery_state_activates_factor_removal_without_transplanting_history():
    from tests.pair_recovery_fixture import pair_recovery_fixture as _fixture

    controller, states, modes, priorities = _fixture("full_local_static_local")
    on = controller.constraints(states, modes, priorities, observation_epoch=0)
    assert on.pair_recovery_choices[1, 2].admitted
    controller.nonrotating_braking_candidates = False
    off = controller.constraints(states, modes, priorities, observation_epoch=0)
    assert off.pair_recovery_choices[1, 2].skip_reason == "nonrotating_braking_candidates_disabled"
    assert not any(
        label in ("tangent", "normal") or label.startswith("frozen_")
        for label in off.selected_branches.values()
    )
    assert off.pair_observation_context.history_status == "initial"
    assert set(off.pair_cycle_certificates) == set(on.pair_cycle_certificates)
    for choice in off.pair_cycle_certificates.values():
        assert len(choice.certificate.rows) == len(choice.endpoint_certificate.rows) == 16


@pytest.mark.parametrize("assertions", [False, True])
def test_four_vertex_switch_replaces_only_braking_rows_and_keeps_original_rem(assertions):
    drive, shape = DifferentialDrive(), Rectangle()
    wall = Wall(np.array([0.0, -1.0]), 0.70, "bottom")
    state = State(0, -0.37, -0.01, 0.30, 0)
    sampling = WallSamplingParameters(state_assertions_in_qp=assertions)
    corner = corner_wall_constraints(state, drive, wall, shape, sampling=sampling)
    scalar = corner_wall_constraints(
        state, drive, wall, shape, sampling=sampling, four_vertex_braking=False
    )
    assert len(corner[0]) == len(scalar[0]) + 3
    assert scalar[0][0].label == "bottom:smooth_support"
    _rows_equal(corner[0][4:], scalar[0][1:])
    expected = braking_hocbf(wall_geometry(state.q, wall, shape), [state], [drive])
    np.testing.assert_array_equal(scalar[0][0].normal, expected.gains[0])
    assert scalar[0][0].offset == expected.drift
    assert scalar[1:] == (expected.h, expected.psi1, expected.drift)


def test_scalar_wall_jet_binds_actual_rows_and_keeps_four_vertex_period_certificate():
    controller = _controller(count=1, four_vertex_wall_braking=False)
    states = [State(0, -0.3, -0.01, 0.1)]
    snapshot = controller.constraints(states, [MotionMode.CRUISE], observation_epoch=0)
    jets, _ = _wall_jets(controller, states, [MotionMode.CRUISE], snapshot, 0)
    assert len(jets) == len(controller.walls)
    assert all(jet["key"][1] == "smooth_support" for jet in jets)
    for jet in jets:
        assert any(row is jet["row"] for row in snapshot.rows[0])
        np.testing.assert_array_equal(jet["raw_gain"], jet["row"].normal)
    for choice in snapshot.static_cycle_certificates.values():
        assert len(choice.certificate.rows) == 4


def test_capability_only_domain_retains_prior_pairs_but_cannot_approve_an_empty_actual_domain():
    controller = _controller(static_capability_domain=False)
    box = InputBox([-1, -1], [1, 1])
    wall = AffineConstraint([-1, 0], 0, "wall", "wall")
    parallel = AffineConstraint([0, 1], 1, "parallel", "parallel")
    previous_pair = AffineConstraint([-1, 0], 0.5, "pair:earlier", "vehicle")
    actual = [wall, parallel, previous_pair]
    capabilities = controller.capability_rows(actual)
    assert [row.label for row in capabilities] == ["parallel", "pair:earlier"]
    evaluation = HOCBFEvaluation(1.0, 0.0, 0.0, 1.0, -1.0, np.array([[1, 0], [1, 0]]))
    full = allocate_row_group([evaluation], box, box, static_i=actual, priority=1.0)
    ablated = allocate_row_group(
        [evaluation], box, box, static_i=actual, priority=1.0,
        capability_i=capabilities, capability_j=[],
    )
    assert full[1] and full[0][0].capacity_i == 0.0
    assert ablated[0][0].capacity_i == 0.5
    assert ablated[0][0].interval.feasible
    assert not ablated[1] and not len(ablated[2])
    actual_rows = [*actual, ablated[0][0].row_i]
    independent = linprog(
        np.zeros(2), A_ub=-np.array([row.normal for row in actual_rows]),
        b_ub=np.array([row.offset for row in actual_rows]),
        bounds=list(zip(box.lower, box.upper, strict=True)), method="highs",
    )
    assert not independent.success
    assert [row.label for row in actual] == ["wall", "parallel", "pair:earlier"]


def test_independent_support_intervals_survive_prior_and_initial_actual_rejection():
    box = InputBox([-1, -1], [1, 1])
    wall = AffineConstraint([-1, 0], 0, "wall", "wall")
    prior = AffineConstraint([-1, 0], 0.5, "pair:prior", "vehicle")
    evaluations = [
        HOCBFEvaluation(1, 0, 0, 1, drift, np.array([[1, 0], [1, 0]]))
        for drift in (-1.0, -0.5)
    ]
    group, admitted, actual_i, _ = allocate_row_group(
        evaluations, box, box, static_i=[wall, prior], priority=1.0,
        capability_i=[prior], capability_j=[],
    )
    assert all(row.interval.feasible for row in group)
    assert not admitted and not len(actual_i)
    assert group[1].capacity_i == 0.5
    impossible = AffineConstraint([0, 0], -1, "wall:impossible", "wall")
    group, admitted, actual_i, _ = allocate_row_group(
        evaluations, box, box, static_i=[impossible], capability_i=[], capability_j=[]
    )
    assert all(row.interval.feasible for row in group)
    assert not any(row.parallel_box_fallback_i or row.parallel_box_fallback_j for row in group)
    assert not admitted and not len(actual_i)
    unchanged = allocate_row_group(evaluations, box, box, static_i=[impossible])
    assert not any(row.interval.feasible for row in unchanged[0])


def test_ordinary_sampled_candidate_uses_filtered_capability_and_complete_actual_prefix(monkeypatch):
    controller = _controller(count=3, static_capability_domain=False)
    states = [State(0, 0, 0, 0.3), State(1.4, 0, math.pi, 0.3), State(-1.3, 0, 0, 0.4)]
    observations = []
    original = controller_module.allocate_row_group

    def checked(evaluations, box_i, box_j, **options):
        for suffix in ("i", "j"):
            actual = options[f"static_{suffix}"]
            capability = options[f"capability_{suffix}"]
            assert any(row.family == "wall" for row in actual)
            assert not any(row.family == "wall" for row in capability)
            assert [row.label for row in capability] == [
                row.label for row in actual if row.family != "wall"
            ]
        observations.append(options["label"])
        return original(evaluations, box_i, box_j, **options)

    monkeypatch.setattr(controller_module, "allocate_row_group", checked)
    monkeypatch.setattr(sampled_constraints, "allocate_row_group", checked)
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 3, observation_epoch=0)
    assert {"pair:0:1", "pair:0:2", "pair:1:2"} <= set(observations)
    assert all(any(row.family == "wall" for row in rows) for rows in snapshot.rows)


def test_nonredundant_period_rows_use_filtered_support_and_keep_actual_wall_rows(monkeypatch):
    controller = fleet.make_controller(
        {"clearance_budget": {}, "stopping": {"dt": 0.2}},
        CorridorWorld(-5, 5, 5),
        2,
        {**METHOD_FIXTURES["full_sampled_core"], "static_capability_domain": False},
    )
    states = [State(0, 0, 0.3, 0, -0.3), State(1.1, 0, math.pi)]
    captured = []
    original = sampled_constraints.allocate_row_group

    def checked(evaluations, box_i, box_j, **options):
        if options["label"].endswith(":cycle"):
            captured.append(
                {
                    key: tuple(value)
                    if key in ("static_i", "static_j", "capability_i", "capability_j")
                    else value
                    for key, value in options.items()
                }
            )
        return original(evaluations, box_i, box_j, **options)

    monkeypatch.setattr(sampled_constraints, "allocate_row_group", checked)
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 2)
    assert captured and snapshot.pair_cycle_certificates[0, 1].allocations
    for options in captured:
        for side in ("i", "j"):
            actual = options[f"static_{side}"]
            capability = options[f"capability_{side}"]
            assert any(row.family == "wall" for row in actual)
            assert any(row.family == "vehicle" for row in capability)
            assert [row.label for row in capability] == [
                row.label for row in actual if row.family != "wall"
            ]
    assert all(snapshot.common_feasible)


def test_recovery_and_complete_reordering_keep_same_filtered_capability_contract(monkeypatch):
    from tests.pair_recovery_fixture import pair_recovery_fixture as _fixture

    controller, states, modes, priorities = _fixture("full_local_static_local")
    controller.static_capability_domain = False
    captured = []
    original = sampled_constraints.allocate_row_group

    def checked(evaluations, box_i, box_j, **options):
        for side in ("i", "j"):
            assert options[f"capability_{side}"] == [
                row for row in options[f"static_{side}"] if row.family != "wall"
            ]
        captured.append(options["label"])
        return original(evaluations, box_i, box_j, **options)

    # Build the original immutable static prefix from the actual on controller.
    controller.static_capability_domain = True
    snapshot = controller.constraints(states, modes, priorities, observation_epoch=0)
    controller.static_capability_domain = False
    monkeypatch.setattr(sampled_constraints, "allocate_row_group", checked)
    existing = [
        [row for row in rows if not row.label.startswith("pair:")]
        for rows in snapshot.rows
    ]
    from python_sim.core.sqrt_stopping_automaton import net_input_box

    net_boxes = [
        net_input_box(state, mode, drive, controller.stopping)
        for state, mode, drive in zip(states, modes, controller.drives, strict=True)
    ]
    sampled_constraints.recover_pair_rectangle(
        controller, 1, 2, states, net_boxes, snapshot.boxes, existing, priorities[1, 2]
    )
    recovery = snapshot.pair_recovery_choices[1, 2]
    sampled_constraints._recover_complete_pair_group_order(
        controller, (1, 2), states, net_boxes, snapshot.boxes, existing,
        priorities[1, 2], recovery.branch, recovery.cycle.certificate.axis,
        "current", sampled_constraints.ConstraintTiming(False),
    )
    assert any("frozen_axis" in label for label in captured)
    assert any("complete_order" in label for label in captured)
