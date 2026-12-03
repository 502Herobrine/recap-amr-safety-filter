"""Complete branch selection uses both original QP targets and stable order."""
from types import SimpleNamespace

import numpy as np
import pytest

import python_sim.controller as module
from python_sim.benchmarks.world import CorridorWorld
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.decoupled_responsibility import RobustnessBounds
from python_sim.core.lexicographic_hocbf_qp import QPParameters
from python_sim.core.sampled_constraints import CycleChoice, pair_candidate_cost
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters, GeometryParameters, HOCBFEvaluation, PairBranch, ParallelParameters, Rectangle,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def fixture(monkeypatch, drifts, count=2):
    controller = DistributedSafetyFilter(
        world=CorridorWorld(-4, 4, 4), drives=[DifferentialDrive() for _ in range(count)],
        shapes=[Rectangle() for _ in range(count)], keep_separation_branch=True,
        enforce_parallel=False, prefer_sat=True,
        geometry=GeometryParameters(), braking=BrakingParameters(), parallel=ParallelParameters(),
        stopping=StoppingParameters(), qp=QPParameters(), robustness=RobustnessBounds(),
    )
    branches = tuple(PairBranch(label, (HOCBFEvaluation(
        1., 0., 0., psi, drift, np.array([[1., 0.], [1., 0.]])),))
        for label, drift, psi in drifts)
    monkeypatch.setattr(module, "iter_certified_pair_branches", lambda *a, **k: iter(branches))
    states = [State(x, y, 0 if i == 0 else np.pi, 0, 0)
              for i, (x, y) in enumerate(zip(np.linspace(-3, 3, count), np.linspace(-.2, .2, count)))]
    return controller, states, [MotionMode.CRUISE] * count


def test_selects_smallest_joint_qp_cost_even_when_sat_is_accepted(monkeypatch):
    controller, states, modes = fixture(monkeypatch, [("sat", -2., 1.), ("tangent", 0., .2)])
    filtered = controller.filter(states, modes, [np.zeros(2)] * 2)
    assert filtered.selected_branches[0, 1] == "tangent"
    assert filtered.branch_admitted[0, 1]
    assert all(solution.tier == 1 and solution.objective == 0 for solution in filtered.solutions)
    assert all(allocation.interval.feasible for allocation in filtered.group_allocations[0, 1])


@pytest.mark.parametrize("prefer_sat", [False, True])
def test_exact_cost_ties_retain_candidate_order(monkeypatch, prefer_sat):
    controller, states, modes = fixture(monkeypatch, [("sat", 0., .1), ("tangent", 0., 10.)])
    controller.prefer_sat = prefer_sat
    for _ in range(3):
        filtered = controller.filter(states, modes, [np.zeros(2)] * 2)
        assert filtered.selected_branches[0, 1] == "sat"
        assert sum(solution.objective for solution in filtered.solutions) == 0


def test_nonadmitted_branch_cannot_displace_an_accepted_branch(monkeypatch):
    controller, states, modes = fixture(monkeypatch, [("sat", -1000., 20.), ("tangent", 0., .1)])
    filtered = controller.filter(states, modes, [np.zeros(2)] * 2)
    assert filtered.selected_branches[0, 1] == "tangent"
    assert filtered.branch_admitted[0, 1]
    assert all(solution.tier == 1 for solution in filtered.solutions)


def test_both_local_ends_select_same_branch_with_same_joint_targets(monkeypatch):
    controller, states, modes = fixture(monkeypatch, [("sat", -2., 1.), ("tangent", 0., .2)])
    targets = [np.array([.1, .2]), np.array([.3, -.2])]
    snapshots = [controller.constraints(states, modes, local_index=i,
                 nominal_controls=targets, references=[(.35, 0.)] * 2) for i in (0, 1)]
    assert snapshots[0].selected_branches == snapshots[1].selected_branches == {(0, 1): "tangent"}
    for side in (0, 1):
        for a, b in zip(snapshots[0].rows[side], snapshots[1].rows[side], strict=True):
            np.testing.assert_array_equal(a.normal, b.normal)
            assert a.offset == b.offset


def test_local_ends_keep_preceding_pair_rows_for_three_robot_branch_costs(monkeypatch):
    controller, states, modes = fixture(monkeypatch, [("sat", -2., 1.)], count=3)
    targets = [np.zeros(2)] * 3
    full = controller.constraints(states, modes, nominal_controls=targets)
    assert full.branch_admitted[1, 2]
    for owner in range(3):
        local = controller.constraints(states, modes, local_index=owner, nominal_controls=targets)
        assert local.selected_branches == full.selected_branches
        assert local.branch_admitted == full.branch_admitted
        for index in range(3):
            for expected, actual in zip(full.rows[index], local.rows[index], strict=True):
                np.testing.assert_array_equal(actual.normal, expected.normal)
                assert actual.offset == expected.offset


def test_actual_period_rejection_excludes_an_affine_feasible_candidate(monkeypatch):
    controller, states, modes = fixture(monkeypatch, [("sat", 0., 1.)])
    snapshot = controller.constraints(states, modes)
    controller.sampled_separation = True
    cycle = CycleChoice(SimpleNamespace(admissible=True,
                        minimum_cycle_lower_bound=lambda controls: -.001), True)
    admitted, cost = pair_candidate_cost(controller, (0, 1), states, snapshot.boxes,
        snapshot.rows, (), cycle, {}, snapshot.brake_inputs, [np.zeros(2)] * 2, None)
    assert not admitted
    assert np.isinf(cost)
