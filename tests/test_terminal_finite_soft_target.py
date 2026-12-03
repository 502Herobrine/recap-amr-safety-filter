"""Original negative-corner capture failure: change nominal, retain hard rows."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from python_sim.benchmarks import fleet
from python_sim.benchmarks.terminal_soft_target import _wall_jets
from python_sim.benchmarks.terminal_recovery import RecoveryParameters, TerminalRecovery
from python_sim.core.exact_hold import F1PlantObservation
from python_sim.core.execution_contract import SynchronousExecutionContract
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

FIXTURES = Path(__file__).resolve().parent/'fixtures'


def test_finite_original_negative_corner_pulse_keeps_HEAD_HOLD_and_every_original_hard_row():
    config = json.loads(
        (FIXTURES / "terminal_reference_stop_configuration.json").read_text(encoding="utf-8")
    )
    name = "full_sampled_hold_continuation_pair_static_finite_terminal_core"
    config["method"] = {"name": name, **deepcopy(METHOD_FIXTURES[name])}
    config, controller, nominal, _ = fleet.setup(config)
    fixture = json.loads(
        (FIXTURES / "terminal_finite_original_epoch1219.json").read_text(encoding="utf-8")
    )
    states = [State(*row) for row in fixture["states"]]
    epoch = fixture["original_epoch"]
    modes = [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
    contract = SynchronousExecutionContract(
        (epoch, epoch), (epoch * 0.02, epoch * 0.02), (epoch * 0.02, epoch * 0.02), (0.02, 0.02)
    )
    plant = F1PlantObservation.capture(
        controller, states, modes, epoch=epoch, execution_contract=contract
    )
    params = dict(enabled=True, feasible_braking=True, interior_drift_share=False)
    old = TerminalRecovery(RecoveryParameters(**params), 2, 0.02)
    new = TerminalRecovery(RecoveryParameters(**params, finite_inward_stop_target=True), 2, 0.02)
    old.phase[0] = new.phase[0] = "brake"
    zeros = np.zeros((2, 2))
    args = (
        controller,
        states,
        config["scenario"]["goals"],
        modes,
        zeros.copy(),
        zeros.copy(),
        {(0, 1): 0.5},
        [True, True],
        nominal,
        epoch * 0.02,
    )
    before = old.apply(*args, guarded=False, observation_epoch=epoch, plant_observation=plant)
    after = new.apply(*args, guarded=False, observation_epoch=epoch, plant_observation=plant)
    assert before[0] == after[0] == [MotionMode.CRUISE, MotionMode.YIELD_HOLD]
    assert "recovery_stop_finite_inward_attempted" not in before[-1]
    assert after[-1]["recovery_stop_finite_inward_attempted"].tolist() == [True, False]
    assert after[-1]["recovery_stop_finite_inward_accepted"].tolist() == [True, False]
    assert not np.array_equal(before[2][0], after[2][0])
    assert np.array_equal(before[2][1], after[2][1])
    snapshots = [
        controller.constraints(
            states,
            result[0],
            result[3],
            observation_epoch=epoch,
            plant_observation=plant.for_modes(result[0]),
        )
        for result in (before, after)
    ]
    for a, b in zip(snapshots[0].boxes, snapshots[1].boxes, strict=True):
        assert np.array_equal(a.lower, b.lower) and np.array_equal(a.upper, b.upper)
    for a, b in zip(snapshots[0].rows, snapshots[1].rows, strict=True):
        assert len(a) == len(b)
        assert all(
            x.label == y.label and np.array_equal(x.normal, y.normal) and x.offset == y.offset
            for x, y in zip(a, b, strict=True)
        )
    assert snapshots[1].exact_hold_context.qualified == (False, True)
    filtered = controller.filter(
        states,
        after[0],
        after[2],
        after[1],
        after[3],
        observation_epoch=epoch,
        execution_contract=contract,
        plant_observation=plant.for_modes(after[0]),
    )
    assert [solution.tier for solution in filtered.solutions] == [1, 1]
    assert all(solution.maximum_slack == 0 for solution in filtered.solutions)


def test_endpoint_wall_layout_binds_initial_assertion_without_corner_jets():
    config = json.loads((FIXTURES / "terminal_reference_stop_configuration.json").read_text())
    config["method"]["sampled_wall_braking"] = True
    _, controller, _, _ = fleet.setup(config)
    fixture = json.loads((FIXTURES / "terminal_finite_original_epoch1219.json").read_text())
    states = [State(*row) for row in fixture["states"]]
    modes = [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
    snapshot = controller.constraints(states, modes, observation_epoch=fixture["original_epoch"])
    published = [row for row in snapshot.rows[0] if row.label.startswith("wall:c")
                 and row.label.removeprefix("wall:c").isdecimal()]
    assert published and all(np.array_equal(row.normal, [0, 0]) for row in published)
    assert all(
        snapshot.static_cycle_certificates[0, wall.label].endpoint_certificate is not None
        for wall in controller.walls
    )
    jets, _ = _wall_jets(controller, states, modes, snapshot, 0)
    assert jets == []


def test_endpoint_wall_braking_requires_complete_vertex_family():
    config = json.loads((FIXTURES / "terminal_reference_stop_configuration.json").read_text())
    config["method"].update(sampled_wall_braking=True, four_vertex_wall_braking=False)
    with pytest.raises(ValueError, match="requires complete sampled vertices"):
        fleet.setup(config)
