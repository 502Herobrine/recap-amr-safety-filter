"""Candidate-mode provenance and disabled-path protection for terminal factors."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim.benchmarks import fleet
from python_sim.benchmarks.terminal_recovery import (
    _constraint_options_for_modes,
)
from python_sim.core.exact_hold import F1PlantObservation
from python_sim.core.execution_contract import SynchronousExecutionContract
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

SOURCE = Path(__file__).resolve().parents[1]
CANDIDATE = SOURCE.parent


def configuration():
    config = json.loads(
        (SOURCE / "tests/fixtures/terminal_reference_stop_configuration.json").read_text(
            encoding="utf-8"
        )
    )
    name = "full_sampled_hold_continuation_pair_static_finite_reference_stop_terminal_core"
    config["method"] = {"name": name, **deepcopy(METHOD_FIXTURES[name])}
    return config


def test_actual_plant_mode_rebinding_preserves_state_identity_and_exact_HOLD_qualification():
    _, controller, _, _ = fleet.setup(configuration())
    states = [
        State(
            3.1561163381830095, -0.04639045293289961, -1.0348349969013102, 0, -0.39155948279568126
        ),
        State(-3.2, 0, np.pi, 0, 0),
    ]
    original_modes = [MotionMode.CRUISE, MotionMode.YIELD_HOLD]
    candidate_modes = [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD]
    epoch = 1857
    contract = SynchronousExecutionContract(
        (epoch, epoch), (epoch * 0.02, epoch * 0.02), (epoch * 0.02, epoch * 0.02), (0.02, 0.02)
    )
    plant = F1PlantObservation.capture(
        controller, states, original_modes, epoch=epoch, execution_contract=contract
    )
    original = {"plant_observation": plant, "observation_epoch": epoch, "pair_axis_history": None}
    changed = _constraint_options_for_modes(original, candidate_modes)
    assert original["plant_observation"] is plant and plant.modes == tuple(original_modes)
    assert changed["plant_observation"].modes == tuple(candidate_modes)
    assert all(a is b for a, b in zip(changed["plant_observation"].states, states, strict=True))
    assert changed["plant_observation"].execution_contract is contract
    snapshot = controller.constraints(states, candidate_modes, {(0, 1): 0.5}, **changed)
    assert snapshot.exact_hold_context.qualified == (False, True)
    assert snapshot.exact_hold_context.reasons[1] == "qualified_exact_plant_hold"
    mismatch = controller.constraints(states, candidate_modes, {(0, 1): 0.5}, **original)
    assert not any(mismatch.exact_hold_context.qualified)
    assert set(mismatch.exact_hold_context.reasons) == {"plant_mode_binding_mismatch"}
