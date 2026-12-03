"""The accepted goal position must not reactivate an opposing position ray."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from python_sim.baselines.dmpc import DMPC, DMPCParameters
from python_sim.baselines.nh_orca import NHORCA
from python_sim.benchmarks.fleet import fleet_nominal
from python_sim.benchmarks.nominal import (
    NominalParameters,
    nominal_reference,
    terminal_capture_reference,
)
from python_sim.core.smooth_sat_cbf import GeometryParameters, Rectangle
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    StoppingParameters,
    stopping_distance_sampled,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State, wrap_angle


def _saved_case():
    path = Path(__file__).parent / "fixtures/warehouse1008_terminal_heading_threshold.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("number", [0, 1])
def test_saved_1008_terminal_states_keep_the_final_heading_reference(number):
    case = _saved_case()
    state = State(*case["epochs"][number]["state"])
    parameters = NominalParameters(**case["nominal"])
    stopping = StoppingParameters(**case["stopping"])
    reference = nominal_reference(state, case["goal"], 0.35, parameters, stopping)
    assert np.linalg.norm(state.q[:2] - np.asarray(case["goal"][:2])) < parameters.goal_position_tolerance
    assert reference[0] == 0
    assert reference[1] > 0
    assert reference[1] * wrap_angle(case["goal"][2] - state.theta) > 0


@pytest.mark.parametrize("tolerance", [0.03, 0.08, 0.12])
def test_position_and_heading_switch_use_the_configured_goal_tolerance(tolerance):
    parameters, stopping = NominalParameters(goal_position_tolerance=tolerance), StoppingParameters()
    state = State(0, 0, 0)
    inside = nominal_reference(state, [tolerance * 0.9, 0, math.pi / 2], 0.35, parameters, stopping)
    outside = nominal_reference(state, [tolerance * 1.1, 0, math.pi / 2], 0.35, parameters, stopping)
    assert inside[0] == 0 and inside[1] > 0
    assert outside[0] > 0 and outside[1] == 0


def test_sampled_angular_capture_applies_throughout_the_accepted_position_region():
    parameters, stopping = NominalParameters(), StoppingParameters(gamma_v=9, gamma_omega=8)
    state, goal = State(0, 0, 0), [0.07, 0, 0.1]
    reference = terminal_capture_reference(
        state, goal, [0, 0.6], parameters, stopping, radius=0.8
    )
    assert 0 < reference[1] < 0.6
    assert stopping_distance_sampled(
        reference[1], stopping.alpha_stop, stopping.gamma_omega, stopping.dt
    ) <= 0.1 - parameters.goal_heading_tolerance / 2 + 1e-12


def test_actual_fleet_reference_matches_the_public_python_goal_contract():
    case = _saved_case()
    parameters, stopping = NominalParameters(**case["nominal"]), StoppingParameters(**case["stopping"])
    states = [State(*case["epochs"][0]["state"]), State(10, 10, 0)]
    goals = np.array([case["goal"], [11, 10, 0]])
    controller = SimpleNamespace(
        drives=[DifferentialDrive(), DifferentialDrive()], shapes=[Rectangle(), Rectangle()],
        geometry=GeometryParameters(), stopping=stopping,
    )
    _, references = fleet_nominal(
        controller, states, goals, [MotionMode.CRUISE] * 2, parameters, 0.35, [(0, 1)],
        (np.array([[1, 0], [1, 0]]), [False, False]),
    )
    for index, state in enumerate(states):
        expected = nominal_reference(state, goals[index], 0.35, parameters, stopping)
        np.testing.assert_allclose(references[index], expected, atol=1e-14, rtol=1e-14)
    assert references[0, 1] > 0


def test_dmpc_native_reference_uses_the_same_declared_final_position_tolerance():
    planner = DMPC.__new__(DMPC)
    planner.dmpc = DMPCParameters(horizon_steps=2)
    planner.task = {
        "nominal": NominalParameters(), "goals": [[1, 0, math.pi / 2]], "cruise_speed": 0.35,
    }
    planner.paths = [SimpleNamespace(arc=np.array([0, 1]), at=lambda value: ([value, 0], [1, 0]))]
    planner.progress = [0.93]
    reference = planner.reference(0, State(0.93, 0, 0))
    np.testing.assert_array_equal(reference, [[1, 0, math.pi / 2, 0]] * 2)


def test_orca_native_preference_stops_inside_the_same_declared_position_tolerance():
    planner = NHORCA.__new__(NHORCA)
    planner.task = {
        "nominal": NominalParameters(), "targets": [[0.07, 0, 0]],
        "guidance": None, "cruise_speed": 0.35,
    }
    assert planner.preferred_velocity(0, State(0, 0, 0)) == (0.0, 0.0)
