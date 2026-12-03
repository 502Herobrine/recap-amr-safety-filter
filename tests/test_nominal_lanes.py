"""Straight lane guidance is shared by the public and compiled fleet paths."""
import math

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.benchmarks import fleet
from python_sim.benchmarks.nominal import (
    NominalParameters, nominal_reference, straight_lane_guidance, straight_lane_targets,
)
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES


@pytest.mark.parametrize("method", ["full_sampled_route_core", "poly_cbf_shared", "dmpc_core"])
@pytest.mark.parametrize("compiled", [False, True])
def test_perturbed_lanes_keep_inward_tracking_shared_across_methods(monkeypatch, method, compiled):
    if compiled and not acceleration.AVAILABLE:
        pytest.skip("Numba is not installed")
    monkeypatch.setattr(acceleration, "ENABLED", compiled)
    controller = fleet.make_controller({}, CorridorWorld(-4, 4, 1.38), 2, METHOD_FIXTURES[method])
    states = [State(-1, -.349, 0, 0, 0), State(1, .347, math.pi, 0, 0)]
    goals = np.array([[3.2, -.345, 0], [-3.2, .345, math.pi]])
    parameters = NominalParameters()
    _, references = fleet.fleet_nominal(controller, states, goals, [MotionMode.CRUISE] * 2,
                                        parameters, .35, [(0, 1)],
                                        straight_lane_guidance(states, goals, parameters))
    for i, state in enumerate(states):
        heading = math.atan2(3 * (goals[i, 1] - state.y), math.cos(goals[i, 2]))
        error = math.atan2(math.sin(heading - state.theta), math.cos(heading - state.theta))
        np.testing.assert_allclose(references[i], [.35 * math.cos(error), 2.5 * error], atol=1e-14)
        assert references[i, 1] > 0
        # An explicit lane target has exactly the same reference for any peer gap.
        for gap in (0, 10):
            expected = nominal_reference(state, goals[i], .35, parameters, StoppingParameters(),
                                         neighbors=[(states[1-i], gap)], circulate=True,
                                         lane_target=goals[i, 1])
            np.testing.assert_allclose(references[i], expected, atol=1e-14)


@pytest.mark.parametrize("goals", [
    [[3, 0, 0], [-3, 0, math.pi]],
    [[3, -.3, 0], [3, .3, 0]],
    [[0, 3, math.pi/2], [0, -3, -math.pi/2]],
    [[3, -.3, .2], [-3, .3, math.pi]],
    [[3, -.3, 0]],
])
def test_other_tasks_do_not_select_straight_lane_tracking(goals):
    assert straight_lane_targets(goals) is None


@pytest.mark.parametrize("method", ["full_sampled_route_core", "poly_cbf_shared", "dmpc_core"])
def test_trial_scene_preprocessing_supplies_the_shared_lane_guidance(method):
    result = fleet.run_trial({
        "common": {},
        "scenario": {
            "name": "straight_lanes", "world": {"type": "corridor", "x_min": -4, "x_max": 4, "width": 1.38},
            "initial_states": [[-1, -.349, 0, 0, 0], [1, .347, math.pi, 0, 0]],
            "goals": [[3.2, -.345, 0], [-3.2, .345, math.pi]],
            "cruise_speed": .35, "max_time": .02,
            "priorities": {"mode": "uniform", "value": .5},
            "stagnation_window_s": 5., "stagnation_position_span_m": .01,
            "stagnation_goal_progress_m": .01,
        },
        "method": {"name": method, **METHOD_FIXTURES[method]},
    })
    assert result.arrays["references"][0, 0, 1] > 0
    assert result.arrays["references"][0, 1, 1] > 0


def test_explicit_route_and_disabled_circulation_keep_previous_reference(monkeypatch):
    monkeypatch.setattr(acceleration, "ENABLED", False)
    controller = fleet.make_controller({}, CorridorWorld(-4, 4, 2), 2, METHOD_FIXTURES["poly_cbf_shared"])
    states = [State(-1, -.3, 0, 0, 0), State(1, .3, math.pi, 0, 0)]
    goals = np.array([[3, -.3, 0], [-3, .3, math.pi]])
    modes = [MotionMode.CRUISE] * 2
    guidance = (np.array([[1, -.2], [-1, .2]]), [True, True])
    for parameters, route in ((NominalParameters(), guidance),
                              (NominalParameters(circulation_gain=0), None)):
        before = fleet.fleet_nominal(controller, states, goals, modes, parameters, .35, [(0, 1)], route)
        with monkeypatch.context() as patch:
            patch.setattr(fleet, "straight_lane_guidance", lambda *args: None)
            legacy = fleet.fleet_nominal(controller, states, goals, modes, parameters, .35, [(0, 1)], route)
        for actual, expected in zip(before, legacy, strict=True):
            np.testing.assert_array_equal(actual, expected)
