"""Keep the physical acceptance line independent of controller inflation."""

from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks.stage_one import ROOT, load_config, run_experiment


def _near_wall_configuration(gap, *, explicit=True):
    config = deepcopy(load_config(ROOT / "configs/stage1.json"))
    if explicit:
        config["common"]["clearance_budget"] = {"rho_m": 0.01}
    else:
        config["common"].pop("clearance_budget", None)
        config["common"].pop("required_clearance_m", None)
        config["common"]["geometry"].update(wall_clearance=0.0305, pair_clearance=0.0405)
    scene = config["experiments"]["exp1"]
    scene["world"]["width"] = 1.6
    scene["circulation"] = False
    scene["cruise_speed"] = 0.1
    scene["initial_states"][0] = [-3, -(0.8 - 0.3 - gap), 0, 0, 0]
    scene["initial_states"][1] = [3, 0.2, np.pi, 0, 0]
    scene["goals"] = [[3.2, scene["initial_states"][0][1], 0], [-3.2, 0.2, np.pi]]
    return config


@pytest.mark.parametrize("gap,expected", [(0.025, True), (0.015, False)])
def test_two_actual_holds_audit_twenty_mm_without_refunding_inflation(gap, expected):
    source = _near_wall_configuration(gap)
    original = deepcopy(source)
    trial = run_experiment("exp1", source, max_time=0.04)
    summary, common = trial.summary, trial.configuration["common"]
    assert source == original
    assert summary["control_steps"] == 2
    assert summary["required_pair_clearance_m"] == summary["required_wall_clearance_m"] == 0.02
    assert common["geometry"]["wall_clearance"] == pytest.approx(0.0305)
    assert common["geometry"]["pair_clearance"] == pytest.approx(0.0405)
    wall_lower = float(np.min(trial.arrays["wall_clearance_lower_bound"]))
    pair_lower = float(np.min(trial.arrays["pair_clearance_lower_bound"]))
    assert wall_lower < common["geometry"]["wall_clearance"]
    assert (wall_lower >= 0.02 and pair_lower >= 0.02) == expected
    assert summary["continuous_geometric_clearance_verified"] == expected
    assert summary["clearance_budget"]["rho_m"] == 0.01


def test_historical_entrypoint_retains_its_controller_distance_when_no_audit_line_declared():
    trial = run_experiment("exp1", _near_wall_configuration(0.025, explicit=False), max_time=0.04)
    assert trial.summary["required_pair_clearance_m"] == 0.0405
    assert trial.summary["required_wall_clearance_m"] == 0.0305
    assert not trial.summary["continuous_geometric_clearance_verified"]
    assert trial.summary["clearance_budget"] is None
