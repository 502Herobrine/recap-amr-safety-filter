"""Exp 3 pocket runner and the optional single-factor method declarations."""

import json
from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks import fleet, pocket
from python_sim.benchmarks.fleet_study import (
    audit_study,
    expand_protocol,
    run_study,
    runner,
    shared_instances,
    trial_configuration,
)
from python_sim.benchmarks.stage_one import ROOT, load_config, run_experiment
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.lexicographic_hocbf_qp import SingleStagePenaltyQP
from python_sim.core.smooth_sat_cbf import BrakingParameters, LinearBarrierParameters
from tests.method_fixtures import METHOD_FIXTURES


def pocket_protocol(horizon=None, seeds=0, methods=("full", "ablation5")):
    compact = json.loads((ROOT / "configs" / "exp3_pocket.json").read_text(encoding="utf-8"))
    compact.update(seed_count=seeds, first_seed=7, methods=list(methods), bootstrap_samples=200)
    if horizon is not None:
        compact["scenario"]["max_time"] = horizon
    return compact


def blocked_protocol(horizon):
    compact = pocket_protocol(horizon)
    layout = compact["scenario"]["layout"]
    layout["initial_states"].append([-1.1, 0.05, 0.0, 0.0, 0.0])  # Stage 1 blocking probe
    layout["goals"].append([-1.1, 0.05, 0.0])
    compact["scenario"]["priorities"] = {"mode": "rank", "ranks": [1, 0, 2], "high_share": 0.25}
    return compact


def standard(compact, method="full"):
    return trial_configuration(
        shared_instances(expand_protocol(compact))[0][2], method, pocket.METHODS
    )


def test_fleet_factors_reach_the_filter_and_keep_common_braking_base_only():
    compact = {
        "common_from": "configs/exp2.json",
        "scenario": {
            "name": "factor_test",
            "world": {"type": "intersection", "half_extent": 4.0, "width": 3.6},
            "layout": {"type": "intersection_lanes", "start": 3.0, "goal": 3.2, "lanes": [0.0]},
            "cruise_speed": 0.35,
            "max_time": 0.04,
            "priorities": {"mode": "uniform", "value": 0.5},
            "stagnation_window_s": 5.0,
            "stagnation_position_span_m": 0.01,
            "stagnation_goal_progress_m": 0.01,
        },
        "seed_count": 0,
        "first_seed": 0,
        "initial_offset_low": [0.0] * 5,
        "initial_offset_high": [0.0] * 5,
        "methods": ["full", "ablation2"],
        "reference": "full",
        "method_declarations": METHOD_FIXTURES,
    }
    case = shared_instances(expand_protocol(compact))[0][2]
    full_config, full, _, _ = fleet.setup(trial_configuration(case, "full", METHOD_FIXTURES))
    config, ablated, _, _ = fleet.setup(trial_configuration(case, "ablation2", METHOD_FIXTURES))
    assert type(full.braking) is BrakingParameters
    assert isinstance(ablated.braking, LinearBarrierParameters) and ablated.braking.k1 == 2.0
    assert config["common"]["braking"] == full_config["common"]["braking"]
    assert "k1" not in config["common"]["braking"]
    fleet.setup(config)  # the stored configuration replays
    _, soft, _, _ = fleet.setup(trial_configuration(case, "ablation6", METHOD_FIXTURES))
    assert isinstance(soft.solver, SingleStagePenaltyQP) and soft.solver.penalty == 1e6
    _, linear, _, _ = fleet.setup(trial_configuration(case, "ablation5", METHOD_FIXTURES))
    assert linear.linear_stopping == (4.0, 4.0)
    assert (
        fleet.stop_tolerance(trial_configuration(case, "ablation5", METHOD_FIXTURES)["method"])
        == 1e-3
    )
    assert fleet.stop_tolerance(trial_configuration(case, "full", METHOD_FIXTURES)["method"]) == 0.0


def test_two_robot_pocket_run_reproduces_the_frozen_stage_one_loop():
    config = standard(pocket_protocol(horizon=3.0))
    assert runner(config) is pocket
    result = pocket.run_trial(config)
    frozen = run_experiment("exp3", require_initial_backup=True, max_time=3.0)
    np.testing.assert_array_equal(result.arrays["states"], frozen.arrays["states"])
    np.testing.assert_array_equal(result.arrays["controls"], frozen.arrays["controls"])
    np.testing.assert_array_equal(result.arrays["modes"], frozen.arrays["modes"])
    assert result.summary["yielders"][0]["retreat_start_s"] is not None
    pocket.replay_trial(result)


def test_pocket_setup_checks_the_slot_resource_condition():
    config = standard(pocket_protocol(horizon=0.04))
    pocket.setup(config)
    wide = deepcopy(config)
    wide["scenario"]["world"]["width"] = 1.4
    with pytest.raises(ValueError, match="single-lane"):
        pocket.setup(wide)
    shoulder = deepcopy(config)
    shoulder["scenario"]["yielders"][0]["pocket_pose"] = [-2.9, 0.8, 0.0]
    with pytest.raises(ValueError, match="not certified"):
        pocket.setup(shoulder)
    crowded = deepcopy(config)
    crowded["scenario"]["initial_states"].append([-1.1, 0.0, 0.0, 0.0, 0.0])
    crowded["scenario"]["goals"].append([1.9, 0.0, 0.0])
    crowded["scenario"]["priorities"] = {"mode": "uniform", "value": 0.5}
    crowded["scenario"]["yielders"].append(
        {"robot": 2, "pocket_pose": [-2.5, 0.8, 0.0], "clear_distance": 0.55}
    )
    with pytest.raises(ValueError, match="overlap"):
        pocket.setup(crowded)
    crowded["scenario"]["yielders"][1]["pocket_pose"] = [-2.55, 0.8, 0.0]
    crowded["scenario"]["yielders"][0]["pocket_pose"] = [-1.3, 0.8, 0.0]
    pocket.setup(crowded)
    with pytest.raises(ValueError, match="pocket"):
        pocket.setup({**config, "scenario": {**config["scenario"], "runner": "fleet"}})


def test_blocked_retreat_stays_stopped_and_is_not_relabelled():
    result = pocket.run_trial(standard(blocked_protocol(2.0)))
    s = result.summary
    assert s["termination"] == "retreat_blocked" and not s["success"]
    assert not s["liveness_claim_applicable"]
    yielder = s["yielders"][0]
    assert yielder["final_requested_mode"] == "YIELD_BRAKE" and yielder["last_route_status"] == 0
    assert yielder["route_blocked_samples"] > 0 and yielder["retreat_start_s"] is None
    assert np.all(result.arrays["states"][:, 0, 3] >= 0)  # never reverses into the blocker
    assert s["final_exact_zero"][0] and s["pair_clearance_lower_bound_m"] >= 0.02


def test_tiny_pocket_study_audits_with_runner_metrics(tmp_path):
    protocol = pocket_protocol(horizon=0.1, seeds=1)
    records = run_study(tmp_path / "study", protocol, workers=2, progress=None)
    assert len(records) == 4 and {r["method"] for r in records} == {"full", "ablation5"}
    summary = json.loads((tmp_path / "study" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["runner_metrics"]) == {"full", "ablation5"}
    report = audit_study(tmp_path / "study", replay="all", workers=2, progress=None)
    assert report["status"] == "pass" and report["replayed"] == 4


def test_filter_kwargs_stay_frozen_for_original_methods():
    common = load_config()["common"]
    case = standard(pocket_protocol(horizon=0.04))
    _, controller, _, _ = pocket.setup(case)
    assert type(controller) is DistributedSafetyFilter
    assert controller.linear_stopping is None and type(controller.braking) is BrakingParameters
    assert controller.braking == BrakingParameters(**common["braking"])


def test_static_precheck_separates_the_two_three_car_layouts():
    from python_sim.benchmarks.pocket_precheck import precheck

    def load(name, seeds):
        compact = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
        compact["seed_count"] = seeds
        return expand_protocol(compact)

    revised = precheck(load("exp3_pocket_cascade", 4))
    assert revised["inadmissible"] == 0 and revised["minimum_route_margin_m"] >= 0.02
    assert all(set(row["route_margins_m"]) == {0, 2} for row in revised["rows"])
    original = precheck(load("exp3_pocket_3car", 3))  # seeds 1 and 2 are inadmissible
    assert original["inadmissible"] == 2 and original["uncertified_routes"] >= 1
    blocked = precheck(load("exp3_pocket_blocked", 0))
    assert blocked["inadmissible"] == 0 and blocked["uncertified_routes"] == 1
