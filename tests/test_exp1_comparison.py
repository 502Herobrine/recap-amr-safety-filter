"""Pairing, complete-task positive controls, and honest failure accounting."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks._comparison_audit import audit_trial
from python_sim.benchmarks.exp1_comparison import (
    DEFAULT_PROTOCOL,
    audit_comparison,
    run_case,
    run_comparison,
    shared_instances,
)
from python_sim.benchmarks.stage_one import ExperimentResult, load_config
from python_sim.stats_and_plots import paired_pilot_summary


@pytest.fixture
def protocol():
    return json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))


def test_initial_jitter_is_reproducible_seed_local_and_does_not_mutate_inputs(protocol):
    configuration = load_config()
    original = deepcopy(configuration)
    cases = shared_instances(configuration, protocol)
    assert configuration == original and len(cases) == 21
    assert cases[0] == ("standard", None, original)
    assert len({row[1] for row in cases}) == 21
    protocol.update(first_seed=5, seed_count=1)
    replay = shared_instances(configuration, protocol)[1]
    assert replay == cases[6]
    initial = np.array(configuration["experiments"]["exp1"]["initial_states"])
    for _, _, case in cases[1:]:
        changed = np.array(case["experiments"]["exp1"]["initial_states"])
        assert np.all(abs(changed - initial) <= np.array(protocol["initial_jitter"]) + 1e-14)


def test_same_initial_nominal_reference_and_common_initial_admission(protocol):
    config = load_config()
    config["experiments"]["exp1"]["max_time"] = 0.04
    results = [run_case(config, protocol, method) for method in ("full", "disk_hocbf")]
    for key in ("references", "nominal_controls"):
        np.testing.assert_array_equal(results[0].arrays[key][0], results[1].arrays[key][0])
    for r in results:
        assert r.summary["require_initial_backup"]
        assert r.summary["initial_backup_admission"]["accepted"]
        assert not r.summary["success"] and r.summary["termination"] == "time_limit"
        assert len(r.summary["backup_events"]) == 2
        assert all(len(e["candidate_tiers"]) == 2 for e in r.summary["backup_events"])
    assert results[0].configuration["experiments"] == results[1].configuration["experiments"]


def test_initial_rejection_is_saved_as_a_failed_zero_step_case(protocol, tmp_path):
    config = load_config()
    config["experiments"]["exp1"]["initial_states"] = [[-2, -0.3, 0, 0, 0], [2, 0.3, math.pi, 0, 0]]
    result = run_case(config, protocol, "disk_hocbf", case_id="blocked_initial", seed=31)
    assert not result.summary["success"] and result.summary["termination"] == "initial_inadmissible"
    assert result.summary["control_steps"] == 0 and len(result.arrays["states"]) == 1
    assert not result.summary["admission"]["accepted"]
    result.save(tmp_path)
    replay = ExperimentResult.load(tmp_path)
    assert replay.summary["method"] == "disk_hocbf"
    assert "rejected_backup_controls" in replay.arrays
    audit_trial(replay)


def test_runner_audits_every_pair_and_rejects_overwriting_or_changed_artifacts(protocol, tmp_path):
    config = load_config()
    config["experiments"]["exp1"]["max_time"] = 0.04
    protocol["seed_count"] = 1
    summary = run_comparison(tmp_path, configuration=config, protocol=protocol)
    assert summary["pilot"]["sample_size"] == 1
    assert summary["pilot"]["paired_success_table"]["neither"] == 1
    with pytest.raises(ValueError, match="new or empty"):
        run_comparison(tmp_path, configuration=config, protocol=protocol)
    result = ExperimentResult.load(tmp_path / "standard" / "full")
    result.arrays["controls"][0, 0, 0] += 0.01
    with pytest.raises(AssertionError):
        audit_trial(result)
    (tmp_path / "seed_0000" / "disk_hocbf" / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Method result does not match"):
        audit_comparison(tmp_path)


@pytest.mark.integration
def test_full_comparison_replays_existing_initial_admitted_exp1(
    protocol, initial_backup_stage1_results
):
    result = run_case(load_config(), protocol, "full")
    reference = initial_backup_stage1_results["exp1"]
    assert result.summary["success"]
    for key in ("states", "controls", "references", "modes"):
        np.testing.assert_array_equal(result.arrays[key], reference.arrays[key])


@pytest.mark.integration
def test_disk_positive_control_completes_a_wide_two_lane_corridor(protocol):
    config = load_config()
    scenario = config["experiments"]["exp1"]
    scenario.update(
        world={"x_min": -4, "x_max": 4, "width": 3.0},
        initial_states=[[-3, -0.75, 0, 0.15, 0], [3, 0.75, math.pi, 0.15, 0]],
        goals=[[3.2, -0.75, 0], [-3.2, 0.75, math.pi]],
        circulation=False,
        max_time=40.0,
    )
    result = run_case(config, protocol, "disk_hocbf")
    assert result.summary["success"] and result.summary["termination"] == "goals_reached"
    assert result.summary["continuous_geometric_clearance_verified"]
    assert np.all(result.arrays["states"][-1, :, 3:] == 0)
    assert result.summary["tier2_solves"] == 0


def test_paired_summary_keeps_failures_and_excludes_standard_from_seed_counts():
    records = []
    for seed in (None, 0, 1):
        for method in ("full", "disk_hocbf"):
            success = method == "full" and seed != 1
            records.append(
                {
                    "case_id": str(seed),
                    "seed": seed,
                    "method": method,
                    "success": success,
                    "termination": "goals_reached" if success else "initial_inadmissible",
                    "simulated_time_s": 20 if success else 0,
                    "horizon_s": 90,
                }
            )
    summary = paired_pilot_summary(records)
    assert summary["sample_size"] == 2
    assert summary["paired_success_table"] == {
        "both_succeed": 0,
        "first_only": 1,
        "second_only": 0,
        "neither": 1,
    }
    assert summary["methods"]["full"]["all_sample_penalized_time"]["values_s"] == [20, 90]
    assert summary["methods"]["disk_hocbf"]["successful_time"]["median_s"] is None
    with pytest.raises(ValueError, match="Every seed"):
        paired_pilot_summary(records[:-1])
    records[-1]["seed"] = 2
    with pytest.raises(ValueError, match="Every seed"):
        paired_pilot_summary(records)
