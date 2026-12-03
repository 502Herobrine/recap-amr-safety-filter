"""Four-car launch, six-pair replay, failure retention and archive integrity."""

from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks._exp2_audit import audit_trial
from python_sim.benchmarks.exp2 import (
    DEFAULT_CONFIG,
    PAIRS,
    audit_benchmark,
    fleet_nominal,
    run_benchmark,
    run_intersection,
    setup,
)
from python_sim.benchmarks.stage_one import load_config
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State


@pytest.fixture
def short_config():
    config = load_config(DEFAULT_CONFIG)
    config["experiment"]["max_time"] = 0.04
    return config


@pytest.fixture
def short_run(short_config):
    return run_intersection(short_config)


def test_four_car_nominal_is_position_driven_and_robot_id_invariant():
    config, controller, nominal = setup()
    initial = np.asarray(config["experiment"]["initial_states"])
    initial[:, :2] *= 0.6
    states = [State(*row) for row in initial]
    goals = np.asarray(config["experiment"]["goals"])
    modes = [MotionMode.CRUISE] * 4
    controls, references = fleet_nominal(controller, states, goals, modes, nominal, 0.35)
    assert np.all(abs(references[:, 1]) > 0.1)  # zero speed still excites a turn
    np.testing.assert_allclose(references, np.repeat(references[:1], 4, axis=0), atol=2e-15)
    order = [2, 0, 3, 1]
    permuted, refs = fleet_nominal(
        controller, [states[i] for i in order], goals[order], modes, nominal, 0.35
    )
    np.testing.assert_allclose(permuted, controls[order], atol=2e-14)
    np.testing.assert_allclose(refs, references[order], atol=2e-15)


def test_all_four_robots_start_on_one_clock_and_all_six_pairs_are_logged(short_run):
    a, s = short_run.arrays, short_run.summary
    assert s["termination"] == "time_limit" and not s["success"]
    assert s["control_steps"] == 2 and s["simulated_time_s"] == 0.04
    assert np.all(a["states"][0, :, 3:] == 0)
    assert np.all(a["states"][1, :, 3] > 0)
    np.testing.assert_array_equal(a["pair_indices"], PAIRS)
    assert a["responsibility_bounds"].shape == (2, 6, 2)
    assert a["pair_clearance_lower_bound"].shape == (2, 6)
    for k in range(2):
        labels = a["constraint_label"][a["constraint_step"] == k].tolist()
        assert all(labels.count(f"pair:{i}:{j}") == 2 for i, j in PAIRS)
    assert audit_trial(short_run)["physical_pair_intervals"] == 12


@pytest.mark.parametrize("target", ["last_pair", "control", "constraint_row", "summary"])
def test_replay_detects_changed_pair_control_constraints_and_conclusion(short_run, target):
    result = deepcopy(short_run)
    if target == "last_pair":
        result.arrays["pair_clearance_lower_bound"][0, 5] += 0.01
    elif target == "control":
        result.arrays["controls"][0, 3, 0] += 0.01
    elif target == "constraint_row":
        result.arrays["constraint_offset"][0] += 0.01
    else:
        result.summary["success"] = True
    with pytest.raises((ValueError, AssertionError)):
        audit_trial(result)


def test_initial_corner_collision_is_retained_as_a_rejected_zero_step_attempt(short_config):
    short_config["experiment"]["initial_states"][0] = [1.65, 1.65, 0, 0, 0]
    result = run_intersection(short_config)
    assert result.summary["termination"] == "initial_inadmissible"
    assert not result.summary["success"] and result.summary["control_steps"] == 0
    assert not result.summary["initial_backup_admission"]["accepted"]
    assert result.summary["initial_backup_admission"]["rejection_reasons"]
    assert "initial_backup_states" in result.arrays
    assert audit_trial(result)["joint_intervals"] == 0


def test_short_failed_task_is_archived_replayed_and_never_overwritten(tmp_path, short_config):
    result = run_benchmark(tmp_path, configuration=short_config)
    assert not result.summary["success"]
    assert audit_benchmark(tmp_path).summary["termination"] == "time_limit"
    with pytest.raises(ValueError, match="new or empty"):
        run_benchmark(tmp_path, configuration=short_config)
    (tmp_path / "full" / "trace.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        audit_benchmark(tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("require_initial_backup", False),
        ("guard_scaling", True),
        ("circulation", False),
        ("max_time", 0.03),
        ("priority", 1.1),
    ],
)
def test_full_protocol_rejects_silent_contract_changes(short_config, key, value):
    short_config["experiment"][key] = value
    with pytest.raises(ValueError):
        run_intersection(short_config)


@pytest.mark.integration
def test_standard_four_car_task_finishes_with_full_body_clearance(request):
    result = run_intersection()
    output = request.config.getoption("--stage1-output")
    if output is not None:
        result.save(output / "exp2")
    s, a = result.summary, result.arrays
    assert s["success"] and all(s["goals_reached"])
    assert np.all(a["states"][-1, :, 3:] == 0)
    assert np.min(a["pair_clearance_lower_bound"]) >= 0.02
    assert np.min(a["wall_clearance_lower_bound"]) >= 0.02
    # The existing runner applies the ordinary QP after initial admission.
    # Its four-neighbor rows can require Tier-2; record that behavior instead
    # of conflating geometric success with zero slack or a runtime guard.
    assert np.all(np.isin(a["tiers"], [1, 2]))
    assert s["tier2_solves"] == np.count_nonzero(a["tiers"] == 2)
    assert s["maximum_safety_slack"] == pytest.approx(a["max_slack"].max())
    assert np.min(a["constraint_residual"] + a["constraint_slack"]) >= -1e-8
    assert np.all(a["controls"] >= a["input_box_lower"] - 1e-8)
    assert np.all(a["controls"] <= a["input_box_upper"] + 1e-8)
    assert s["initial_backup_admission"]["accepted"]
    assert s["simulated_time_s"] < s["horizon_s"]
