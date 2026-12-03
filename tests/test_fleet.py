"""Fleet runner and paired-study framework: declared factors, replay and audit."""

import json
from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks.exp2 import DEFAULT_CONFIG, run_intersection
from python_sim.benchmarks.fleet import (
    method_options,
    replay_trial,
    resolve_priorities,
    run_trial,
    setup,
)
from python_sim.benchmarks.fleet_study import (
    audit_study,
    expand_protocol,
    intersection_lanes,
    run_study,
    shared_instances,
    trial_configuration,
)
from python_sim.benchmarks.stage_one import load_config
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.decoupled_responsibility import allocate_responsibility
from python_sim.core.types import InputBox
from tests.method_fixtures import METHOD_FIXTURES


def compact_protocol(horizon=0.04, seeds=2, methods=("full", "ablation3")):
    return {
        "common_from": "configs/exp2.json",
        "scenario": {
            "name": "fleet_test",
            "world": {"type": "intersection", "half_extent": 4.0, "width": 3.6},
            "layout": {"type": "intersection_lanes", "start": 3.0, "goal": 3.2, "lanes": [0.0]},
            "cruise_speed": 0.35,
            "max_time": horizon,
            "priorities": {"mode": "uniform", "value": 0.5},
            "stagnation_window_s": 5.0,
            "stagnation_position_span_m": 0.01,
            "stagnation_goal_progress_m": 0.01,
        },
        "seed_count": seeds,
        "first_seed": 100,
        "initial_offset_low": [-0.05, -0.05, -0.03, 0.0, -0.01],
        "initial_offset_high": [0.05, 0.05, 0.03, 0.02, 0.01],
        "offset_frame": "body",
        "methods": list(methods),
        "reference": "full",
        "include_standard": True,
        "bootstrap_samples": 200,
        "method_declarations": METHOD_FIXTURES,
    }


@pytest.fixture(scope="module")
def short_case():
    protocol = expand_protocol(compact_protocol())
    return shared_instances(protocol)[0][2]


@pytest.fixture(scope="module")
def short_full(short_case):
    return run_trial(trial_configuration(short_case, "full", METHOD_FIXTURES))


def test_disabled_projection_uses_the_raw_priority_and_keeps_the_interval():
    box, narrow = InputBox([-1, -1], [1, 1]), InputBox([-0.3, -1], [0.3, 1])
    options = dict(priority=0.0)
    projected = allocate_responsibility([1, 0], [1, 0], -1.0, box, narrow, **options)
    raw = allocate_responsibility([1, 0], [1, 0], -1.0, box, narrow, project=False, **options)
    assert projected.interval == raw.interval and raw.interval.feasible
    assert raw.gamma_i == 0.0 and projected.gamma_i == pytest.approx(raw.interval.lower)
    assert projected.gamma_i > 0
    np.testing.assert_array_equal(raw.row_i.normal, projected.row_i.normal)
    assert raw.row_j.offset < projected.row_j.offset  # robot j is left the whole drift
    with pytest.raises(ValueError, match="boolean"):
        allocate_responsibility([1, 0], [1, 0], -1.0, box, narrow, project=1)


def test_method_declarations_change_exactly_one_factor(short_case):
    assert METHOD_FIXTURES["ablation3"] == {
        **METHOD_FIXTURES["full"],
        "capability_projection": False,
    }
    assert METHOD_FIXTURES["ablation4"] == {**METHOD_FIXTURES["full"], "circulation": False}
    with pytest.raises(ValueError, match="Unknown"):
        method_options({"name": "other"})
    assert method_options(
        {"name": "custom", "capability_projection": False, "circulation": True}
    ) == {"capability_projection": False, "circulation": True}
    _, ablation3, nominal3, _ = setup(trial_configuration(short_case, "ablation3", METHOD_FIXTURES))
    _, ablation4, nominal4, _ = setup(trial_configuration(short_case, "ablation4", METHOD_FIXTURES))
    assert not ablation3.capability_projection and ablation4.capability_projection
    assert nominal3.circulation_gain > 0 and nominal4.circulation_gain == 0


def test_filter_validates_projection_switch(short_case):
    _, controller, _, _ = setup(trial_configuration(short_case, "full", METHOD_FIXTURES))
    with pytest.raises(ValueError, match="capability_projection"):
        DistributedSafetyFilter(
            controller.world,
            controller.shapes,
            controller.drives,
            geometry=controller.geometry,
            braking=controller.braking,
            parallel=controller.parallel,
            stopping=controller.stopping,
            qp=controller.solver.parameters,
            robustness=controller.robustness,
            capability_projection=1,
        )


def test_priority_modes_are_explicit_and_bounded():
    assert set(resolve_priorities({"mode": "uniform", "value": 0.5}, 3).values()) == {0.5}
    assert set(resolve_priorities({"mode": "index_order", "high_share": 0.2}, 3).values()) == {0.2}
    ranked = resolve_priorities({"mode": "rank", "ranks": [2, 0, 1], "high_share": 0.2}, 3)
    assert ranked == {(0, 1): 0.8, (0, 2): 0.8, (1, 2): 0.2}
    with pytest.raises(ValueError, match="permutation"):
        resolve_priorities({"mode": "rank", "ranks": [0, 0, 1], "high_share": 0.2}, 3)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        resolve_priorities({"mode": "uniform", "value": 1.2}, 3)


def test_lane_layout_reproduces_the_archived_four_car_launch_bitwise():
    experiment = load_config(DEFAULT_CONFIG)["experiment"]
    states, goals = intersection_lanes(3.0, 3.2, [0.0])
    assert states == experiment["initial_states"] and goals == experiment["goals"]
    states, goals = intersection_lanes(3.0, 3.2, [0.9, -0.9])
    assert len(states) == len(goals) == 8


def test_full_fleet_run_matches_the_frozen_exp2_loop(short_full):
    config = load_config(DEFAULT_CONFIG)
    config["experiment"]["max_time"] = 0.04
    archived = run_intersection(config)
    for key in ("states", "controls", "pair_clearance_lower_bound", "wall_clearance_lower_bound"):
        np.testing.assert_array_equal(short_full.arrays[key], archived.arrays[key])


def test_fleet_trace_replays_bitwise_and_detects_changes(short_full):
    assert short_full.summary["control_steps"] == 2
    replay_trial(short_full)
    changed = deepcopy(short_full)
    changed.arrays["controls"][0, 3, 0] += 1e-9
    with pytest.raises(ValueError, match="controls"):
        replay_trial(changed)
    changed = deepcopy(short_full)
    changed.summary["success"] = True
    with pytest.raises(ValueError, match="success"):
        replay_trial(changed)


def test_shared_instances_are_seeded_once_and_identical_for_every_method():
    protocol = expand_protocol(compact_protocol())
    first, second = shared_instances(protocol), shared_instances(protocol)
    assert first == second and [case[0] for case in first] == [
        "standard",
        "seed_0100",
        "seed_0101",
    ]
    standard = np.asarray(first[0][2]["scenario"]["initial_states"])
    offset = np.asarray(first[1][2]["scenario"]["initial_states"]) - standard
    assert np.all(offset[:, 3] >= 0) and np.any(offset[:, :2] != 0)
    for method in ("full", "ablation3"):
        config = trial_configuration(first[1][2], method, METHOD_FIXTURES)
        assert config["scenario"] == first[1][2]["scenario"]


def test_tiny_study_checks_data_and_rejects_reuse_and_changed_summary(tmp_path):
    output = tmp_path / "study"
    records = run_study(output, compact_protocol(), workers=2, progress=None)
    assert len(records) == 6 and {r["method"] for r in records} == {"full", "ablation3"}
    report = audit_study(output, replay="all", workers=2, progress=None)
    assert report == {
        "status": "pass",
        "trials": 6,
        "replayed": 6,
        "plant_and_oracle_rechecked": 6,
    }
    with pytest.raises(ValueError, match="new or empty"):
        run_study(output, compact_protocol(), workers=1, progress=None)
    summary = output / "seed_0100" / "full" / "summary.json"
    value = json.loads(summary.read_text(encoding="utf-8"))
    value["case_id"] = "wrong_case"
    summary.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError):
        audit_study(output, replay="none", workers=2, progress=None)


def test_study_rejects_unknown_methods_before_creating_output(tmp_path):
    output = tmp_path / "study"
    with pytest.raises(ValueError, match="explicit declarations"):
        run_study(output, compact_protocol(methods=("full", "unknown")), workers=1, progress=None)
    assert not output.exists()


def test_parked_peers_are_appended_at_rest_on_their_own_goal():
    compact = compact_protocol()
    compact["scenario"]["layout"]["parked"] = [[0.0, 1.0, 0.5]]
    scenario = expand_protocol(compact)["base"]["scenario"]
    assert len(scenario["initial_states"]) == len(scenario["goals"]) == 5
    assert scenario["initial_states"][-1] == [0.0, 1.0, 0.5, 0.0, 0.0]
    assert scenario["goals"][-1] == [0.0, 1.0, 0.5]
    plain = expand_protocol(compact_protocol())["base"]["scenario"]
    assert scenario["initial_states"][:4] == plain["initial_states"]


def test_declared_static_peers_are_not_perturbed_and_other_draws_are_unchanged():
    compact = compact_protocol()
    compact["scenario"]["layout"]["parked"] = [[0.0, 0.0, 0.7853981633974483]]
    plain = shared_instances(expand_protocol(compact))
    compact["unperturbed_robots"] = [4]
    fixed = shared_instances(expand_protocol(compact))
    for (_, seed, a), (_, _, b) in zip(plain, fixed, strict=True):
        sa, sb = a["scenario"]["initial_states"], b["scenario"]["initial_states"]
        assert sa[:4] == sb[:4]
        assert sb[4] == [0.0, 0.0, 0.7853981633974483, 0.0, 0.0]
        if seed is not None:
            assert sa[4] != sb[4]
    for bad in ([5], [0, 0], [1.0], "4"):
        compact["unperturbed_robots"] = bad
        with pytest.raises(ValueError, match="unperturbed"):
            shared_instances(expand_protocol(compact))
