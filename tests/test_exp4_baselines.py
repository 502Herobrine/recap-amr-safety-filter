"""Exp 4 external baselines inside the shared fleet runner: dispatch, declarations, audits."""

import pytest

from python_sim.baselines.disk_hocbf import DiskHOCBF
from python_sim.baselines.dmpc import DMPC, DMPCParameters
from python_sim.baselines.nh_orca import NHORCA, ORCAParameters
from python_sim.baselines.poly_cbf import PolyCBF
from python_sim.benchmarks import fleet
from python_sim.benchmarks.fleet_study import (
    audit_study,
    expand_protocol,
    run_study,
    shared_instances,
    trial_configuration,
)
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.smooth_sat_cbf import BrakingParameters
from tests.method_fixtures import METHOD_FIXTURES

LANES = {"narrow_offset": 0.38, "wide_offset": 0.75, "ramp_m": 2.0, "wide_circulation": True}


def warehouse_protocol(methods, horizon=0.2, count=4):
    """The Exp 4 scenario block (compact trace, exact fixed-point stop), one seed."""
    return {
        "common_from": "configs/exp2.json",
        "scenario": {
            "name": "baseline_test",
            "world": {"type": "warehouse", "bay_length": 2.6},
            "layout": {
                "type": "warehouse_tasks",
                "family": "random",
                "count": count,
                "length_band": [8, 24],
                "standard_seed": 0,
            },
            "cruise_speed": 0.35,
            "max_time": horizon,
            "priorities": {"mode": "uniform", "value": 0.5},
            "waypoint_switch_m": 0.5,
            "route_lanes": LANES,
            "early_stop": "exact_fixed_point",
            "trace": "compact",
            "stagnation_window_s": 5.0,
            "stagnation_position_span_m": 0.01,
            "stagnation_goal_progress_m": 0.01,
        },
        "seed_count": 1,
        "first_seed": 3,
        "initial_offset_low": [0.0] * 5,
        "initial_offset_high": [0.0] * 5,
        "methods": list(methods),
        "reference": methods[0],
        "include_standard": False,
        "bootstrap_samples": 200,
        "method_declarations": METHOD_FIXTURES,
    }


def first_case(methods):
    return shared_instances(expand_protocol(warehouse_protocol(methods)))[0][2]


def test_methods_build_their_declared_safety_layer():
    case = first_case(["full"])
    expected = {
        "full": (DistributedSafetyFilter, True),
        "disk_hocbf": (DiskHOCBF, True),
        "poly_cbf": (PolyCBF, False),
        "poly_cbf_plain": (PolyCBF, False),
        "nh_orca": (NHORCA, False),
        "dmpc": (DMPC, False),
    }
    for method, (kind, projection) in expected.items():
        _, controller, _, options = fleet.setup(trial_configuration(case, method, METHOD_FIXTURES))
        assert type(controller) is kind and controller.capability_projection is projection
        assert len(controller.obstacles) == 36
        if kind in (DiskHOCBF, PolyCBF):
            assert controller.constraint_parameters.k1 == 2.0
    _, orca, nominal, _ = fleet.setup(trial_configuration(case, "nh_orca", METHOD_FIXTURES))
    assert orca.orca == ORCAParameters(**METHOD_FIXTURES["nh_orca"]["orca"])
    assert nominal.circulation_gain == 0.0
    _, planner, nominal, _ = fleet.setup(trial_configuration(case, "dmpc", METHOD_FIXTURES))
    assert planner.dmpc == DMPCParameters(**METHOD_FIXTURES["dmpc"]["dmpc"])
    assert planner.replan_steps == 5 and nominal.circulation_gain == 0.0
    assert METHOD_FIXTURES["poly_cbf_plain"] == {
        **METHOD_FIXTURES["poly_cbf"],
        "route_lanes": False,
    }


def test_baseline_declarations_reject_framework_factors():
    braking = BrakingParameters()
    base = dict(METHOD_FIXTURES["poly_cbf"])
    for change in (
        {"controller": "unknown"},
        {"linear_barrier_k1": 2.0},
        {"single_stage_penalty": 1e6},
        {"linear_hocbf_k1": None} | {"controller": "rectangle"},
    ):
        options = {**base, **change}
        if options["linear_hocbf_k1"] is None:
            del options["linear_hocbf_k1"]
            options["controller"] = "poly_cbf"
        with pytest.raises(ValueError):
            fleet.controller_factors(options, braking)
    with pytest.raises(ValueError, match="linear_hocbf_k1"):
        fleet.controller_factors({**METHOD_FIXTURES["full"], "linear_hocbf_k1": 2.0}, braking)
    orca = METHOD_FIXTURES["nh_orca"]
    for options in (
        {key: value for key, value in orca.items() if key != "orca"},
        {**base, "orca": orca["orca"]},
        {**orca, "linear_hocbf_k1": 2.0},
        {**orca, "single_stage_penalty": 1e6},
        {**orca, "orca": {**orca["orca"], "rays": 10}},
    ):
        with pytest.raises(ValueError):
            fleet.controller_factors(options, braking)
    dmpc = METHOD_FIXTURES["dmpc"]
    for options in (
        {key: value for key, value in dmpc.items() if key != "dmpc"},
        {**orca, "dmpc": dmpc["dmpc"]},
        {**dmpc, "orca": orca["orca"]},
        {**dmpc, "dmpc": {**dmpc["dmpc"], "horizon_steps": 0}},
        {**dmpc, "dmpc": {**dmpc["dmpc"], "unknown": 1.0}},
    ):
        with pytest.raises((ValueError, TypeError)):
            fleet.controller_factors(options, braking)


def test_baselines_run_audit_and_replay_on_the_warehouse(tmp_path):
    methods = ["disk_hocbf", "poly_cbf", "poly_cbf_plain", "nh_orca", "dmpc"]
    protocol = warehouse_protocol(methods)
    records = run_study(tmp_path / "study", protocol, workers=4, progress=None)
    assert sorted(r["method"] for r in records) == sorted(methods)
    assert all(r["control_steps"] == 10 or r["termination"] != "time_limit" for r in records)
    report = audit_study(tmp_path / "study", replay="all", workers=4, progress=None)
    assert report["status"] == "pass" and report["replayed"] == 5
    for planner in ("nh_orca", "dmpc"):
        record = next(r for r in records if r["method"] == planner)
        assert record["applied_minimum_constraint_residual"] is None
        assert record["candidate_empty_responsibility_intervals"] == 0
        assert record["candidate_tier2_solves"] == 0
