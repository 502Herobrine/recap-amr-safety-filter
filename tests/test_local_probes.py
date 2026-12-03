"""Local Lemma 2 / Lemma 3 probes behind Ablation-2 and Ablation-5."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks import local_probes as lp
from python_sim.benchmarks.stage_one import ROOT
from python_sim.core.smooth_sat_cbf import BrakingParameters, LinearBarrierParameters, alpha_brk
from python_sim.core.sqrt_stopping_automaton import PocketBudget, StoppingParameters
from tests.method_fixtures import METHOD_FIXTURES

PROTOCOL = json.loads((ROOT / "configs" / "local_probes.json").read_text(encoding="utf-8"))
COMMON = lp.load_common(PROTOCOL)


def test_channel_policies_pick_the_declared_admissible_values():
    assert lp.channel_value(0.2, 0.5, "slowest") == 0.2
    assert lp.channel_value(0.2, 0.5, "fastest") == 0.5
    assert lp.channel_value(-0.5, -0.2, "slowest") == -0.2
    assert lp.channel_value(-0.5, -0.2, "midpoint") == pytest.approx(-0.35)
    assert lp.channel_value(0.0, 0.0, "fastest") == 0.0


def test_sqrt_stop_keeps_the_lemma3_budget_where_the_linear_map_faults():
    distance, angle = PocketBudget().totals(StoppingParameters(**COMMON["stopping"]))
    full = lp.stopping_case(
        COMMON, "full", -0.1, 0.15, "aligned", "slowest", 2.0, options=METHOD_FIXTURES["full"]
    )
    assert full["outcome"] == "hold" and full["exact_zero_step"] <= 40
    assert full["within_distance_budget"] and full["within_rotation_budget"]
    assert full["position_error_max_m"] <= distance
    assert full["heading_error_max_deg"] <= math.degrees(angle)
    assert full["drift_after_decision_m"] == 0.0
    linear = lp.stopping_case(
        COMMON,
        "ablation5",
        -0.1,
        0.15,
        "aligned",
        "slowest",
        4.0,
        options=METHOD_FIXTURES["ablation5"],
    )
    assert linear["outcome"] == "fault"
    assert linear["fault"] == "stopped_outside_certified_pocket_pose"
    assert linear["exact_zero_step"] is None and not linear["within_distance_budget"]
    assert linear["position_error_at_decision_m"] > PocketBudget().position_tolerance
    fastest = lp.stopping_case(
        COMMON,
        "ablation5",
        -0.1,
        0.15,
        "aligned",
        "fastest",
        4.0,
        options=METHOD_FIXTURES["ablation5"],
    )
    assert fastest["outcome"] == "hold" and fastest["drift_after_decision_m"] > 0
    with pytest.raises(ValueError, match="trigger domain"):
        lp.stopping_case(
            COMMON, "full", -0.2, 0.0, "aligned", "slowest", 1.0, options=METHOD_FIXTURES["full"]
        )


def test_sampled_stop_and_certified_boundary_are_exact():
    distance, steps = lp.sampled_stop(0.6, lambda v: 1.5, 0.02)
    assert steps == 20 and distance == pytest.approx(0.6**2 / 3.0)  # held = continuous
    sqrt = BrakingParameters(**COMMON["braking"])
    for v in (0.01, 0.3, 0.6):
        assert alpha_brk(lp.certified_gap(v, sqrt), sqrt) == pytest.approx(v, abs=1e-12)
        linear = LinearBarrierParameters(**COMMON["braking"], k1=2.0)
        assert lp.certified_gap(v, linear) == pytest.approx(v / 2)


def test_static_map_separates_the_braking_map_from_linear_gains():
    spec = {"h_max": 0.6, "h_step": 0.005, "v_step": 0.02, "linear_k1": [2, 20]}
    maps = lp.barrier_map(COMMON, spec)["maps"]
    for model in ("a_eff", "actuator_net_limit", "cruise_box"):
        assert maps["sqrt"]["models"][model]["unsound_cells"] == 0
        assert maps["linear_k1_2"]["models"][model]["unsound_cells"] == 0
    brake = maps["sqrt"]["models"]["brake_box_max"]
    assert 0 < brake["maximum_boundary_shortfall_m"] < COMMON["geometry"]["pair_clearance"]
    assert brake["contact_cells"] == 0
    actuator = "actuator_net_limit"
    assert (
        maps["linear_k1_2"]["models"][actuator]["conservative_cells"]
        > 3 * maps["sqrt"]["models"][actuator]["conservative_cells"]
    )
    assert maps["linear_k1_20"]["models"][actuator]["contact_cells"] > 0


def test_closed_loop_approach_retains_initial_admission_and_rejected_empty_interval():
    from python_sim.benchmarks.world import CorridorWorld
    from python_sim.core.sqrt_stopping_automaton import MotionMode
    from python_sim.dynamics.diff_drive_2nd_order import State

    spec = {**PROTOCOL["barrier_loop"], "horizon_s": 0.1, "dt": 0.02}
    full, arrays = lp.loop_case(COMMON, spec, "full", 0.2, 0.6, options=METHOD_FIXTURES["full"])
    assert full["admitted"] and full["control_steps"] == 5
    assert not lp.loop_case(
        COMMON, spec, "ablation2", 0.2, 0.6, options=METHOD_FIXTURES["ablation2"]
    )[0]["admitted"]
    unguarded, _ = lp.loop_case(
        COMMON, spec, "full_unguarded", 0.2, 0.6, options=METHOD_FIXTURES["full_unguarded"]
    )
    linear, _ = lp.loop_case(
        COMMON,
        spec,
        "ablation2_unguarded",
        0.2,
        0.6,
        options=METHOD_FIXTURES["ablation2_unguarded"],
    )
    assert unguarded["empty_interval_steps"] == 0
    # Legacy method names do not bypass the runner's initial backup admission.
    assert not linear["admitted"] and linear["control_steps"] == 0
    assert linear["first_empty_interval_s"] is None
    snapshots = []
    for method in ("full_unguarded", "ablation2_unguarded"):
        controller = lp.fleet.make_controller(
            COMMON, CorridorWorld(**spec["world"]), 2, METHOD_FIXTURES[method]
        )
        states = [
            State(-(2 * controller.shapes[0].half_length + 0.2), 0, 0, 0.6),
            State(0, 0, 0),
        ]
        snapshots.append(
            controller.constraints(
                states,
                [MotionMode.CRUISE, MotionMode.YIELD_HOLD],
                lp.fleet.resolve_priorities(spec["priorities"], 2),
            )
        )
    assert snapshots[0].allocations[0, 1].interval.feasible
    assert not snapshots[1].allocations[0, 1].interval.feasible
    assert snapshots[1].pairs[0, 1].psi1 < snapshots[0].pairs[0, 1].psi1 < 0
    again, repeat = lp.loop_case(COMMON, spec, "full", 0.2, 0.6, options=METHOD_FIXTURES["full"])
    assert again == full
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], repeat[key])


def test_tiny_probe_run_audits(tmp_path):
    protocol = deepcopy(PROTOCOL)
    protocol["stopping"].update(
        speeds=[-0.1], omegas=[0.15], placements=["aligned"], policies=["slowest"], horizon_s=1.0
    )
    protocol["barrier_map"].update(h_step=0.05, v_step=0.1, linear_k1=[2])
    protocol["barrier_loop"].update(
        gaps=[0.4], speeds=[0.3], methods=["full", "ablation2_unguarded"], horizon_s=0.1
    )
    lp.run_probes(tmp_path / "probe", protocol, workers=2)
    manifest = json.loads((tmp_path / "probe" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    report = lp.audit_probes(tmp_path / "probe", workers=2)
    assert report == {"status": "pass", "replayed": 2, "issues": []}
    with pytest.raises(ValueError, match="never overwrite"):
        lp.audit_probes(tmp_path / "probe", workers=2)
    with pytest.raises(ValueError, match="new or empty"):
        lp.run_probes(tmp_path / "probe", protocol, workers=2)
