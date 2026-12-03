"""Mainline contracts: guard isolation, saturation threshold, independent witness."""

from copy import deepcopy

import numpy as np
import pytest

from python_sim.benchmarks import mainline_recovery as recovery
from python_sim.benchmarks.fleet import replay_trial, run_trial
from python_sim.core.sqrt_stopping_automaton import (
    saturation_covering_gains,
    stopping_magnitudes,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive
from tests.method_fixtures import METHOD_FIXTURES


def test_calibration_covers_both_channels_and_threshold_is_necessary():
    drive, dt = DifferentialDrive(), 0.02
    gains = saturation_covering_gains(drive, dt)
    for limit, gain in zip(drive.parameters.net_limits, gains, strict=True):
        speeds = np.r_[0, np.geomspace(1e-10, 1, 150), limit * dt]
        for speed in speeds:
            _, high = stopping_magnitudes(speed, limit, 0.5, gain, dt)
            assert high == pytest.approx(min(limit, speed / dt), abs=1e-12)
        _, short = stopping_magnitudes(limit * dt, limit, 0.5, gain * 0.99, dt)
        assert short < limit


def test_core_loop_never_constructs_successor_guard():
    import python_sim.benchmarks.fleet as fleet

    assert not hasattr(fleet, "SuccessorGuard")
    protocol = recovery.load_config(recovery.DEFAULT_PROTOCOL)
    scene = recovery.scenario(protocol, 1.6)
    scene["max_time"] = 0.04
    for method in ("full_core", "ablation1_core", "ablation3_core"):
        result = run_trial(
            {
                "common": recovery.common_config(protocol),
                "scenario": scene,
                "method": {"name": method, **METHOD_FIXTURES[method]},
            }
        )
        assert result.summary["initial_backup_admission"] is None
        assert set(result.arrays["control_source"]) == {"qp"}
        assert np.all(result.arrays["control_chain_seconds"] >= result.arrays["controller_seconds"])
        replay_trial(result)


def test_independent_witness_and_calibrated_satcut_equality():
    protocol = recovery.load_config(recovery.DEFAULT_PROTOCOL)
    common = recovery.common_config(protocol)
    witness, arrays = recovery.straight_witness(common, recovery.scenario(protocol, 1.3))
    assert witness["status"] == "verified"
    assert len(arrays["states"]) > 1
    for speed in (-0.02, -0.05, -0.1):
        calibrated, ca = recovery.stop_rollout(common, speed, 0.15, "full_calibrated_max")
        saturated, sa = recovery.stop_rollout(common, speed, 0.15, "satcut")
        np.testing.assert_array_equal(ca["states"], sa["states"])
        assert calibrated == saturated


def test_instance_grid_has_all_declared_cells():
    protocol = deepcopy(recovery.load_config(recovery.DEFAULT_PROTOCOL))
    assert len(list(recovery.cases(protocol, "width"))) == 12
    assert len(list(recovery.cases(protocol, "wall"))) == 6
    assert len(list(recovery.cases(protocol, "asymmetric"))) == 6


def test_v2_protocol_scene_rules_and_audited_clearance():
    protocol = recovery.load_config(recovery.ROOT / "configs/mainline_recovery_v2.json")
    common = recovery.common_config(protocol)
    assert common["required_clearance_m"] == 0.02
    assert common["geometry"]["wall_clearance"] > common["required_clearance_m"]
    walls = dict(recovery.cases(protocol, "wall"))
    assert len(walls) == 6
    assert all(scene["peer_circulation"] is False for scene in walls.values())
    asymmetric = dict(recovery.cases(protocol, "asymmetric"))
    assert len(asymmetric) == 12
    weak = asymmetric["priority_0_speed_0.6_drive_weak"]
    assert weak["drive_overrides"] == [None, {"a_min": -1.3, "a_max": 1.3}]
    assert asymmetric["priority_1_speed_0.35_drive_shared"]["drive_overrides"] == [None, None]
    scene = deepcopy(walls["wall_0.080_omega_0"])
    scene["max_time"] = 0.1
    result = run_trial(
        {
            "common": common,
            "scenario": scene,
            "method": {"name": "full_core", **METHOD_FIXTURES["full_core"]},
        }
    )
    # The controller never sees circulation and the audit uses the 2 cm task value.
    assert result.configuration["common"]["required_clearance_m"] == 0.02
    replay_trial(result)


def test_required_clearance_cannot_exceed_controller_clearance():
    protocol = recovery.load_config(recovery.DEFAULT_PROTOCOL)
    common = recovery.common_config(protocol)
    common["required_clearance_m"] = 0.05
    scene = recovery.scenario(protocol, 1.6)
    scene["max_time"] = 0.04
    with pytest.raises(ValueError, match="required_clearance_m"):
        run_trial(
            {
                "common": common,
                "scenario": scene,
                "method": {"name": "full_core", **METHOD_FIXTURES["full_core"]},
            }
        )


def test_section8_repair_factors_and_deterministic_replay():
    protocol = recovery.load_config(recovery.ROOT / "configs/mainline_recovery_v3_section8.json")
    common = recovery.common_config(protocol)
    assert set(protocol["methods"]) == {
        "full_core",
        "full_cap_core",
        "full_wall_core",
        "full_sep_core",
        "full_cap_wall_core",
        "full_cap_sep_core",
        "full_wall_sep_core",
        "full_v3_core",
    }
    scene = recovery.scenario(protocol, 1.3, 0.0)
    scene["max_time"] = 0.06
    for method in ("full_cap_core", "full_wall_core", "full_sep_core", "full_v3_core"):
        result = run_trial(
            {
                "common": common,
                "scenario": scene,
                "method": {"name": method, **METHOD_FIXTURES[method]},
            }
        )
        assert result.summary["candidate_tier2_solves"] == 0
        assert result.summary["continuous_geometric_clearance_verified"] is True
        replay_trial(result)


def test_v3_propositions_static_capability_corner_wall_and_separation_branch():
    import math

    from python_sim.benchmarks.world import CorridorWorld
    from python_sim.controller import DistributedSafetyFilter
    from python_sim.core._rectangle_distance import rectangle_distance_relative
    from python_sim.core.decoupled_responsibility import (
        RobustnessBounds,
        allocate_responsibility,
        control_support,
    )
    from python_sim.core.lexicographic_hocbf_qp import QPParameters
    from python_sim.core.smooth_sat_cbf import (
        BrakingParameters,
        GeometryParameters,
        ParallelParameters,
        Rectangle,
        Wall,
        WallSamplingParameters,
        corner_wall_constraints,
        legacy_pair_candidates,
    )
    from python_sim.core.sqrt_stopping_automaton import (
        MotionMode,
        StoppingParameters,
        net_input_box,
    )
    from python_sim.core.types import AffineConstraint
    from python_sim.dynamics.diff_drive_2nd_order import State

    drive = DifferentialDrive()
    shape = Rectangle()
    geo_params = GeometryParameters()
    brk_params = BrakingParameters()
    stop_params = StoppingParameters()
    state_probe = State(0.0, 0.0, 0.0, 0.35, 0.0)
    box = drive.actuator_box_for_net(
        state_probe, net_input_box(state_probe, MotionMode.CRUISE, drive, stop_params)
    )

    # 1. Proposition 2**: Static capability support domain is a contraction and guarantees Tier-1 compatibility
    wall_row = AffineConstraint(np.array([0.0, 0.5]), -0.05, "wall_bottom")
    parallel_row = AffineConstraint(np.array([0.0, -1.0]), 0.8, "parallel")
    a_pair_i = np.array([-0.4, -0.6])
    a_pair_j = np.array([-0.4, 0.2])
    c_legacy_i, _ = control_support(a_pair_i, box, [parallel_row])
    c_static_i, _ = control_support(a_pair_i, box, [wall_row, parallel_row])
    assert c_static_i < c_legacy_i
    alloc_static = allocate_responsibility(
        a_pair_i,
        a_pair_j,
        -0.12,
        box,
        box,
        priority=0.8,
        parallel_i=[wall_row, parallel_row],
        parallel_j=[parallel_row],
    )
    assert alloc_static.interval.feasible

    # 2. Lemma 1**: 4-corner wall CBF matches exact vertex wall clearance and preserves angular feasibility
    wall = Wall(normal=np.array([0.0, -1.0]), offset=0.70, label="bottom")
    state_wall = State(0.0, -0.37, -0.01, 0.30, 0.0)
    rows, min_h, _, _ = corner_wall_constraints(
        state_wall,
        drive,
        wall,
        shape,
        geo_params,
        brk_params,
        sampling=WallSamplingParameters(state_assertions_in_qp=True),
    )
    assert len(rows) == 10  # four vertices, cycle/start certificates, four end budgets
    exact_min_h = min(
        wall.offset - float(wall.normal @ c) - geo_params.wall_clearance
        for c in shape.corners(state_wall.q)
    )
    assert min_h == pytest.approx(exact_min_h, abs=1e-12)
    # Positive restoring angular acceleration satisfies the complete row group.
    u_restore = np.array([0.0, 0.5])
    assert all(float(r.normal @ u_restore + r.offset) >= 0.0 for r in rows)

    # 3. Proposition 1**: Certified non-rotating separation branch is a strict lower bound on pair distance
    state_i = State(-0.75, -0.35, 0.02, 0.35, 0.0)
    state_j = State(0.75, 0.35, math.pi + 0.02, 0.35, 0.0)
    cands = legacy_pair_candidates(
        [state_i, state_j], [shape, shape], [drive, drive], geo_params, brk_params
    )
    assert len(cands) >= 2
    d_exact = (
        float(rectangle_distance_relative(state_i.q, state_j.q, shape, shape))
        - geo_params.pair_clearance
    )
    for cand in cands[1:]:
        assert cand.h <= d_exact + 1e-12
        assert cand.psi1 >= 0.0

    # Verify controller solves with zero Tier-2 slack on this configuration
    world = CorridorWorld(x_min=-5.0, x_max=5.0, width=1.60)
    ctrl = DistributedSafetyFilter(
        world,
        [shape, shape],
        [drive, drive],
        geometry=geo_params,
        braking=brk_params,
        parallel=ParallelParameters(),
        stopping=stop_params,
        qp=QPParameters(),
        robustness=RobustnessBounds(),
        static_capability_domain=True,
        corner_wall_cbf=True,
        keep_separation_branch=True,
    )
    snap = ctrl.constraints(
        [state_i, state_j],
        [MotionMode.CRUISE, MotionMode.CRUISE],
        {(0, 1): 0.5},
    )
    assert snap.allocations[(0, 1)].interval.feasible
