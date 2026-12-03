import math

import numpy as np
import pytest

from python_sim.benchmarks.world import CorridorWorld, rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("name", ["exp1", "exp3"])
def test_nominal_closed_loop_reaches_both_goals_with_hard_safety(stage1_results, name):
    result = stage1_results[name]
    s, a, common = result.summary, result.arrays, result.configuration["common"]
    assert s["success"] and s["termination"] == "goals_reached"
    assert all(s["goals_reached"])
    assert s["continuous_geometric_clearance_verified"]
    assert s["pair_clearance_lower_bound_m"] >= common["geometry"]["pair_clearance"]
    assert s["wall_clearance_lower_bound_m"] >= common["geometry"]["wall_clearance"]
    assert np.all(a["states"][-1, :, 3:] == 0)
    assert s["minimum_pair_h"] >= 0 and s["minimum_wall_h"] >= 0
    assert s["minimum_pair_psi1"] >= 0 and s["minimum_wall_psi1"] >= 0
    assert s["tier2_solves"] == 0 and s["maximum_safety_slack"] == 0
    assert s["empty_responsibility_intervals"] == 0
    assert s["maximum_actuator_utilization"] <= 1 + 1e-12
    assert s["parallel_constraint_steps"] > 0
    assert np.all(a["controls"] >= a["input_box_lower"] - 1e-10)
    assert np.all(a["controls"] <= a["input_box_upper"] + 1e-10)
    inputs = a["dense_actuator_inputs"]
    assert inputs[..., 0].min() >= common["drive"]["a_min"] - 1e-10
    assert inputs[..., 0].max() <= common["drive"]["a_max"] + 1e-10
    assert abs(inputs[..., 1]).max() <= common["drive"]["alpha_max"] + 1e-10
    # Check serialized coefficients against the actual control for each row.
    controls = a["controls"][a["constraint_step"], a["constraint_robot"]]
    residual = np.einsum("ni,ni->n", a["constraint_normal"], controls) + a["constraint_offset"]
    np.testing.assert_allclose(residual, a["constraint_residual"], atol=2e-12)
    assert residual.min() >= -common["qp"]["feasibility_tolerance"]


@pytest.mark.parametrize("name", ["exp1", "exp3"])
def test_between_check_clearance_bounds_cover_finer_physical_samples(stage1_results, name):
    result = stage1_results[name]
    common, a = result.configuration["common"], result.arrays
    world = CorridorWorld(**result.configuration["experiments"][name]["world"])
    shape = Rectangle(**common["shape"])
    candidates = {
        int(np.argmin(a["wall_clearance"].min(axis=1))),
        int(np.argmin(a["pair_clearance"])),
    }
    for k in candidates:
        fine = np.array(
            [
                DifferentialDrive.held_trajectory(
                    State(*state), acceleration, np.linspace(0, common["stopping"]["dt"], 101)
                )
                for state, acceleration in zip(
                    a["states"][k], a["net_accelerations"][k], strict=True
                )
            ]
        )
        pair_min = rectangle_distance(fine[0, :, :3], fine[1, :, :3], shape, shape).min()
        wall_min = np.array([world.wall_clearances(body[:, :3], shape).min() for body in fine])
        assert a["pair_clearance_lower_bound"][k] <= pair_min + 1e-12
        assert np.all(a["wall_clearance_lower_bound"][k] <= wall_min + 1e-12)


def test_pocket_cycle_has_exact_stop_pose_guards_dwell_and_no_u_turn(stage1_results):
    result = stage1_results["exp3"]
    s, a = result.summary, result.arrays
    common, scenario = result.configuration["common"], result.configuration["experiments"]["exp3"]
    events = s["yield_events"]
    assert [event["current"] for event in events] == [
        "YIELD_BRAKE",
        "YIELD_REV_CRUISE",
        "YIELD_REV_STOP",
        "YIELD_HOLD",
        "CRUISE",
    ]
    assert s["yield_cycle_complete"] and s["path_certificate"]["clear"]
    assert s["pocket_certificate"]["certified"] and s["certified_tracking_tube_observed"]
    assert (
        s["reverse_tracking_position_error_upper_bound_m"]
        <= s["path_certificate"]["position_tube_m"]
    )
    assert (
        s["reverse_tracking_heading_error_upper_bound_rad"]
        <= s["path_certificate"]["heading_tube_rad"]
    )
    dt = common["stopping"]["dt"]
    before_reverse = a["states"][round(events[1]["time"] / dt), 0]
    assert np.all(before_reverse[3:] == 0)
    holding, release = (round(events[k]["time"] / dt) for k in (3, 4))
    hold = a["states"][holding, 0]
    assert np.all(hold[3:] == 0)
    assert (
        np.linalg.norm(hold[:2] - scenario["pocket_pose"][:2])
        <= common["pocket_budget"]["position_tolerance"]
    )
    assert abs(hold[2] - scenario["pocket_pose"][2]) <= common["pocket_budget"]["heading_tolerance"]
    np.testing.assert_array_equal(
        a["states"][holding : release + 1, 0], np.broadcast_to(hold, (release - holding + 1, 5))
    )
    assert (release - holding) * dt >= common["pocket_budget"]["dwell_time"]
    assert a["states"][release, 1, 0] <= scenario["pocket_pose"][0] - scenario["clear_distance"]
    reverse = a["modes"][:, 0] == "YIELD_REV_CRUISE"
    assert np.any(reverse) and np.all(a["states"][:-1, 0, 3][reverse] <= 0)
    assert np.max(abs(a["states"][:-1, 0, 2][reverse])) < math.pi / 2


def test_blocked_third_vehicle_is_reported_and_stays_stopped(system_evidence):
    probe = system_evidence["blocked_retreat_probe"]
    assert not probe["task_success"] and probe["termination"] == "retreat_blocked"
    assert not probe["route_certificate"]["clear"]
    assert probe["final_mode"] == "YIELD_BRAKE"
    assert probe["both_channels_stopped"] and not probe["reverse_motion_attempted"]
    assert probe["last_half_second_pose_variation"] == 0
    assert probe["pair_clearance_lower_bound_m"] >= 0.02
    assert probe["wall_clearance_lower_bound_m"] >= 0.02
    assert probe["tier2_solves"] == 0


def test_position_circulation_survives_filter_at_rest_and_in_short_rollout(system_evidence):
    probe = system_evidence["stationary_circulation_probe"]
    assert probe["boundary_h"] >= 0
    assert probe["without_circulation_control_norm"] < 1e-7
    assert np.max(abs(probe["with_circulation_controls"][:, 1])) > 0.1
    assert probe["with_circulation_tiers"] == [1, 1]
    final = np.array(probe["one_second_final_states"])
    assert final[0, 1] < -1e-3 and final[1, 1] > 1e-3
    assert probe["one_second_pair_clearance_lower_bound_m"] >= 0.02
    assert probe["one_second_wall_clearance_lower_bound_m"] >= 0.02
    assert probe["one_second_tier2_solves"] == 0


def test_backup_hypotheses_and_hybrid_switch_evidence_are_explicit(system_evidence):
    backups = system_evidence["backup_stopping_probes"]
    for name, probe in backups.items():
        assert probe["both_channels_stopped"]
        assert math.isfinite(probe["minimum_backup_constraint_residual"])
        if name != "exp1_minimum_wall_clearance":
            assert probe["geometry_verified"] and probe["backup_common_feasible"]
    # A safely driven state can lie outside the safe stopping subset. Keep the
    # diagnostic rejection: it must not be silently called an invariant set.
    rejected = backups["exp1_minimum_wall_clearance"]
    assert not rejected["geometry_verified"]
    assert rejected["minimum_sampled_h"] < 0
    assert rejected["wall_clearance_lower_bound_m"] < 0.02
    # R6 gives the other distinction: even a geometrically safe backup can be
    # incompatible with the parallel constraint when the stop box is hard.
    conflict = system_evidence["parallel_stop_conflict_probe"]
    assert conflict["both_channels_stopped"] and conflict["geometry_verified"]
    assert not conflict["backup_common_feasible"]
    assert conflict["tier2_solves_for_same_states"] > 0
    hybrid = system_evidence["hybrid_switch_probe"]
    assert hybrid["yield_switches"] <= hybrid["conditional_switch_bound_m_emg_zero"]
    assert hybrid["observed_hold_s"] >= hybrid["required_dwell_s"]
    assert hybrid["finite_goal_arrival_observed"]
