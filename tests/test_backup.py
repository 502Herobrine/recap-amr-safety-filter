import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim.backup import BackupAdmissionChecker, BackupSupervisor, TerminalPose
from python_sim.benchmarks.stage_one import load_config, make_filter, run_experiment
from python_sim.benchmarks.verification import parallel_stop_conflict_case
from python_sim.benchmarks.world import CorridorWorld, swept_clearance_bounds
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State


def moving_pair():
    controller = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    return controller, [State(-1, 0, 0, 0.15), State(1, 0, math.pi, 0.15)]


def integrate(controller, states, controls):
    return [
        drive.step(state, control, controller.stopping.dt)
        for drive, state, control in zip(controller.drives, states, controls, strict=True)
    ]


def test_admitted_backup_executes_candidate_without_qp_and_holds_until_release(monkeypatch):
    controller, states = moving_pair()
    supervisor = BackupSupervisor(controller)
    modes = [MotionMode.CRUISE] * 2
    nominal = np.ones((2, 2))

    def unexpected_solve(*args, **kwargs):
        raise AssertionError("An admitted backup must execute its own checked controls")

    with monkeypatch.context() as patch:
        patch.setattr(controller.solver, "solve", unexpected_solve)
        command = supervisor.step(states, modes, nominal, request_backup=True)
        admission = supervisor.last_admission
        assert admission.accepted and command.event["status"] == "accepted"
        stop_steps = len(admission.arrays["states"]) - 1
        # Execute outside the admission rollout and remain in hold for 0.4 s.
        for k in range(stop_steps + 20):
            assert command.filtered is None
            assert command.source == ("backup" if k < stop_steps else "backup_hold")
            np.testing.assert_array_equal(
                command.controls, admission.arrays["controls"][min(k, stop_steps)]
            )
            assert (
                min(r.min() for r in command.residuals)
                >= -controller.solver.parameters.feasibility_tolerance
            )
            steps = integrate(controller, states, command.controls)
            pairs, walls = swept_clearance_bounds(steps, controller.world, controller.shapes)
            assert min(pairs.values()) >= controller.geometry.pair_clearance
            assert min(walls) >= controller.geometry.wall_clearance
            states = [step.state for step in steps]
            np.testing.assert_array_equal(
                [s.as_array() for s in states], admission.arrays["states"][min(k + 1, stop_steps)]
            )
            command = supervisor.step(states, modes, nominal)
    assert all(s.v == 0 and s.omega == 0 for s in states)
    assert supervisor.active
    supervisor.release()
    assert supervisor.step(states, modes, nominal).source == "qp"


@pytest.mark.parametrize("change", ["peer_state", "priority"])
def test_stale_backup_is_invalidated_before_next_control(change):
    controller, states = moving_pair()
    supervisor = BackupSupervisor(controller)
    modes, nominal = [MotionMode.CRUISE] * 2, np.zeros((2, 2))
    first = supervisor.step(states, modes, nominal, request_backup=True)
    states = [step.state for step in integrate(controller, states, first.controls)]
    priority = None
    if change == "peer_state":
        states[1] = replace(states[1], y=states[1].y + 1e-10)
    elif change == "priority":
        priority = {(0, 1): 0.75}
    expected = controller.filter(states, modes, nominal, priorities=priority)
    decision = supervisor.step(states, modes, nominal, priorities=priority)
    assert decision.source == "qp" and not supervisor.active
    assert decision.event["status"] == "invalidated"
    assert decision.event["reason"] == (
        "state_mismatch" if change == "peer_state" else "context_changed"
    )
    np.testing.assert_array_equal(decision.controls, [s.control for s in expected.solutions])


def test_configuration_update_rebinds_backup_checkers_and_discards_the_old_plan():
    controller, states = moving_pair()
    supervisor = BackupSupervisor(controller)
    modes, nominal = [MotionMode.CRUISE] * 2, np.zeros((2, 2))
    first = supervisor.step(states, modes, nominal, request_backup=True)
    states = [step.state for step in integrate(controller, states, first.controls)]
    common = load_config()["common"]
    common["configuration_version"] = controller.configuration_version + 1
    common["drive"]["b_v"] = 1.01
    updated = make_filter(common, controller.world)
    supervisor.reconfigure(updated)
    assert not supervisor.active and supervisor.last_admission is None
    assert all(checker.controller.configuration_version == common["configuration_version"]
               for checker in supervisor.checkers)
    expected = updated.filter(states, modes, nominal)
    decision = supervisor.step(states, modes, nominal)
    assert decision.source == "qp"
    np.testing.assert_array_equal(decision.controls, [s.control for s in expected.solutions])
    with pytest.raises(ValueError, match="newer configuration_version"):
        supervisor.reconfigure(controller)


def test_r6_safe_geometry_is_rejected_and_actual_tier2_is_not_hidden():
    common, world, states = parallel_stop_conflict_case(load_config()["common"])
    controller = make_filter(common, world)
    supervisor = BackupSupervisor(controller)
    modes = [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
    nominal = np.zeros((2, 2))
    expected = controller.filter(states, modes, nominal)
    decision = supervisor.step(states, modes, nominal, request_backup=True)
    admission = supervisor.last_admission
    assert admission.metrics["geometry_verified"] and admission.metrics["both_channels_stopped"]
    assert not admission.accepted and not admission.metrics["backup_common_feasible"]
    assert "parallel_constraint" in {issue.code for issue in admission.issues}
    assert decision.source == "qp" and not supervisor.active
    np.testing.assert_array_equal(decision.controls, [s.control for s in expected.solutions])
    assert decision.filtered.solutions[0].tier == 2
    assert decision.filtered.solutions[0].maximum_slack > 0
    assert not np.array_equal(decision.controls, admission.arrays["controls"][0])


def test_terminal_hold_and_requested_pocket_pose_are_checked_even_from_rest():
    configuration = load_config()
    scenario = configuration["experiments"]["exp3"]
    controller = make_filter(configuration["common"], CorridorWorld(**scenario["world"]))
    states = [State(*scenario["pocket_pose"]), State(2.8, 0, math.pi)]
    checker = BackupAdmissionChecker(controller, max_time=0.01)
    target = TerminalPose(0, scenario["pocket_pose"], 0.05, math.radians(5))
    good = checker.assess(states, terminal_poses=[target])
    assert good.accepted and good.metrics["stop_time_s"] == 0
    assert good.metrics["terminal_hold_verified"]
    assert math.isfinite(good.metrics["wall_clearance_lower_bound_m"])
    bad = checker.assess(states, terminal_poses=[replace(target, pose=[-1, 0.8, 0])])
    assert not bad.accepted and {i.code for i in bad.issues} == {"terminal_pose"}
    # Exact zero velocities alone are not enough for a legal terminal hold.
    overlapping = checker.assess([states[0], states[0]])
    assert not overlapping.accepted and not overlapping.metrics["terminal_hold_verified"]
    assert "pair_clearance" in {i.code for i in overlapping.issues}


def test_short_horizon_and_illegal_mode_domain_are_explicit_rejections():
    controller, states = moving_pair()
    short = BackupAdmissionChecker(controller, max_time=0.02).assess(states)
    assert not short.accepted and not short.metrics["both_channels_stopped"]
    assert short.metrics["stop_time_s"] is None
    assert short.arrays["times"][-1] <= 0.02
    assert "stop_horizon_exceeded" in {i.code for i in short.issues}
    states[0] = replace(states[0], v=controller.stopping.v_max + 0.1)
    invalid = BackupAdmissionChecker(controller).assess(states)
    assert not invalid.accepted and not invalid.metrics["input_verified"]
    assert "invalid_stop_domain" in {i.code for i in invalid.issues}


def test_reverse_backup_stops_inside_requested_pocket_pose():
    configuration = load_config()
    scenario = configuration["experiments"]["exp3"]
    controller = make_filter(configuration["common"], CorridorWorld(**scenario["world"]))
    states = [State(-1.99, 0.8, 0, -0.08, 0.03), State(2.8, 0, math.pi)]
    target = TerminalPose(0, scenario["pocket_pose"], 0.05, math.radians(5))
    supervisor = BackupSupervisor(controller)
    modes = [MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_HOLD]
    decision = supervisor.step(
        states, modes, np.zeros((2, 2)), request_backup=True, terminal_poses=[target]
    )
    assert supervisor.last_admission.accepted
    assert decision.modes[0] == MotionMode.YIELD_REV_STOP
    for _ in range(len(supervisor.last_admission.arrays["states"])):
        assert decision.source in ("backup", "backup_hold")
        states = [step.state for step in integrate(controller, states, decision.controls)]
        assert states[0].v <= 0
        decision = supervisor.step(states, modes, np.zeros((2, 2)))
    assert decision.source == "backup_hold"
    assert states[0].v == 0 and states[0].omega == 0
    assert np.linalg.norm(states[0].q[:2] - target.pose[:2]) <= target.position_tolerance
    assert abs(states[0].theta - target.pose[2]) <= target.heading_tolerance


@pytest.mark.integration
@pytest.mark.parametrize(
    "name, snapshot", [("exp1", "initial"), ("exp1", "closest_pair"), ("exp3", "initial")]
)
def test_existing_positive_snapshots_are_admitted_and_execute_to_the_checked_terminal(
    stage1_results, name, snapshot
):
    result = stage1_results[name]
    k = 0 if snapshot == "initial" else int(np.argmin(result.arrays["pair_clearance"]))
    controller = make_filter(
        result.configuration["common"],
        CorridorWorld(**result.configuration["experiments"][name]["world"]),
    )
    supervisor = BackupSupervisor(controller)
    states = [State(*row) for row in result.arrays["states"][k]]
    modes = [MotionMode(mode) for mode in result.arrays["modes"][k]]
    priorities = {(0, 1): 0.75 if name == "exp3" else 0.5}
    decision = supervisor.step(
        states,
        modes,
        result.arrays["nominal_controls"][k],
        priorities=priorities,
        request_backup=True,
    )
    admission = supervisor.last_admission
    assert admission.accepted
    for _ in range(len(admission.arrays["states"])):
        assert decision.source in ("backup", "backup_hold")
        states = [step.state for step in integrate(controller, states, decision.controls)]
        decision = supervisor.step(states, modes, np.zeros((2, 2)), priorities=priorities)
    np.testing.assert_array_equal([s.as_array() for s in states], admission.arrays["states"][-1])
    assert decision.source == "backup_hold"


def test_wall_counterexample_is_rejected_and_normal_closed_loop_control_is_applied():
    configuration = load_config()
    controller = make_filter(
        configuration["common"],
        CorridorWorld(**configuration["experiments"]["exp1"]["world"]),
    )
    supervisor = BackupSupervisor(controller)
    # Fixed near-wall state: the initial rows pass but the stopping rollout
    # does not certify the wall margin. Do not select this fixture from a
    # changing closed-loop trajectory.
    states = [
        State(1.37598883, -0.2878, 0.46262685, 0.37224097, 0.5),
        State(-1.37598883, 0.2878, math.pi + 0.46262685, 0.37224097, 0.5),
    ]
    modes, nominal = [MotionMode.CRUISE] * 2, np.zeros((2, 2))
    expected = controller.filter(states, modes, nominal)
    decision = supervisor.step(
        states,
        modes,
        nominal,
        request_backup=True,
    )
    admission = supervisor.last_admission
    assert not admission.accepted and not supervisor.active
    # Every initial hard row passes. The failure lies later in the candidate
    # trajectory, so an instantaneous check would incorrectly admit it.
    assert admission.arrays["minimum_residual"][0] > 0
    assert admission.arrays["minimum_h"][0] > 0
    assert not admission.metrics["geometry_verified"]
    assert admission.metrics["wall_clearance_lower_bound_m"] < controller.geometry.wall_clearance
    assert "wall_clearance" in {i.code for i in admission.issues}
    assert decision.source == "qp" and decision.event["status"] == "rejected"
    np.testing.assert_array_equal(decision.controls, [s.control for s in expected.solutions])
    steps = integrate(controller, states, decision.controls)
    assert not np.array_equal([s.state.as_array() for s in steps], [s.as_array() for s in states])


def test_scenario_runner_logs_accepted_backup_as_an_intentional_stop_not_goal_success():
    result = run_experiment("exp3", backup_at=0, max_time=2)
    assert result.summary["backup_completed"] and not result.summary["success"]
    assert result.summary["termination"] == "backup_stopped"
    assert result.summary["backup_events"][0]["status"] == "accepted"
    assert result.summary["qp_ms"]["p50"] is None
    assert np.all(result.arrays["tiers"] == 0)
    assert result.arrays["control_source"][-1] == "backup_hold"
    np.testing.assert_array_equal(result.arrays["states"][-1], result.arrays["states"][-2])
