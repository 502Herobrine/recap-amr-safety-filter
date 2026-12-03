"""Terminal stop conflicts use a legal mode only after complete safety admission."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

from python_sim.benchmarks import fleet, pocket
from python_sim.benchmarks.mainline_recovery import common_config
from python_sim.benchmarks.stage_one import ROOT, load_config
from python_sim.benchmarks.terminal_recovery import (
    RecoveryParameters,
    TerminalRecovery,
    recovery_summary,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES


def _configuration(method="full_sampled_terminal_core"):
    common = common_config(load_config(ROOT / "configs/mainline_recovery_v3_section8.json"))
    return {
        "common": common,
        "scenario": {
            "name": "frontier_terminal_stop_counterexample",
            "world": {"type": "corridor", "x_min": -4.0, "x_max": 4.0, "width": 1.3},
            # Frozen width_1.30/1001 cycle 1405, before its sole legacy Tier-2.
            "initial_states": [
                [
                    3.145059756501304,
                    -0.21575613331305035,
                    -0.2458611241219274,
                    -0.01000000000000001,
                    0.0,
                ],
                [-3.1998377916650496, 0.00027760412227558065, 3.1789186816707082, 0.0, 0.0],
            ],
            "goals": [[3.2, 0.0, 0.0], [-3.2, 0.0, math.pi]],
            "cruise_speed": 0.35,
            "max_time": 0.04,
            "priorities": {"mode": "uniform", "value": 0.5},
            "stagnation_window_s": 5.0,
            "stagnation_position_span_m": 0.01,
            "stagnation_goal_progress_m": 0.01,
            "trace": "full",
        },
        "method": {"name": method, **METHOD_FIXTURES[method]},
    }


def _fixture(method="full_sampled_terminal_core"):
    config, controller, nominal, _ = fleet.setup(_configuration(method))
    states = [State(*values) for values in config["scenario"]["initial_states"]]
    parameters = RecoveryParameters(**config["scenario"]["terminal_recovery"])
    recovery = TerminalRecovery(parameters, len(states), controller.stopping.dt)
    recovery.phase[0] = "stop"
    return config, controller, nominal, states, recovery


def _local_lp(box, rows):
    return linprog(
        np.zeros(2),
        A_ub=-np.array([row.normal for row in rows]).reshape(-1, 2),
        b_ub=np.array([row.offset for row in rows]),
        bounds=list(zip(box.lower, box.upper, strict=True)),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )


def _assert_complete_domain(snapshot):
    assert np.all(snapshot.static_support_nonempty)
    assert np.all(snapshot.common_feasible)
    for box, rows in zip(snapshot.boxes, snapshot.rows, strict=True):
        independent = _local_lp(box, rows)
        assert independent.success, independent.message
        assert min(row.residual(independent.x) for row in rows) >= -2e-9
    for choices in (snapshot.static_cycle_certificates, snapshot.pair_cycle_certificates):
        assert choices
        assert all(choice.admitted and choice.certificate.admissible for choice in choices.values())


def _integrate(state, shape, command, times):
    def rhs(_time, values):
        _, _, heading, speed, yaw_rate = values
        return [speed * math.cos(heading), speed * math.sin(heading), yaw_rate, *command]

    solution = solve_ivp(
        rhs,
        (0.0, times[-1]),
        state.as_array(),
        method="DOP853",
        rtol=2e-13,
        atol=2e-14,
        t_eval=times,
    )
    assert solution.success
    values = solution.y.T
    local = np.array(
        [
            [-shape.half_length, -shape.half_width],
            [shape.half_length, -shape.half_width],
            [shape.half_length, shape.half_width],
            [-shape.half_length, shape.half_width],
        ]
    )
    heading = values[:, 2]
    c, s = np.cos(heading), np.sin(heading)
    rotation = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)
    return values, np.einsum("tij,kj->tki", rotation, local) + values[:, None, :2]


def _polygon_distance(first, second):
    """Independent polygon oracle, from SAT overlap and point-segment distances."""
    separated = False
    for points in (first, second):
        edges = np.roll(points, -1, axis=0) - points
        for edge in edges:
            axis = np.array([-edge[1], edge[0]])
            one, two = first @ axis, second @ axis
            separated |= bool(max(one) < min(two) or max(two) < min(one))
    if not separated:
        return 0.0
    minimum = math.inf
    for points, boundary in ((first, second), (second, first)):
        for start, finish in zip(boundary, np.roll(boundary, -1, axis=0), strict=True):
            edge = finish - start
            projection = np.clip((points - start) @ edge / (edge @ edge), 0.0, 1.0)
            distances = np.linalg.norm(points - start - projection[:, None] * edge, axis=1)
            minimum = min(minimum, float(min(distances)))
    return minimum


def _assert_independent_hold(controller, states, filtered):
    dt = controller.stopping.dt
    times = np.linspace(0.0, dt, 101)
    values, points, remainders, next_states = [], [], [], []
    controls = np.array([solution.control for solution in filtered.solutions])
    for state, shape, drive, control in zip(
        states, controller.shapes, controller.drives, controls, strict=True
    ):
        command = drive.net_acceleration(state, control)
        trajectory, corners = _integrate(state, shape, command, times)
        actual = drive.step(state, control, dt)
        np.testing.assert_allclose(actual.state.as_array(), trajectory[-1], rtol=0, atol=3e-13)
        parameters = drive.parameters
        denominators = np.where(parameters.damping_bounds > 0, parameters.damping_bounds, 1)
        damping = -parameters.damping_bounds * np.tanh(
            parameters.damping_slopes * trajectory[:, 3:] / denominators
        )
        raw = (command - damping) / parameters.gains
        assert np.all(raw >= parameters.actuator_box.lower - 1e-12)
        assert np.all(raw <= parameters.actuator_box.upper + 1e-12)
        speed_bound = np.max(abs(trajectory[:, 3]) + shape.radius * abs(trajectory[:, 4]))
        remainders.append(speed_bound * np.max(np.diff(times)) / 2)
        values.append(trajectory)
        points.append(corners)
        next_states.append(actual.state)
    for robot, corners in enumerate(points):
        wall_distance = min(
            float(np.min(wall.offset - corners @ wall.normal)) for wall in controller.walls
        )
        assert wall_distance - remainders[robot] >= 0.02
    distance = min(_polygon_distance(one, two) for one, two in zip(*points, strict=True))
    assert distance - sum(remainders) >= 0.02
    for (robot, _), choice in filtered.static_cycle_certificates.items():
        assert choice.certificate.minimum_cycle_lower_bound([controls[robot], [0, 0]]) >= 0
    for pair, choice in filtered.pair_cycle_certificates.items():
        assert choice.certificate.minimum_cycle_lower_bound(controls[list(pair)]) >= 0
    return next_states


def _apply(config, controller, nominal, states, recovery, time_s=0):
    modes = [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD]
    zeros = np.zeros((2, 2))
    return recovery.apply(
        controller,
        states,
        config["scenario"]["goals"],
        modes,
        zeros,
        zeros,
        {(0, 1): 0.5},
        [True, True],
        nominal,
        time_s,
        guarded=False,
    )


def test_frozen_terminal_conflict_recovers_in_two_certified_holds_and_exact_rest():
    config, controller, nominal, states, recovery = _fixture()
    original = controller.constraints(states, [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD])
    assert not _local_lp(original.boxes[0], original.rows[0]).success
    assert not original.static_support_nonempty[0]
    expected_commands = [
        [0.4855288785247989, 0.08164247194297614],
        [0.01447112147520131, -0.08164247194297612],
    ]
    for cycle, expected in enumerate(expected_commands):
        modes, references, raw, priorities, record = _apply(
            config, controller, nominal, states, recovery, cycle * controller.stopping.dt
        )
        assert modes == [
            MotionMode.YIELD_REV_CRUISE if cycle == 0 else MotionMode.YIELD_REV_STOP,
            MotionMode.YIELD_HOLD,
        ]
        assert record["recovery_stop_mode_changed"].tolist() == [cycle == 0, False]
        assert not np.any(record["recovery_stop_mode_rejected"])
        assert priorities == {(0, 1): 0.5}
        assert recovery.phase[0] == "stop"
        np.testing.assert_array_equal(references, np.zeros((2, 2)))
        filtered = controller.filter(states, modes, raw, references, priorities)
        assert [solution.tier for solution in filtered.solutions] == [1, 1]
        assert all(solution.maximum_slack == 0 for solution in filtered.solutions)
        _assert_complete_domain(filtered)
        np.testing.assert_allclose(
            controller.drives[0].net_acceleration(states[0], filtered.solutions[0].control),
            expected,
            rtol=0,
            atol=3e-11,
        )
        states = _assert_independent_hold(controller, states, filtered)
    assert all(state.v == 0 and state.omega == 0 for state in states)
    _assert_complete_domain(controller.constraints(states, [MotionMode.YIELD_HOLD] * 2))


def test_compatible_stop_preserves_original_mode_reference_and_input():
    config, controller, nominal, states, recovery = _fixture()
    states = [State(0.0, 0.0, 0.0, -0.01, 0.0), states[1]]
    off = deepcopy(recovery)
    off.parameters = RecoveryParameters(enabled=True, interior_drift_share=False)
    baseline = _apply(config, controller, nominal, states, off)
    actual = _apply(config, controller, nominal, states, recovery)
    assert actual[0] == baseline[0] and actual[3] == baseline[3]
    for index in (1, 2):
        np.testing.assert_array_equal(actual[index], baseline[index])
    assert not np.any(actual[4]["recovery_stop_mode_changed"])
    assert not np.any(actual[4]["recovery_stop_mode_rejected"])
    assert actual[4]["recovery_stop_prechecks"] == 1
    assert "recovery_stop_mode_changed" not in baseline[4]


def test_disabled_factor_retains_the_original_tier_two_counterexample():
    config, controller, nominal, states, recovery = _fixture("full_sampled_core")
    modes, references, raw, priorities, record = _apply(
        config, controller, nominal, states, recovery
    )
    assert modes[0] == MotionMode.YIELD_REV_STOP
    assert not any(key.startswith("recovery_stop_") for key in record)
    result = controller.filter(states, modes, raw, references, priorities)
    assert result.solutions[0].tier == 2
    assert result.solutions[0].maximum_slack == pytest.approx(0.024984902850884644)


def test_candidate_rejects_a_real_overlapping_neighbor_and_keeps_all_entities():
    config = _configuration()
    first = config["scenario"]["initial_states"][0]
    config["scenario"]["initial_states"].append([first[0] - 0.1, first[1], first[2], 0.0, 0.0])
    config["scenario"]["goals"].append([0.0, 0.0, 0.0])
    config, controller, _, _ = fleet.setup(config)
    states = [State(*values) for values in config["scenario"]["initial_states"]]
    recovery = TerminalRecovery(RecoveryParameters(enabled=True, feasible_braking=True), 3, 0.02)
    recovery.phase[0] = "stop"
    modes = [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD, MotionMode.CRUISE]
    zeros = np.zeros((3, 2))
    priorities = {pair: 0.5 for pair in fleet.pair_indices(3)}
    recovered, refs, raw, record = recovery._recover_stop_modes(
        controller, states, modes, zeros.copy(), zeros.copy(), priorities
    )
    assert recovered == modes
    np.testing.assert_array_equal(refs, zeros)
    np.testing.assert_array_equal(raw, zeros)
    assert not np.any(record["recovery_stop_mode_changed"])
    assert record["recovery_stop_mode_rejected"].tolist() == [True, False, False]
    candidate = controller.constraints(
        states, [MotionMode.YIELD_REV_CRUISE, *modes[1:]], priorities
    )
    assert set(candidate.pairs) == set(priorities)
    assert set(candidate.pair_cycle_certificates) == set(priorities)
    assert len(candidate.static_cycle_certificates) == 3 * len(controller.walls)
    assert not candidate.pair_cycle_certificates[0, 2].certificate.admissible


def test_zero_linear_speed_retains_the_requested_reverse_running_domain():
    config, controller, nominal, states, recovery = _fixture()
    first = states[0]
    states[0] = State(first.x, first.y, first.theta, 0.0, 0.01)
    modes, references, raw, priorities, record = _apply(
        config, controller, nominal, states, recovery
    )
    assert record["recovery_stop_mode_changed"].tolist() == [True, False]
    assert modes[0] == MotionMode.YIELD_REV_CRUISE
    filtered = controller.filter(states, modes, raw, references, priorities)
    _assert_complete_domain(filtered)
    assert filtered.solutions[0].tier == 1
    assert (
        controller.drives[0].net_acceleration(states[0], filtered.solutions[0].control)[0] <= 1e-10
    )


@pytest.mark.parametrize("phase", ["idle", "reverse", "align"])
def test_nonstop_phases_never_change_mode_despite_the_same_static_conflict(phase):
    _, controller, _, states, recovery = _fixture()
    recovery.phase[0] = phase
    modes = [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD]
    zeros = np.zeros((2, 2))
    recovered, _, _, record = recovery._recover_stop_modes(
        controller, states, modes, zeros, zeros, {(0, 1): 0.5}
    )
    assert recovered == modes
    assert record["recovery_stop_prechecks"] == 0
    assert not np.any(record["recovery_stop_mode_changed"])


def test_guarded_recovery_is_rejected_before_any_override():
    config, controller, nominal, states, recovery = _fixture()
    with pytest.raises(ValueError, match="unguarded"):
        recovery.apply(
            controller,
            states,
            config["scenario"]["goals"],
            [MotionMode.CRUISE] * 2,
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {(0, 1): 0.5},
            [True] * 2,
            nominal,
            0.0,
            guarded=True,
        )


@pytest.mark.parametrize(
    "parent,child",
    [
        ("full_rollback_core", "full_terminal_core"),
        ("full_rollback_local", "full_terminal_local"),
        ("full_sampled_core", "full_sampled_terminal_core"),
        ("full_sampled_local", "full_sampled_terminal_local"),
        ("full_sampled_route_core", "full_sampled_route_terminal_core"),
        ("full_sampled_route_local", "full_sampled_route_terminal_local"),
        ("poly_cbf_shared", "poly_cbf_shared_terminal"),
        ("disk_hocbf_shared", "disk_hocbf_shared_terminal"),
    ],
)
def test_declared_alias_changes_only_the_shared_terminal_factor(parent, child):
    assert METHOD_FIXTURES[child] == {**METHOD_FIXTURES[parent], "terminal_feasible_braking": True}
    config, _, _, _ = fleet.setup(_configuration(child))
    assert config["scenario"]["terminal_recovery"]["feasible_braking"] is True
    assert "terminal_feasible_braking" not in pocket.METHODS["full_v3_recovery_core"]


@pytest.mark.parametrize("value", [1, "true", None])
def test_factor_requires_a_boolean_and_terminal_guidance(value):
    with pytest.raises(ValueError, match="boolean"):
        RecoveryParameters(feasible_braking=value)
    options = {**METHOD_FIXTURES["full_sampled_terminal_core"], "terminal_feasible_braking": value}
    with pytest.raises(ValueError, match="boolean"):
        fleet.controller_factors(options, fleet.BrakingParameters())


@pytest.mark.parametrize(
    "override,message",
    [
        ({"successor_guard": True}, "successor_guard is retired"),
        ({"terminal_recovery": False}, "requires terminal guidance"),
    ],
)
def test_factor_cannot_bypass_its_declared_context(override, message):
    options = {**METHOD_FIXTURES["full_sampled_terminal_core"], **override}
    with pytest.raises(ValueError, match=message):
        fleet.controller_factors(options, fleet.BrakingParameters())


def test_summary_distinguishes_changed_and_rejected_robot_intervals():
    result = recovery_summary(
        {
            "recovery_phase": np.array([["stop", "idle"], ["stop", "idle"]]),
            "recovery_stop_mode_changed": np.array([[True, False], [False, False]]),
            "recovery_stop_mode_rejected": np.array([[False, False], [True, False]]),
            "recovery_stop_prechecks": np.array([2, 2]),
        }
    )
    assert result["stop_mode_changed_robot_steps"] == 1
    assert result["stop_mode_rejected_robot_steps"] == 1
    assert result["stop_mode_prechecks"] == 4


@pytest.mark.parametrize("trace", ["full", "compact"])
def test_actual_runner_replays_the_new_mode_trace_and_excludes_only_timing(trace, monkeypatch):
    # Enter directly at the preserved failure cycle, rather than waiting for a
    # full 28 s prefix. Both the original run and replay use the same phase.
    original = TerminalRecovery.__init__

    def entered(self, *args):
        original(self, *args)
        self.phase[0] = "stop"

    monkeypatch.setattr(TerminalRecovery, "__init__", entered)
    config = _configuration()
    config["scenario"].update(trace=trace, review_metrics=True, profile_control_chain=True)
    result = fleet.run_trial(config)
    assert result.summary["control_steps"] == 2
    assert result.summary["candidate_tier2_solves"] == 0
    assert result.summary["terminal_recovery"]["stop_mode_changed_robot_steps"] == 1
    assert result.arrays["requested_modes"][0, 0] == "YIELD_REV_CRUISE"
    assert result.arrays["recovery_stop_requested_modes"][0, 0] == "YIELD_REV_STOP"
    assert np.all(result.arrays["pair_cycle_execution_certified"])
    assert np.all(result.arrays["static_cycle_execution_certified"])
    assert np.all(result.arrays["control_chain_seconds"] >= result.arrays["controller_seconds"])
    assert np.all(result.arrays["recovery_stop_precheck_seconds"] > 0)
    replayed = fleet.replay_trial(result)
    assert replayed.summary["candidate_tier2_solves"] == 0
