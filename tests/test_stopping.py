import math

import numpy as np
import pytest
from scipy.integrate import quad

from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    PocketBudget,
    StoppingParameters,
    YieldAutomaton,
    net_input_box,
    stopping_distance_sampled,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


def test_compensated_microvelocity_stops_exactly_without_posthoc_clipping():
    model = DifferentialDrive(
        DriveParameters(damping_v_bound=1, a_min=-2.5, a_max=2.5),
        damping=lambda nu: np.array([-nu[0], 0]),
    )
    state = State(0, 0, 0, 1e-6, 0)
    box = net_input_box(state, MotionMode.YIELD_BRAKE, model)
    raw = model.raw_control(state.nu, box.lower)
    step = model.step(state, raw, 0.02, substeps=20)
    assert step.state.v == 0
    assert step.state.x == pytest.approx(1e-8, abs=1e-22)
    assert step.actuator_inputs[0, 0] != step.actuator_inputs[-1, 0]
    np.testing.assert_allclose(step.states[:, 3], 1e-6 * (1 - step.times / 0.02), atol=1e-21)


def test_position_integration_against_adaptive_quadrature():
    state = State(0.2, -0.3, 0.4, -0.1, -0.4)
    acceleration = np.array([0.12, 0.8])
    result = DifferentialDrive.held_trajectory(state, acceleration, [0.15])[0]

    def phase(t):
        return state.theta + state.omega * t + 0.5 * acceleration[1] * t * t

    x = quad(lambda t: (state.v + acceleration[0] * t) * math.cos(phase(t)), 0, 0.15)[0]
    y = quad(lambda t: (state.v + acceleration[0] * t) * math.sin(phase(t)), 0, 0.15)[0]
    np.testing.assert_allclose(result[:2], state.q[:2] + [x, y], atol=1e-14)


@pytest.mark.parametrize("reverse", [False, True])
def test_sampled_double_channel_stop_respects_budget_and_never_changes_sign(reverse):
    drive, parameters = DifferentialDrive(), StoppingParameters()
    mode = MotionMode.YIELD_REV_STOP if reverse else MotionMode.YIELD_BRAKE
    speed_limit = abs(parameters.v_min) if reverse else parameters.v_max
    for speed in np.geomspace(1e-7, speed_limit, 18):
        state = State(0, 0, 0, -speed if reverse else speed, -0.7 * speed)
        initial = state
        distance = angle = 0.0
        for _ in range(500):
            box = net_input_box(state, mode, drive, parameters)
            # Slowest admissible stopping, the worst case for the budget.
            acceleration = np.array([box.lower[0] if reverse else box.upper[0], box.lower[1]])
            result = drive.step(state, drive.raw_control(state.nu, acceleration), parameters.dt, 2)
            distance += abs(state.v * parameters.dt + 0.5 * acceleration[0] * parameters.dt**2)
            angle += abs(state.omega * parameters.dt + 0.5 * acceleration[1] * parameters.dt**2)
            assert result.state.v * initial.v >= 0
            assert result.state.omega * initial.omega >= 0
            state = result.state
            if state.v == 0 and state.omega == 0:
                break
        else:
            pytest.fail("finite-step stop did not terminate")
        assert distance <= stopping_distance_sampled(initial.v, 0.5, 2, 0.02) + 1e-13
        assert angle <= stopping_distance_sampled(initial.omega, 0.5, 2, 0.02) + 1e-13


@pytest.mark.parametrize("mode", list(MotionMode))
def test_mode_boxes_are_nonempty_and_one_step_velocity_invariant(mode):
    drive, parameters = DifferentialDrive(), StoppingParameters()
    rng = np.random.default_rng(5)
    reverse = mode in (MotionMode.YIELD_REV_STOP, MotionMode.YIELD_REV_CRUISE)
    v_min, v_max = (parameters.v_min, 0) if reverse else (0, parameters.v_max)
    w_max = parameters.omega_max_reverse if reverse else parameters.omega_max
    for _ in range(30):
        state = (
            State(0, 0, 0)
            if mode == MotionMode.YIELD_HOLD
            else State(0, 0, 0, rng.uniform(v_min, v_max), rng.uniform(-w_max, w_max))
        )
        box = net_input_box(state, mode, drive, parameters)
        raw_box = drive.actuator_box_for_net(state, box)
        for raw in raw_box.vertices():
            step = drive.step(state, raw, parameters.dt, 2)
            assert v_min - 1e-12 <= step.state.v <= v_max + 1e-12
            assert abs(step.state.omega) <= w_max + 1e-12


def test_guards_require_both_channels_pose_and_dwell_and_blocked_route():
    automaton = YieldAutomaton([0, 0, 0])
    assert automaton.advance(State(1, 0, 0, 0.2), 0, yield_requested=True) == MotionMode.YIELD_BRAKE
    assert automaton.advance(State(1, 0, 0, 0, 1e-6), 1) == MotionMode.YIELD_BRAKE
    assert automaton.advance(State(1, 0, 0), 1.1, route_clear=False) == MotionMode.YIELD_BRAKE
    assert automaton.advance(State(1, 0, 0), 1.2) == MotionMode.YIELD_REV_CRUISE
    assert automaton.advance(State(0.01, 0, 0, -0.1, 0.2), 2) == MotionMode.YIELD_REV_CRUISE
    assert automaton.advance(State(0.01, 0, 0, -0.1, 0.1), 2.1) == MotionMode.YIELD_REV_STOP
    assert automaton.advance(State(0.01, 0, 0, 0, 1e-9), 2.2) == MotionMode.YIELD_REV_STOP
    assert automaton.advance(State(0.01, 0, 0), 2.3) == MotionMode.YIELD_HOLD
    assert automaton.advance(State(0.01, 0, 0), 2.4, peer_cleared=True) == MotionMode.YIELD_HOLD
    assert automaton.advance(State(0.01, 0, 0), 3, peer_cleared=True) == MotionMode.CRUISE
    assert automaton.advance(State(0.01, 0, 0), 3.1, yield_requested=True) == MotionMode.CRUISE
    with pytest.raises(ValueError, match="budget"):
        YieldAutomaton([0, 0, 0], budget=PocketBudget(omega_trigger=0.5))
    with pytest.raises(ValueError, match="legal domain"):
        net_input_box(State(0, 0, 0, -0.1), MotionMode.CRUISE, DifferentialDrive())


def test_every_automaton_cycle_including_pass_contains_positive_dwell():
    automaton, state = YieldAutomaton([0, 0, 0]), State(0, 0, 0)
    for _ in range(1000):
        automaton.advance(state, 0, pass_requested=True, peer_cleared=True)
    assert len(automaton.events) == 1 and automaton.mode == MotionMode.PASS
    for k in range(1, 1001):
        # Repeated observations at the same time may traverse a finite chain,
        # but must not bypass the clock on either return cycle to CRUISE.
        for _ in range(6):
            automaton.advance(
                state,
                k / 100,
                yield_requested=k % 3 == 0,
                pass_requested=True,
                route_clear=True,
                peer_cleared=True,
            )
    assert {e.current for e in automaton.events} == {m.value for m in MotionMode}
    entered = 0
    for e in automaton.events:
        if e.previous in (MotionMode.PASS.value, MotionMode.YIELD_HOLD.value):
            assert e.time - entered >= automaton.budget.dwell_time
        entered = e.time
    assert len(automaton.events) <= 5 * (math.floor(10 / automaton.budget.dwell_time) + 1)
