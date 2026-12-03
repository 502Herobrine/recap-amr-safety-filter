"""The optimized prediction must execute exactly through the scalar plant."""

import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim._backup_rollout import stopping_rollout
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


@pytest.mark.parametrize("dt", [0.01, 0.04])
@pytest.mark.parametrize("fraction", [(1.0, 1.0), (0.0, 0.0), (0.37, 0.61)])
def test_full_dense_rollout_matches_scalar_with_long_stop_and_clipped_initial_domain(dt, fraction):
    common = load_config()["common"]
    common["stopping"].update(dt=dt, a_stop=0.1, alpha_stop=0.1, gamma_v=0.5, gamma_omega=0.5)
    c = make_filter(common, CorridorWorld(-8, 8, 3.6), 4)
    c.drives[1] = DifferentialDrive(replace(c.drives[1].parameters, b_v=0.8, b_omega=1.2))
    c.drives[2] = DifferentialDrive(
        replace(c.drives[2].parameters, damping_v_bound=0.0, damping_omega_bound=0.0)
    )
    states = [
        State(-3.0, 0.1, -1.8, c.stopping.v_max + 5e-13, c.stopping.omega_max + 5e-13),
        State(-1.0, 0.2, math.pi, c.stopping.v_min - 5e-13, -c.stopping.omega_max_reverse - 5e-13),
        State(1.0, -0.1, -2.8, 0.43, -0.26),
        State(3.0, -0.2, 0.01, -1e-20, 1e-20),
    ]
    substeps = 7
    result = stopping_rollout(c, states, 12.0, substeps, fraction)
    assert result is not None and len(result.states) > 30
    for k, controls in enumerate(result.controls):
        np.testing.assert_array_equal(result.states[k], [s.as_array() for s in states])
        following = []
        for i, (drive, state, control) in enumerate(zip(c.drives, states, controls, strict=True)):
            mode = (
                MotionMode.YIELD_HOLD
                if state.v == state.omega == 0
                else MotionMode.YIELD_REV_STOP
                if state.v < 0
                else MotionMode.YIELD_BRAKE
            )
            assert result.modes[k, i] == mode.value
            box = net_input_box(state, mode, drive, c.stopping)
            raw_box = drive.actuator_box_for_net(state, box)
            np.testing.assert_array_equal(result.box_lower[k, i], raw_box.lower)
            np.testing.assert_array_equal(result.box_upper[k, i], raw_box.upper)
            low, high = (
                np.minimum(abs(box.lower), abs(box.upper)),
                np.maximum(abs(box.lower), abs(box.upper)),
            )
            magnitude = np.where(np.array(fraction) == 1, high, low + fraction * (high - low))
            expected = drive.raw_control(state.nu, np.where(state.nu >= 0, -magnitude, magnitude))
            np.testing.assert_array_equal(control, expected)
            step = drive.step(state, control, dt, substeps)
            np.testing.assert_array_equal(result.times, step.times)
            np.testing.assert_array_equal(result.dense[k, i], step.states)
            assert np.all(step.states[:, 3:] * state.nu >= 0)
            following.append(step.state)
        states = following
    assert np.all(result.states[-1, :, 3:] == 0)
    assert all(s.v == s.omega == 0 for s in states)
    # A later prediction must not overwrite the returned certificate workspace.
    previous = {name: value.copy() for name, value in vars(result).items()}
    hold = stopping_rollout(c, states, 12.0, 11, fraction)
    assert len(hold.states) == 1
    for name, value in previous.items():
        np.testing.assert_array_equal(getattr(result, name), value)


def test_truncation_and_invalid_velocity_still_request_scalar_diagnostics():
    c = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    states = [State(-1, 0, 0, 0.001), State(1, 0, math.pi)]
    assert stopping_rollout(c, states, 0.99 * c.stopping.dt, 10) is None
    stopped = stopping_rollout(c, states, c.stopping.dt, 10)
    assert len(stopped.states) == 2
    assert np.all(stopped.states[-1, :, 3:] == 0)
    states[0] = replace(states[0], v=c.stopping.v_max + 1e-9)
    assert stopping_rollout(c, states, 10, 10) is None
