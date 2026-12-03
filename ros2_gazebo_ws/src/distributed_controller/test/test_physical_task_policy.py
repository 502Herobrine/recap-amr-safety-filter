"""Shared physical guidance checks do not run a safety filter or a plant."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.physical_task_policy import SharedPhysicalTaskPolicy, resolve_physical_config

from python_sim.benchmarks.nominal import nominal_reference
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State
from tests.method_fixtures import METHOD_FIXTURES


def config(method):
    value = json.loads((Path(__file__).resolve().parents[1] / "config/exp1.json").read_text())
    value["method"] = {"name": method, **METHOD_FIXTURES[method]}
    return value


def test_native_transverse_metadata_keeps_the_cpp_declaration_and_requires_complete_fleet():
    value = config("full_local_static_core")
    value["runtime"]["fleet_owner"] = True
    value["method"]["preserve_straight_lane_separation"] = True
    resolved = resolve_physical_config(value)
    assert resolved["method"] == value["method"]
    assert resolved["resolved_method_options"]["preserve_straight_lane_separation"] is True
    for key in ("fleet_owner", "sampled_separation", "pair_braking_continuation"):
        changed = json.loads(json.dumps(value))
        changed["runtime" if key == "fleet_owner" else "method"][key] = False
        with pytest.raises(ValueError, match="native complete Full"):
            resolve_physical_config(changed)


@pytest.mark.parametrize("method", ("full_local_static_core", "poly_cbf", "dmpc_core"))
def test_slew_capture_metadata_keeps_the_native_law_and_checks_both_memories(method):
    value = config(method)
    value["runtime"].update(fleet_owner=True, robust_control={
        "linear_slew_limit_mps2":.3, "angular_slew_limit_radps2":.3})
    value["method"]["slew_aware_capture"] = True
    resolved = resolve_physical_config(value)
    assert resolved["method"] == value["method"]
    assert resolved["resolved_method_options"]["slew_aware_capture"] is True
    for key in ("linear_slew_limit_mps2", "angular_slew_limit_radps2"):
        changed = json.loads(json.dumps(value))
        changed["runtime"]["robust_control"][key] = 0
        with pytest.raises(ValueError, match="both actual-request"):
            resolve_physical_config(changed)


def test_native_full_and_baselines_share_exact_task_reference_and_signed_stop():
    methods = ("full_local_static_core", "poly_cbf", "dmpc_core", "dmpc")
    policies = [SharedPhysicalTaskPolicy(config(method)) for method in methods]
    states = [State(-2.0, -0.345, 0.0, 0.15, 0.01), State(2.0, 0.345, math.pi, 0.15, 0.01)]
    results = [policy.step(states, 1.0) for policy in policies]
    for modes, references, complete in results:
        assert modes == [MotionMode.CRUISE, MotionMode.CRUISE]
        assert not complete
        assert np.array_equal(references, results[0][1])
    resting = [State(3.2, -0.345, 0.0, 0.0, 0.0), State(-3.2, 0.345, math.pi, 0.0, 0.0)]
    for policy in policies:
        assert policy.step(resting, 2.0)[0] == [MotionMode.YIELD_BRAKE] * 2
        modes, references, complete = policy.step(resting, 2.02)
        assert modes == [MotionMode.YIELD_HOLD] * 2
        assert complete and np.array_equal(references, np.zeros((2, 2)))
        residual = [State(3.2, -0.345, 0, -0.0008, 0), resting[1]]
        modes, references, complete = policy.step(residual, 2.04)
        assert modes[0] == MotionMode.YIELD_REV_STOP
        assert np.array_equal(references[0], np.zeros(2))


@pytest.mark.parametrize(
    "speed",
    [
        pytest.param(0.0, id="exact_zero"),
        pytest.param(-0.0, id="negative_zero"),
        pytest.param(math.nextafter(0.0, -math.inf), id="negative_ulp_from_zero"),
        pytest.param(-3.2973795882593529e-13, id="recorded_clean_residual"),
        pytest.param(math.nextafter(-1e-12, 0.0), id="lower_boundary_inside_ulp"),
        pytest.param(-1e-12, id="lower_boundary"),
        pytest.param(math.nextafter(-1e-12, -math.inf), id="lower_boundary_outside_ulp"),
        pytest.param(-0.0008, id="physical_reverse_velocity"),
        pytest.param(0.15, id="normal_forward_velocity"),
    ],
)
def test_forward_numerical_boundary_retains_original_reference_box_and_state_bytes(speed):
    recorded_omega = -1.1983360999348062e-09
    for method in ("full_local_static_core", "poly_cbf", "dmpc_core", "dmpc"):
        policy = SharedPhysicalTaskPolicy(config(method))
        states = [
            State(-3.0, -0.345, 0.0),
            State(3.0, 0.345, math.pi, speed, recorded_omega),
        ]
        before = [state.as_array().tobytes() for state in states]
        normal = nominal_reference(
            states[1], policy.goals[1], policy.cruise_speed, policy.nominal, policy.stopping,
            neighbors=None, circulate=False,
        )
        modes, references, complete = policy.step(states, 0.0)
        forward = speed >= -1e-12
        assert modes[1] == (MotionMode.CRUISE if forward else MotionMode.YIELD_REV_STOP)
        np.testing.assert_array_equal(references[1], normal if forward else np.zeros(2))
        assert [state.as_array().tobytes() for state in states] == before
        assert not complete
        drive = DifferentialDrive(DriveParameters(**policy.config["common"].get("drive", {})))
        if forward:
            for mode in (MotionMode.CRUISE, MotionMode.PASS):
                box = net_input_box(states[1], mode, drive, policy.stopping)
                if speed <= 0.0:
                    zero_speed = State(3.0, 0.345, math.pi, 0.0, recorded_omega)
                    original_zero_box = net_input_box(zero_speed, mode, drive, policy.stopping)
                    np.testing.assert_array_equal(box.lower, original_zero_box.lower)
                    np.testing.assert_array_equal(box.upper, original_zero_box.upper)
        else:
            with pytest.raises(ValueError, match="legal domain"):
                net_input_box(states[1], MotionMode.CRUISE, drive, policy.stopping)
            net_input_box(states[1], modes[1], drive, policy.stopping)


@pytest.mark.parametrize(
    "speed",
    [0.0, -3.2973795882593529e-13, -1e-12, math.nextafter(-1e-12, -math.inf), -0.0008, 0.15],
)
def test_existing_brake_and_reverse_stop_keep_original_signed_residual_semantics(speed):
    policy = SharedPhysicalTaskPolicy(config("full_local_static_core"))
    states = [State(3.2, -0.345, 0.0, 0.2), State(3.0, 0.345, math.pi)]
    assert policy.step(states, 0.0)[0][0] == MotionMode.YIELD_BRAKE
    states[0] = State(2.0, -0.345, 0.0, -0.0008)
    assert policy.step(states, 0.02)[0][0] == MotionMode.YIELD_REV_STOP
    states[0] = State(2.0, -0.345, 0.0, speed)
    before = [state.as_array().tobytes() for state in states]
    modes, references, _ = policy.step(states, 0.04)
    assert modes[0] == (MotionMode.YIELD_REV_STOP if speed < 0.0 else MotionMode.YIELD_BRAKE)
    np.testing.assert_array_equal(references[0], np.zeros(2))
    assert [state.as_array().tobytes() for state in states] == before


@pytest.mark.parametrize(
    "speed,omega",
    [
        (0.0, 0.0),
        (-3.2973795882593529e-13, -1.1983360999348062e-09),
        (-1e-12, 0.0),
        (math.nextafter(0.0, math.inf), 0.0),
        (math.nextafter(0.0, -math.inf), 0.0),
        (0.0, math.nextafter(0.0, math.inf)),
        (0.0, math.nextafter(0.0, -math.inf)),
    ],
)
def test_every_nonzero_hold_residual_still_requests_original_signed_stop(speed, omega):
    policy = SharedPhysicalTaskPolicy(config("full_local_static_core"))
    states = [State(3.2, -0.345, 0.0), State(3.0, 0.345, math.pi)]
    assert policy.step(states, 0.0)[0][0] == MotionMode.YIELD_BRAKE
    assert policy.step(states, 0.02)[0][0] == MotionMode.YIELD_HOLD
    states[0] = State(3.2, -0.345, 0.0, speed, omega)
    before = [state.as_array().tobytes() for state in states]
    modes, references, _ = policy.step(states, 0.04)
    nonzero = speed != 0.0 or omega != 0.0
    expected = (
        (MotionMode.YIELD_REV_STOP if speed < 0 else MotionMode.YIELD_BRAKE)
        if nonzero else MotionMode.YIELD_HOLD
    )
    assert modes[0] == expected
    np.testing.assert_array_equal(references[0], np.zeros(2))
    assert [state.as_array().tobytes() for state in states] == before
    if nonzero:
        drive = DifferentialDrive(DriveParameters(**policy.config["common"].get("drive", {})))
        with pytest.raises(ValueError, match="exact zero"):
            net_input_box(states[0], MotionMode.YIELD_HOLD, drive, policy.stopping)


def test_native_exp1_guidance_does_not_construct_python_safety_geometry(monkeypatch):
    import distributed_controller.runtime as runtime

    import python_sim.core.smooth_sat_cbf as geometry

    def forbidden(*args, **kwargs):
        raise AssertionError("Shared physical guidance entered a Python safety controller")

    monkeypatch.setattr(runtime, "build_filter", forbidden)
    monkeypatch.setattr(geometry, "pair_geometry", forbidden)
    policy = SharedPhysicalTaskPolicy(config("full_local_static_local"))
    states = [State(*row) for row in policy.config["scenario"]["initial_states"]]
    policy.step(states, 1.0)


def test_circulation_requires_an_explicit_native_guidance_implementation():
    value = config("full_local_static_local")
    value["scenario"]["circulation"] = True
    with pytest.raises(ValueError, match="straight task lanes"):
        SharedPhysicalTaskPolicy(value)
