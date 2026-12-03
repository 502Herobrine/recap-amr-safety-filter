"""Exercise the shared nominal kernel through actual fleet controller entrypoints."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.benchmarks import fleet
from python_sim.benchmarks.nominal import NominalParameters
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.smooth_sat_cbf import GeometryParameters, Rectangle
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State
from tests.method_fixtures import METHOD_FIXTURES

pytestmark = pytest.mark.skipif(not acceleration.AVAILABLE, reason="Numba is not installed")

METHOD_NAMES = (
    "full_core",
    "full_rollback_core",
    "full_sampled_route_core",
    "poly_cbf_shared",
    "disk_hocbf_shared",
    "dmpc_core",
)
ROUTES = ("none", "unit", "nonunit", "zero", "mixed")


def _controller(method="full_sampled_route_core"):
    # No planner solve is needed: the test calls its actual nominal entrypoint
    # with exactly the same physical information as the QP controllers.
    return fleet.make_controller({}, CorridorWorld(-5, 5, 4), 4, METHOD_FIXTURES[method])


def _arguments(controller, route="unit"):
    states = [
        State(-1.0, -0.2, 0.3, 0.2, -0.04),
        State(0.2, 0.8, -1.1, 0.0, 0.0),
        State(1.4, -0.7, 2.0, 0.1, 0.02),
        State(-2.2, 1.4, -2.1, 0.0, 0.0),
    ]
    goals = np.array([[4, 1, 0.1], [-4, 2, -0.3], [1.41, -0.69, 2.2], [3, 2, -1.2]])
    directions = np.array([[1.0, 0.0], [0.6, 0.8], [-0.8, 0.6], [0.0, -1.0]])
    if route == "nonunit":
        directions *= np.array([2.0, 0.2, 1.3, 3.4])[:, None]
    elif route == "zero":
        directions[:] = 0.0
    elif route == "mixed":
        directions[::2] = 0.0
    elif route not in ("none", "unit"):
        raise ValueError(route)
    return (
        controller,
        states,
        goals,
        [MotionMode.CRUISE, MotionMode.YIELD_HOLD, MotionMode.CRUISE, MotionMode.YIELD_BRAKE],
        NominalParameters(circulation_gain=1.6, circulation_beta=0.35),
        0.35,
        [(i, j) for i in range(4) for j in range(i + 1, 4)],
        None if route == "none" else (directions, [True, False, True, True]),
    )


@pytest.fixture
def kernel_spy(monkeypatch):
    from python_sim.benchmarks import _jit_nominal

    original, calls = _jit_nominal.fleet_references, []

    def watched(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(_jit_nominal, "fleet_references", watched)
    return calls


def _python_and_compiled(monkeypatch, arguments, projected):
    monkeypatch.setattr(acceleration, "ENABLED", False)
    expected = fleet.fleet_nominal(*arguments, route_tangent_circulation=projected)
    monkeypatch.setattr(acceleration, "ENABLED", True)
    actual = fleet.fleet_nominal(*arguments, route_tangent_circulation=projected)
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference, rtol=0, atol=3e-12)
    # Held robots keep their zero reference and the terminal robot aligns its
    # final heading at rest; neither branch may change with the backend.
    np.testing.assert_array_equal(actual[1][[1, 3]], np.zeros((2, 2)))
    assert actual[1][2, 0] == expected[1][2, 0] == 0.0
    np.testing.assert_array_equal(actual[1][:, 0] > 3e-12, expected[1][:, 0] > 3e-12)
    return actual


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_actual_controller_entrypoints_dispatch_the_same_shared_reference(
    monkeypatch, kernel_spy, method, projected, route
):
    arguments = _arguments(_controller(method), route)
    states_before = [state.as_array().copy() for state in arguments[1]]
    goals_before = arguments[2].copy()
    route_before = None if arguments[7] is None else arguments[7][0].copy()
    _python_and_compiled(monkeypatch, arguments, projected)
    assert len(kernel_spy) == 1
    assert kernel_spy[0][-1] is projected
    np.testing.assert_array_equal([state.as_array() for state in arguments[1]], states_before)
    np.testing.assert_array_equal(arguments[2], goals_before)
    if route_before is not None:
        np.testing.assert_array_equal(arguments[7][0], route_before)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("method", ["full_rollback_core", "poly_cbf_shared", "disk_hocbf_shared"])
def test_heterogeneous_standard_drives_and_footprints_use_the_shared_kernel(
    monkeypatch, kernel_spy, method, projected
):
    controller = _controller(method)
    controller.drives = [
        DifferentialDrive(),
        DifferentialDrive(
            DriveParameters(
                b_v=1.2,
                b_omega=0.9,
                damping_v_bound=0.21,
                damping_omega_bound=0.15,
                damping_v_slope=0.31,
                damping_omega_slope=0.37,
                residual_v_bound=0.02,
                residual_omega_bound=0.01,
            )
        ),
        DifferentialDrive(DriveParameters(damping_v_bound=0.0, damping_omega_bound=0.0)),
        DifferentialDrive(DriveParameters(damping_v_slope=0.0, damping_omega_slope=0.0)),
    ]
    controller.shapes = [Rectangle(0.4 + i * 0.05, 0.23 + i * 0.02) for i in range(4)]
    _python_and_compiled(monkeypatch, _arguments(controller, "nonunit"), projected)
    assert len(kernel_spy) == 1


@pytest.mark.parametrize("route", ROUTES)
def test_default_false_preserves_the_original_kernel_outputs(monkeypatch, kernel_spy, route):
    from python_sim.benchmarks._jit_nominal import fleet_references

    monkeypatch.setattr(acceleration, "ENABLED", True)
    arguments = _arguments(_controller("full_core"), route)
    actual = fleet.fleet_nominal(*arguments)
    assert len(kernel_spy) == 1 and kernel_spy[0][-1] is False
    # The unchanged pre-projection arithmetic path is selected by the kernel's
    # default argument; its bitwise legacy oracle is checked independently in
    # test_jit_route_circulation.py.
    expected = fleet_references(*kernel_spy[0][:-1])
    explicit = fleet.fleet_nominal(*arguments, route_tangent_circulation=False)
    for default, old, flagged in zip(actual, expected, explicit, strict=True):
        assert default.tobytes() == old.tobytes() == flagged.tobytes()


@pytest.mark.parametrize("projected", [False, True])
def test_custom_damping_retains_python_reference_and_raw_compensation(
    monkeypatch, kernel_spy, projected
):
    controller = _controller()
    controller.drives[0] = DifferentialDrive(damping=lambda nu: np.array([-0.12, -0.14]) * nu)
    arguments = _arguments(controller, "nonunit")
    _python_and_compiled(monkeypatch, arguments, projected)
    assert not kernel_spy


@pytest.mark.parametrize("model", ["drive", "shape", "geometry"])
def test_derived_models_retain_the_public_python_entrypoint(monkeypatch, kernel_spy, model):
    class DerivedDrive(DifferentialDrive):
        pass

    class DerivedRectangle(Rectangle):
        pass

    class DerivedGeometry(GeometryParameters):
        pass

    controller = _controller()
    if model == "drive":
        controller.drives[0] = DerivedDrive()
    elif model == "shape":
        controller.shapes[0] = DerivedRectangle()
    else:
        controller.geometry = DerivedGeometry()
    _python_and_compiled(monkeypatch, _arguments(controller), True)
    assert not kernel_spy


def test_disabled_acceleration_does_not_enter_kernel(monkeypatch, kernel_spy):
    monkeypatch.setattr(acceleration, "ENABLED", False)
    fleet.fleet_nominal(*_arguments(_controller()), route_tangent_circulation=True)
    assert not kernel_spy


def test_world_type_and_safety_flags_do_not_change_nominal_eligibility(monkeypatch, kernel_spy):
    class DerivedCorridor(CorridorWorld):
        pass

    controller = _controller()
    controller.world = DerivedCorridor(-5, 5, 4)
    assert controller.static_capability_domain
    assert controller.corner_wall_cbf and controller.keep_separation_branch
    assert controller.sampled_separation
    _python_and_compiled(monkeypatch, _arguments(controller), True)
    assert len(kernel_spy) == 1


@pytest.mark.parametrize("projected", [False, True])
def test_planner_and_qp_controllers_receive_identical_shared_nominal_information(
    monkeypatch, kernel_spy, projected
):
    monkeypatch.setattr(acceleration, "ENABLED", True)
    outputs = [
        fleet.fleet_nominal(*_arguments(_controller(method)), route_tangent_circulation=projected)
        for method in METHOD_NAMES
    ]
    assert len(kernel_spy) == len(METHOD_NAMES)
    for actual in outputs[1:]:
        for value, expected in zip(actual, outputs[0], strict=True):
            np.testing.assert_array_equal(value, expected)


def test_near_terminal_and_clipped_heading_keep_the_python_branches(monkeypatch, kernel_spy):
    arguments = list(_arguments(_controller()))
    arguments[1] = [
        State(0, 0, 0, 0.1, 0.01),
        State(0, -1, math.pi, 0.0, 0.0),
        State(0.5, 0.5, -math.pi, 0.2, -0.01),
        State(2, -1, 0.6, 0.0, 0.0),
    ]
    arguments[2] = np.array([[0.061, 0, 0], [0, -1.04, 0], [0.54, 0.53, -2.9], [3, -1, 0]])
    arguments[3] = [MotionMode.CRUISE] * 4
    arguments[4] = replace(arguments[4], heading_gain=4.0)
    monkeypatch.setattr(acceleration, "ENABLED", False)
    expected = fleet.fleet_nominal(*arguments, route_tangent_circulation=True)
    monkeypatch.setattr(acceleration, "ENABLED", True)
    actual = fleet.fleet_nominal(*arguments, route_tangent_circulation=True)
    assert len(kernel_spy) == 1
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference, rtol=0, atol=3e-12)
    np.testing.assert_array_equal(actual[1][1:3, 0], np.zeros(2))
    limit = arguments[0].stopping.omega_max
    np.testing.assert_array_equal(abs(actual[1][:, 1]) >= limit, abs(expected[1][:, 1]) >= limit)
