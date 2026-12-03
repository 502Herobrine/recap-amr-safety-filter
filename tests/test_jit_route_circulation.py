"""Numerical contracts for optional route circulation in the fleet kernel.

The legacy fixture freezes the kernel from db52f56, before route projection.
Its arithmetic order is an independent oracle for the default acceleration
path; the public Python nominal and drive APIs check the projected path.
"""

import math

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.benchmarks.nominal import (
    APPROACH_GAIN,
    TERMINAL_DISTANCE,
    NominalParameters,
    nominal_net_acceleration,
    nominal_reference,
)
from python_sim.core.decoupled_responsibility import circulation_direction
from python_sim.core.smooth_sat_cbf import GeometryParameters, Rectangle, pair_geometry
from python_sim.core.sqrt_stopping_automaton import StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

pytestmark = pytest.mark.skipif(not acceleration.AVAILABLE, reason="Numba is not installed")

ROUTES = ("none", "unit", "nonunit", "zero", "mixed")
ARGUMENTS = (
    "states",
    "goals",
    "halves",
    "drives",
    "circulate",
    "directions",
    "held",
    "gains",
    "geometry",
    "cruise",
    "omega_limit",
)


@pytest.fixture(scope="module")
def kernel():
    from python_sim.benchmarks._jit_nominal import fleet_references

    return fleet_references


@pytest.fixture(scope="module")
def legacy_kernel():
    from numba import njit

    from python_sim.core._jit_fixed_geometry import fixed_frames, fixed_value
    from python_sim.core._jit_math import rounded_exp

    @njit(cache=True, nogil=True)
    def legacy(
        states,
        goals,
        halves,
        drives,
        circulate,
        directions,
        held,
        gains,
        geometry,
        cruise,
        omega_limit,
    ):
        count = len(states)
        gaps = np.zeros((count, count))
        for i in range(count):
            for j in range(i + 1, count):
                if not (circulate[i] or circulate[j]):
                    continue
                frames = fixed_frames(
                    states[i, 2],
                    states[j, 2],
                    halves[i, 0],
                    halves[i, 1],
                    halves[j, 0],
                    halves[j, 1],
                    geometry[1],
                )
                value = fixed_value(
                    states[j, 0] - states[i, 0],
                    states[j, 1] - states[i, 1],
                    frames,
                    geometry[0],
                    geometry[2],
                    geometry[3],
                )
                gaps[i, j], gaps[j, i] = value, value
        references, controls = np.empty((count, 2)), np.empty((count, 2))
        for i in range(count):
            delta = goals[i, :2] - states[i, :2]
            distance = np.linalg.norm(delta)
            direction = delta / max(distance, 1e-12)
            if len(directions):
                direction = directions[i].copy()
            if circulate[i]:
                for j in range(count):
                    if i == j:
                        continue
                    difference = states[i, :2] - states[j, :2]
                    separation = np.linalg.norm(difference)
                    if separation == 0.0:
                        continue
                    factor = gains[3] * rounded_exp(-gains[4] * gaps[i, j] * gaps[i, j])
                    direction[0] += factor * (-difference[1]) / separation
                    direction[1] += factor * difference[0] / separation
            terminal = distance <= gains[5]
            heading = goals[i, 2] if terminal else math.atan2(direction[1], direction[0])
            angle = heading - states[i, 2]
            error = math.atan2(math.sin(angle), math.cos(angle))
            speed = (
                0.0 if terminal else min(cruise, gains[6] * distance) * max(0.0, math.cos(error))
            )
            omega = min(max(gains[1] * error, -omega_limit), omega_limit)
            if held[i]:
                speed, omega = 0.0, 0.0
            references[i, 0], references[i, 1] = speed, omega
            for axis in range(2):
                bound, slope = drives[i, 2 + axis], drives[i, 4 + axis]
                drift = -bound * math.tanh(
                    slope * states[i, 3 + axis] / (bound if bound > 0 else 1.0)
                )
                gain = gains[0] if axis == 0 else gains[2]
                net_acceleration = gain * (references[i, axis] - states[i, 3 + axis])
                controls[i, axis] = (net_acceleration - drift) / drives[i, axis]
        return controls, references

    return legacy


def _case(count, route, sample):
    """Identical deterministic physical inputs for every route/flag variant."""
    rng = np.random.default_rng(719302 + count * 10000 + sample)
    states = np.column_stack(
        (
            rng.uniform(-3.0, 3.0, (count, 2)),
            rng.uniform(-math.pi, math.pi, count),
            rng.uniform(-0.5, 0.6, count),
            rng.uniform(-0.4, 0.4, count),
        )
    )
    goals = np.column_stack(
        (states[:, :2] + rng.uniform(-3.0, 3.0, (count, 2)), rng.uniform(-math.pi, math.pi, count))
    )
    if sample % 8 == 0:
        goals[0, :2] = states[0, :2]  # final heading at the exact goal
    elif sample % 8 == 1:
        goals[0, :2] = states[0, :2] + [0.03, 0.01]  # terminal capture region
    if sample % 16 == 3:
        states[1, :2] = states[0, :2]  # zero inter-centre distance
    drives = np.column_stack((rng.uniform(0.9, 1.4, (count, 2)), rng.uniform(0.0, 0.3, (count, 4))))
    if sample % 3 == 0:
        drives[0, 2:4] = 0.0  # zero damping bounds use the original denominator branch
    if sample % 5 == 0:
        drives[-1, 4:] = 0.0
    circulate, held = rng.random(count) > 0.3, rng.random(count) < 0.2
    if sample % 8 == 2:
        circulate[:] = False
    elif sample % 8 == 3:
        circulate[:] = True
    if sample % 8 == 4:
        held[:] = True
    directions = rng.normal(size=(count, 2))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if route == "none":
        directions = np.empty((0, 2))
    elif route == "nonunit":
        directions *= rng.uniform(0.05, 3.0, (count, 1))
    elif route == "zero":
        directions[:] = 0.0
    elif route == "mixed":
        directions[::2] = 0.0
    elif route != "unit":
        raise ValueError(route)
    return {
        "states": states,
        "goals": goals,
        "halves": rng.uniform([0.35, 0.2], [0.65, 0.38], (count, 2)),
        "drives": drives,
        "circulate": circulate,
        "directions": directions,
        "held": held,
        "gains": np.array(
            [
                rng.uniform(1.0, 5.0),
                rng.uniform(0.05, 3.0),
                rng.uniform(4.0, 12.0),
                0.0 if sample % 7 == 0 else rng.uniform(0.3, 3.0),
                0.0 if sample % 7 == 1 else rng.uniform(0.1, 1.0),
                TERMINAL_DISTANCE,
                APPROACH_GAIN,
            ]
        ),
        "geometry": np.array(
            [rng.uniform(0.0003, 0.003), rng.uniform(0.0003, 0.003), rng.uniform(50, 140), 0.02]
        ),
        "cruise": rng.uniform(0.2, 0.6),
        "omega_limit": 0.6,
    }


def _outputs(kernel, case, projected=None):
    args = tuple(case[key] for key in ARGUMENTS)
    return kernel(*args) if projected is None else kernel(*args, projected)


def _python_outputs(case, projected):
    """Use the public Python nominal, SAT and actuator-compensation interfaces."""
    gains = case["gains"]
    parameters = NominalParameters(
        speed_gain=gains[0],
        heading_gain=gains[1],
        omega_gain=gains[2],
        circulation_gain=gains[3],
        circulation_beta=gains[4],
        goal_position_tolerance=gains[5],
    )
    states = [State(*row) for row in case["states"]]
    shapes = [Rectangle(*row) for row in case["halves"]]
    geometry = GeometryParameters(
        **dict(
            zip(
                ("epsilon_d", "epsilon_s", "kappa", "pair_clearance"), case["geometry"], strict=True
            )
        )
    )
    gaps = {
        (i, j): pair_geometry(states[i].q, states[j].q, shapes[i], shapes[j], geometry).value
        for i in range(len(states))
        for j in range(i + 1, len(states))
        if case["circulate"][i] or case["circulate"][j]
    }
    controls, references = [], []
    for i, state in enumerate(states):
        reference = nominal_reference(
            state,
            case["goals"][i],
            case["cruise"],
            parameters,
            StoppingParameters(omega_max=case["omega_limit"]),
            neighbors=[
                (other, gaps[tuple(sorted((i, j)))]) for j, other in enumerate(states) if i != j
            ]
            if case["circulate"][i]
            else [],
            circulate=bool(case["circulate"][i]),
            route_direction=case["directions"][i] if len(case["directions"]) else None,
            route_tangent_circulation=projected,
        )
        if case["held"][i]:
            reference = np.zeros(2)
        drive = DifferentialDrive(
            DriveParameters(
                **dict(
                    zip(
                        (
                            "b_v",
                            "b_omega",
                            "damping_v_bound",
                            "damping_omega_bound",
                            "damping_v_slope",
                            "damping_omega_slope",
                        ),
                        case["drives"][i],
                        strict=True,
                    )
                )
            )
        )
        references.append(reference)
        controls.append(
            drive.raw_control(state.nu, nominal_net_acceleration(state, reference, parameters))
        )
    return np.asarray(controls), np.asarray(references)


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("route", ROUTES)
def test_default_and_false_are_bitwise_equal_to_the_prechange_kernel(
    kernel, legacy_kernel, count, route
):
    for sample in range(48):
        case = _case(count, route, sample)
        expected = _outputs(legacy_kernel, case)
        for actual in (_outputs(kernel, case), _outputs(kernel, case, False)):
            for value, old in zip(actual, expected, strict=True):
                assert value.tobytes() == old.tobytes(), (count, route, sample)


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("projected", [False, True])
def test_jit_matches_python_nominal_and_raw_compensation(
    kernel, monkeypatch, count, route, projected
):
    monkeypatch.setattr(acceleration, "ENABLED", False)
    for sample in range(32):
        case = _case(count, route, sample)
        actual, expected = _outputs(kernel, case, projected), _python_outputs(case, projected)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=0, atol=3e-12)
        # Rounding must not change active forward motion or the clipping branches.
        np.testing.assert_array_equal(actual[1][:, 0] > 3e-12, expected[1][:, 0] > 3e-12)
        np.testing.assert_array_equal(
            np.abs(actual[1][:, 1]) >= case["omega_limit"] - 3e-12,
            np.abs(expected[1][:, 1]) >= case["omega_limit"] - 3e-12,
        )


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("route", ["none", "zero"])
def test_true_with_absent_or_zero_routes_keeps_the_original_bits(kernel, count, route):
    for sample in range(32):
        case = _case(count, route, sample)
        for actual, expected in zip(
            _outputs(kernel, case, True), _outputs(kernel, case, False), strict=True
        ):
            assert actual.tobytes() == expected.tobytes()


def test_projection_uses_a_frozen_ray_and_includes_held_peers(kernel):
    case = _case(4, "unit", 19)
    case.update(
        states=np.array(
            [[0, 0, 0, 0.1, 0.02], [-1, 0, 0, 0, 0], [0, -1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=float
        ),
        goals=np.array([[10, 2, 0]] * 4, dtype=float),
        directions=np.array([[1, 0]] * 4, dtype=float),
        circulate=np.array([True, False, False, False]),
        held=np.array([False, True, True, True]),
        gains=np.array([3, 0.1, 10, 2, 0, TERMINAL_DISTANCE, APPROACH_GAIN]),
        cruise=0.35,
    )
    inputs = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    _, reference = _outputs(kernel, case, True)
    np.testing.assert_allclose(
        reference[0], [0.35 / math.sqrt(5), 0.1 * math.atan2(2, 1)], rtol=0, atol=1e-14
    )
    np.testing.assert_array_equal(reference[1:], np.zeros((3, 2)))
    for key, expected in inputs.items():
        np.testing.assert_array_equal(case[key], expected)


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("route", ["unit", "nonunit"])
def test_unclipped_heading_has_the_python_direction_and_positive_route_progress(
    kernel, monkeypatch, count, route
):
    monkeypatch.setattr(acceleration, "ENABLED", False)
    for sample in range(32):
        case = _case(count, route, sample)
        case["gains"][1] = 0.07  # atan2 errors are all below the angular speed limit
        case["goals"][:, :2] = case["states"][:, :2] + [5, 1]
        case["circulate"][:] = True
        case["held"][:] = False
        controls, reference = _outputs(kernel, case, True)
        expected_controls, expected_reference = _python_outputs(case, True)
        angles = case["states"][:, 2] + reference[:, 1] / case["gains"][1]
        expected_angles = case["states"][:, 2] + expected_reference[:, 1] / case["gains"][1]
        rays = np.column_stack((np.cos(angles), np.sin(angles)))
        expected_rays = np.column_stack((np.cos(expected_angles), np.sin(expected_angles)))
        np.testing.assert_allclose(rays, expected_rays, rtol=0, atol=3e-12)
        np.testing.assert_allclose(controls, expected_controls, rtol=0, atol=3e-12)
        assert np.all(np.sum(rays * case["directions"], axis=1) > 0)


def test_nonunit_projection_matches_the_independent_transverse_direction(kernel):
    case = _case(2, "nonunit", 19)
    case.update(
        states=np.array([[0, 0, 0, 0, 0], [0, -1, 0, 0, 0]], dtype=float),
        goals=np.array([[10, 2, 0]] * 2, dtype=float),
        directions=np.array([[2, 1], [1, 0]], dtype=float),
        circulate=np.array([True, False]),
        held=np.array([False, True]),
        gains=np.array([3, 0.1, 10, 2, 0, TERMINAL_DISTANCE, APPROACH_GAIN]),
        cruise=0.35,
    )
    contribution = circulation_direction([0, 0], [0, -1], 0, gain=2, beta=0)
    route = case["directions"][0]
    direction = route + contribution - route * (route @ contribution) / (route @ route)
    heading = math.atan2(direction[1], direction[0])
    _, reference = _outputs(kernel, case, True)
    np.testing.assert_allclose(
        reference[0], [0.35 * math.cos(heading), 0.1 * heading], rtol=0, atol=1e-14
    )
