"""Route-transverse circulation prevents the observed longitudinal reversal."""

import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim.benchmarks.nominal import NominalParameters, nominal_reference
from python_sim.core.sqrt_stopping_automaton import StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import State

PARAMETERS = NominalParameters(heading_gain=0.1, circulation_gain=2.0, circulation_beta=0.0)
STOPPING = StoppingParameters()


def _reference(state, peers, route, *, projected=True, circulate=True, parameters=PARAMETERS):
    return nominal_reference(
        state,
        [10, 2, 0],
        0.35,
        parameters,
        STOPPING,
        neighbors=[(peer, 0.0) for peer in peers],
        circulate=circulate,
        route_direction=route,
        route_tangent_circulation=projected,
    )


def test_longitudinal_circulation_can_reverse_heading_by_pi_and_projection_prevents_it():
    state, peer = State(0, 0, 0), State(0, -1, 0)
    original = _reference(state, [peer], [1, 0], projected=False)
    projected = _reference(state, [peer], [1, 0])
    assert original[0] == 0
    assert abs(original[1]) == pytest.approx(math.pi * PARAMETERS.heading_gain)
    np.testing.assert_allclose(projected, [0.35, 0.0], atol=1e-14)


def test_all_peers_use_the_original_frozen_ray_and_input_order_preserves_the_heading():
    state = State(0, 0, 0)
    peers = [State(-1, 0, 0), State(0, -1, 0)]
    route = np.array([1.0, 0.0])
    original_route = route.copy()
    reference = _reference(state, peers, route)
    np.testing.assert_allclose(
        reference,
        [0.35 / math.sqrt(5), PARAMETERS.heading_gain * math.atan2(2, 1)],
        atol=1e-14,
    )
    np.testing.assert_array_equal(route, original_route)
    np.testing.assert_allclose(
        _reference(state, list(reversed(peers)), route), reference, atol=1e-14
    )


def test_nonunit_ray_uses_the_squared_norm_in_the_projection():
    state, peer = State(0, 0, 0), State(0, -1, 0)
    reference = _reference(state, [peer], [2, 1])
    expected_heading = math.atan2(1.8, 1.6)
    np.testing.assert_allclose(
        reference,
        [0.35 * math.cos(expected_heading), PARAMETERS.heading_gain * expected_heading],
        atol=1e-14,
    )


def test_projected_direction_has_positive_route_component_for_multiple_peers():
    rng = np.random.default_rng(38291)
    for _ in range(100):
        route = rng.uniform(-2, 2, size=2)
        if np.linalg.norm(route) < 0.2:
            route[0] += 0.5
        state = State(*rng.uniform(-1, 1, size=2), float(rng.uniform(-math.pi, math.pi)))
        peers = [State(*rng.uniform(-3, 3, size=2), 0) for _ in range(5)]
        reference = _reference(state, peers, route)
        heading = state.theta + reference[1] / PARAMETERS.heading_gain
        direction = np.array([math.cos(heading), math.sin(heading)])
        assert route @ direction > 0


@pytest.mark.parametrize("angle", [0.3, math.pi / 6, math.pi / 2, -1.7])
def test_route_projection_and_reference_are_rigid_transform_equivariant(angle):
    state = State(0.4, -0.2, 0.3, 0.1, 0.02)
    peers = [State(-0.2, 0.8, -0.1), State(-1.2, -0.1, 1.1)]
    route, goal = np.array([2.0, 1.0]), np.array([10.0, 2.0, 0.4])
    parameters = replace(PARAMETERS, circulation_beta=0.35)
    original = nominal_reference(
        state,
        goal,
        0.35,
        parameters,
        STOPPING,
        neighbors=list(zip(peers, (0.1, 0.8), strict=True)),
        circulate=True,
        route_direction=route,
        route_tangent_circulation=True,
    )
    c, s = math.cos(angle), math.sin(angle)
    rotation, translation = np.array([[c, -s], [s, c]]), np.array([2.3, -4.1])

    def transform(original):
        moved = rotation @ original.q[:2] + translation
        return replace(original, x=float(moved[0]), y=float(moved[1]), theta=original.theta + angle)

    moved_goal = np.r_[rotation @ goal[:2] + translation, goal[2] + angle]
    actual = nominal_reference(
        transform(state),
        moved_goal,
        0.35,
        parameters,
        STOPPING,
        neighbors=list(zip([transform(peer) for peer in peers], (0.1, 0.8), strict=True)),
        circulate=True,
        route_direction=rotation @ route,
        route_tangent_circulation=True,
    )
    np.testing.assert_allclose(actual, original, atol=1e-14)


@pytest.mark.parametrize("route", [None, [0, 0]])
def test_absent_or_zero_route_retains_the_original_circulation(route):
    state, peers = State(0.1, 0.2, 0.3), [State(-1, 0, 0), State(0, -1, 0)]
    np.testing.assert_array_equal(
        _reference(state, peers, route), _reference(state, peers, route, projected=False)
    )


def test_no_circulation_and_default_false_keep_the_original_numerical_path():
    state, peers, route = State(0.1, 0.2, 0.3), [State(-1, 0, 0)], [2, 1]
    np.testing.assert_array_equal(
        _reference(state, peers, route, circulate=False),
        _reference(state, peers, route, projected=False, circulate=False),
    )
    default = nominal_reference(
        state,
        [10, 2, 0],
        0.35,
        PARAMETERS,
        STOPPING,
        neighbors=[(peer, 0.0) for peer in peers],
        circulate=True,
        route_direction=route,
    )
    np.testing.assert_array_equal(default, _reference(state, peers, route, projected=False))


@pytest.mark.parametrize("invalid", [None, 0, 1, "true", [], {}, math.nan, np.bool_(True)])
def test_route_projection_flag_is_strictly_boolean(invalid):
    with pytest.raises(ValueError, match="route_tangent_circulation must be a bool"):
        _reference(State(0, 0, 0), [], [1, 0], projected=invalid)
