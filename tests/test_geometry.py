import math

import numpy as np
import pytest

from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryParameters,
    Rectangle,
    Wall,
    alpha_brk,
    alpha_brk_prime,
    approximation_error_bound,
    braking_hocbf,
    critical_angle,
    pair_geometry,
    parallel_curvature,
    parallel_omega_bounds,
    parallel_wall_constraints,
    wall_geometry,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State
from scripts.verify_theory_claims import (
    rectangles_overlap,
    separation_certificate,
    wall_barrier_y,
)


def test_full_body_geometry_against_independent_frozen_oracle():
    rng = np.random.default_rng(123)
    for _ in range(150):
        poses = rng.uniform(-3, 3, (2, 3))
        shapes = [Rectangle(*rng.uniform(0.1, 1.0, 2)) for _ in range(2)]
        half = [np.array([s.half_length, s.half_width]) for s in shapes]
        result = pair_geometry(*poses, *shapes)
        oracle, exact, bound = separation_certificate(*poses, *half)
        assert result.value == pytest.approx(oracle, abs=2e-14)
        assert -2e-14 <= exact - result.value <= bound + 2e-14
        assert approximation_error_bound(*shapes) == pytest.approx(bound)
        reverse = pair_geometry(poses[1], poses[0], shapes[1], shapes[0])
        permutation = [3, 4, 5, 0, 1, 2]
        np.testing.assert_allclose(result.gradient, reverse.gradient[permutation], atol=2e-12)
        if result.value >= 0:
            assert not rectangles_overlap(*poses, *half)
    # The old sampled-feature barrier missed this actual edge crossing.
    assert (
        pair_geometry(
            [0, 0, 0], [0.9, 0.9, math.pi / 2], Rectangle(2, 0.1), Rectangle(2, 0.1)
        ).value
        < 0
    )


@pytest.mark.parametrize("theta", [0.0, 0.0003, 0.2, math.pi])
def test_analytic_gradient_and_hessian_include_moving_axes(theta):
    q = np.array([0.1, -0.2, theta, 1.3, 0.72, -0.3])
    parameters = GeometryParameters(epsilon_s=0.02)

    def evaluate(z):
        return pair_geometry(z[:3], z[3:], parameters=parameters)

    result = evaluate(q)
    delta = 2e-6
    grad, hess = np.zeros(6), np.zeros((6, 6))
    for k in range(6):
        step = np.eye(6)[k] * delta
        plus, minus = evaluate(q + step), evaluate(q - step)
        grad[k] = (plus.value - minus.value) / (2 * delta)
        hess[:, k] = (plus.gradient - minus.gradient) / (2 * delta)
    np.testing.assert_allclose(result.gradient, grad, rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(result.hessian, hess, rtol=2e-5, atol=1e-7)


def test_lie_derivatives_against_independent_trajectory_differences():
    drives = [DifferentialDrive(), DifferentialDrive()]
    states = [State(-1, -0.2, 0.24, 0.3, -0.1), State(1, 0.2, 2.9, 0.2, 0.12)]
    controls = np.array([[0.3, 0.2], [-0.1, -0.3]])
    geometry = pair_geometry(*(s.q for s in states))
    evaluation = braking_hocbf(geometry, states, drives)
    dt = 1e-4
    shifted = []
    # Taylor propagation under the raw control-affine vector field at t=0.
    for direction in (-1, 1):
        qs = []
        for state, drive, control in zip(states, drives, controls, strict=True):
            velocity, drift, gain = drive.kinematics(state)
            qs.append(state.q + direction * dt * velocity + 0.5 * dt**2 * (drift + gain @ control))
        shifted.append(pair_geometry(*qs).value)
    assert evaluation.hdot == pytest.approx((shifted[1] - shifted[0]) / (2 * dt), abs=2e-7)
    assert evaluation.lf2 + np.sum(evaluation.gains * controls) == pytest.approx(
        (sum(shifted) - 2 * geometry.value) / dt**2, abs=2e-6
    )


def test_wall_parallel_degeneracy_and_global_negative_observations():
    drive, state, wall = DifferentialDrive(), State(0, 0.4, 0, 0.3, 0.01), Wall([0, 1], 0.8)
    geometry = wall_geometry(state.q, wall)
    assert geometry.value == pytest.approx(wall_barrier_y(0.4, 0, np.array([0.5, 0.3])))
    hocbf = braking_hocbf(geometry, [state], [drive])
    np.testing.assert_allclose(hocbf.gains, 0, atol=4e-14)
    curvature = parallel_curvature(Rectangle(), 0.001)
    assert hocbf.lf2 == pytest.approx(-state.v * state.omega - curvature * state.omega**2)
    assert math.degrees(critical_angle(Rectangle(), 0.5)) == pytest.approx(67.45043607798635)
    assert alpha_brk(-0.029) == pytest.approx(-1.9453791404248177)
    assert alpha_brk(0) == 0
    assert alpha_brk(1e-16) > 0
    assert alpha_brk_prime(0) == alpha_brk_prime(-0.029)
    for h in [-1.0, -0.029, 0.0, 1e-4, 1.0]:
        bounds = parallel_omega_bounds(0, h, curvature)
        assert bounds.lower <= 0 <= bounds.upper
        assert all(math.isfinite(v) for v in vars(bounds).values())


@pytest.mark.parametrize(
    "normal,heading", [([0, 1], 0.0), ([0, -1], 0.0), ([0, 1], math.pi), ([1, 0], math.pi / 2)]
)
def test_parallel_full_boundary_derivative_in_both_directions(normal, heading):
    drive = DifferentialDrive()
    wall = Wall(normal, 0.34)
    state = State(0, 0, heading + 0.001, 0.4, 0.003)
    geometry = wall_geometry(state.q, wall)
    rows = parallel_wall_constraints(state, drive, wall, geometry, force_active=True)
    control = np.array([0.7, -0.01])
    acceleration = drive.net_acceleration(state, control)
    dt = 1e-7

    def margins(s):
        geo = wall_geometry(s.q, wall)
        tangent = np.array([normal[1], -normal[0]])
        orientation = np.sign(tangent @ [math.cos(s.theta), math.sin(s.theta)])
        b = parallel_omega_bounds(
            orientation * s.v, geo.value, parallel_curvature(Rectangle(), 0.001)
        )
        return np.array([b.upper - s.omega, s.omega - b.lower])

    next_state = State(*drive.held_trajectory(state, acceleration, [dt])[0])
    expected = (margins(next_state) - margins(state)) / dt + 2 * margins(state)
    np.testing.assert_allclose([r.residual(control) for r in rows], expected, atol=2e-7)


def test_c1_braking_excludes_doomed_initial_state():
    parameters = BrakingParameters()
    assert -0.01 + alpha_brk(1e-5, parameters) < 0
    for h in np.geomspace(1e-9, 1, 50):
        assert 0 <= alpha_brk(h) <= math.sqrt(2 * parameters.eta * parameters.a_eff * h)
        assert 0 < alpha_brk_prime(h) <= parameters.slope_at_zero
