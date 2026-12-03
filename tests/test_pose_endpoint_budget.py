"""Independent initial/fresh pose integration on complete wall and pair B."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from python_sim.core.pair_braking_continuation import pair_endpoint_certificate
from python_sim.core.sampled_separation import frozen_axis_cycle_rows, wall_cycle_rows
from python_sim.core.smooth_sat_cbf import BrakingParameters, Rectangle, Wall
from python_sim.core.types import InputBox
from python_sim.core.wall_braking_continuation import wall_endpoint_certificate
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


@pytest.mark.parametrize("age", [.02, .04])
def test_delayed_pose_bounds_cover_integrated_motion_and_sampled_residual(age):
    from python_sim.core.clearance_budget import delayed_pose_error_bounds

    stopping = dict(v_max=.6, v_min=-.1, omega_max=.6, omega_max_reverse=.5, dt=.02)
    observation = dict(position_error_m=.001, yaw_error_rad=.005, pose_delay_s=age)
    position, yaw = delayed_pose_error_bounds(observation, stopping, (1.1, .8))
    times = np.linspace(0., age, 1001)
    # The physical speed/rate can exceed the sampled limit by a residual hold.
    speeds = .6 + 1.1 * (times % .02)
    rates = .6 + .8 * (times % .02)
    assert .001 + np.trapz(speeds, times) <= position
    assert .005 + np.trapz(rates, times) <= yaw


@pytest.mark.parametrize("pose_error", [(.001, 0.), (0., .001), (.001, .001)])
def test_complete_endpoint_debits_cover_initial_and_fresh_pose_with_held_residual(pose_error):
    shape, wall = Rectangle(), Wall([0., -1.], .69)
    drive = DifferentialDrive(DriveParameters(residual_v_bound=.1, residual_omega_bound=.1))
    box = InputBox([-.5, -.5], [.5, .5])
    braking = BrakingParameters(a_eff=.5)
    rng = np.random.default_rng(210)
    for _ in range(16):
        observed = State(0., -.25, rng.uniform(-.2, .2), rng.uniform(.1, .4), rng.uniform(-.2, .2))
        period = wall_cycle_rows(observed, shape, drive, wall, .025, .02, box, yaw_error_bound=pose_error[1])
        certificate = wall_endpoint_certificate(period, observed, shape, drive, box, .0005, braking, pose_error)
        assert certificate.admissible
        raw = drive.raw_control(observed.nu, rng.uniform([-.3, -.3], [.3, .3]))
        net = drive.net_acceleration(observed, raw)
        for direction in (-1., 1.):
            initial = observed.as_array() + [0., direction * pose_error[0], direction * pose_error[1], 0., 0.]

            def rhs(t, x):
                error = .1 * np.array([math.sin(400 * t), math.cos(400 * t)])
                return [x[3] * math.cos(x[2]), x[3] * math.sin(x[2]), x[4], *(net + error)]

            truth = solve_ivp(rhs, [0., .02], initial, method="DOP853", rtol=2e-13, atol=2e-14)
            assert truth.success
            fresh = truth.y[:, -1] + [0., direction * pose_error[0], direction * pose_error[1], 0., 0.]
            for row in certificate.rows:
                k = row.period_row.corners[0]
                corner = shape.corner(fresh[:3], k)
                radius = corner - fresh[:2]
                velocity = fresh[3] * np.array([math.cos(fresh[2]), math.sin(fresh[2])])
                velocity += fresh[4] * np.array([-radius[1], radius[0]])
                h, d, _ = row.endpoint_lower([raw, [0., 0.]], braking)
                assert h <= wall.offset - wall.normal @ corner - .0255 + 2e-12
                assert d <= -wall.normal @ velocity + 2e-12


def test_position_debit_neither_refunds_rho_nor_changes_the_original_period():
    shape, drive, wall = Rectangle(), DifferentialDrive(), Wall([0., -1.], .69)
    state, box = State(0., -.3665, 0., 0., 0.), InputBox([0., 0.], [0., 0.])
    braking = BrakingParameters(a_eff=.5)
    period = wall_cycle_rows(state, shape, drive, wall, .022, .02, box)
    exact = wall_endpoint_certificate(period, state, shape, drive, box, .0005, braking)
    noisy = wall_endpoint_certificate(period, state, shape, drive, box, .0005, braking, (.001, 0.))
    for old, new in zip(exact.rows, noisy.rows, strict=True):
        assert old.period_row is new.period_row
        assert new.ch == old.ch - .002
        assert new.cd == old.cd
    assert exact.minimum_endpoint_lower([[0., 0.], [0., 0.]], braking)[0] == pytest.approx(.001)
    assert noisy.minimum_endpoint_lower([[0., 0.], [0., 0.]], braking)[0] == pytest.approx(-.001)


@pytest.mark.parametrize("pose_error", [(.001, 0.), (0., .001), (.001, .001)])
def test_all_sixteen_pair_endpoints_cover_independent_initial_fresh_pose_errors(pose_error):
    shapes = [Rectangle(), Rectangle(.41, .21)]
    drives = [DifferentialDrive(DriveParameters(residual_v_bound=.1, residual_omega_bound=.08))] * 2
    boxes = [InputBox([-.5, -.5], [.5, .5])] * 2
    braking, axis, dt, clearance = BrakingParameters(a_eff=.5), np.array([1., 0.]), .02, .025
    rng = np.random.default_rng(316)
    for _ in range(16):
        states = [State(x, y, rng.uniform(-.2, .2), rng.uniform(.1, .4), rng.uniform(-.2, .2))
                  for x, y in [(-1., -.2), (1., .2)]]
        period = frozen_axis_cycle_rows(states, shapes, drives, axis, clearance, dt, boxes)
        certificate = pair_endpoint_certificate(period, states, shapes, drives, boxes, .0005,
                                                braking, pose_error)
        assert certificate.admissible and len(certificate.rows) == 16
        raw = [drive.raw_control(state.nu, rng.uniform([-.3, -.3], [.3, .3]))
               for state, drive in zip(states, drives, strict=True)]
        fresh = []
        for body in range(2):
            initial = states[body].as_array().copy()
            direction = rng.uniform(-math.pi, math.pi)
            initial[:2] += pose_error[0] * np.array([math.cos(direction), math.sin(direction)])
            initial[2] += rng.choice([-1., 1.]) * pose_error[1]
            net = drives[body].net_acceleration(states[body], raw[body])

            def rhs(t, x, net=net, body=body):
                residual = [.1 * math.sin(400 * t + body), .08 * math.cos(400 * t - body)]
                return [x[3] * math.cos(x[2]), x[3] * math.sin(x[2]), x[4], *(net + residual)]

            integrated = solve_ivp(rhs, [0., dt], initial, method="DOP853", rtol=2e-13, atol=2e-14)
            assert integrated.success
            observed = integrated.y[:, -1].copy()
            direction = rng.uniform(-math.pi, math.pi)
            observed[:2] += pose_error[0] * np.array([math.cos(direction), math.sin(direction)])
            observed[2] += rng.choice([-1., 1.]) * pose_error[1]
            fresh.append(observed)
        for row in certificate.rows:
            positions, velocities = [], []
            for body, corner in enumerate(row.period_row.corners):
                state = fresh[body]
                point = shapes[body].corner(state[:3], corner)
                radius = point - state[:2]
                positions.append(point)
                velocities.append(state[3] * np.array([math.cos(state[2]), math.sin(state[2])])
                                  + state[4] * np.array([-radius[1], radius[0]]))
            h, d, _ = row.endpoint_lower(raw, braking)
            assert h <= axis @ (positions[1] - positions[0]) - clearance - .0005 + 2e-12
            assert d <= axis @ (velocities[1] - velocities[0]) + 2e-12


def test_zero_pose_error_retains_every_original_endpoint_scalar_exactly():
    states = [State(-1., 0., .03, .3, -.1), State(1., .1, -.04, .2, .05)]
    shapes, drives = [Rectangle()] * 2, [DifferentialDrive()] * 2
    boxes = [InputBox([-.5, -.5], [.5, .5])] * 2
    braking = BrakingParameters(a_eff=.5)
    period = frozen_axis_cycle_rows(states, shapes, drives, [1., 0.], .025, .02, boxes)
    original = pair_endpoint_certificate(period, states, shapes, drives, boxes, .0005, braking)
    explicit = pair_endpoint_certificate(period, states, shapes, drives, boxes, .0005, braking, (0., 0.))
    for before, after in zip(original.rows, explicit.rows, strict=True):
        assert before.period_row is after.period_row
        assert (before.ch, before.cd, before.terminal_required_nominal_acceleration,
                before.allocation_row.required_acceleration, before.allocation_row.drift) == (
                after.ch, after.cd, after.terminal_required_nominal_acceleration,
                after.allocation_row.required_acceleration, after.allocation_row.drift)
