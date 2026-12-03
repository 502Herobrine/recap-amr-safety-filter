"""Independent fixed-axis error transport oracles; no controller or plant step."""

from __future__ import annotations

import dataclasses
import itertools
import math
import struct
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad

from python_sim.core.clearance_budget import ClearanceBudget, body_initial_error_hold_bound
from python_sim.core.observation_error_budget import (
    FreshObservationBounds,
    MotionBounds,
    NetAccelerationErrorBounds,
    RawActuationErrorSources,
    StateErrorBounds,
    body_error_budget,
    diagnose_endpoint_coefficients,
    diagnose_fixed_axis_gap,
    pair_error_budget,
    static_error_budget,
)
from python_sim.core.pair_braking_continuation import pair_endpoint_certificate
from python_sim.core.sampled_separation import frozen_axis_cycle_rows
from python_sim.core.smooth_sat_cbf import BrakingParameters, Rectangle
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State

BRAKING = BrakingParameters(a_eff=0.5, eta=0.9, epsilon_h=0.0001, k2=2.0)
RADIUS = math.hypot(0.5, 0.3)
CORNERS = np.array([[-0.5, -0.3], [0.5, -0.3], [-0.5, 0.3], [0.5, 0.3]])


def alpha_decimal(h):
    with localcontext() as context:
        context.prec = 80
        value = Decimal.from_float(float(h))
        eta, acceleration, epsilon = map(Decimal.from_float, (BRAKING.eta, BRAKING.a_eff, BRAKING.epsilon_h))
        if value < 0:
            return float((eta * acceleration / (2 * epsilon)).sqrt() * value)
        return float((2 * eta * acceleration).sqrt() * ((value + epsilon).sqrt() - epsilon.sqrt()))


def trajectory(initial, net, time):
    """Independently integrate center kinematics with affine v/omega."""
    x, y, theta, velocity, omega = initial
    a, angular_a = net
    def heading(t):
        return theta + omega * t + angular_a * t * t / 2
    def vx(t):
        return (velocity + a * t) * math.cos(heading(t))
    def vy(t):
        return (velocity + a * t) * math.sin(heading(t))
    dx = quad(vx, 0, time, epsabs=1e-13, epsrel=1e-13)[0] if time else 0.0
    dy = quad(vy, 0, time, epsabs=1e-13, epsrel=1e-13)[0] if time else 0.0
    return np.array([x + dx, y + dy, heading(time), velocity + a * time, omega + angular_a * time])


def points_and_velocities(state):
    x, y, theta, velocity, omega = state
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    rotated = CORNERS @ rotation.T
    points = rotated + [x, y]
    velocities = velocity * np.array([math.cos(theta), math.sin(theta)])
    velocities = velocities + omega * np.column_stack((-rotated[:, 1], rotated[:, 0]))
    return points, velocities


def vertex_pair_values(first, second, axis, clearance=0.02):
    p0, d0 = points_and_velocities(first)
    p1, d1 = points_and_velocities(second)
    return ((p1[None, :, :] - p0[:, None, :]) @ axis - clearance,
            (d1[None, :, :] - d0[:, None, :]) @ axis)


def motion_bounds(state, net, duration):
    return MotionBounds(max(abs(state[3]), abs(state[3] + net[0] * duration)),
                        max(abs(state[4]), abs(state[4] + net[1] * duration)))


def zero_body(duration=0.02, fresh=None):
    return body_error_budget(radius_m=RADIUS, hold_time_s=duration,
        initial=StateErrorBounds(), held_residual=NetAccelerationErrorBounds(),
        nominal_motion=MotionBounds(0.6, 0.5), fresh=fresh)


def term(body, label):
    return next(value for value in body.terms if value.source.endswith(":" + label))


@pytest.mark.parametrize("name", tuple(StateErrorBounds.__dataclass_fields__))
@pytest.mark.parametrize("value", [True, -0.1, math.nan, math.inf, "0.1", None])
def test_state_error_fields_reject_invalid_units(name, value):
    with pytest.raises(ValueError):
        StateErrorBounds(**{name: value})


@pytest.mark.parametrize("constructor", [MotionBounds, NetAccelerationErrorBounds, RawActuationErrorSources])
def test_other_typed_bounds_reject_nonfinite_negative_and_boolean(constructor):
    first = next(iter(constructor.__dataclass_fields__))
    for value in (False, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            constructor(**{first: value})


@pytest.mark.parametrize("heading,yaw_error,duration", [
    (0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.0, 1e-18, 0.02),
    (0.03, 0.0, 0.2), (0.03, 0.2, 0.2), (math.pi - 0.01, 0.3, 0.2),
    (math.pi, 0.4, 0.2), (math.pi + 0.1, 0.4, 0.2), (0.2, 8.0, 1.2),
])
def test_initial_position_chord_integral_matches_independent_quadrature(heading, yaw_error, duration):
    error = StateErrorBounds(0.003, heading, 0.02, yaw_error)
    body = body_error_budget(radius_m=RADIUS, hold_time_s=duration, initial=error,
        held_residual=NetAccelerationErrorBounds(), nominal_motion=MotionBounds(0.7, 0.5))
    integral = quad(lambda t: 2 * math.sin(min(math.pi, heading + yaw_error * t) / 2),
                    0, duration, points=[(math.pi - heading) / yaw_error]
                    if yaw_error and 0 < (math.pi - heading) / yaw_error < duration else None,
                    epsabs=1e-13, epsrel=1e-13)[0] if duration else 0.0
    expected = 0.003 + 0.02 * duration + 0.7 * integral
    expected += 2 * RADIUS * math.sin(min(math.pi, heading + yaw_error * duration) / 2)
    assert term(body, "initial_state").beta_h_m == pytest.approx(expected, abs=2e-13)
    older = body_initial_error_hold_bound(e_p_m=0.003, e_theta_rad=heading,
        e_v_mps=0.02, e_omega_radps=yaw_error, radius_m=RADIUS,
        nominal_speed_bound_mps=0.7, hold_time_s=duration)
    assert term(body, "initial_state").beta_h_m <= older + 2e-13


@pytest.mark.parametrize("ev,ew,dalpha,duration", [
    (0.0, 0.0, 0.03, 0.02), (0.02, 0.0, 0.03, 0.02),
    (0.0, 0.04, 0.03, 0.02), (0.02, 0.04, 0.0, 0.02),
    (0.02, 0.04, 0.03, 0.0), (0.2, 0.3, 0.4, 0.7),
])
def test_residual_interaction_is_exact_difference_of_two_residual_bounds(ev, ew, dalpha, duration):
    radius, v, w, da = map(Fraction, (0.625, 0.5, 0.25, 0.0625))
    evq, ewq, bq, tq = map(Fraction, (ev, ew, dalpha, duration))
    def independent_residual(speed, yaw):
        return ((da + radius * bq) * tq * tq / 2 + speed * bq * tq**3 / 6,
                (da + radius * bq) * tq + (speed + radius * yaw) * bq * tq * tq / 2)
    old_h, old_d = independent_residual(v, w)
    true_h, true_d = independent_residual(v + evq, w + ewq)
    body = body_error_budget(radius_m=float(radius), hold_time_s=duration,
        initial=StateErrorBounds(e_v_mps=ev, e_omega_radps=ew),
        held_residual=NetAccelerationErrorBounds(float(da), dalpha),
        period_B_residual=NetAccelerationErrorBounds(float(da), dalpha),
        nominal_motion=MotionBounds(float(v), float(w)))
    base, interaction = term(body, "held_residual_base"), term(body, "initial_residual_interaction")
    assert base.coverage_owner == "existing_period_B"
    assert interaction.coverage_owner == "external_observation"
    assert base.beta_h_m == pytest.approx(float(old_h), abs=1e-16)
    assert base.beta_d_mps == pytest.approx(float(old_d), abs=1e-16)
    assert interaction.beta_h_m == pytest.approx(float(true_h - old_h), abs=1e-16)
    assert interaction.beta_d_mps == pytest.approx(float(true_d - old_d), abs=1e-16)


@pytest.mark.parametrize("sign", [-1, 1])
def test_nominal_V_zero_does_not_cover_residual_rotation_of_uncertain_true_velocity(sign):
    duration, ev, dalpha = 2.0, 0.2, 0.3
    body = body_error_budget(radius_m=0.0, hold_time_s=duration,
        initial=StateErrorBounds(e_v_mps=ev), held_residual=NetAccelerationErrorBounds(0, dalpha),
        period_B_residual=NetAccelerationErrorBounds(0, dalpha),
        nominal_motion=MotionBounds())
    true_initial = (0, 0, 0, sign * ev, 0)
    reference = trajectory(true_initial, (0, 0), duration)
    actual = trajectory(true_initial, (0, sign * dalpha), duration)
    position_difference = np.linalg.norm(reference[:2] - actual[:2])
    true_velocity = actual[3] * np.array([math.cos(actual[2]), math.sin(actual[2])])
    reference_velocity = reference[3] * np.array([1.0, 0.0])
    rate_difference = np.linalg.norm(reference_velocity - true_velocity)
    assert term(body, "held_residual_base").beta_h_m == 0.0
    assert position_difference > 0.01 and rate_difference > 0.01
    assert position_difference <= term(body, "initial_residual_interaction").beta_h_m + 1e-13
    assert rate_difference <= term(body, "initial_residual_interaction").beta_d_mps + 1e-13


@pytest.mark.parametrize("seed", range(64))
def test_all16_vertices_signed_velocities_commands_and_wrapped_angles(seed):
    rng = np.random.default_rng(10000 + seed)
    duration = 0.02 if seed % 2 else 0.2
    initial_errors = [StateErrorBounds(0.003, (0.03, math.pi, math.pi + 0.1, 1e-12)[seed % 4],
                                      0.02, 0.04) for _ in range(2)]
    residual = NetAccelerationErrorBounds(0.03, 0.04)
    nominal, actual_initial, commands, actual_commands, budgets = [], [], [], [], []
    for body_index in range(2):
        sign_v = 1 if (seed >> body_index) & 1 else -1
        sign_w = 1 if (seed >> (body_index + 2)) & 1 else -1
        state = np.array([(-1.5 if body_index == 0 else 1.5), 0.2 * body_index,
                          rng.uniform(-math.pi, math.pi), sign_v * 0.35, sign_w * 0.25])
        net = np.array([0.15 * (1 if seed & 16 else -1), 0.1 * (1 if seed & 32 else -1)])
        error = initial_errors[body_index]
        direction = rng.uniform(-math.pi, math.pi)
        true = state.copy()
        true[:2] += error.e_p_m * np.array([math.cos(direction), math.sin(direction)])
        true[2] += sign_w * min(error.e_theta_rad, math.pi) * 0.95
        true[2] += (body_index - 1) * 2 * math.pi
        true[3] += sign_v * error.e_v_mps
        true[4] += sign_w * error.e_omega_radps
        actual_net = net + [sign_w * residual.e_a_mps2, -sign_v * residual.e_alpha_radps2]
        fresh_error = StateErrorBounds(0.002, 0.015, 0.01, 0.02)
        fresh = FreshObservationBounds(fresh_error, source_epoch_ns=20_000_000,
                                      target_epoch_ns=20_000_000, source_id=f"sensor_{body_index}")
        budgets.append(body_error_budget(radius_m=RADIUS, hold_time_s=duration,
            initial=error, held_residual=residual, nominal_motion=motion_bounds(state, net, duration),
            fresh=fresh, source_id=f"body_{body_index}"))
        nominal.append(state)
        actual_initial.append(true)
        commands.append(net)
        actual_commands.append(actual_net)
    pair = pair_error_budget(*budgets, clearances=ClearanceBudget(rho_m=0.03))
    beta_h, beta_d = pair.totals(residual_coverage="nominal_without_residual")
    axis_angle = rng.uniform(-math.pi, math.pi)
    axis = np.array([math.cos(axis_angle), math.sin(axis_angle)])
    for time in (0.0, duration / 4, duration / 2, duration):
        estimated = [trajectory(state, net, time) for state, net in zip(nominal, commands, strict=True)]
        actual = [trajectory(state, net, time) for state, net in zip(actual_initial, actual_commands, strict=True)]
        h_hat, d_hat = vertex_pair_values(*estimated, axis)
        h_true, d_true = vertex_pair_values(*actual, axis)
        if time == duration:
            for body_index, state in enumerate(actual):
                error = budgets[body_index].fresh.errors
                state[:2] += [(-1 if body_index else 1) * error.e_p_m, 0]
                state[2] += (-1 if body_index else 1) * error.e_theta_rad
                state[3] += (-1 if body_index else 1) * error.e_v_mps
                state[4] += (-1 if body_index else 1) * error.e_omega_radps
            h_true, d_true = vertex_pair_values(*actual, axis)
        assert np.all(h_true >= h_hat - beta_h - 2e-12)
        assert np.all(d_true >= d_hat - beta_d - 2e-12)
        for index in np.ndindex((4, 4)):
            diagnostic = diagnose_fixed_axis_gap(h_hat[index], d_hat[index], budget=pair, braking=BRAKING)
            assert d_true[index] + alpha_decimal(h_true[index]) >= diagnostic.psi_lower_mps - 2e-11


def test_actual_channel_gain_damping_tracking_and_model_errors_are_distinct():
    sources = RawActuationErrorSources(1.8, 1.3, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09)
    combined = sources.net_acceleration_error()
    assert combined.e_a_mps2 == pytest.approx(0.02 * 1.8 + 0.04 + 0.06 + 0.08)
    assert combined.e_alpha_radps2 == pytest.approx(0.03 * 1.3 + 0.05 + 0.07 + 0.09)
    for signs in itertools.product((-1, 1), repeat=5):
        linear = signs[0] * 1.8 * signs[1] * 0.02 + signs[2] * 0.04 + signs[3] * 0.06 + signs[4] * 0.08
        angular = signs[0] * 1.3 * signs[1] * 0.03 + signs[2] * 0.05 + signs[3] * 0.07 + signs[4] * 0.09
        assert abs(linear) <= combined.e_a_mps2 + 1e-15
        assert abs(angular) <= combined.e_alpha_radps2 + 1e-15


def test_fresh_gap_and_velocity_counterexamples_give_no_rho_credit():
    gap = 0.001953125
    clearances = ClearanceBudget(0.02, 0.00048828125, 0.00048828125, 0.021005859375)
    pose = FreshObservationBounds(StateErrorBounds(e_p_m=0.002))
    pair = pair_error_budget(zero_body(fresh=pose), zero_body(fresh=pose), clearances=clearances)
    value = diagnose_fixed_axis_gap(gap, 0.0, budget=pair, braking=BRAKING)
    assert value.h_lower_m == -0.002046875
    assert math.isfinite(value.psi_lower_mps) and value.psi_lower_mps < 0
    velocity = FreshObservationBounds(StateErrorBounds(e_v_mps=0.04))
    pair = pair_error_budget(zero_body(fresh=velocity), zero_body(), clearances=clearances)
    value = diagnose_fixed_axis_gap(gap, 0.0, budget=pair, braking=BRAKING)
    assert value.psi_lower_mps == pytest.approx(-0.006500643337783843, abs=1e-15)
    uninflated = pair_error_budget(zero_body(fresh=velocity), zero_body(), clearances=ClearanceBudget(rho_m=0.0))
    assert diagnose_fixed_axis_gap(gap, 0.0, budget=uninflated, braking=BRAKING) == value


@pytest.mark.parametrize("h", [-1.0, -0.0001, -1e-12, -0.0, 0.0, 1e-12, 0.0001, 1.0])
def test_C1_lower_uses_monotone_alpha_after_h_error(h):
    fresh = FreshObservationBounds(StateErrorBounds(e_p_m=0.0002, e_v_mps=0.03))
    budget = static_error_budget(zero_body(fresh=fresh), clearances=ClearanceBudget())
    result = diagnose_fixed_axis_gap(h, -0.02, budget=budget, braking=BRAKING)
    assert result.psi_lower_mps == pytest.approx(-0.05 + alpha_decimal(h - 0.0002), abs=2e-14)
    for real_h in (h - 0.0002, h, h + 0.0002):
        assert -0.05 + alpha_decimal(real_h) >= result.psi_lower_mps - 2e-14


@pytest.mark.parametrize("sign_v,sign_w", itertools.product((-1, 1), repeat=2))
def test_unpredicted_age_covers_all_corners_and_predicted_age_is_zero_debit(sign_v, sign_w):
    duration = 0.04
    motion = MotionBounds(0.4, 0.5, 0.2, 0.1)
    fresh = FreshObservationBounds(source_epoch_ns=1_000_000_000, target_epoch_ns=1_040_000_000,
                                  age_motion=motion)
    body = zero_body(fresh=fresh)
    age = term(body, "unpredicted_fresh_age")
    assert fresh.source_age_s == fresh.uncompensated_age_s == duration
    first = np.array([0, 0, 0.2, sign_v * 0.3, sign_w * 0.4])
    last = trajectory(first, (sign_w * 0.2, sign_v * 0.1), duration)
    p0, d0 = points_and_velocities(first)
    p1, d1 = points_and_velocities(last)
    assert np.all(np.linalg.norm(p1 - p0, axis=1) <= age.beta_h_m + 1e-13)
    assert np.all(np.linalg.norm(d1 - d0, axis=1) <= age.beta_d_mps + 1e-13)
    predicted = FreshObservationBounds(source_epoch_ns=1_000_000_000, target_epoch_ns=1_040_000_000,
                                      age_transport="predicted_to_target")
    prediction_body = zero_body(fresh=predicted)
    assert predicted.source_age_s == duration and predicted.uncompensated_age_s == 0.0
    assert predicted.error_frame == "predicted_target_state"
    assert all(value.beta_h_m == value.beta_d_mps == 0.0 for value in prediction_body.terms)


def test_epochs_prediction_and_unknown_age_contracts_are_rejected():
    for kwargs in ({"source_epoch_ns": True}, {"target_epoch_ns": -1},
                   {"source_epoch_ns": 2, "target_epoch_ns": 1},
                   {"target_epoch_ns": 20_000_000},
                   {"age_transport": "guess"},
                   {"age_transport": "predicted_to_target", "age_motion": MotionBounds()}):
        with pytest.raises(ValueError):
            FreshObservationBounds(**kwargs)
    a = zero_body(fresh=FreshObservationBounds(target_epoch_ns=0))
    b = zero_body(fresh=FreshObservationBounds(source_epoch_ns=1, target_epoch_ns=1))
    with pytest.raises(ValueError):
        pair_error_budget(a, b, clearances=ClearanceBudget())


def freeze(value):
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.strides, value.flags.writeable, value.tobytes())
    if dataclasses.is_dataclass(value):
        return tuple((field.name, freeze(getattr(value, field.name))) for field in dataclasses.fields(value))
    if isinstance(value, tuple):
        return tuple(freeze(item) for item in value)
    if isinstance(value, float):
        return struct.pack(">d", value)
    return value


def test_zero_error_16_endpoint_fields_thresholds_gains_boxes_and_signed_zeros_are_exact():
    states = (State(-1.5, -0.2, 0.2, 0.2, -0.1), State(1.5, 0.2, 3.0, -0.15, 0.08))
    shapes, drives = (Rectangle(), Rectangle()), (DifferentialDrive(), DifferentialDrive())
    boxes = (InputBox([-0.1, -0.1], [0.1, 0.1]), InputBox([-0.1, -0.1], [0.1, 0.1]))
    period = frozen_axis_cycle_rows(states, shapes, drives, [1.0, 0.0], 0.02, 0.02, boxes)
    endpoint = pair_endpoint_certificate(period, states, shapes, drives, boxes, 0.0005, BRAKING)
    assert period.admissible and endpoint.admissible and len(endpoint.rows) == 16
    controls = np.array([drive.raw_control(state.nu, net) for drive, state, net in
                         zip(drives, states, ([0.03, -0.02], [-0.02, 0.01]), strict=True)])
    budget = pair_error_budget(zero_body(), zero_body(), clearances=ClearanceBudget())
    before = freeze((period, endpoint, boxes, controls))
    for row in endpoint.rows:
        acceleration = row.period_row.lf2 + float(np.sum(row.period_row.gains * controls))
        result = diagnose_endpoint_coefficients(row.ch, row.cd, period.dt, acceleration,
                                               budget=budget, braking=BRAKING)
        assert freeze(result.original_ch_m) == freeze(result.diagnostic_ch_m) == freeze(row.ch)
        assert freeze(result.original_cd_mps) == freeze(result.diagnostic_cd_mps) == freeze(row.cd)
        assert freeze(result.original_required_gap_acceleration_mps2) == freeze(row.terminal_required_nominal_acceleration)
        assert freeze(result.diagnostic_required_gap_acceleration_mps2) == freeze(row.terminal_required_nominal_acceleration)
        assert freeze((result.gap.h_lower_m, result.gap.hdot_lower_mps, result.gap.psi_lower_mps)) == freeze(row.endpoint_lower(controls, BRAKING))
    assert freeze((period, endpoint, boxes, controls)) == before
    static = static_error_budget(zero_body(), clearances=ClearanceBudget())
    for signed in (-0.0, 0.0):
        result = diagnose_fixed_axis_gap(signed, signed, budget=static, braking=BRAKING)
        assert freeze(result.h_hat_m) == freeze(result.h_lower_m) == freeze(signed)
        assert freeze(result.hdot_hat_mps) == freeze(result.hdot_lower_mps) == freeze(signed)


def test_residual_coverage_map_and_clearance_metadata_do_not_double_debit():
    body = body_error_budget(radius_m=RADIUS, hold_time_s=0.02,
        initial=StateErrorBounds(e_v_mps=0.01), held_residual=NetAccelerationErrorBounds(0.02, 0.03),
        period_B_residual=NetAccelerationErrorBounds(0.02, 0.03),
        nominal_motion=MotionBounds(0.5, 0.3))
    budget = static_error_budget(body, clearances=ClearanceBudget(rho_m=0.1),
                                map_gap_error_m=0.004, map_gap_rate_error_mps=0.005)
    total = budget.totals(residual_coverage="nominal_without_residual")
    additional = budget.totals(residual_coverage="existing_period_B")
    base = term(body, "held_residual_base")
    assert total[0] == pytest.approx(additional[0] + base.beta_h_m, abs=1e-16)
    assert total[1] == pytest.approx(additional[1] + base.beta_d_mps, abs=1e-16)
    without_map = static_error_budget(body, clearances=ClearanceBudget())
    original = without_map.totals(residual_coverage="existing_period_B")
    assert additional[0] == pytest.approx(original[0] + 0.004)
    assert additional[1] == pytest.approx(original[1] + 0.005)
    assert any("HOLD" in name for name in budget.uncovered_contracts)
    with pytest.raises(ValueError):
        budget.totals(residual_coverage="refund_rho")
    for values in ((math.inf, 0), (0, math.nan), (True, 0)):
        with pytest.raises(ValueError):
            diagnose_fixed_axis_gap(*values, budget=budget, braking=BRAKING)


def test_new_residual_sources_are_uncovered_without_original_period_B_receipt():
    body = body_error_budget(radius_m=RADIUS, hold_time_s=0.02,
        initial=StateErrorBounds(), held_residual=NetAccelerationErrorBounds(0.02, 0.03),
        nominal_motion=MotionBounds(0.5, 0.3))
    assert term(body, "held_residual_base").beta_h_m == 0.0
    assert term(body, "held_residual_base").beta_d_mps == 0.0
    assert term(body, "held_uncovered_residual").beta_h_m > 0.0
    budget = static_error_budget(body, clearances=ClearanceBudget())
    assert budget.totals(residual_coverage="existing_period_B") == budget.totals(residual_coverage="nominal_without_residual")
    partial = body_error_budget(radius_m=RADIUS, hold_time_s=0.02,
        initial=StateErrorBounds(), held_residual=NetAccelerationErrorBounds(0.02, 0.03),
        period_B_residual=NetAccelerationErrorBounds(0.01, 0.0),
        nominal_motion=MotionBounds(0.5, 0.3))
    assert term(partial, "held_residual_base").beta_h_m == pytest.approx(0.01 * 0.02**2 / 2)
    assert term(partial, "held_uncovered_residual").beta_d_mps > 0.0


def test_root_cubed_hold_underflow_has_nonzero_independent_scaled_displacement():
    duration = 1e-120
    x = duration * (quad(lambda z: math.cos(0.5 * z * z), 0, 1, epsabs=1e-14)[0] - 1)
    y = duration * quad(lambda z: math.sin(0.5 * z * z), 0, 1, epsabs=1e-14)[0]
    independent = math.hypot(x, y)
    assert independent == pytest.approx(1.6556867959434998e-121, rel=1e-13, abs=0)
    assert independent > 0.0 and duration * duration * duration == 0.0
    with pytest.raises(ValueError, match="cubed hold time"):
        body_error_budget(radius_m=0.0, hold_time_s=duration,
            initial=StateErrorBounds(), held_residual=NetAccelerationErrorBounds(0, 1e240),
            nominal_motion=MotionBounds(1.0, 0.0))


def test_root_half_angle_underflow_has_representable_independent_chord_component():
    angle = math.nextafter(0.0, math.inf)
    assert angle > 0.0 and angle / 2 == 0.0
    displacement = 1e308 * math.sin(angle)
    assert displacement > 0.0
    assert displacement == pytest.approx(4.9406564584124655e-16, rel=1e-15)
    with pytest.raises(ValueError, match="half-angle"):
        body_error_budget(radius_m=1e308, hold_time_s=0,
            initial=StateErrorBounds(e_theta_rad=angle), held_residual=NetAccelerationErrorBounds(),
            nominal_motion=MotionBounds())


@pytest.mark.parametrize("duration,error,radius,motion", [
    (1e-200, NetAccelerationErrorBounds(1e300, 0), 0.0, MotionBounds()),
    (1e-200, NetAccelerationErrorBounds(0, 1e300), 1.0, MotionBounds()),
    (1e200, NetAccelerationErrorBounds(0.1, 0), 1.0, MotionBounds()),
    (1e110, NetAccelerationErrorBounds(0, 0.1), 1.0, MotionBounds(1, 0)),
])
def test_needed_squared_power_underflow_and_power_overflow_reject(duration, error, radius, motion):
    with pytest.raises(ValueError):
        body_error_budget(radius_m=radius, hold_time_s=duration, initial=StateErrorBounds(),
                          held_residual=error, nominal_motion=motion)


def test_unused_cubic_underflow_does_not_erase_representable_linear_residual():
    duration = 1e-120
    body = body_error_budget(radius_m=0, hold_time_s=duration, initial=StateErrorBounds(),
        held_residual=NetAccelerationErrorBounds(1e240, 0), nominal_motion=MotionBounds())
    assert duration * duration * duration == 0.0
    assert term(body, "held_uncovered_residual").beta_h_m == pytest.approx(0.5, abs=1e-15)
    assert term(body, "held_uncovered_residual").beta_d_mps > 0.0


def test_true_zero_hold_ignores_future_residual_products_and_keeps_pose_and_rate_errors():
    initial = StateErrorBounds(0.003, 0.04, 0.02, 0.01)
    body = body_error_budget(radius_m=1.0, hold_time_s=0.0, initial=initial,
        held_residual=NetAccelerationErrorBounds(1e308, 1e308),
        nominal_motion=MotionBounds(0.6, 0.5))
    assert term(body, "initial_state").beta_h_m == pytest.approx(0.003 + 2 * math.sin(0.02))
    assert term(body, "initial_state").beta_d_mps > 0.0
    for label in ("held_residual_base", "held_uncovered_residual", "initial_residual_interaction"):
        assert term(body, label).beta_h_m == term(body, label).beta_d_mps == 0.0


def test_positive_linear_and_raw_gain_products_cannot_silently_underflow():
    tiny = math.nextafter(0.0, math.inf)
    with pytest.raises(ValueError, match="product"):
        body_error_budget(radius_m=0, hold_time_s=0.02,
            initial=StateErrorBounds(e_v_mps=tiny), held_residual=NetAccelerationErrorBounds(),
            nominal_motion=MotionBounds())
    with pytest.raises(ValueError, match="product"):
        RawActuationErrorSources(raw_a_abs_bound_mps2=1e-120,
                                 absolute_gain_v_error=1e-240).net_acceleration_error()


@pytest.mark.parametrize("duration", [1e-200, 2.2e-162])
def test_endpoint_position_transport_underflow_is_explicit(duration):
    budget = pair_error_budget(zero_body(duration), zero_body(duration), clearances=ClearanceBudget())
    with pytest.raises(ValueError):
        diagnose_endpoint_coefficients(0.0, 0.0, duration, 1e300, budget=budget, braking=BRAKING)
