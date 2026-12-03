"""Independent target coordinate and mode interval assertions, without trials."""

from __future__ import annotations

import itertools
import math

import pytest
from python_sim.core.observation_contract_diagnostics import (
    Interval,
    diagnose_gap_target,
    diagnose_mode_input,
    finite_unforced_dwell,
    intersect_fresh_interval,
    straight_wall_zero_net_dwell_bound,
)

from python_sim.core.clearance_budget import ClearanceBudget
from python_sim.core.observation_error_budget import (
    FreshObservationBounds,
    MotionBounds,
    NetAccelerationErrorBounds,
    StateErrorBounds,
    body_error_budget,
    pair_error_budget,
    static_error_budget,
)
from python_sim.core.smooth_sat_cbf import BrakingParameters
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

PARAMETERS = StoppingParameters(k_v=50, k_omega=20, gamma_v=9, gamma_omega=8)
BRAKING = BrakingParameters(a_eff=0.5)


def body(initial=None, fresh=None):
    return body_error_budget(radius_m=math.hypot(0.5, 0.3), hold_time_s=0.02,
        initial=StateErrorBounds() if initial is None else initial,
        held_residual=NetAccelerationErrorBounds(), nominal_motion=MotionBounds(0.6, 0.5),
        fresh=fresh)


def budget(kind="pair", *, initial=None, fresh=None, clearances=None):
    clearances = ClearanceBudget(rho_m=0.01) if clearances is None else clearances
    if kind == "pair":
        return pair_error_budget(body(initial, fresh), body(initial, fresh), clearances=clearances)
    return static_error_budget(body(initial, fresh), clearances=clearances, entity_kind=kind)


@pytest.mark.parametrize("kind", ("pair", "wall", "static_rectangle"))
def test_three_coordinate_targets_do_not_refund_rho_as_reserve(kind):
    errors = budget(kind)
    clearances = errors.clearances
    rho = clearances.rho_m * (2 if kind == "pair" else 1)
    numerical = clearances.delta_num_pair_m if kind == "pair" else clearances.delta_num_wall_m
    distance = 0.2
    bases = {
        "nominal_period_inflated": distance - clearances.delta_req_m - rho,
        "nominal_braking_inflated": distance - clearances.delta_req_m - rho - numerical,
        "true_physical_gap": distance - clearances.delta_req_m,
    }
    for name, value in bases.items():
        for target in ("true_physical_period", "true_braking_state", "fresh_inflated_qualification"):
            result = diagnose_gap_target(value, 0.0, budget=errors, target=target,
                basis=name, basis_receipt="exact_shared_map_example", braking=BRAKING)
            expected = distance - clearances.delta_req_m
            if target != "true_physical_period":
                expected -= rho + numerical
            assert result.h_lower_m == pytest.approx(expected, abs=1e-15)
            assert result.rho_sum_m == rho
            assert result.numerical_reserve_m == numerical
            assert result.psi_lower_mps is None if target == "true_physical_period" else result.psi_lower_mps is not None
    assert clearances.wall_clearance_m == clearances.delta_req_m + clearances.delta_num_wall_m + clearances.rho_m


def test_physical_true_braking_and_fresh_qualification_are_different_results():
    clearances = ClearanceBudget(0.02, 0.00048828125, 0.00048828125, 0.021005859375)
    fresh = FreshObservationBounds(StateErrorBounds(e_v_mps=0.04))
    errors = pair_error_budget(body(fresh=fresh), body(), clearances=clearances)
    values = {target: diagnose_gap_target(0.044453125, 0, budget=errors,
        target=target, basis="true_physical_gap", basis_receipt="constant_true_state_interval_example",
        braking=BRAKING) for target in ("true_physical_period", "true_braking_state", "fresh_inflated_qualification")}
    assert values["true_physical_period"].criterion_satisfied
    assert values["true_braking_state"].criterion_satisfied
    assert not values["fresh_inflated_qualification"].criterion_satisfied
    assert values["fresh_inflated_qualification"].psi_lower_mps == pytest.approx(-0.006500643337783843)
    known = diagnose_gap_target(0.001953125, -0.04, budget=errors,
        target="fresh_inflated_qualification", basis="fresh_observed_inflated",
        basis_receipt="already_observed_fresh_values", braking=BRAKING)
    assert known.beta_h_m == known.beta_d_mps == 0.0
    assert not known.criterion_satisfied


def test_physical_gap_can_pass_while_true_inflated_braking_state_fails():
    errors = budget()
    physical = diagnose_gap_target(0.0203, 0, budget=errors, target="true_physical_period",
        basis="true_physical_gap", basis_receipt="true_actual_input_transport", braking=BRAKING)
    braking = diagnose_gap_target(0.0203, 0, budget=errors, target="true_braking_state",
        basis="true_physical_gap", basis_receipt="true_actual_input_transport", braking=BRAKING)
    assert physical.criterion_satisfied and braking.h_lower_m < 0 and not braking.criterion_satisfied


def test_already_true_basis_does_not_debit_initial_or_held_transport_again():
    fresh = FreshObservationBounds(StateErrorBounds(e_p_m=0.002))
    errors = budget(initial=StateErrorBounds(e_p_m=0.003), fresh=fresh)
    true = diagnose_gap_target(0.05, 0, budget=errors, target="true_physical_period",
        basis="true_physical_gap", basis_receipt="complete_actual_input_true_transport")
    assert true.h_lower_m == 0.05 and true.beta_h_m == 0.0
    future = diagnose_gap_target(0.05, 0, budget=errors, target="fresh_inflated_qualification",
        basis="true_physical_gap", basis_receipt="complete_actual_input_true_transport", braking=BRAKING)
    assert future.beta_h_m == 0.004
    assert all(name.endswith(("fresh_measurement", "unpredicted_fresh_age")) for name in future.selected_sources)


def test_known_fresh_coordinate_and_nonzero_map_need_correct_receipts():
    errors = static_error_budget(body(), clearances=ClearanceBudget(), map_gap_error_m=0.001)
    with pytest.raises(ValueError, match="map-frame"):
        diagnose_gap_target(0.1, 0, budget=errors, target="true_physical_period",
                            basis="true_physical_gap", basis_receipt="map_not_exact")
    with pytest.raises(ValueError):
        diagnose_gap_target(0.1, 0, budget=budget(), target="true_physical_period",
                            basis="fresh_observed_inflated", basis_receipt="not_a_period_certificate")


def test_true_prediction_and_fresh_tube_intersect_without_strong_future_margin():
    h = intersect_fresh_interval(Interval(0.0443, 0.0446), 0.040453125, 0.004)
    d = intersect_fresh_interval(Interval(-0.001, 0.001), -0.04, 0.04)
    assert not h.empty and not d.empty
    assert h.lower == 0.0443 and h.upper == pytest.approx(0.044453125)
    assert d.lower == -0.001 and d.upper == 0.0
    result = diagnose_gap_target(h.lower, d.lower, budget=budget(), target="true_braking_state",
        basis="true_physical_gap", basis_receipt="same_target_prediction_fresh_intersection", braking=BRAKING)
    assert result.criterion_satisfied
    assert intersect_fresh_interval(Interval(0.0443, 0.0446), 0.05, 0.001).empty


def independent_point_box(state, mode, drive, parameters):
    """Reconstruct min-law bounds directly from documented scalars."""
    p = drive.parameters
    av = min(p.b_v * p.a_max, -p.b_v * p.a_min) - p.damping_v_bound - p.residual_v_bound
    aw = p.b_omega * p.alpha_max - p.damping_omega_bound - p.residual_omega_bound
    if mode == MotionMode.YIELD_HOLD:
        return ((0.0, 0.0), (0.0, 0.0))
    reverse = mode in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP)
    vlo, vhi = (parameters.v_min, 0.0) if reverse else (0.0, parameters.v_max)
    limit = parameters.omega_max_reverse if reverse else parameters.omega_max
    bounds = []
    for value, authority, low, high, gain, rate, gamma in (
        (state.v, av, vlo, vhi, parameters.k_v, parameters.a_stop, parameters.gamma_v),
        (state.omega, aw, -limit, limit, parameters.k_omega, parameters.alpha_stop, parameters.gamma_omega)):
        if mode in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP):
            forced = min(rate, gamma * math.sqrt(abs(value)) / 2, abs(value) / parameters.dt)
            maximum = min(authority, gamma * math.sqrt(abs(value)), abs(value) / parameters.dt)
            bounds.append((-maximum, -forced) if value >= 0 else (forced, maximum))
        else:
            bounds.append((-min(authority, gain * (value - low), (value - low) / parameters.dt),
                           min(authority, gain * (high - value), (high - value) / parameters.dt)))
    return tuple(bounds)


@pytest.mark.parametrize("mode,v,w", [
    (MotionMode.CRUISE, 0.0, 0.0), (MotionMode.CRUISE, 0.59, 0.59),
    (MotionMode.PASS, 0.3, -0.2), (MotionMode.YIELD_REV_CRUISE, -0.09, -0.49),
    (MotionMode.YIELD_BRAKE, 0.003, 0.0), (MotionMode.YIELD_BRAKE, 0.02, 0.05),
    (MotionMode.YIELD_REV_STOP, -0.003, 0.0), (MotionMode.YIELD_REV_STOP, -0.02, -0.05),
    (MotionMode.YIELD_HOLD, 0.0, 0.0),
])
def test_original_nuhat_boxes_match_independent_min_formula(mode, v, w):
    state, drive = State(0, 0, 0, v, w), DifferentialDrive()
    result = diagnose_mode_input(state, mode, drive, PARAMETERS,
        e_v_mps=0, e_omega_radps=0, total_actual_residual=NetAccelerationErrorBounds())
    expected = independent_point_box(state, mode, drive, PARAMETERS)
    assert result.original_net_bounds is not None
    for actual, pair in zip(result.original_net_bounds, expected, strict=True):
        assert (actual.lower, actual.upper) == pytest.approx(pair, abs=1e-14)


def test_original_legal_control_can_violate_true_velocity_endpoint():
    result = diagnose_mode_input(State(0, 0, 0, 0.59, 0), MotionMode.CRUISE,
        DifferentialDrive(), PARAMETERS, e_v_mps=0.01, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds())
    assert result.initial_domain_valid
    assert result.original_net_bounds[0].lower <= 0.02 <= result.original_net_bounds[0].upper
    assert 0.6 + 0.02 * PARAMETERS.dt == pytest.approx(0.6004)
    assert 0.6 + 0.02 * PARAMETERS.dt > PARAMETERS.v_max
    assert result.final_diagnostic_intervals[0].upper == 0.0


def test_endpoint_shrink_does_not_repair_initial_sign_domain():
    result = diagnose_mode_input(State(0, 0, 0, 0, 0), MotionMode.CRUISE,
        DifferentialDrive(), PARAMETERS, e_v_mps=0.001, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds())
    assert not result.initial_domain_valid
    assert not result.final_diagnostic_intervals[0].empty
    assert result.status == "true_initial_mode_domain_invalid"


def test_whole_mode_initial_interval_with_tiny_residual_has_empty_common_command():
    result = diagnose_mode_input(State(0, 0, 0, 0.3, 0), MotionMode.CRUISE,
        DifferentialDrive(), PARAMETERS, e_v_mps=0.3, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds(1e-6, 0))
    assert result.initial_domain_valid
    assert result.robust_endpoint_intervals[0].lower == pytest.approx(1e-6)
    assert result.robust_endpoint_intervals[0].upper == pytest.approx(-1e-6)
    assert result.status == "robust_input_intersection_empty"


def test_feasible_mode_interval_covers_all_start_control_and_residual_extrema():
    result = diagnose_mode_input(State(0, 0, 0, 0.3, 0.1), MotionMode.CRUISE,
        DifferentialDrive(), PARAMETERS, e_v_mps=0.01, e_omega_radps=0.01,
        total_actual_residual=NetAccelerationErrorBounds(0.02, 0.03))
    assert result.status == "conditional_mode_interval_feasible"
    for channel, residual in enumerate((0.02, 0.03)):
        initial, commands, domain = result.true_initial_nu[channel], result.final_diagnostic_intervals[channel], result.mode_domain[channel]
        for start, command, error, time in itertools.product(
            (initial.lower, initial.upper), (commands.lower, commands.upper),
            (-residual, residual), (0.0, PARAMETERS.dt / 2, PARAMETERS.dt)):
            end = start + time * (command + error)
            assert domain.lower - 1e-14 <= end <= domain.upper + 1e-14


def test_capture_common_input_empty_but_away_from_capture_stop_intersection_exists():
    drive = DifferentialDrive()
    close = diagnose_mode_input(State(0, 0, 0, 0.003, 0), MotionMode.YIELD_BRAKE,
        drive, PARAMETERS, e_v_mps=0.001, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds())
    assert close.universal_stop_intervals[0].empty
    assert close.status == "robust_input_intersection_empty"
    assert 0.002 - 0.15 * PARAMETERS.dt < 0
    away = diagnose_mode_input(State(0, 0, 0, 0.02, 0.05), MotionMode.YIELD_BRAKE,
        drive, PARAMETERS, e_v_mps=0.001, e_omega_radps=0.001,
        total_actual_residual=NetAccelerationErrorBounds())
    assert away.status == "conditional_mode_interval_feasible"
    assert not any(value.empty for value in away.final_diagnostic_intervals)


def test_original_invalid_box_reverse_residual_and_uncertain_HOLD_are_distinct():
    invalid = diagnose_mode_input(State(0, 0, 0, -0.001, 0), MotionMode.CRUISE,
        DifferentialDrive(), PARAMETERS, e_v_mps=0, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds())
    assert invalid.status == "original_box_invalid" and invalid.original_box_error
    reverse = diagnose_mode_input(State(0, 0, 0, -0.05, 0), MotionMode.YIELD_REV_CRUISE,
        DifferentialDrive(), PARAMETERS, e_v_mps=0.001, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds(0.001, 0))
    assert reverse.status == "nonzero_residual_original_mode_unsupported"
    hold = diagnose_mode_input(State(0, 0, 0, 0, 0), MotionMode.YIELD_HOLD,
        DifferentialDrive(), PARAMETERS, e_v_mps=0.001, e_omega_radps=0,
        total_actual_residual=NetAccelerationErrorBounds())
    assert hold.original_net_bounds[0] == Interval(0, 0)
    assert not hold.initial_domain_valid and hold.robust_endpoint_intervals[0].empty
    declared = diagnose_mode_input(State(0, 0, 0, 0.02, 0), MotionMode.YIELD_BRAKE,
        DifferentialDrive(DriveParameters(residual_v_bound=0.001)), PARAMETERS,
        e_v_mps=0, e_omega_radps=0, total_actual_residual=NetAccelerationErrorBounds(0.001, 0))
    assert declared.status == "original_box_invalid"


def test_finite_dwell_drift_cannot_be_relabelled_infinite_HOLD():
    short = finite_unforced_dwell(speed_bound_mps=0.001, yaw_bound_radps=0.0001,
        residual=NetAccelerationErrorBounds(), radius_m=math.hypot(0.5, 0.3),
        dwell_time_s=3, position_margin_m=0.08, heading_margin_rad=math.radians(5),
        available_static_margin_m=0.0005)
    assert short.position_drift_m == 0.003 and not short.bounds_imply_static_motion
    assert not short.generic_static_margin_sufficient
    directional = straight_wall_zero_net_dwell_bound(speed_bound_mps=0.001, yaw_bound_radps=0.0001,
        dwell_time_s=3, half_length_m=0.5, half_width_m=0.3)
    assert directional < 0.0005 < short.body_point_drift_m
    long = finite_unforced_dwell(speed_bound_mps=0.001, yaw_bound_radps=0.0001,
        residual=NetAccelerationErrorBounds(), radius_m=math.hypot(0.5, 0.3),
        dwell_time_s=90, position_margin_m=0.08, heading_margin_rad=math.radians(5),
        available_static_margin_m=0.0005)
    assert long.position_drift_m == 0.09 and not long.position_margin_sufficient


@pytest.mark.parametrize("case", ("translation", "body", "directional_corner"))
def test_finite_dwell_records_refuse_nonfinite_composed_bounds(case):
    # Inputs and individual terms are finite; an infinite diagnostic cannot
    # be serialized into the required finite evidence or used as a receipt.
    with pytest.raises(ValueError):
        if case == "directional_corner":
            straight_wall_zero_net_dwell_bound(speed_bound_mps=0.0,
                yaw_bound_radps=math.pi / 2, dwell_time_s=1.0,
                half_length_m=1.7e308, half_width_m=5e307)
        else:
            finite_unforced_dwell(speed_bound_mps=1.7e308 if case == "translation" else 1.1e308,
                yaw_bound_radps=0.0 if case == "translation" else 1.0,
                residual=NetAccelerationErrorBounds(1.7e308, 0) if case == "translation" else NetAccelerationErrorBounds(),
                radius_m=1.0 if case == "translation" else 8e307,
                dwell_time_s=1.0, position_margin_m=1.0, heading_margin_rad=1.0,
                available_static_margin_m=1.0)
