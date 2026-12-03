"""Read-only target coordinates, true velocity intervals and finite dwell bounds."""

from __future__ import annotations

import math
from dataclasses import dataclass

from python_sim.dynamics.diff_drive_2nd_order import (
    DifferentialDrive,
    DriveParameters,
    State,
)

from .clearance_budget import _nonnegative
from .observation_error_budget import (
    FixedAxisErrorBudget,
    NetAccelerationErrorBounds,
    _product,
    _signed,
    _sum,
    heading_chord,
)
from .smooth_sat_cbf import BrakingParameters, alpha_brk
from .sqrt_stopping_automaton import (
    MotionMode,
    StoppingParameters,
    net_input_box,
    stopping_magnitudes,
)

TRUE_SOURCES = frozenset(("initial_state", "held_residual_base",
                         "held_uncovered_residual", "initial_residual_interaction"))
FRESH_SOURCES = frozenset(("fresh_measurement", "unpredicted_fresh_age"))


@dataclass(frozen=True)
class TargetGapDiagnostic:
    target: str
    basis: str
    gap_coordinate: str
    h_lower_m: float
    hdot_lower_mps: float
    psi_lower_mps: float | None
    beta_h_m: float
    beta_d_mps: float
    coordinate_shift_m: float
    rho_sum_m: float
    numerical_reserve_m: float
    selected_sources: tuple[str, ...]
    criterion_satisfied: bool
    basis_receipt: str


def diagnose_gap_target(h_basis_m, d_basis_mps, *, budget, target, basis,
                        residual_coverage="existing_period_B", basis_receipt,
                        braking=None):
    """Report a chosen target; never install the strongest target in a QP.

    Targets use the same exact axis/map. Nonzero map errors need a separate
    declared-to-physical map conversion and are refused here. A true physical
    basis must already contain true initial/held-input transport; its named
    receipt is descriptive, not a new physical/history qualification.
    """
    if type(budget) is not FixedAxisErrorBudget:
        raise ValueError("A typed error budget is required")
    if target not in ("true_physical_period", "true_braking_state", "fresh_inflated_qualification"):
        raise ValueError("Unknown target")
    if basis not in ("nominal_period_inflated", "nominal_braking_inflated",
                     "true_physical_gap", "fresh_observed_inflated"):
        raise ValueError("Unknown basis coordinate")
    if basis == "fresh_observed_inflated" and target != "fresh_inflated_qualification":
        raise ValueError("A known observed qualification is separate from a true period certificate")
    if residual_coverage not in ("nominal_without_residual", "existing_period_B"):
        raise ValueError("Residual coverage must be explicit")
    if not isinstance(basis_receipt, str) or not basis_receipt:
        raise ValueError("A named basis/transport receipt is required")
    h, d = _signed(h_basis_m, "h_basis_m"), _signed(d_basis_mps, "d_basis_mps")
    terms = []
    for term in budget.terms:
        phase = term.source.rsplit(":", 1)[-1]
        if phase == "map_projection":
            if term.beta_h_m != 0 or term.beta_d_mps != 0:
                raise ValueError("Nonzero map error requires explicit map-frame transport")
            continue
        if phase not in TRUE_SOURCES | FRESH_SOURCES:
            raise ValueError("Unknown ledger source phase")
        if basis == "fresh_observed_inflated":
            continue
        if basis == "true_physical_gap" and phase in TRUE_SOURCES:
            continue
        if target != "fresh_inflated_qualification" and phase in FRESH_SOURCES:
            continue
        if basis != "true_physical_gap" and residual_coverage == "existing_period_B" and term.coverage_owner == "existing_period_B":
            continue
        terms.append(term)
    beta_h = _sum((term.beta_h_m for term in terms), "selected gap error")
    beta_d = _sum((term.beta_d_mps for term in terms), "selected gap-rate error")
    clearance = budget.clearances
    rho = clearance.rho_m * (2 if budget.entity_kind == "pair" else 1)
    numerical = clearance.delta_num_pair_m if budget.entity_kind == "pair" else clearance.delta_num_wall_m
    if basis == "nominal_period_inflated":
        shift = rho if target == "true_physical_period" else -numerical
    elif basis == "nominal_braking_inflated":
        shift = rho + numerical if target == "true_physical_period" else 0.0
    elif basis == "true_physical_gap":
        shift = 0.0 if target == "true_physical_period" else -rho - numerical
    else:
        shift = 0.0
    lower_h = h + shift - beta_h
    lower_d = d - beta_d
    if not math.isfinite(lower_h) or not math.isfinite(lower_d):
        raise ValueError("Target lower values must be finite")
    if target == "true_physical_period":
        psi = None
        passed = lower_h >= 0
        coordinate = "true gap minus delta_req"
    else:
        braking = BrakingParameters() if braking is None else braking
        if type(braking) is not BrakingParameters:
            raise ValueError("Use the current C1 braking map")
        psi = lower_d + alpha_brk(lower_h, braking)
        if not math.isfinite(psi):
            raise ValueError("Target Psi must be finite")
        passed = lower_h >= 0 and psi >= 0
        coordinate = "gap minus delta_req, delta_num and rho_sum"
    return TargetGapDiagnostic(target, basis, coordinate, lower_h, lower_d, psi,
        beta_h, beta_d, shift, rho, numerical, tuple(term.source for term in terms),
        passed, basis_receipt)


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    def __post_init__(self):
        object.__setattr__(self, "lower", _signed(self.lower, "interval.lower"))
        object.__setattr__(self, "upper", _signed(self.upper, "interval.upper"))

    @property
    def empty(self):
        return self.lower > self.upper

    def intersect(self, other):
        if type(other) is not Interval:
            raise ValueError("An Interval is required")
        return Interval(max(self.lower, other.lower), min(self.upper, other.upper))


def intersect_fresh_interval(predicted_true, fresh_estimate, fresh_error):
    """Intersect a propagated true interval and fresh tube at the same target."""
    if type(predicted_true) is not Interval or predicted_true.empty:
        raise ValueError("A nonempty propagated true interval is required")
    estimate = _signed(fresh_estimate, "fresh_estimate")
    error = _nonnegative(fresh_error, "fresh_error")
    return predicted_true.intersect(_centered_interval(estimate, error))


def _centered_interval(value, error):
    lower, upper = value - error, value + error
    if error > 0 and (lower == value or upper == value):
        raise ValueError("Nonzero state-error interval is not representable at this scale")
    return Interval(lower, upper)


def _mode_domain(mode, parameters):
    if mode == MotionMode.YIELD_HOLD:
        return (Interval(0, 0), Interval(0, 0))
    reverse = mode in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP)
    linear = Interval(parameters.v_min, 0) if reverse else Interval(0, parameters.v_max)
    limit = parameters.omega_max_reverse if reverse else parameters.omega_max
    return linear, Interval(-limit, limit)


def _all_state_stop_interval(interval, limit, stop_rate, gamma, dt):
    lo, hi = interval.lower, interval.upper
    if lo >= 0:
        _, minimum_maximal = stopping_magnitudes(lo, limit, stop_rate, gamma, dt)
        maximum_forced, _ = stopping_magnitudes(hi, limit, stop_rate, gamma, dt)
        return Interval(-minimum_maximal, -maximum_forced)
    if hi <= 0:
        maximum_forced, _ = stopping_magnitudes(-lo, limit, stop_rate, gamma, dt)
        _, minimum_maximal = stopping_magnitudes(-hi, limit, stop_rate, gamma, dt)
        return Interval(maximum_forced, minimum_maximal)
    forced_negative, _ = stopping_magnitudes(-lo, limit, stop_rate, gamma, dt)
    forced_positive, _ = stopping_magnitudes(hi, limit, stop_rate, gamma, dt)
    return Interval(forced_negative, -forced_positive)


@dataclass(frozen=True)
class ModeInputDiagnostic:
    mode: str
    observed_nu: tuple[float, float]
    true_initial_nu: tuple[Interval, Interval]
    mode_domain: tuple[Interval, Interval]
    initial_domain_valid: bool
    original_net_bounds: tuple[Interval, Interval] | None
    original_raw_bounds: tuple[Interval, Interval] | None
    original_box_error: str | None
    robust_endpoint_intervals: tuple[Interval, Interval]
    universal_stop_intervals: tuple[Interval, Interval] | None
    final_diagnostic_intervals: tuple[Interval, Interval] | None
    original_residual_mode_contract_valid: bool
    status: str


def diagnose_mode_input(state, mode, drive, parameters, *, e_v_mps, e_omega_radps,
                        total_actual_residual):
    """Report true initial domain and universal endpoint bounds, without QP."""
    if (type(state) is not State or type(drive) is not DifferentialDrive
            or type(drive.parameters) is not DriveParameters or drive._custom_damping is not None):
        raise ValueError("This read-only mode diagnostic uses the built-in nominal drive")
    if type(parameters) is not StoppingParameters or type(total_actual_residual) is not NetAccelerationErrorBounds:
        raise ValueError("Typed stopping parameters and total residual are required")
    mode = MotionMode(mode)
    errors = (_nonnegative(e_v_mps, "e_v_mps"), _nonnegative(e_omega_radps, "e_omega_radps"))
    observed = (float(state.v), float(state.omega))
    initial = tuple(_centered_interval(value, error) for value, error in zip(observed, errors, strict=True))
    domains = _mode_domain(mode, parameters)
    initial_valid = all(value.lower >= domain.lower and value.upper <= domain.upper
                        for value, domain in zip(initial, domains, strict=True))
    residuals = (total_actual_residual.e_a_mps2, total_actual_residual.e_alpha_radps2)
    endpoints = tuple(Interval((domain.lower - value.lower) / parameters.dt + residual,
                              (domain.upper - value.upper) / parameters.dt - residual)
                      for value, domain, residual in zip(initial, domains, residuals, strict=True))
    original = raw = None
    error = None
    try:
        box = net_input_box(state, mode, drive, parameters)
        raw_box = drive.actuator_box_for_net(state, box)
        original = tuple(Interval(float(lo), float(hi)) for lo, hi in zip(box.lower, box.upper, strict=True))
        raw = tuple(Interval(float(lo), float(hi)) for lo, hi in zip(raw_box.lower, raw_box.upper, strict=True))
    except ValueError as exception:
        error = str(exception)
    universal = None
    if mode in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP) and initial_valid and original is not None:
        rates = (parameters.a_stop, parameters.alpha_stop)
        gammas = (parameters.gamma_v, parameters.gamma_omega)
        intervals = tuple(_all_state_stop_interval(value, float(limit), rate, gamma, parameters.dt)
                          for value, limit, rate, gamma in zip(initial, drive.parameters.net_limits,
                                                              rates, gammas, strict=True))
        universal = tuple(Interval(value.lower + residual, value.upper - residual)
                          for value, residual in zip(intervals, residuals, strict=True))
    final = None if original is None else tuple(value.intersect(endpoint)
        for value, endpoint in zip(original, endpoints, strict=True))
    if final is not None and universal is not None:
        final = tuple(value.intersect(stop) for value, stop in zip(final, universal, strict=True))
    terminal = mode not in (MotionMode.CRUISE, MotionMode.PASS)
    terminal_valid = not terminal or (
        all(value == 0 for value in residuals)
        and all(value == 0 for value in drive.parameters.residual_bounds)
    )
    if original is None:
        status = "original_box_invalid"
    elif not initial_valid:
        status = "true_initial_mode_domain_invalid"
    elif not terminal_valid:
        status = "nonzero_residual_original_mode_unsupported"
    elif final is not None and any(value.empty for value in final):
        status = "robust_input_intersection_empty"
    else:
        status = "conditional_mode_interval_feasible"
    return ModeInputDiagnostic(mode.value, observed, initial, domains, initial_valid,
        original, raw, error, endpoints, universal, final, terminal_valid, status)


@dataclass(frozen=True)
class FiniteDwellDiagnostic:
    dwell_time_s: float
    position_drift_m: float
    heading_drift_rad: float
    body_point_drift_m: float
    position_margin_sufficient: bool
    heading_margin_sufficient: bool
    generic_static_margin_sufficient: bool
    bounds_imply_static_motion: bool


def finite_unforced_dwell(*, speed_bound_mps, yaw_bound_radps, residual, radius_m,
                          dwell_time_s, position_margin_m, heading_margin_rad,
                          available_static_margin_m):
    """Finite zero-NET dwell envelope from true initial speed bounds."""
    if type(residual) is not NetAccelerationErrorBounds:
        raise ValueError("Typed residual bounds are required")
    v, w, radius, duration, position, heading, static = (
        _nonnegative(value, name) for value, name in (
            (speed_bound_mps, "speed_bound_mps"), (yaw_bound_radps, "yaw_bound_radps"),
            (radius_m, "radius_m"), (dwell_time_s, "dwell_time_s"),
            (position_margin_m, "position_margin_m"), (heading_margin_rad, "heading_margin_rad"),
            (available_static_margin_m, "available_static_margin_m")))
    displacement = _sum((
        _product("dwell speed motion", v, duration),
        _product("dwell residual translation", residual.e_a_mps2,
                 duration, duration, divisor=2)), "dwell position drift")
    angle = _sum((
        _product("dwell yaw motion", w, duration),
        _product("dwell residual rotation", residual.e_alpha_radps2,
                 duration, duration, divisor=2)), "dwell heading drift")
    body = _sum((displacement,
        _product("dwell body chord", radius, heading_chord(angle))), "dwell body drift")
    static_motion = v == w == residual.e_a_mps2 == residual.e_alpha_radps2 == 0
    return FiniteDwellDiagnostic(duration, displacement, angle, body,
        displacement <= position, angle <= heading, body <= static, static_motion)


def straight_wall_zero_net_dwell_bound(*, speed_bound_mps, yaw_bound_radps,
                                       dwell_time_s, half_length_m, half_width_m):
    """Local y-wall example: true theta(0)=0 and constant v/omega, no residual."""
    v, w, duration, length, width = (
        _nonnegative(value, name) for value, name in (
            (speed_bound_mps, "speed_bound_mps"), (yaw_bound_radps, "yaw_bound_radps"),
            (dwell_time_s, "dwell_time_s"), (half_length_m, "half_length_m"),
            (half_width_m, "half_width_m")))
    angle = _product("straight dwell yaw angle", w, duration)
    if angle > math.pi / 2:
        raise ValueError("This local wall bound requires yaw motion <= pi/2")
    center = _product("straight dwell lateral center", v, w, duration, duration, divisor=2)
    corner = _product("straight dwell corner turn", length, math.sin(angle))
    chord = heading_chord(angle)
    corner = _sum((corner,
        _product("straight dwell width rotation", width, chord, chord, divisor=2)),
        "straight dwell corner drift")
    return _sum((center, corner), "straight dwell wall drift")
