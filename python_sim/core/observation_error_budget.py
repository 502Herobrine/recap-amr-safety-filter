"""Unit-labelled fixed-axis observation diagnostics, separate from hard rows.

The axis and geometric clearance must be the same in both compared states.
Initial-state, held NET residual, fresh measurement and unpredicted age are
separate transport legs. Existing period/B residual allowances are labelled,
so an endpoint diagnostic does not debit them a second time. These records
neither construct input constraints nor qualify an observed zero for HOLD.
Positive terms whose intermediate powers or products cannot be represented
raise ValueError; zero hold time retains the instantaneous pose diagnostic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

from .clearance_budget import ClearanceBudget, _nonnegative
from .pair_braking_continuation import endpoint_acceleration_requirement
from .smooth_sat_cbf import BrakingParameters, LinearBarrierParameters, alpha_brk


def _positive_zero(value, name):
    result = _nonnegative(value, name)
    return 0.0 if result == 0.0 else result


def _signed(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _derived(value, name):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Derived {name} must be finite and nonnegative")
    return 0.0 if value == 0.0 else value


def _sum(values, name):
    try:
        result = math.fsum(values)
    except OverflowError as error:
        raise ValueError(f"Derived {name} must be finite") from error
    return _derived(result, name)


def _product(name, *factors, divisor=1.0):
    """Retain the original product order, refusing loss of a positive term."""
    if any(factor == 0 for factor in factors):
        return 0.0
    result = factors[0]
    for factor in factors[1:]:
        result *= factor
        if not math.isfinite(result) or result == 0:
            raise ValueError(f"Positive {name} product is not representable")
    result /= divisor
    if not math.isfinite(result) or result == 0:
        raise ValueError(f"Positive {name} quotient is not representable")
    return result


def _validate_nonnegative_fields(instance):
    for name, value in vars(instance).items():
        object.__setattr__(instance, name, _positive_zero(value, name))


def heading_chord(e_theta_rad):
    """Maximum displacement of a unit-radius point under wrapped yaw error."""
    angle = _positive_zero(e_theta_rad, "e_theta_rad")
    half = min(angle, math.pi) / 2
    if angle > 0 and half == 0:
        raise ValueError("Positive heading half-angle is not representable")
    return 2 * math.sin(half)


def _initial_chord_integral(heading_rad, yaw_rate_radps, duration_s):
    """Integral of the monotone heading chord, including saturation at pi."""
    if duration_s == 0:
        return 0.0
    if heading_rad >= math.pi:
        return 2 * duration_s
    if yaw_rate_radps == 0:
        return _product("initial chord integral", duration_s, heading_chord(heading_rad))
    ramp = min(duration_s, (math.pi - heading_rad) / yaw_rate_radps)
    half_increment = _product("initial chord half-increment", yaw_rate_radps, ramp, divisor=4)
    sinc = 1.0 if half_increment == 0 else math.sin(half_increment) / half_increment
    return (
        _product("initial chord ramp integral", 2, ramp,
                 math.sin(heading_rad / 2 + half_increment), sinc)
        + 2 * (duration_s - ramp)
    )


@dataclass(frozen=True)
class StateErrorBounds:
    e_p_m: float = 0.0
    e_theta_rad: float = 0.0
    e_v_mps: float = 0.0
    e_omega_radps: float = 0.0

    def __post_init__(self):
        _validate_nonnegative_fields(self)


@dataclass(frozen=True)
class NetAccelerationErrorBounds:
    e_a_mps2: float = 0.0
    e_alpha_radps2: float = 0.0

    def __post_init__(self):
        _validate_nonnegative_fields(self)


@dataclass(frozen=True)
class RawActuationErrorSources:
    """Channel gain errors multiply raw acceleration bounds in named units.

    The gain errors are absolute, dimensionless channel errors of b_v/b_omega.
    Existing row-coefficient RobustnessBounds are a different contract.
    Damping, tracking and model residual fields describe disjoint sources.
    """

    raw_a_abs_bound_mps2: float = 0.0
    raw_alpha_abs_bound_radps2: float = 0.0
    absolute_gain_v_error: float = 0.0
    absolute_gain_omega_error: float = 0.0
    damping_v_error_mps2: float = 0.0
    damping_omega_error_radps2: float = 0.0
    tracking_v_error_mps2: float = 0.0
    tracking_omega_error_radps2: float = 0.0
    model_residual_v_mps2: float = 0.0
    model_residual_omega_radps2: float = 0.0

    def __post_init__(self):
        _validate_nonnegative_fields(self)

    def net_acceleration_error(self):
        return NetAccelerationErrorBounds(
            _sum(
                (_product("linear gain error", self.absolute_gain_v_error, self.raw_a_abs_bound_mps2),
                           self.damping_v_error_mps2, self.tracking_v_error_mps2,
                           self.model_residual_v_mps2),
                "linear acceleration error",
            ),
            _sum(
                (_product("angular gain error", self.absolute_gain_omega_error, self.raw_alpha_abs_bound_radps2),
                           self.damping_omega_error_radps2, self.tracking_omega_error_radps2,
                           self.model_residual_omega_radps2),
                "angular acceleration error",
            ),
        )


@dataclass(frozen=True)
class MotionBounds:
    speed_abs_mps: float = 0.0
    yaw_rate_abs_radps: float = 0.0
    acceleration_abs_mps2: float = 0.0
    yaw_acceleration_abs_radps2: float = 0.0

    def __post_init__(self):
        _validate_nonnegative_fields(self)


@dataclass(frozen=True)
class FreshObservationBounds:
    errors: StateErrorBounds = field(default_factory=StateErrorBounds)
    source_epoch_ns: int = 0
    target_epoch_ns: int = 0
    age_transport: str = "unpredicted"
    age_motion: MotionBounds | None = None
    source_id: str = "fresh_source"

    def __post_init__(self):
        if type(self.errors) is not StateErrorBounds:
            raise ValueError("fresh errors must be StateErrorBounds")
        for name in ("source_epoch_ns", "target_epoch_ns"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.target_epoch_ns < self.source_epoch_ns:
            raise ValueError("Fresh target precedes the source epoch")
        if self.age_transport not in ("unpredicted", "predicted_to_target"):
            raise ValueError("Unknown fresh age transport")
        age = self.uncompensated_age_s
        if self.age_motion is not None and type(self.age_motion) is not MotionBounds:
            raise ValueError("age_motion must be MotionBounds")
        if age and self.age_motion is None:
            raise ValueError("Unpredicted age requires physical motion bounds over the age interval")
        if self.age_transport == "predicted_to_target" and self.age_motion is not None:
            raise ValueError("Predicted nominal age motion must not be debited again")
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("A fresh source_id is required")

    @property
    def source_age_s(self):
        try:
            result = (self.target_epoch_ns - self.source_epoch_ns) / 1_000_000_000
        except OverflowError as error:
            raise ValueError("Derived source age must be finite") from error
        return _derived(result, "source age")

    @property
    def uncompensated_age_s(self):
        return self.source_age_s if self.age_transport == "unpredicted" else 0.0

    @property
    def error_frame(self):
        return "source_state" if self.age_transport == "unpredicted" else "predicted_target_state"


@dataclass(frozen=True)
class GapErrorTerm:
    source: str
    beta_h_m: float
    beta_d_mps: float
    coverage_owner: str

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("An error term must identify its source")
        if self.coverage_owner not in ("external_observation", "existing_period_B"):
            raise ValueError("Unknown error coverage owner")
        object.__setattr__(self, "beta_h_m", _positive_zero(self.beta_h_m, "beta_h_m"))
        object.__setattr__(self, "beta_d_mps", _positive_zero(self.beta_d_mps, "beta_d_mps"))


@dataclass(frozen=True)
class BodyErrorBudget:
    radius_m: float
    hold_time_s: float
    initial: StateErrorBounds
    held_residual: NetAccelerationErrorBounds
    period_B_residual: NetAccelerationErrorBounds
    nominal_motion: MotionBounds
    fresh: FreshObservationBounds
    physical_speed_upper_mps: float
    physical_yaw_rate_upper_radps: float
    terms: tuple[GapErrorTerm, ...]


@dataclass(frozen=True)
class FixedAxisErrorBudget:
    terms: tuple[GapErrorTerm, ...]
    clearances: ClearanceBudget
    entity_kind: str
    uncovered_contracts: tuple[str, ...] = (
        "true initial mode velocity domain and physical input authority",
        "moving or uncertain axis and original HOCBF coefficient errors",
        "actual command activation, asynchronously held inputs and dropped-command response",
        "different neighbor observations and responsibility consistency",
        "initial/source/target/actual-application epoch binding and prediction-error calibration",
        "a change of inflated clearance or error contract at the next epoch",
        "finite terminal capture/dwell and nonzero sensor errors at HOLD",
    )

    def __post_init__(self):
        if type(self.terms) is not tuple or any(type(term) is not GapErrorTerm for term in self.terms):
            raise ValueError("An immutable tuple of typed error terms is required")
        if type(self.clearances) is not ClearanceBudget:
            raise ValueError("Independent ClearanceBudget metadata is required")
        if self.entity_kind not in ("pair", "wall", "static_rectangle"):
            raise ValueError("Unsupported fixed-axis entity kind")

    def totals(self, *, residual_coverage):
        if residual_coverage not in ("nominal_without_residual", "existing_period_B"):
            raise ValueError("Residual coverage must be explicitly declared")
        terms = self.terms if residual_coverage == "nominal_without_residual" else tuple(
            term for term in self.terms if term.coverage_owner != "existing_period_B"
        )
        return (
            _sum((term.beta_h_m for term in terms), "gap error"),
            _sum((term.beta_d_mps for term in terms), "gap-rate error"),
        )


@dataclass(frozen=True)
class GapLowerDiagnostic:
    h_hat_m: float
    hdot_hat_mps: float
    h_lower_m: float
    hdot_lower_mps: float
    psi_hat_mps: float
    psi_lower_mps: float
    beta_h_m: float
    beta_d_mps: float
    residual_coverage: str


@dataclass(frozen=True)
class EndpointLowerDiagnostic:
    original_ch_m: float
    original_cd_mps: float
    diagnostic_ch_m: float
    diagnostic_cd_mps: float
    nominal_gap_acceleration_mps2: float
    original_required_gap_acceleration_mps2: float
    diagnostic_required_gap_acceleration_mps2: float
    gap: GapLowerDiagnostic


def body_error_budget(*, radius_m, hold_time_s, initial, held_residual, nominal_motion,
                      fresh=None, period_B_residual=None, source_id="body"):
    """Bound each point of a body throughout a held NET interval.

    Motion bounds apply over the complete nominal hold. Held residuals bound
    deviations from that net command, including any declared raw/gain/damping
    discrepancy. Fresh age bounds independently cover the source-to-target
    age interval; known predicted nominal motion should not be added again.
    """
    radius = _positive_zero(radius_m, "radius_m")
    duration = _positive_zero(hold_time_s, "hold_time_s")
    if type(initial) is not StateErrorBounds or type(held_residual) is not NetAccelerationErrorBounds:
        raise ValueError("Initial-state and held-residual typed bounds are required")
    if type(nominal_motion) is not MotionBounds:
        raise ValueError("Nominal MotionBounds are required")
    fresh = FreshObservationBounds() if fresh is None else fresh
    if type(fresh) is not FreshObservationBounds:
        raise ValueError("FreshObservationBounds are required")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("A body source_id is required")
    covered = NetAccelerationErrorBounds() if period_B_residual is None else period_B_residual
    if type(covered) is not NetAccelerationErrorBounds:
        raise ValueError("An explicit original period/B residual receipt must be typed")
    v, w = nominal_motion.speed_abs_mps, nominal_motion.yaw_rate_abs_radps
    ep, et, ev, ew = initial.e_p_m, initial.e_theta_rad, initial.e_v_mps, initial.e_omega_radps
    da, dalpha = held_residual.e_a_mps2, held_residual.e_alpha_radps2
    duration2 = _derived(duration * duration, "squared hold time")
    duration3 = _derived(duration2 * duration, "cubed hold time")
    if duration > 0:
        if duration2 == 0 and (da > 0 or (dalpha > 0 and (radius > 0 or v > 0 or ev > 0))):
            raise ValueError("Positive residual squared hold time is not representable")
        if duration3 == 0 and dalpha > 0 and (v > 0 or ev > 0):
            raise ValueError("Positive residual cubed hold time is not representable")
    angle = min(math.pi, et + _product("initial yaw displacement", ew, duration))
    initial_h = ep + _product("initial speed displacement", ev, duration)
    initial_h += _product("initial translation chord", v, _initial_chord_integral(et, ew, duration))
    initial_h += _product("initial body chord", radius, heading_chord(angle))
    radius_yaw_error = _product("initial corner yaw-rate error", radius, ew)
    initial_d = ev + radius_yaw_error
    initial_d += _product("initial velocity direction", v + _product("nominal corner speed", radius, w), heading_chord(angle))
    # Only residual channels explicitly covered by the original E/Q contract
    # receive credit. New gain/tracking/damping sources default to uncovered.
    credited_a, credited_alpha = min(da, covered.e_a_mps2), min(dalpha, covered.e_alpha_radps2)
    missing_a, missing_alpha = da - credited_a, dalpha - credited_alpha
    if duration == 0:
        residual_h = residual_d = missing_h = missing_d = 0.0
        interaction_h = interaction_d = 0.0
        physical_v = _derived(v + ev, "physical speed bound")
        physical_w = _derived(w + ew, "physical yaw-rate bound")
    else:
        covered_coefficient = credited_a + _product("covered corner angular residual", radius, credited_alpha)
        missing_coefficient = missing_a + _product("uncovered corner angular residual", radius, missing_alpha)
        corner_speed = v + _product("nominal angular corner speed", radius, w)
        residual_h = _product("covered residual position", covered_coefficient, duration2, divisor=2)
        residual_h += _product("covered residual translation", v, credited_alpha, duration3, divisor=6)
        residual_d = _product("covered residual velocity", covered_coefficient, duration)
        residual_d += _product("covered residual direction", corner_speed, credited_alpha, duration2, divisor=2)
        missing_h = _product("uncovered residual position", missing_coefficient, duration2, divisor=2)
        missing_h += _product("uncovered residual translation", v, missing_alpha, duration3, divisor=6)
        missing_d = _product("uncovered residual velocity", missing_coefficient, duration)
        missing_d += _product("uncovered residual direction", corner_speed, missing_alpha, duration2, divisor=2)
        interaction_h = _product("initial residual position interaction", ev, dalpha, duration3, divisor=6)
        interaction_d = _product("initial residual velocity interaction", ev + radius_yaw_error,
                                  dalpha, duration2, divisor=2)
        physical_v = _derived(v + ev + _product("residual speed growth", da, duration), "physical speed bound")
        physical_w = _derived(w + ew + _product("residual yaw-rate growth", dalpha, duration), "physical yaw-rate bound")
    age = fresh.uncompensated_age_s
    age_h = age_d = 0.0
    measurement_v, measurement_w = physical_v, physical_w
    if age:
        motion = fresh.age_motion
        assert motion is not None
        measurement_v = max(measurement_v, motion.speed_abs_mps)
        measurement_w = max(measurement_w, motion.yaw_rate_abs_radps)
        age_angle = _product("fresh age yaw displacement", motion.yaw_rate_abs_radps, age)
        age_h = _product("fresh age translation", motion.speed_abs_mps, age)
        age_h += _product("fresh age body chord", radius, heading_chord(age_angle))
        age_d = _product("fresh age velocity growth", motion.acceleration_abs_mps2
                         + _product("fresh age corner acceleration", radius, motion.yaw_acceleration_abs_radps2), age)
        age_d += _product("fresh age velocity direction", motion.speed_abs_mps
                          + _product("fresh age corner speed", radius, motion.yaw_rate_abs_radps), heading_chord(age_angle))
    errors = fresh.errors
    fresh_h = errors.e_p_m + _product("fresh body chord", radius, heading_chord(errors.e_theta_rad))
    fresh_d = errors.e_v_mps + _product("fresh corner yaw-rate error", radius, errors.e_omega_radps)
    fresh_d += _product("fresh velocity direction", measurement_v
                        + _product("fresh physical corner speed", radius, measurement_w), heading_chord(errors.e_theta_rad))
    values = (
        ("initial_state", initial_h, initial_d, "external_observation"),
        ("held_residual_base", residual_h, residual_d, "existing_period_B"),
        ("held_uncovered_residual", missing_h, missing_d, "external_observation"),
        ("initial_residual_interaction", interaction_h, interaction_d, "external_observation"),
        ("fresh_measurement", fresh_h, fresh_d, "external_observation"),
        ("unpredicted_fresh_age", age_h, age_d, "external_observation"),
    )
    terms = tuple(GapErrorTerm(source_id + ":" + label, _derived(h, label + " h"),
                               _derived(d, label + " d"), owner) for label, h, d, owner in values)
    return BodyErrorBudget(radius, duration, initial, held_residual, covered, nominal_motion, fresh,
                           physical_v, physical_w, terms)


def pair_error_budget(first, second, *, clearances):
    if type(first) is not BodyErrorBudget or type(second) is not BodyErrorBudget:
        raise ValueError("Two typed body budgets are required")
    if first.hold_time_s != second.hold_time_s:
        raise ValueError("The fixed-axis pair must share the same target hold time")
    if first.fresh.target_epoch_ns != second.fresh.target_epoch_ns:
        raise ValueError("Fresh pair diagnostics must have the same target epoch")
    return FixedAxisErrorBudget(first.terms + second.terms, clearances, "pair")


def static_error_budget(body, *, clearances, entity_kind="wall", map_gap_error_m=0.0,
                        map_gap_rate_error_mps=0.0):
    if type(body) is not BodyErrorBudget:
        raise ValueError("A typed body budget is required")
    if entity_kind not in ("wall", "static_rectangle"):
        raise ValueError("A static budget requires wall or static_rectangle")
    map_term = GapErrorTerm("map_projection", map_gap_error_m, map_gap_rate_error_mps,
                           "external_observation")
    return FixedAxisErrorBudget(body.terms + (map_term,), clearances, entity_kind)


def diagnose_fixed_axis_gap(h_hat_m, hdot_hat_mps, *, budget, braking,
                            residual_coverage="nominal_without_residual"):
    """Monotone C1 braking lower diagnostic in the original gap coordinates."""
    h, d = _signed(h_hat_m, "h_hat_m"), _signed(hdot_hat_mps, "hdot_hat_mps")
    if type(budget) is not FixedAxisErrorBudget:
        raise ValueError("A fixed-axis typed error budget is required")
    if type(braking) not in (BrakingParameters, LinearBarrierParameters):
        raise ValueError("An existing monotone braking map is required")
    eh, ed = budget.totals(residual_coverage=residual_coverage)
    # Preserve even signed zeros on the exact-observation path.
    lower_h, lower_d = (h if eh == 0 else h - eh), (d if ed == 0 else d - ed)
    psi_hat, psi_lower = d + alpha_brk(h, braking), lower_d + alpha_brk(lower_h, braking)
    if not all(math.isfinite(value) for value in (lower_h, lower_d, psi_hat, psi_lower)):
        raise ValueError("Diagnostic gap and braking values must be finite")
    return GapLowerDiagnostic(h, d, lower_h, lower_d, psi_hat, psi_lower, eh, ed,
                              residual_coverage)


def diagnose_endpoint_coefficients(ch_m, cd_mps, hold_time_s, nominal_gap_acceleration_mps2,
                                  *, budget, braking,
                                  residual_coverage="existing_period_B"):
    """Read-only Ch/Cd/threshold diagnostic; construct no strengthened row.

    ``existing_period_B`` is valid only when the supplied original coefficients
    already contain the ledger's held-residual base. Initial/residual
    interactions and source observation/age terms remain additional debits.
    """
    ch, cd = _signed(ch_m, "ch_m"), _signed(cd_mps, "cd_mps")
    if type(budget) is not FixedAxisErrorBudget:
        raise ValueError("A fixed-axis typed error budget is required")
    duration = _positive_zero(hold_time_s, "hold_time_s")
    if duration == 0:
        raise ValueError("Endpoint hold_time_s must be positive")
    duration2 = duration * duration
    if not math.isfinite(duration2) or duration2 == 0:
        raise ValueError("Endpoint squared hold_time_s must be representable and positive")
    acceleration = _signed(nominal_gap_acceleration_mps2, "nominal_gap_acceleration_mps2")
    position_scale = 0.5 * duration2
    if acceleration != 0 and position_scale == 0:
        raise ValueError("Positive endpoint position scale is not representable")
    position_term = position_scale * acceleration
    velocity_term = duration * acceleration
    if acceleration != 0 and (position_term == 0 or velocity_term == 0):
        raise ValueError("Nonzero endpoint acceleration transport is not representable")
    eh, ed = budget.totals(residual_coverage=residual_coverage)
    robust_ch, robust_cd = (ch if eh == 0 else ch - eh), (cd if ed == 0 else cd - ed)
    original_threshold = endpoint_acceleration_requirement(ch, cd, duration, braking)
    diagnostic_threshold = endpoint_acceleration_requirement(robust_ch, robust_cd, duration, braking)
    original_h = ch + position_term
    original_d = cd + velocity_term
    lower_h, lower_d = robust_ch + position_term, robust_cd + velocity_term
    psi_hat = original_d + alpha_brk(original_h, braking)
    psi_lower = lower_d + alpha_brk(lower_h, braking)
    if not all(math.isfinite(value) for value in (original_h, original_d, lower_h, lower_d,
                                                 psi_hat, psi_lower)):
        raise ValueError("Endpoint diagnostic values must be finite")
    gap = GapLowerDiagnostic(original_h, original_d, lower_h, lower_d, psi_hat, psi_lower,
                              eh, ed, residual_coverage)
    return EndpointLowerDiagnostic(ch, cd, robust_ch, robust_cd, acceleration,
                                   original_threshold, diagnostic_threshold, gap)
