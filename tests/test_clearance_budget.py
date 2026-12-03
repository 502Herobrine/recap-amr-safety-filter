"""Independent geometry checks for inflation retained in sampling budgets."""

import math
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from python_sim.core.clearance_budget import (
    ClearanceBudget,
    apply_clearance_budget,
    body_initial_error_hold_bound,
    body_pose_error_bound,
    parallel_required_width,
    resolve_clearance_budget,
)
from python_sim.core.smooth_sat_cbf import (
    GeometryParameters,
    Rectangle,
    Wall,
    WallSamplingParameters,
    pair_geometry,
    wall_interval_bounds,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def test_explicit_inflation_survives_wall_and_pair_sampling_allowances():
    shape = Rectangle()
    state = State(0, 0, 0.1, 0.2, 0.1)
    drive = DifferentialDrive()
    wall = Wall([0, 1], 1.0)
    samples, pair_samples, audit_lines = [], [], []
    for rho in (0.0, 0.01, 0.03):
        common = apply_clearance_budget({"clearance_budget": {"rho_m": rho}})
        budget = resolve_clearance_budget(common)
        geometry = GeometryParameters(**common["geometry"])
        sampling = WallSamplingParameters(reserve=budget.wall_sampling_reserve_m)
        lower = wall_interval_bounds(state, drive, wall, shape, geometry, sampling)[3]
        samples.append(np.min(lower) + sampling.reserve)
        gap = pair_geometry([-1, 0, 0], [1, 0, math.pi], shape, shape, geometry).value
        pair_samples.append(gap + budget.pair_sampling_reserve_m)
        audit_lines.append((budget.required_wall_m, budget.required_pair_m))
        assert budget.wall_sampling_reserve_m == 0.0005
        assert budget.pair_sampling_reserve_m == 0.0005
        assert geometry.wall_clearance - sampling.reserve - budget.required_wall_m == pytest.approx(
            rho
        )
        assert (
            geometry.pair_clearance - budget.pair_sampling_reserve_m - budget.required_pair_m
        ) == pytest.approx(2 * rho)
    np.testing.assert_allclose(samples, samples[0] - np.array([0.0, 0.01, 0.03]), atol=1e-14)
    np.testing.assert_allclose(
        pair_samples, pair_samples[0] - np.array([0.0, 0.02, 0.06]), atol=1e-14
    )
    assert audit_lines == [(0.02, 0.02)] * 3


def test_explicit_override_is_deliberate_and_preserves_the_input():
    source = {
        "geometry": {"wall_clearance": 0.03, "pair_clearance": 0.04, "kappa": 80.0},
        "required_clearance_m": 0.025,
        "clearance_budget": asdict(ClearanceBudget(rho_m=0.01)),
        "other": {"values": [1, 2]},
    }
    original = deepcopy(source)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_clearance_budget(source)
    resolved_common = apply_clearance_budget(source)
    resolved = resolve_clearance_budget(resolved_common)
    assert resolved.wall_clearance_m == pytest.approx(0.0305)
    assert resolved.pair_clearance_m == pytest.approx(0.0405)
    assert resolved.required_clearance_m == 0.02
    assert resolved.explicit
    assert resolved_common["geometry"]["kappa"] == 80.0
    resolved_common["other"]["values"].append(3)
    assert source == original


def test_audit_line_conflict_is_rejected_even_when_geometry_agrees():
    source = apply_clearance_budget({"clearance_budget": {}})
    source["required_clearance_m"] = 0.025
    with pytest.raises(ValueError, match="required_clearance_m conflicts"):
        resolve_clearance_budget(source)


@pytest.mark.parametrize("required", [None, 0.02])
def test_legacy_configuration_keeps_its_separate_or_shared_audit_lines(required):
    common = {"geometry": {"wall_clearance": 0.03, "pair_clearance": 0.05}}
    if required is not None:
        common["required_clearance_m"] = required
    resolved = resolve_clearance_budget(common)
    assert not resolved.explicit
    assert resolved.rho_m == 0
    assert resolved.required_wall_m == (0.03 if required is None else required)
    assert resolved.required_pair_m == (0.05 if required is None else required)
    assert resolved.required_clearance_m == required
    assert resolved.wall_sampling_reserve_m == pytest.approx(0.0 if required is None else 0.01)
    assert resolved.pair_sampling_reserve_m == pytest.approx(0.0 if required is None else 0.03)
    assert apply_clearance_budget(common) == common
    assert "clearance_budget" not in apply_clearance_budget(common)


def test_missing_legacy_geometry_retains_constructor_defaults_without_inserting_keys():
    resolved = resolve_clearance_budget({})
    assert resolved.wall_clearance_m == resolved.pair_clearance_m == 0.02
    assert resolved.required_clearance_m == 0.02
    assert apply_clearance_budget({}) == {}


@pytest.mark.parametrize("field", list(ClearanceBudget.__dataclass_fields__))
@pytest.mark.parametrize("invalid", [-0.001, math.nan, math.inf, -math.inf, True, "0.02", None])
def test_explicit_distance_components_reject_invalid_values(field, invalid):
    with pytest.raises(ValueError):
        resolve_clearance_budget({"clearance_budget": {field: invalid}})


@pytest.mark.parametrize(
    "common",
    [
        {"clearance_budget": None},
        {"clearance_budget": []},
        {"clearance_budget": {"rho": 0.01}},
        {"geometry": None},
        {"geometry": {"wall_clearance": math.nan}},
        {"geometry": {"pair_clearance": -0.01}},
        {"required_clearance_m": True},
        {"required_clearance_m": math.inf},
        {"required_clearance_m": 0.03},
        {"clearance_budget": {"delta_req_m": 1e308, "rho_m": 1e308}},
    ],
)
def test_invalid_configuration_or_overflow_cannot_be_silently_applied(common):
    with pytest.raises(ValueError):
        apply_clearance_budget(common)


def test_pose_error_bound_covers_transformed_rectangle_vertices():
    shape = Rectangle()
    translation = np.array([0.012, -0.016])
    for angle in (0.0, 0.7, -1.3):
        original = shape.corners([0, 0, angle])
        for error in (0.0, 0.05, 0.2, math.pi):
            perturbed = shape.corners([*translation, angle + error])
            largest_error = np.max(np.linalg.norm(perturbed - original, axis=1))
            bound = body_pose_error_bound(float(np.linalg.norm(translation)), error, shape.radius)
            assert largest_error <= bound + 1e-14
    assert body_pose_error_bound(0.02, 0.0, shape.radius) == 0.02
    assert body_pose_error_bound(0.02, 10 * math.pi, shape.radius) == pytest.approx(
        0.02 + 2 * shape.radius
    )
    assert body_pose_error_bound(0.02, 0.3, 0.0) == 0.02


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -0.01, True])
def test_pose_error_bounds_reject_invalid_inputs(invalid):
    for values in ((invalid, 0.1, 0.6), (0.02, invalid, 0.6), (0.02, 0.1, invalid)):
        with pytest.raises(ValueError):
            body_pose_error_bound(*values)


def _initial_hold_arguments():
    return {
        "e_p_m": 0.02,
        "e_theta_rad": 0.07,
        "e_v_mps": 0.03,
        "e_omega_radps": 0.08,
        "radius_m": math.hypot(0.5, 0.3),
        "nominal_speed_bound_mps": 0.7,
        "hold_time_s": 0.1,
    }


def _integrated_body_points(initial_state, command, times):
    """Independent continuous dynamics integration and direct vertex geometry."""

    def rhs(_time, values):
        _, _, heading, speed, yaw_rate = values
        return [speed * math.cos(heading), speed * math.sin(heading), yaw_rate, *command]

    integrated = solve_ivp(
        rhs,
        (0, times[-1]),
        initial_state,
        t_eval=times,
        method="DOP853",
        rtol=2e-13,
        atol=2e-14,
    )
    assert integrated.success
    values = integrated.y.T
    local = np.array([[-0.5, -0.3], [0.5, -0.3], [-0.5, 0.3], [0.5, 0.3]])
    c, s = np.cos(values[:, 2]), np.sin(values[:, 2])
    corners = np.empty((len(times), 4, 2))
    corners[:, :, 0] = values[:, None, 0] + c[:, None] * local[:, 0] - s[:, None] * local[:, 1]
    corners[:, :, 1] = values[:, None, 1] + s[:, None] * local[:, 0] + c[:, None] * local[:, 1]
    return corners


@pytest.mark.parametrize("duration", [0.02, 0.1, 0.4])
@pytest.mark.parametrize("nominal_velocity", [-0.45, 0.6])
def test_initial_error_hold_bound_covers_every_vertex_through_independent_integration(
    duration, nominal_velocity
):
    command = np.array([0.25, -0.3])
    nominal = np.array([0.3, -0.2, 0.6, nominal_velocity, -0.2])
    times = np.linspace(0, duration, 1001)
    reference = _integrated_body_points(nominal, command, times)
    arguments = _initial_hold_arguments()
    arguments.update(
        hold_time_s=duration,
        nominal_speed_bound_mps=max(abs(nominal_velocity), abs(nominal_velocity + 0.25 * duration)),
    )
    bound = body_initial_error_hold_bound(**arguments)
    for heading_sign in (-1, 1):
        for speed_sign in (-1, 1):
            for rate_sign in (-1, 1):
                actual = nominal + np.array(
                    [0.012, -0.016, heading_sign * 0.07, speed_sign * 0.03, rate_sign * 0.08]
                )
                points = _integrated_body_points(actual, command, times)
                errors = np.linalg.norm(points - reference, axis=-1)
                assert np.max(errors) <= bound + 2e-12


def test_heading_and_yaw_rate_errors_outgrow_the_snapshot_pose_bound_at_nonzero_speed():
    duration, speed, heading_error, yaw_rate_error = 0.2, 0.6, 0.03, 0.12
    times = np.linspace(0, duration, 1001)
    reference = _integrated_body_points([0, 0, 0, speed, 0], [0, 0], times)
    actual = _integrated_body_points([0, 0, heading_error, speed, yaw_rate_error], [0, 0], times)
    errors = np.linalg.norm(actual - reference, axis=-1)
    initial = body_pose_error_bound(0, heading_error, math.hypot(0.5, 0.3))
    hold_bound = body_initial_error_hold_bound(
        e_p_m=0,
        e_theta_rad=heading_error,
        e_v_mps=0,
        e_omega_radps=yaw_rate_error,
        radius_m=math.hypot(0.5, 0.3),
        nominal_speed_bound_mps=speed,
        hold_time_s=duration,
    )
    assert np.max(errors[0]) <= initial + 2e-14
    assert np.max(errors[-1]) > initial + 0.001
    assert np.max(errors) <= hold_bound + 2e-12


def test_initial_error_hold_bound_reduces_to_pose_error_at_zero_time_or_zero_transport():
    arguments = _initial_hold_arguments()
    initial = body_pose_error_bound(
        arguments["e_p_m"], arguments["e_theta_rad"], arguments["radius_m"]
    )
    assert (
        body_initial_error_hold_bound(
            **{
                **arguments,
                "e_v_mps": 1e308,
                "e_omega_radps": 1e308,
                "nominal_speed_bound_mps": 1e308,
                "hold_time_s": 0,
            }
        )
        == initial
    )
    arguments.update(e_v_mps=0, e_omega_radps=0, nominal_speed_bound_mps=0, hold_time_s=1e308)
    assert body_initial_error_hold_bound(**arguments) == initial


@pytest.mark.parametrize("field", list(_initial_hold_arguments()))
@pytest.mark.parametrize(
    "invalid", [-0.001, math.nan, math.inf, -math.inf, True, "0.02", None, 10**400]
)
def test_initial_error_hold_arguments_reject_invalid_values_and_float_conversion_overflow(
    field, invalid
):
    arguments = _initial_hold_arguments()
    arguments[field] = invalid
    with pytest.raises(ValueError, match=field):
        body_initial_error_hold_bound(**arguments)


@pytest.mark.parametrize(
    "overrides",
    [
        {"e_p_m": 1e308, "radius_m": 1e308, "e_theta_rad": math.pi},
        {"nominal_speed_bound_mps": 1e308, "hold_time_s": 10},
        {"e_omega_radps": 1e308, "hold_time_s": 10},
        {"hold_time_s": 1e308},
    ],
)
def test_initial_error_hold_bound_rejects_overflow_of_derived_terms(overrides):
    with pytest.raises(ValueError, match="must be finite"):
        body_initial_error_hold_bound(**{**_initial_hold_arguments(), **overrides})


def test_parallel_pass_width_counts_four_body_inflations():
    source = ClearanceBudget(delta_num_wall_m=0.001, delta_num_pair_m=0.002)
    widths = []
    for rho in (0.0, 0.01, 0.03):
        budget = replace(source, rho_m=rho)
        resolved = resolve_clearance_budget({"clearance_budget": asdict(budget)})
        widths.append(resolved.parallel_required_width_m(0.6))
        assert widths[-1] == pytest.approx(
            parallel_required_width(0.6, budget.wall_clearance_m, budget.pair_clearance_m)
        )
    np.testing.assert_allclose(widths, widths[0] + 4 * np.array([0.0, 0.01, 0.03]), atol=1e-14)


@pytest.mark.parametrize(
    "values", [(0, 0.02, 0.02), (-1, 0.02, 0.02), (0.6, math.nan, 0.02), (0.6, 0.02, math.inf)]
)
def test_parallel_pass_width_rejects_invalid_inputs(values):
    with pytest.raises(ValueError):
        parallel_required_width(*values)
