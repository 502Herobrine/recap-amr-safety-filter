"""Independent disturbed holds for the complete wall endpoint certificate."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

from python_sim.benchmarks import fleet
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.execution_contract import SynchronousExecutionContract
from python_sim.core.pair_braking_continuation import certify_applied_continuation
from python_sim.core.sampled_separation import wall_cycle_rows
from python_sim.core.smooth_sat_cbf import BrakingParameters, Rectangle, Wall, alpha_brk
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.core.types import InputBox
from python_sim.core.wall_braking_continuation import wall_endpoint_certificate
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


def certificate(state, *, dt=0.02, wall=None, residual=(1.1, 0.8)):
    shape = Rectangle()
    drive = DifferentialDrive(
        DriveParameters(
            residual_v_bound=residual[0],
            residual_omega_bound=residual[1],
            reserve_residual_in_raw_authority=False,
        )
    )
    box = InputBox(np.array([-1.5, -1.0]), np.array([1.5, 1.0]))
    wall = Wall(np.array([0.0, -1.0]), 0.69, "lower") if wall is None else wall
    reserve, braking = 0.0005, BrakingParameters(a_eff=0.5, k2=2.0)
    period = wall_cycle_rows(state, shape, drive, wall, 0.0205 - reserve, dt, box)
    endpoint = wall_endpoint_certificate(period, state, shape, drive, box, reserve, braking)
    return period, endpoint, shape, drive, box, wall, braking


def test_raw_authority_reservation_matches_the_native_contract():
    original = DriveParameters(residual_v_bound=1.1, residual_omega_bound=0.8)
    np.testing.assert_allclose(original.net_limits, [0.4, 0.2], atol=1e-14)
    nominal = replace(original, reserve_residual_in_raw_authority=False)
    np.testing.assert_allclose(nominal.net_limits, [1.5, 1.0], atol=1e-14)
    np.testing.assert_array_equal(nominal.residual_bounds, original.residual_bounds)
    with pytest.raises(ValueError, match="boolean"):
        replace(original, reserve_residual_in_raw_authority=0)


def test_original_parallel_rest_has_a_wall_endpoint_domain_with_yaw_authority():
    state = State(-3, -0.345, 0, 0, 0)
    period, endpoint, _, drive, box, _, braking = certificate(state)
    assert endpoint.admissible and len(endpoint.rows) == 4
    # The continuous robust wall rows are contradictory at this same state.
    assert 2 * alpha_brk(0.0245, braking) - 0.5 * 0.8 < 0
    raw_box = drive.actuator_box_for_net(state, box)
    rows = endpoint.rows
    A = -np.array([r.allocation_row.gains[0] for r in rows])
    b = np.array([r.allocation_row.drift for r in rows])
    for yaw_sign in (-1, 1):
        lp = linprog(
            [0, yaw_sign],
            A_ub=A,
            b_ub=b,
            bounds=list(zip(raw_box.lower, raw_box.upper, strict=True)),
            method="highs",
        )
        assert lp.success and yaw_sign * lp.x[1] < -0.25
        joint = np.array([lp.x, [0, 0]])
        assert period.minimum_cycle_lower_bound(joint) >= 0
        lower = endpoint.minimum_endpoint_lower(joint, braking)
        assert lower[0] >= 0 and lower[2] >= 0


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "moving_second", "static_rectangle", "inadmissible"]
)
def test_incomplete_or_nonwall_geometry_cannot_supply_a_wall_endpoint(defect):
    state = State(0, 0, 0, 0.2, 0.1)
    period, _, shape, drive, box, _, braking = certificate(state)
    rows = list(period.rows)
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows[-1] = rows[0]
    elif defect == "moving_second":
        gains = np.array(rows[0].gains)
        gains[1, 0] = 1.0
        rows[0] = replace(rows[0], gains=gains)
    elif defect == "static_rectangle":
        rows[0] = replace(rows[0], corners=(0, 0))
    period = replace(period, rows=tuple(rows), admissible=defect != "inadmissible")
    endpoint = wall_endpoint_certificate(period, state, shape, drive, box, 0.0005, braking)
    assert (
        not endpoint.admissible
        and not endpoint.rows
        and endpoint.reason == "incomplete_wall_period"
    )


def test_initial_braking_violation_remains_rejected():
    _, endpoint, *_ = certificate(State(0, -0.345, 0, 0, -0.5))
    assert not endpoint.admissible
    assert endpoint.minimum_initial_h > 0 and endpoint.minimum_initial_psi < 0


def test_complete_filter_consumes_wall_endpoints_and_rejects_a_missing_endpoint():
    from copy import deepcopy

    common = {
        "clearance_budget": {},
        "drive": {
            "residual_v_bound": 1.1,
            "residual_omega_bound": 0.8,
            "reserve_residual_in_raw_authority": False,
        },
        "braking": {"a_eff": 0.5, "k2": 2.0},
        "geometry": {"wall_clearance": 0.0205, "pair_clearance": 0.0205},
        "stopping": {"dt": 0.02, "k_v": 50, "k_omega": 20},
    }
    world = CorridorWorld(-4, 4, 1.38)
    states = [State(-3, -0.345, 0, 0.2, 0), State(3, 0.345, np.pi, 0.2, 0)]
    modes = [MotionMode.CRUISE] * 2
    contract = SynchronousExecutionContract((0, 0), (0.0, 0.0), (0.0, 0.0), (0.02, 0.02))
    options = deepcopy(fleet.METHODS["full_local_static_core"])
    controller = fleet.make_controller(common, world, 2, options)
    raw = [
        drive.raw_control(state.nu, [0, -0.25])
        for drive, state in zip(controller.drives, states, strict=True)
    ]
    parent = controller.filter(states, modes, raw, execution_contract=contract)
    assert not np.any(parent.static_support_nonempty)
    controller = fleet.make_controller(common, world, 2, {**options, "sampled_wall_braking": True})
    result = controller.filter(states, modes, raw, execution_contract=contract)
    assert np.all(result.static_support_nonempty)
    assert all(solution.tier == 1 for solution in result.solutions)
    controls = np.array([solution.control for solution in result.solutions])
    assert np.all(controls[:, 1] < -0.2)
    for choice in result.static_cycle_certificates.values():
        assert choice.endpoint_certificate is not None
        assert len(choice.endpoint_certificate.rows) == 4
        assert all(
            any(row.period_row is original for original in choice.certificate.rows)
            for row in choice.endpoint_certificate.rows
        )
    commit = certify_applied_continuation(
        controller, result, states, controls, modes, execution_contract=contract
    )
    assert commit.history is not None
    choices = dict(result.static_cycle_certificates)
    key = next(iter(choices))
    choices[key] = replace(choices[key], endpoint_certificate=None)
    bad = replace(result, static_cycle_certificates=choices)
    commit = certify_applied_continuation(
        controller, bad, states, controls, modes, execution_contract=contract
    )
    assert commit.history is None
    assert "actual_wall_endpoint_not_certified" in commit.reasons[0]


def test_four_corner_position_and_velocity_bounds_under_segmented_disturbance():
    rng = np.random.default_rng(8411)
    for case in range(16):
        state = State(*rng.uniform([-0.2, -0.1, -0.8, -0.1, -0.5], [0.2, 0.1, 0.8, 0.5, 0.5]))
        angle = rng.uniform(-np.pi, np.pi)
        wall = Wall(np.array([np.cos(angle), np.sin(angle)]), 1.1, "rotated")
        dt = 0.02 if case < 8 else 0.2
        period, endpoint, shape, drive, box, wall, braking = certificate(state, dt=dt, wall=wall)
        assert endpoint.admissible
        net = rng.uniform(box.lower, box.upper)
        joint = np.array([drive.raw_control(state.nu, net), [0, 0]])
        for row, original in zip(endpoint.rows, period.rows, strict=True):
            assert row.period_row is original
            tolerance = (
                32
                * np.finfo(float).eps
                * (1 + abs(original.drift) + abs(original.required_acceleration))
            )
            assert row.allocation_row.effective_acceleration(joint) == pytest.approx(
                original.effective_acceleration(joint), abs=tolerance
            )
        for signs in product((-1, 1), repeat=3):
            current = np.array([state.x, state.y, state.theta, state.v, state.omega])
            residual = drive.parameters.residual_bounds * signs[:2]
            for segment in range(2):
                acceleration = net + (residual if segment == 0 else signs[2] * residual)

                def ode(_, x, acceleration=acceleration):
                    return [x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[4], *acceleration]

                times = np.linspace(0, dt / 2, 51)
                hold = solve_ivp(
                    ode, (0, dt / 2), current, method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13
                )
                assert hold.success
                for k, row in enumerate(endpoint.rows):
                    half_length = shape.half_length if k & 1 else -shape.half_length
                    w = shape.half_width if k & 2 else -shape.half_width
                    theta = hold.y[2]
                    radial = np.array(
                        [
                            half_length * np.cos(theta) - w * np.sin(theta),
                            half_length * np.sin(theta) + w * np.cos(theta),
                        ]
                    )
                    h = wall.offset - wall.normal @ (hold.y[:2] + radial) - 0.0205
                    t = times + segment * dt / 2
                    nominal = row.period_row.lf2 + np.sum(row.period_row.gains * joint)
                    lower = (
                        row.h_braking
                        + row.period_row.hdot * t
                        + 0.5 * (nominal - row.period_row.acceleration_error) * t**2
                        - row.period_row.remainder_rate * t**3 / 6
                    )
                    assert np.min(h - lower) >= -1e-11
                    if segment == 1:
                        velocity = np.array([hold.y[3] * np.cos(theta), hold.y[3] * np.sin(theta)])
                        velocity += hold.y[4] * np.array([-radial[1], radial[0]])
                        d = -wall.normal @ velocity[:, -1]
                        H, D, Psi = row.endpoint_lower(joint, braking)
                        assert h[-1] >= H - 1e-11 and d >= D - 1e-11
                        assert d + alpha_brk(h[-1], braking) >= Psi - 1e-11
                current = hold.y[:, -1]
