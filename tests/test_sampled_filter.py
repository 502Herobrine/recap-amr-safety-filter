"""Independent integration and common-input checks for the sampled filter."""

from __future__ import annotations

import itertools
import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

import python_sim.controller as controller_module
from python_sim.benchmarks.fleet import make_controller
from python_sim.benchmarks.mainline_recovery import common_config
from python_sim.benchmarks.stage_one import ROOT, load_config
from python_sim.benchmarks.world import CorridorWorld, IntersectionWorld
from python_sim.core import sampled_constraints
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES


def _mainline_common():
    return common_config(load_config(ROOT / "configs/mainline_recovery_v3_section8.json"))


def _local_lp(box, rows):
    """Use an independent LP implementation, including segment/singleton boxes."""
    return linprog(
        np.zeros(2),
        A_ub=-np.array([row.normal for row in rows]).reshape(-1, 2),
        b_ub=np.array([row.offset for row in rows]),
        bounds=list(zip(box.lower, box.upper, strict=True)),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )


def _independent_points(state, shape, command, times):
    """Integrate the continuous compensated dynamics with an independent solver.

    Neither the plant's Gauss quadrature nor the certificate's vertex jets are
    used here. The raw input at the observation sets a net command; nominal
    damping compensation is recomputed throughout the hold.
    """

    def rhs(_time, values):
        _, _, heading, speed, yaw_rate = values
        return [speed * math.cos(heading), speed * math.sin(heading), yaw_rate, *command]

    solution = solve_ivp(
        rhs,
        (0.0, times[-1]),
        state.as_array(),
        method="DOP853",
        rtol=2e-13,
        atol=2e-14,
        t_eval=times,
    )
    assert solution.success
    values = solution.y.T
    # Match the public corner indices while constructing the geometry directly.
    local = np.array(
        [
            [-shape.half_length, -shape.half_width],
            [shape.half_length, -shape.half_width],
            [-shape.half_length, shape.half_width],
            [shape.half_length, shape.half_width],
        ]
    )
    heading = values[:, 2]
    c, s = np.cos(heading), np.sin(heading)
    rotation = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)
    return values, np.einsum("tij,kj->tki", rotation, local) + values[:, None, :2]


def _assert_common_witness(snapshot):
    for box, rows in zip(snapshot.boxes, snapshot.rows, strict=True):
        witness = _local_lp(box, rows)
        assert witness.success, witness.message
        assert box.contains(witness.x)
        assert min(row.residual(witness.x) for row in rows) >= -2e-9


def _joint_lp(snapshot):
    """Reconstruct the six-dimensional joint domain without responsibility splits."""
    normals, offsets = [], []
    count = len(snapshot.boxes)
    for robot, rows in enumerate(snapshot.rows):
        for row in rows:
            if row.label.startswith("pair:"):
                continue
            normal = np.zeros(2 * count)
            normal[2 * robot : 2 * robot + 2] = row.normal
            normals.append(normal)
            offsets.append(row.offset)
    for pair, evaluation in snapshot.pairs.items():
        evaluations = list(snapshot.pair_groups.get(pair, (evaluation,)))
        certificate = snapshot.pair_cycle_certificates[pair].certificate
        assert certificate.admissible
        evaluations.extend(certificate.rows)
        for row in evaluations:
            normal = np.zeros(2 * count)
            for index, robot in enumerate(pair):
                normal[2 * robot : 2 * robot + 2] = row.gains[index]
            normals.append(normal)
            offsets.append(row.drift)
    normals, offsets = np.array(normals), np.array(offsets)
    result = linprog(
        np.zeros(2 * count),
        A_ub=-normals,
        b_ub=offsets,
        bounds=[
            bound for box in snapshot.boxes for bound in zip(box.lower, box.upper, strict=True)
        ],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if result.success:
        assert np.min(normals @ result.x + offsets) >= -2e-9
    return result


def test_negative_state_budget_is_diagnostic_without_fabricating_an_impossible_row():
    # First state rejected by the archived v4 wall-state assertion, seed 1002,
    # t=14.00 s. Its real input domain still has a recoverable hold.
    states = [
        State(
            1.7890718160725814,
            -0.3048741434584899,
            0.13485744460440074,
            0.4048900934784048,
            0.12021837854916707,
        ),
        State(
            -1.7446465158593454,
            0.3129797538527614,
            3.2587193975733757,
            0.3974238035501171,
            0.10137130206419401,
        ),
    ]
    controller = make_controller(
        _mainline_common(), CorridorWorld(-4, 4, 1.38), 2, METHOD_FIXTURES["full_sampled_core"]
    )
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 2)
    assert snapshot.wall_start_budget[0] < 0
    assert all(snapshot.static_support_nonempty)
    assert all(snapshot.common_feasible)
    assert all(np.any(row.normal) or row.offset >= 0 for rows in snapshot.rows for row in rows)
    _assert_common_witness(snapshot)


def test_finite_corner_uses_the_complete_rectangle_instead_of_two_face_halfspaces():
    world = IntersectionWorld(5, 1.6)
    state = State(0.55, 0.55, -math.pi / 4, 0.1)
    controller = make_controller(_mainline_common(), world, 1, METHOD_FIXTURES["full_sampled_core"])
    result = controller.filter(
        [state], [MotionMode.CRUISE], [controller.drives[0].raw_control(state.nu, [1.0, 1.0])]
    )
    corner = next(obstacle for obstacle in world.obstacles if obstacle.label == "northeast_corner")
    choice = result.static_cycle_certificates[0, corner.label]
    assert choice.admitted and choice.certificate.admissible
    assert len(choice.certificate.rows) == 4
    assert result.solutions[0].tier == 1
    _assert_common_witness(result)

    command = controller.drives[0].net_acceleration(state, result.solutions[0].control)
    times = np.linspace(0, controller.stopping.dt, 1001)
    _, points = _independent_points(state, controller.shapes[0], command, times)
    # Both infinite face substitutions cut through this safe rotated body.
    assert np.max(points[0, :, 0]) > world.width / 2
    assert np.max(points[0, :, 1]) > world.width / 2
    axis = choice.certificate.axis
    fixed = corner.shape.corners(corner.pose)
    clearance = controller.geometry.wall_clearance - controller.wall_sampling.reserve
    # Min/max over complete rectangles, with one valid separation disjunction.
    gap = np.min(fixed @ axis) - np.max(points @ axis, axis=1) - clearance
    assert np.min(gap) >= -2e-10
    assert choice.certificate.minimum_cycle_lower_bound([result.solutions[0].control, [0, 0]]) >= 0


def test_three_robots_use_every_prior_neighbor_row_in_the_next_support_domain(monkeypatch):
    states = [State(0, 0, 0, 0.3), State(1.4, 0, math.pi, 0.3), State(-1.3, 0, 0, 0.4)]
    controller = make_controller(
        {"clearance_budget": {}}, CorridorWorld(-5, 5, 3), 3, METHOD_FIXTURES["full_sampled_core"]
    )
    priorities = {(0, 1): 1.0, (0, 2): 0.5, (1, 2): 0.5}
    observations = []
    original = controller_module.allocate_row_group

    def checked_group(evaluations, box_i, box_j, **options):
        prior_i = tuple(options.get("static_i", ()))
        prior_j = tuple(options.get("static_j", ()))
        result = original(evaluations, box_i, box_j, **options)
        observations.append(
            (options["label"], {row.label for row in prior_i}, {row.label for row in prior_j})
        )
        if result[1]:
            allocations = result[0]
            assert _local_lp(box_i, [*prior_i, *(row.row_i for row in allocations)]).success
            assert _local_lp(box_j, [*prior_j, *(row.row_j for row in allocations)]).success
        return result

    monkeypatch.setattr(controller_module, "allocate_row_group", checked_group)
    monkeypatch.setattr(sampled_constraints, "allocate_row_group", checked_group)
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 3, priorities)
    assert set(snapshot.pairs) == {(0, 1), (0, 2), (1, 2)}
    assert all(snapshot.branch_admitted.values())
    assert all(choice.admitted for choice in snapshot.pair_cycle_certificates.values())
    assert all(snapshot.common_feasible)
    _assert_common_witness(snapshot)

    for label, first, second in observations:
        if label == "pair:0:2":
            assert any(prior.startswith("pair:0:1:") for prior in first)
        elif label == "pair:1:2":
            assert any(prior.startswith("pair:0:1:") for prior in first)
            assert any(prior.startswith("pair:0:2:") for prior in second)
    assert {label for label, _, _ in observations} >= {"pair:0:1", "pair:0:2", "pair:1:2"}
    # The sampled local-index path also needs the earlier pair (0,1): it defines
    # the common support domain used to distribute robot 2's responsibility.
    local = controller.constraints(states, [MotionMode.CRUISE] * 3, priorities, local_index=2)
    assert set(local.pairs) == set(snapshot.pairs)
    for rows_a, rows_b in zip(snapshot.rows, local.rows, strict=True):
        assert [row.label for row in rows_a] == [row.label for row in rows_b]
        np.testing.assert_allclose([row.normal for row in rows_a], [row.normal for row in rows_b])
        np.testing.assert_allclose([row.offset for row in rows_a], [row.offset for row in rows_b])


def test_local_pair_admission_does_not_hide_later_loss_of_the_common_domain():
    states = [State(0, 0, 0, 0.3), State(1.24, 0, math.pi, 0.3), State(-1.08, 0, 0, 0.6)]
    controller = make_controller(
        {"clearance_budget": {}}, CorridorWorld(-5, 5, 3), 3, METHOD_FIXTURES["full_sampled_core"]
    )
    snapshot = controller.constraints(
        states, [MotionMode.CRUISE] * 3, {(0, 1): 1.0, (0, 2): 0.5, (1, 2): 0.5}
    )
    assert all(snapshot.static_support_nonempty)
    assert snapshot.pair_cycle_certificates[0, 1].admitted
    assert not snapshot.pair_cycle_certificates[0, 2].admitted
    assert snapshot.pair_cycle_certificates[1, 2].admitted
    feasible = [
        _local_lp(box, rows).success
        for box, rows in zip(snapshot.boxes, snapshot.rows, strict=True)
    ]
    assert feasible == [False, True, True]
    np.testing.assert_array_equal(snapshot.common_feasible, feasible)
    # This is an ordered responsibility-allocation limitation. The original
    # static and complete joint rows still admit one physical common command.
    assert _joint_lp(snapshot).success
    assert any(row.label.startswith("pair:0:2:") for row in snapshot.rows[0])
    assert any(row.label.startswith("pair:0:2:") for row in snapshot.rows[2])


@pytest.mark.parametrize("bounded_residual", [False, True])
def test_executed_filter_input_satisfies_nonredundant_cycle_rows_and_dense_hold(bounded_residual):
    # A longer single hold exercises retained period rows; this is not an
    # experimental route/horizon change. The public sample-time parameter must
    # remain sound beyond a case where every cycle row is already redundant.
    common = {"clearance_budget": {}, "stopping": {"dt": 0.2}}
    if bounded_residual:
        common.update(
            drive={"residual_v_bound": 0.01, "residual_omega_bound": 0.02},
            robustness={
                "gain_error": [1e-5, 1e-5],
                "drift_error": 0.005,
                "temporal_lipschitz": 0.005,
            },
        )
    controller = make_controller(
        common, CorridorWorld(-5, 5, 5), 2, METHOD_FIXTURES["full_sampled_core"]
    )
    states = [State(0, 0, 0.3, 0, -0.3), State(1.1, 0, math.pi)]
    result = controller.filter(
        states,
        [MotionMode.CRUISE] * 2,
        [
            drive.raw_control(state.nu, [1.4, 0.9])
            for drive, state in zip(controller.drives, states, strict=True)
        ],
    )
    choice = result.pair_cycle_certificates[0, 1]
    assert choice.admitted and choice.allocations
    assert len(choice.certificate.rows) == 16
    assert all(result.common_feasible)
    assert all(solution.tier == 1 for solution in result.solutions)
    controls = np.array([solution.control for solution in result.solutions])
    for box, rows, control in zip(result.boxes, result.rows, controls, strict=True):
        assert box.contains(control)
        assert min(row.residual(control) for row in rows) >= -2e-9
    assert min(row.residual(controls) for row in choice.certificate.rows) >= -2e-9
    assert choice.certificate.minimum_cycle_lower_bound(controls) >= -1e-12
    for allocation in choice.allocations:
        assert allocation.row_i.label in result.solutions[0].labels
        assert allocation.row_j.label in result.solutions[1].labels
    commands = np.array(
        [
            drive.net_acceleration(state, control)
            for drive, state, control in zip(controller.drives, states, controls, strict=True)
        ]
    )
    times = np.linspace(0, controller.stopping.dt, 1001)
    clearance = controller.geometry.pair_clearance - controller.pair_sampling_reserve
    sign_cases = itertools.product((-1, 1), repeat=4) if bounded_residual else [(0, 0, 0, 0)]
    for signs in sign_cases:
        points = []
        for robot, (state, shape, drive, command) in enumerate(
            zip(states, controller.shapes, controller.drives, commands, strict=True)
        ):
            error = drive.parameters.residual_bounds * np.array(signs[2 * robot : 2 * robot + 2])
            _, body = _independent_points(state, shape, command + error, times)
            points.append(body)
        for row in choice.certificate.rows:
            first, second = row.corners
            actual = (
                points[1][:, second] - points[0][:, first]
            ) @ choice.certificate.axis - clearance
            assert np.all(actual >= row.quadratic_lower(times, controls) - 2e-10)
        full_gap = (
            np.min(points[1] @ choice.certificate.axis, axis=1)
            - np.max(points[0] @ choice.certificate.axis, axis=1)
            - clearance
        )
        assert np.min(full_gap) >= -2e-10


def test_actual_twenty_millisecond_input_also_covers_all_static_cycle_rows():
    common = _mainline_common()
    common["clearance_budget"] = {"rho_m": 0.01}
    common["drive"].update(residual_v_bound=0.005, residual_omega_bound=0.01)
    world = CorridorWorld(-4, 4, 1.48)
    states = [State(-1.1, -0.25, 0.1, 0.35, -0.1), State(1.4, 0.25, math.pi - 0.1, 0.35, 0.1)]
    controller = make_controller(common, world, 2, METHOD_FIXTURES["full_sampled_core"])
    result = controller.filter(
        states,
        [MotionMode.CRUISE] * 2,
        [
            drive.raw_control(state.nu, [1.4, 0.9])
            for drive, state in zip(controller.drives, states, strict=True)
        ],
    )
    assert controller.stopping.dt == 0.02
    assert all(result.common_feasible)
    assert all(solution.tier == 1 for solution in result.solutions)
    times = np.linspace(0, controller.stopping.dt, 1001)
    clearance = controller.geometry.wall_clearance - controller.wall_sampling.reserve
    for robot, (state, drive, shape) in enumerate(
        zip(states, controller.drives, controller.shapes, strict=True)
    ):
        control = result.solutions[robot].control
        command = drive.net_acceleration(state, control)
        for signs in itertools.product((-1, 1), repeat=2):
            _, points = _independent_points(
                state, shape, command + drive.parameters.residual_bounds * signs, times
            )
            for wall in world.walls:
                choice = result.static_cycle_certificates[robot, wall.label]
                assert choice.admitted
                assert choice.certificate.minimum_cycle_lower_bound([control, [0, 0]]) >= -1e-12
                for row in choice.certificate.rows:
                    actual = wall.offset - points[:, row.corners[0]] @ wall.normal - clearance
                    assert row.residual([control, [0, 0]]) >= -2e-9
                    assert np.all(actual >= row.quadratic_lower(times, [control, [0, 0]]) - 2e-10)
                assert np.min(wall.offset - np.max(points @ wall.normal, axis=1) - clearance) >= 0


def test_rho_changes_actual_constructor_and_both_cycle_budgets_without_a_refund():
    states = [State(-0.5, -0.1, 0, 0.1), State(1.5, 0.1, math.pi, 0.2)]
    pair_h, wall_h = [], []
    rhos = np.array([0.0, 0.01, 0.03])
    for rho in rhos:
        common = {"clearance_budget": {"rho_m": float(rho)}}
        original = deepcopy(common)
        controller = make_controller(
            common, CorridorWorld(-4, 4, 2), 2, METHOD_FIXTURES["full_sampled_core"]
        )
        snapshot = controller.constraints(states, [MotionMode.CRUISE] * 2)
        assert common == original
        assert controller.wall_sampling.reserve == 0.0005
        assert controller.pair_sampling_reserve == 0.0005
        assert (
            controller.geometry.wall_clearance - controller.wall_sampling.reserve
            == pytest.approx(0.02 + rho)
        )
        assert (
            controller.geometry.pair_clearance - controller.pair_sampling_reserve
            == pytest.approx(0.02 + 2 * rho)
        )
        pair_h.append(snapshot.pair_cycle_certificates[0, 1].certificate.minimum_h)
        wall_h.append(snapshot.static_cycle_certificates[0, "top"].certificate.minimum_h)
    np.testing.assert_allclose(pair_h, pair_h[0] - 2 * rhos, atol=2e-14)
    np.testing.assert_allclose(wall_h, wall_h[0] - rhos, atol=2e-14)


@pytest.mark.parametrize("method", ["full_core", "full_v3_core", "full_rollback_core"])
def test_archived_methods_do_not_call_new_period_helpers_or_change_legacy_options(
    monkeypatch, method
):
    def unexpected_period(*_args, **_kwargs):
        pytest.fail("An archived method entered the sampled-separation helper")

    monkeypatch.setattr(sampled_constraints, "static_period_rows", unexpected_period)
    monkeypatch.setattr(sampled_constraints, "static_rectangle_period", unexpected_period)
    monkeypatch.setattr(sampled_constraints, "pair_period_allocation", unexpected_period)
    common = _mainline_common()
    before_common, before_options = deepcopy(common), deepcopy(METHOD_FIXTURES[method])
    controller = make_controller(common, CorridorWorld(-4, 4, 1.48), 2, METHOD_FIXTURES[method])
    snapshot = controller.constraints(
        [State(-1.3, -0.3, 0, 0.2), State(1.3, 0.3, math.pi, 0.2)], [MotionMode.CRUISE] * 2
    )
    assert common == before_common and METHOD_FIXTURES[method] == before_options
    assert not controller.sampled_separation
    assert controller.pair_sampling_reserve == 0.0
    assert controller.wall_sampling.reserve == pytest.approx(0.0005)
    assert controller.prefer_sat == (method == "full_rollback_core")
    assert controller.wall_sampling.state_assertions_in_qp == (method != "full_rollback_core")
    assert not snapshot.pair_cycle_certificates and not snapshot.static_cycle_certificates
    assert snapshot.common_feasible is None and snapshot.static_support_nonempty is None
