"""Independent reference-backend comparisons for the compiled numerical contracts."""

import math
from dataclasses import replace

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.baselines.disk_hocbf import DiskHOCBF
from python_sim.baselines.poly_cbf import PolyCBF
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.warehouse import WarehouseWorld
from python_sim.benchmarks.world import CorridorWorld, IntersectionWorld, rectangle_distance
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.lexicographic_hocbf_qp import LexicographicQP, SingleStagePenaltyQP
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.core.types import AffineConstraint, CLFConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import State

pytestmark = pytest.mark.skipif(not acceleration.AVAILABLE, reason="optional Numba is absent")


def test_rounded_exponential_keeps_the_entire_float64_underflow_transition():
    from python_sim.core._jit_math import rounded_exp

    threshold = -1075 * math.log(2)
    values = np.concatenate(
        (
            np.linspace(-10000, 0, 1001),
            np.linspace(-747, -707, 1001),
            [np.nextafter(threshold, -math.inf), threshold, np.nextafter(threshold, math.inf)],
            [np.nextafter(-746.0, -math.inf), -746.0, np.nextafter(-746.0, math.inf)],
        )
    )
    expected = np.array([math.exp(value) for value in values])
    actual = np.array([rounded_exp(value) for value in values])
    np.testing.assert_array_equal(actual, expected)
    # CRT libraries differ at the final subnormal's rounding boundary. Check
    # a positive subnormal supported by all of them as well as exact parity above.
    assert 0 < rounded_exp(-720.0) < np.finfo(float).tiny


def assert_snapshot_close(actual, expected):
    for field in ("minimum_wall_h", "minimum_wall_psi1", "minimum_wall_drift", "brake_inputs"):
        np.testing.assert_allclose(
            getattr(actual, field), getattr(expected, field), atol=2e-10, rtol=1e-10
        )
    np.testing.assert_array_equal(actual.parallel_counts, expected.parallel_counts)
    for aa, bb in zip(actual.boxes, expected.boxes, strict=True):
        np.testing.assert_allclose(aa.lower, bb.lower, atol=1e-14, rtol=0)
        np.testing.assert_allclose(aa.upper, bb.upper, atol=1e-14, rtol=0)
    for aa, bb in zip(actual.rows, expected.rows, strict=True):
        assert [(r.label, r.family) for r in aa] == [(r.label, r.family) for r in bb]
        np.testing.assert_allclose(
            [r.normal for r in aa], [r.normal for r in bb], atol=2e-10, rtol=1e-10
        )
        np.testing.assert_allclose(
            [r.offset for r in aa], [r.offset for r in bb], atol=2e-10, rtol=1e-10
        )
    for pair, actual_pair in actual.pairs.items():
        expected_pair = expected.pairs[pair]
        for field in ("h", "hdot", "lf2", "psi1", "drift", "gains"):
            np.testing.assert_allclose(
                getattr(actual_pair, field), getattr(expected_pair, field), atol=2e-10, rtol=1e-10
            )
        aa, bb = actual.allocations[pair], expected.allocations[pair]
        for field in ("gamma_i", "capacity_i", "capacity_j", "margin_i", "margin_j"):
            np.testing.assert_allclose(
                getattr(aa, field), getattr(bb, field), atol=2e-10, rtol=1e-10
            )
        np.testing.assert_allclose(
            [aa.interval.lower, aa.interval.upper],
            [bb.interval.lower, bb.interval.upper],
            atol=2e-10,
            rtol=1e-10,
        )
        assert aa.parallel_box_fallback_i == bb.parallel_box_fallback_i
        assert aa.parallel_box_fallback_j == bb.parallel_box_fallback_j


@pytest.mark.parametrize("count", [2, 4, 8])
@pytest.mark.parametrize("kind", [DistributedSafetyFilter, DiskHOCBF, PolyCBF])
@pytest.mark.parametrize(
    "world",
    [
        CorridorWorld(-4, 4, 1.6, -3.2, 0.8, 1.5),
        IntersectionWorld(4, 3.6),
        WarehouseWorld(bay_length=2.6),
    ],
)
def test_compiled_rows_match_the_original_backend(monkeypatch, count, kind, world):
    common = load_config()["common"]
    if kind is DistributedSafetyFilter:
        common["robustness"].update(
            gain_error=[0.007, 0.009], drift_error=0.012, temporal_lipschitz=0.04
        )
    template = make_filter(common, world, count, filter_type=kind)
    template.capability_projection = kind is not PolyCBF
    template.shapes[1] = Rectangle(0.61, 0.27)
    template.drives[1].parameters = replace(template.drives[1].parameters, b_v=0.8, b_omega=1.2)
    rng = np.random.default_rng(813)
    states = [
        State(*rng.uniform(-3, 3, 2), rng.uniform(-math.pi, math.pi), 0.2, 0.05)
        for _ in range(count)
    ]
    # Exact parallel heading, a near-wall negative h and a degenerate hold box.
    states[0], states[1] = State(-1, 0.62, 0, 0.3, 0.0), State(1, 0.3, math.pi, 0, 0)
    modes = [MotionMode.CRUISE] * count
    modes[1] = MotionMode.YIELD_HOLD
    priorities = {(i, j): float(rng.uniform()) for i in range(count) for j in range(i + 1, count)}
    monkeypatch.setattr(acceleration, "ENABLED", False)
    expected = template.constraints(states, modes, priorities)
    monkeypatch.setattr(acceleration, "ENABLED", True)
    actual = template.constraints(states, modes, priorities)
    assert_snapshot_close(actual, expected)


def test_compiled_oracle_preserves_penetration_contact_and_all_map_obstacles(monkeypatch):
    rng = np.random.default_rng(814)
    first, second = rng.uniform(-15, 15, (2, 150, 3))
    first[:3], second[:3] = [0, 0, 0], [[1, 0, 0], [1 - 1e-10, 0, 0], [1 + 1e-10, 0, 0]]
    shape = Rectangle()
    maps = [
        CorridorWorld(-4, 4, 1.6, -3.2, 0.8, 1.5),
        IntersectionWorld(4, 3.6),
        WarehouseWorld(bay_length=2.6),
    ]
    monkeypatch.setattr(acceleration, "ENABLED", False)
    expected = rectangle_distance(first, second, shape, shape)
    walls = [world.wall_clearances(first, shape) for world in maps]
    monkeypatch.setattr(acceleration, "ENABLED", True)
    np.testing.assert_allclose(
        rectangle_distance(first, second, shape, shape), expected, rtol=0, atol=1e-14
    )
    for world, reference in zip(maps, walls, strict=True):
        np.testing.assert_allclose(
            world.wall_clearances(first, shape), reference, rtol=0, atol=1e-14
        )


@pytest.mark.parametrize("solver", [LexicographicQP(), SingleStagePenaltyQP(penalty=300.0)])
def test_piecewise_objective_matches_reference_on_conflicting_and_degenerate_boxes(
    monkeypatch, solver
):
    rng = np.random.default_rng(815)
    for kind in range(18):
        low, high = np.array([-0.8, -0.7]), np.array([0.9, 0.6])
        if kind % 3 == 1:
            high[0] = low[0]
        elif kind % 3 == 2:
            high = low.copy()
        box = InputBox(low, high)
        normals, offsets = rng.normal(size=(7, 2)), rng.normal(size=7)
        rows = [
            AffineConstraint(n, b, str(i), "parallel" if i % 2 else "wall")
            for i, (n, b) in enumerate(zip(normals, offsets, strict=True))
        ]
        clf = CLFConstraint([0.2, -0.3], 0.25)
        nominal = rng.normal(size=2)
        monkeypatch.setattr(acceleration, "ENABLED", False)
        reference = solver.solve(nominal, box, rows, clf=clf)
        monkeypatch.setattr(acceleration, "ENABLED", True)
        actual = solver.solve(nominal, box, rows, clf=clf)
        assert actual.tier == reference.tier and actual.labels == reference.labels
        np.testing.assert_allclose(actual.control, reference.control, rtol=0, atol=2e-9)
        assert actual.objective == pytest.approx(reference.objective, rel=1e-11, abs=2e-9)


def test_replacing_cached_rows_changes_the_qp_and_guard_residuals():
    from python_sim.core._constraint_rows import PackedRows, minimum_residuals

    solver, box = LexicographicQP(), InputBox([-1, -1], [1, 1])
    rows = PackedRows([AffineConstraint([1, 0], 0, "first")])
    np.testing.assert_allclose(solver.solve([0, 0], box, rows).control, [0, 0], atol=1e-12)
    rows[0] = AffineConstraint([1, 0], -0.4, "replacement")
    solution = solver.solve([0, 0], box, rows)
    np.testing.assert_allclose(solution.control, [0.4, 0], atol=1e-12)
    np.testing.assert_allclose(minimum_residuals([rows], [[0, 0]]), [-0.4], atol=1e-12)
    assert solution.labels == ("replacement",)
    rows.clear()
    np.testing.assert_allclose(solver.solve([0, 0], box, rows).control, [0, 0], atol=1e-12)
    assert minimum_residuals([rows], [[0, 0]])[0] == math.inf


def test_lazy_snapshot_rows_preserve_slice_edits_ordering_and_solver_results(monkeypatch):
    from python_sim.core._constraint_rows import minimum_residuals, row_arrays, row_labels

    monkeypatch.setattr(acceleration, "ENABLED", True)
    controller = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6), 2)
    snapshot = controller.constraints(
        [State(-1, -0.3, 0), State(1, 0.3, math.pi)], [MotionMode.CRUISE] * 2
    )
    rows, box = snapshot.rows[0], InputBox([-1, -1], [1, 1])
    controller.solver.solve([0, 0], box, rows)  # warm numeric arrays before editing
    rows[:] = [AffineConstraint([1, 0], -0.4, "x"), AffineConstraint([0, 1], 0, "y")]
    expected = list(rows)
    for operation in ("insert", "reverse", "sort", "delete", "repeat", "clear"):
        if operation == "insert":
            row = AffineConstraint([-1, 0], 0.8, "cap")
            rows.insert(1, row)
            expected.insert(1, row)
        elif operation == "reverse":
            rows.reverse()
            expected.reverse()
        elif operation == "sort":
            rows.sort(key=lambda row: row.label)
            expected.sort(key=lambda row: row.label)
        elif operation == "delete":
            del rows[1:2]
            del expected[1:2]
        elif operation == "repeat":
            rows *= 2
            expected *= 2
        else:
            rows.clear()
            expected.clear()
        for actual, reference in zip(row_arrays(rows), row_arrays(expected), strict=True):
            np.testing.assert_array_equal(actual, reference)
        assert row_labels(rows) == tuple(row.label for row in expected)
        actual = controller.solver.solve([0, 0], box, rows)
        reference = controller.solver.solve([0, 0], box, expected)
        np.testing.assert_array_equal(actual.control, reference.control)
        np.testing.assert_array_equal(
            minimum_residuals([rows], [[0, 0]]), minimum_residuals([expected], [[0, 0]])
        )


@pytest.mark.parametrize("has_clf", [False, True])
def test_compiled_tier_one_matches_reference_with_interior_and_boundary_optima(
    monkeypatch, has_clf
):
    from python_sim.core.lexicographic_hocbf_qp import QPParameters

    solver = LexicographicQP(QPParameters(control_weights=(2, 1)))
    rng = np.random.default_rng(819)
    for case in range(70):
        normals = rng.normal(size=(9, 2))
        offsets = rng.uniform(0, 2, 9)  # origin is feasible, some optima bind safety rows
        if case % 7 == 0:
            offsets[0] = 0.0
        rows = [
            AffineConstraint(a, b, str(i))
            for i, (a, b) in enumerate(zip(normals, offsets, strict=True))
        ]
        box = InputBox([-0.8, -0.7], [0.9, 0.6])
        nominal = rng.normal(size=2)
        clf = CLFConstraint(rng.normal(size=2), rng.uniform(-1, 1)) if has_clf else None
        monkeypatch.setattr(acceleration, "ENABLED", False)
        reference = solver.solve(nominal, box, rows, clf=clf)
        monkeypatch.setattr(acceleration, "ENABLED", True)
        actual = solver.solve(nominal, box, rows, clf=clf)
        assert actual.tier == reference.tier == 1
        np.testing.assert_allclose(actual.control, reference.control, atol=2e-10, rtol=1e-10)
        assert actual.objective == pytest.approx(reference.objective, abs=2e-10, rel=1e-10)


@pytest.mark.parametrize("oracle", [False, True])
def test_all_pair_minima_keep_dense_samples_and_broadcast_stationary_poses(oracle):
    from python_sim.benchmarks.world import pair_minima
    from python_sim.core._rectangle_distance import rectangle_distance_relative

    distance = rectangle_distance if oracle else rectangle_distance_relative
    rng = np.random.default_rng(816)
    poses = list(rng.normal(size=(8, 5, 11, 3)))
    poses[0], poses[1] = poses[0][0, 0], poses[1][:1]
    shapes = [Rectangle()] * 8
    actual = pair_minima(poses, shapes, distance)
    for (i, j), values in actual.items():
        qi, qj = np.broadcast_arrays(poses[i], poses[j])
        expected = np.min(distance(qi, qj, shapes[i], shapes[j]), axis=-1)
        np.testing.assert_array_equal(values, np.broadcast_to(expected, (5,)))


def test_fixed_directional_derivative_matches_full_hessian_contraction():
    from python_sim.core._jit_fixed_geometry import fixed_directional, fixed_frames, fixed_jet

    rng = np.random.default_rng(817)
    for _ in range(120):
        dx, dy, theta, other = rng.uniform(-5, 5, 4)
        velocity = rng.uniform(-1, 1, 3)
        frames = fixed_frames(theta, other, 0.5, 0.3, 1.3, 0.4, 0.02)
        jet = fixed_jet(dx, dy, frames, 0.001, 100.0, 0.02)
        value = fixed_directional(dx, dy, frames, 0.001, 100.0, 0.02, *velocity)
        hessian = np.array(
            [[jet[4], jet[5], jet[6]], [jet[5], jet[7], jet[8]], [jet[6], jet[8], jet[9]]]
        )
        np.testing.assert_allclose(value[:4], jet[:4], atol=2e-12, rtol=1e-12)
        assert value[4] == pytest.approx(velocity @ hessian @ velocity, abs=2e-10, rel=2e-10)


@pytest.mark.parametrize("with_guidance", [False, True])
@pytest.mark.parametrize("gain", [0.0, 1.6])
def test_compiled_fleet_nominal_matches_goal_lane_circulation_and_hold(
    monkeypatch, with_guidance, gain
):
    from python_sim.benchmarks.fleet import fleet_nominal
    from python_sim.benchmarks.nominal import NominalParameters

    controller = make_filter(load_config()["common"], IntersectionWorld(4, 3.6), 8)
    rng = np.random.default_rng(818)
    states = [State(*row) for row in rng.uniform(-0.4, 0.4, (8, 5))]
    goals = rng.uniform(-3, 3, (8, 3))
    goals[0, :2] = states[0].q[:2] + 0.01  # terminal heading alignment
    states[1] = states[2]  # coincident centres have zero circulation
    modes = [MotionMode.CRUISE] * 6 + [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    guidance = (rng.normal(size=(8, 2)), [True, False] * 4) if with_guidance else None
    parameters = NominalParameters(circulation_gain=gain)
    monkeypatch.setattr(acceleration, "ENABLED", False)
    expected = fleet_nominal(controller, states, goals, modes, parameters, 0.35, pairs, guidance)
    monkeypatch.setattr(acceleration, "ENABLED", True)
    actual = fleet_nominal(controller, states, goals, modes, parameters, 0.35, pairs, guidance)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("geometry_kind", [0, 1, 2])
def test_ordinary_workspace_reuse_matches_fresh_boxes_priorities_and_parameters(geometry_kind):
    from python_sim._compiled_constraints import OrdinaryConstraintWorkspace, constraints

    kinds = [DistributedSafetyFilter, DiskHOCBF, PolyCBF]
    controller = make_filter(
        load_config()["common"],
        CorridorWorld(-8, 8, 1.6, -3.2, 0.8, 1.5),
        3,
        filter_type=kinds[geometry_kind],
    )
    states = np.tile(
        [[-4.0, -0.42, 0, 0, 0], [1.0, 0.35, math.pi, 0, 0], [4.0, 0.1, 0, 0.2, 0.01]],
        (5, 1, 1),
    )
    states[:, 2, 0] += np.arange(5) * 0.003
    lower, upper, controls = np.full((5, 3, 2), -0.9), np.full((5, 3, 2), 0.8), np.zeros((5, 3, 2))
    # Identical states still need different robust margins and capability boxes.
    lower[2:, 0], upper[2:, 0] = -0.1, 0.2
    priorities = {(0, 1): 0.1, (0, 2): 0.7, (1, 2): 0.4}

    def evaluate(workspace=None):
        return constraints(
            controller, states, lower, upper, controls, priorities, geometry_kind=geometry_kind, workspace=workspace
        )

    evaluate()  # populate the controller-owned buffers
    for change in range(9):
        if change == 0:
            states[:] = states[-1]  # also exercise reuse inside the batch
            priorities[0, 1] = 0.9
        elif change == 1:
            lower, upper = np.full_like(lower, -0.05), np.full_like(upper, 0.15)
        elif change == 2:
            controller.geometry = replace(controller.geometry, epsilon_d=0.002)
        elif change == 3:
            controller.drives[0].parameters = replace(controller.drives[0].parameters, b_v=0.8)
        elif change == 4:
            controller.shapes[0] = Rectangle(0.52, 0.28)
        elif change == 5:
            controller.braking = replace(controller.braking, eta=0.85)
        elif change == 6:
            controller.parallel = replace(controller.parallel, k_omega=1.3)
            controller.enforce_parallel = False
        elif change == 7:
            controller.robustness = replace(
                controller.robustness, gain_error=(0.01, 0.02), drift_error=0.03
            )
            controller.capability_projection = False
        else:
            states[0, 1, 0] += 1e-10  # no approximate state matching
        cached = evaluate()
        fresh = evaluate(OrdinaryConstraintWorkspace())
        for field in ("normals", "offsets", "active", "minimum_wall_h", "minimum_wall_psi1"):
            np.testing.assert_array_equal(getattr(cached, field), getattr(fresh, field))
        for pair in cached.pair_evaluations:
            for aa, bb in zip(
                cached.pair_evaluations[pair], fresh.pair_evaluations[pair], strict=True
            ):
                np.testing.assert_array_equal(aa, bb)
        for k in range(len(states)):
            assert_snapshot_close(cached.materialize(k), fresh.materialize(k))
