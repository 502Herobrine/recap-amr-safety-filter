"""Real producer counts and JSON-safe domain/command evidence."""

from __future__ import annotations

import json
import math

import numpy as np

from python_sim import acceleration
from python_sim.benchmarks import fleet
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.decoupled_responsibility import allocate_row_group
from python_sim.core.execution_contract import SynchronousExecutionContract
from python_sim.core.single_factor_diagnostics import FactorDiagnostics, record_applied_input
from python_sim.core.smooth_sat_cbf import HOCBFEvaluation, iter_certified_pair_branches
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.core.types import AffineConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES
from tests.test_single_factor_ablation import _controller, _rows_equal


def test_plain_rectangle_diagnostics_emit_real_schema_before_compiled_early_return(monkeypatch):
    from python_sim import _compiled_constraints

    controller = fleet.make_controller(
        {"clearance_budget": {}, "single_factor_diagnostics": True},
        CorridorWorld(-5, 5, 1.6),
        2,
        METHOD_FIXTURES["full_core"],
    )
    assert not controller.sampled_separation and not controller.corner_wall_cbf
    # run_trial applies this common option to the constructed owner before
    # its control loop; make_controller itself does not apply loop options.
    controller.collect_factor_diagnostics = True
    assert controller.collect_factor_diagnostics
    assert _compiled_constraints.supported(controller)
    # Exercise the dispatcher branch in both test backends. The original
    # Python path still emits and solves the actual physical rows.
    monkeypatch.setattr(acceleration, "ENABLED", True)

    def forbidden(*args, **kwargs):
        raise AssertionError("An enabled collector cannot take the unrecorded compiled return")

    monkeypatch.setattr(_compiled_constraints, "ordinary", forbidden)
    states = [State(-1, -0.2, 0, 0.1), State(1, 0.2, math.pi, 0.1)]
    modes = [MotionMode.CRUISE] * 2
    nominal = [
        drive.raw_control(state.nu, [0.1, 0.0])
        for drive, state in zip(controller.drives, states, strict=True)
    ]
    snapshot = controller.filter(states, modes, nominal)
    record = snapshot.single_factor_diagnostics
    assert record["schema"] == "single_factor_diagnostics_v1"
    assert len(record["actual_domains"]) == len(record["execution"]) == 2
    assert all(domain["rows"] for domain in record["actual_domains"])
    for robot, (domain, solution) in enumerate(
        zip(record["actual_domains"], snapshot.solutions, strict=True)
    ):
        assert len(domain["rows"]) == len(snapshot.rows[robot])
        np.testing.assert_array_equal(record["execution"][robot]["control"], solution.control)
        assert record["execution"][robot]["tier"] == solution.tier
        for actual, saved in zip(snapshot.rows[robot], domain["rows"], strict=True):
            np.testing.assert_array_equal(saved["normal"], actual.normal)
            assert saved["offset"] == actual.offset
    json.loads(json.dumps(record, allow_nan=False))


def test_plain_rectangle_default_preserves_compiled_ordinary_return(monkeypatch):
    from python_sim import _compiled_constraints

    controller = fleet.make_controller(
        {"clearance_budget": {}},
        CorridorWorld(-5, 5, 1.6),
        2,
        METHOD_FIXTURES["full_core"],
    )
    assert not controller.collect_factor_diagnostics
    assert _compiled_constraints.supported(controller)
    monkeypatch.setattr(acceleration, "ENABLED", True)
    sentinel = object()
    calls = []

    def captured(*args):
        calls.append(args)
        return sentinel

    monkeypatch.setattr(_compiled_constraints, "ordinary", captured)
    states = [State(-1, -0.2, 0, 0.1), State(1, 0.2, math.pi, 0.1)]
    assert controller.constraints(states, [MotionMode.CRUISE] * 2) is sentinel
    assert len(calls) == 1 and calls[0][0] is controller


def test_generator_records_rejected_nonrotating_group_before_any_selection():
    controller = _controller()
    diagnostics = FactorDiagnostics(controller, 0)
    states = [State(-0.75, 0, 0.02, 0.35), State(0.75, 0, math.pi + 0.02, 0.35)]
    branches = list(
        iter_certified_pair_branches(
            states, controller.shapes, controller.drives,
            controller.geometry, controller.braking, walls=controller.walls,
            include_sat=False, diagnostics=diagnostics, diagnostic_key="pair:0:1",
        )
    )
    generated = diagnostics.records["braking_candidates"]
    assert [row["label"] for row in generated] == ["tangent", "normal"]
    assert sum(row["generated_rows"] for row in generated) == 32
    assert generated[0]["state_admitted"] and not generated[1]["state_admitted"]
    assert [row.label for row in branches] == ["tangent"]
    assert not any(row["adopted"] for row in generated)
    assert all(row["domain_attempts"] == [] for row in generated)
    json.dumps(diagnostics.records, allow_nan=False)


def test_empty_actual_domain_and_infinite_support_interval_have_explicit_json_evidence():
    controller = _controller(static_capability_domain=False)
    diagnostics = FactorDiagnostics(controller, 0)
    box = InputBox([-1, -1], [1, 1])
    impossible = AffineConstraint([0, 0], -1, "wall:impossible", "wall")
    row = HOCBFEvaluation(1, 0, 0, 1, 0, np.zeros((2, 2)))
    group, admitted, _, _ = allocate_row_group(
        [row], box, box, static_i=[impossible], capability_i=[], capability_j=[],
        diagnostics=diagnostics,
    )
    assert not admitted and group[0].interval.feasible
    record = diagnostics.records["allocation_groups"][0]
    assert record["actual_prefix"][0][0]["label"] == impossible.label
    assert record["capability_prefix"][0] == []
    step = record["steps"][0]
    assert step["actual_capacity"][0] is None
    assert step["capacity"] == [0.0, 0.0]
    assert step["actual_polygons_before"][0] == []
    assert step["capability_polygons_before"][0] != []
    assert not step["actual_admitted"] and step["interval_feasible"]
    assert step["interval"] == [
        {"value": None, "status": "negative_infinity"},
        {"value": None, "status": "positive_infinity"},
    ]
    json.loads(json.dumps(diagnostics.records, allow_nan=False))


def test_filter_diagnostics_preserve_rows_and_controls_and_bind_wall_and_allocation_evidence():
    states = [State(-1, -0.2, 0, 0.1), State(1, 0.2, math.pi, 0.1)]
    modes = [MotionMode.CRUISE] * 2
    first = _controller()
    second = _controller()
    second.collect_factor_diagnostics = True
    nominal = [drive.raw_control(state.nu, [1, 0.1]) for drive, state in zip(first.drives, states, strict=True)]
    contract = SynchronousExecutionContract((0, 0), (0.0, 0.0), (0.0, 0.0), (0.02, 0.02))
    original = first.filter(states, modes, nominal, execution_contract=contract)
    captured = second.filter(states, modes, nominal, execution_contract=contract)
    assert original.single_factor_diagnostics is None
    for old, new in zip(original.rows, captured.rows, strict=True):
        _rows_equal(old, new)
    np.testing.assert_array_equal(
        [row.control for row in original.solutions], [row.control for row in captured.solutions]
    )
    record = captured.single_factor_diagnostics
    assert record["schema"] == "single_factor_diagnostics_v1"
    assert record["counts"]["wall_generated_braking_rows"] == 4 * len(second.walls) * 2
    assert len(record["wall_groups"]) == len(second.walls) * 2
    assert record["counts"]["nonrotating_generated_candidates"] == 2
    assert record["counts"]["nonrotating_generated_rows"] == 32
    assert [row["label"] for row in record["braking_candidates"] if row["nonrotating"]] == [
        "tangent", "normal",
    ]
    assert len(record["execution"]) == 2
    assert record["allocation_groups"]
    for group in record["allocation_groups"]:
        assert group["actual_prefix"] == group["capability_prefix"]
        for step in group["steps"]:
            assert step["actual_polygons_before"] == step["capability_polygons_before"]
            assert step["capacity"] == step["actual_capacity"]
    for wall in record["wall_groups"]:
        by_label = {row.label: row for row in captured.rows[wall["robot"]]}
        assert wall["generated_braking_rows"] == len(wall["braking_rows"]) == 4
        for row in wall["braking_rows"]:
            actual = by_label[row["label"]]
            np.testing.assert_array_equal(row["normal"], actual.normal)
            assert row["offset"] == actual.offset
        for row in wall["tight_rows"]:
            actual = by_label[row["label"]]
            residual = actual.residual(captured.solutions[wall["robot"]].control)
            assert row["residual"] == residual
            assert abs(residual) <= row["tight_tolerance"]
    proposed = [row["control"][:] for row in record["execution"]]
    actual = np.zeros((2, 2))
    actual_net = [
        drive.net_acceleration(state, raw)
        for drive, state, raw in zip(second.drives, states, actual, strict=True)
    ]
    state_values = np.array([state.as_array() for state in states])
    record_applied_input(
        record, actual, actual_net, "backup", truth_states=state_values,
        observed_states=state_values,
    )
    assert [row["control"] for row in record["execution"]] == proposed
    assert record["actual_execution"]["control_source"] == "backup"
    np.testing.assert_array_equal(record["actual_execution"]["raw_controls"], actual)
    np.testing.assert_array_equal(record["actual_execution"]["net_accelerations"], actual_net)
    for residual in record["actual_execution"]["row_residuals"]:
        row = next(row for row in captured.rows[residual["robot"]] if row.label == residual["label"])
        assert residual["residual"] == row.residual(actual[residual["robot"]])
        assert residual["residual_unit"] == ("rad/s^2" if row.family == "parallel" else "m/s^2")
    json.loads(json.dumps(record, allow_nan=False))


def test_saved_recovery_generation_adoption_and_domain_counts_are_recorded_from_producers():
    from tests.pair_recovery_fixture import pair_recovery_fixture as _fixture

    controller, states, modes, priorities = _fixture("full_local_static_local")
    original = controller.constraints(states, modes, priorities, observation_epoch=0)
    controller.collect_factor_diagnostics = True
    recorded = controller.constraints(states, modes, priorities, observation_epoch=0)
    for old, new in zip(original.rows, recorded.rows, strict=True):
        _rows_equal(old, new)
    record = recorded.single_factor_diagnostics
    assert record["counts"]["nonrotating_generated_candidates"] > 0
    recovery = [row for row in record["braking_candidates"] if row["entity"] == "pair:1:2" and row["label"] == "frozen_axis:0"]
    assert len(recovery) == 1
    assert recovery[0]["generated_rows"] == 16
    assert recovery[0]["state_admitted"] and recovery[0]["adopted"]
    assert any(attempt["admitted"] for attempt in recovery[0]["domain_attempts"])
    assert len(recovery[0]["adopted_rows"]) == 32
    assert record["execution"] is None
    json.loads(json.dumps(record, allow_nan=False))


def test_disabled_generator_has_zero_generation_and_actual_skip_events():
    controller = _controller(nonrotating_braking_candidates=False)
    controller.collect_factor_diagnostics = True
    states = [State(-1, -0.2, 0, 0.1), State(1, 0.2, math.pi, 0.1)]
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 2, observation_epoch=0)
    record = snapshot.single_factor_diagnostics
    assert record["counts"]["nonrotating_generated_rows"] == 0
    assert record["disabled_producers"] == [
        {"entity": "pair:0:1", "factor": "nonrotating_braking_candidates", "stage": "tangent_normal_braking_generator"}
    ]
