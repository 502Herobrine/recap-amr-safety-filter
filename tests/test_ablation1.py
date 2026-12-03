"""Single-factor removal, backup consistency, and moving-boundary witnesses."""

import json
import math

import numpy as np
import pytest

from python_sim.backup import BackupAdmissionChecker
from python_sim.benchmarks._parallel_diagnostics import audit_diagnostics
from python_sim.benchmarks.exp1_comparison import (
    ABLATION_METHODS,
    ABLATION_PROTOCOL,
    run_comparison,
)
from python_sim.benchmarks.parallel_boundary import (
    DEFAULT_PROTOCOL,
    audit_trial,
    fixed_cases,
    moving_boundary_counterexample,
    run_boundary,
)
from python_sim.benchmarks.stage_one import ExperimentResult, load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State


def test_ablation_removes_parallel_rows_and_their_capacity_domain_only():
    config = load_config()
    world = CorridorWorld(-4, 4, 1.6)
    full = make_filter(config["common"], world)
    ablated = make_filter(config["common"], world, enforce_parallel=False)
    for theta in (0, 0.04, -0.04):
        states = [State(-0.6, 0.42, theta, 0.3, 0.09), State(0.6, -0.42, math.pi, 0.2, -0.1)]
        modes = [MotionMode.CRUISE] * 2
        a, b = full.constraints(states, modes), ablated.constraints(states, modes)
        assert sum(a.parallel_counts) > 0 and not any(b.parallel_counts)
        for box_a, box_b, rows_a, rows_b in zip(a.boxes, b.boxes, a.rows, b.rows, strict=True):
            np.testing.assert_array_equal(box_a.lower, box_b.lower)
            np.testing.assert_array_equal(box_a.upper, box_b.upper)
            assert all(r.family != "parallel" for r in rows_b)
            for first, second in zip(
                [r for r in rows_a if r.family == "wall"],
                [r for r in rows_b if r.family == "wall"],
                strict=True,
            ):
                assert first.label == second.label and first.offset == second.offset
                np.testing.assert_array_equal(first.normal, second.normal)
        for key in ("minimum_wall_h", "minimum_wall_psi1", "minimum_wall_drift", "brake_inputs"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        pair = b.pairs[0, 1]
        np.testing.assert_array_equal(pair.gains, a.pairs[0, 1].gains)
        assert pair.drift == a.pairs[0, 1].drift
        allocation = b.allocations[0, 1]
        assert allocation.capacity_i == b.boxes[0].support(pair.gains[0]) - allocation.margin_i
        assert allocation.capacity_j == b.boxes[1].support(pair.gains[1]) - allocation.margin_j
        assert not allocation.parallel_box_fallback_i and not allocation.parallel_box_fallback_j
    with pytest.raises(ValueError, match="boolean"):
        make_filter(config["common"], world, enforce_parallel="false")


@pytest.mark.parametrize("pocket", [False, True])
def test_ablated_batch_and_scalar_backup_check_the_same_retained_rows(pocket):
    world = CorridorWorld(-4, 4, 1.6, -3.2, 0.8, 1.5) if pocket else CorridorWorld(-4, 4, 1.6)
    c = make_filter(load_config()["common"], world, enforce_parallel=False)
    states = [State(-1, 0.40, 0.03, 0.3, 0.08), State(2, 0, math.pi)]
    packed = BackupAdmissionChecker(c).assess(states)
    scalar = BackupAdmissionChecker(c, batch=False).assess(states)
    assert packed.accepted == scalar.accepted
    assert {(x.code, x.robot, x.label) for x in packed.issues} == {
        (x.code, x.robot, x.label) for x in scalar.issues
    }
    for name in ("states", "controls"):
        np.testing.assert_array_equal(packed.arrays[name], scalar.arrays[name])
    assert np.isnan(packed.arrays["minimum_parallel_residual"]).all()
    for k in range(len(packed.arrays["controls"])):
        snapshot = packed._checked[k]
        assert not any(snapshot.parallel_counts)
        assert all(r.family != "parallel" for rows in snapshot.rows for r in rows)


def test_moving_boundary_witness_has_feasible_main_rows_and_negative_full_derivative():
    protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    result = moving_boundary_counterexample(load_config(), protocol)
    expected = result["analytic_margin_derivative_rad_s2"]
    assert expected < 0 and result["full_coupled_residual"] == pytest.approx(expected, abs=1e-12)
    errors = [abs(r["margin_derivative_rad_s2"] - expected) for r in result["finite_differences"]]
    assert errors[-1] < 1e-5 and errors[-1] < errors[0] / 30
    assert result["full_filtered_net_acceleration"][1] < 0


def test_ablation_pair_entry_preserves_common_inputs_and_audits_deleted_rows(tmp_path):
    configuration = load_config()
    configuration["experiments"]["exp1"]["max_time"] = 0.04
    protocol = json.loads(ABLATION_PROTOCOL.read_text(encoding="utf-8"))
    protocol["seed_count"] = 1
    result = run_comparison(
        tmp_path, configuration=configuration, protocol=protocol, methods=ABLATION_METHODS
    )
    assert result["pilot"]["sample_size"] == 1
    assert result["pilot"]["method_order"] == list(ABLATION_METHODS)
    full, ablated = [ExperimentResult.load(tmp_path / "standard" / m) for m in ABLATION_METHODS]
    np.testing.assert_array_equal(
        full.arrays["nominal_controls"][0], ablated.arrays["nominal_controls"][0]
    )
    assert full.configuration["experiments"] == ablated.configuration["experiments"]
    ablated.arrays["constraint_label"][0] = "top:parallel+"
    with pytest.raises(ValueError, match="Executed rows"):
        audit_diagnostics(ablated, ablated.arrays["qp_controls"])


def test_boundary_grid_keeps_every_case_and_replays_actual_controls(tmp_path):
    configuration = load_config()
    protocol = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
    cases = fixed_cases(configuration, protocol)
    assert len(cases) == 27 and len({r["case_id"] for r in cases}) == 27
    protocol.update(
        wall_h_m=[0.005, 0.02], heading_rad=[0.0], omega_upper_fraction=[1.0], horizon_s=0.04
    )
    records = run_boundary(tmp_path, configuration=configuration, protocol=protocol)
    assert len(records) == 4
    with pytest.raises(ValueError, match="new or empty"):
        run_boundary(tmp_path, configuration=configuration, protocol=protocol)
    result = ExperimentResult.load(tmp_path / "boundary_001" / "ablation1")
    assert result.summary["control_steps"] == 2
    result.arrays["controls"][0, 0, 0] += 0.02
    with pytest.raises(AssertionError):
        audit_trial(result)
