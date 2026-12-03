"""Native result decoding, units and immutable candidate/physical separation."""

import json
from copy import deepcopy

import pytest
from distributed_controller.native_runtime import CONTROL_NS
from distributed_controller.native_session import NativeTaskSession
from distributed_controller.native_validation import NativeCandidateCollector, audit_native_report
from native_task_fixture import (
    ORIGIN,
    ROOT,
    configuration,
    fake_dmpc_factory,
    save_case,
    source_states,
)

from python_sim.dynamics.diff_drive_2nd_order import State


@pytest.fixture(scope="module")
def full_report():
    config = configuration()
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN, seed=7)
    collector = NativeCandidateCollector(session)
    collector.append(session.observe(ORIGIN, source_states(config), ORIGIN))
    report = collector.report()
    save_case("full_native_candidate_report", report)
    return report, collector.binding


def test_actual_qp_report_retains_rows_clf_boxes_and_cannot_claim_physics(full_report):
    report, binding = full_report
    assert report["candidate_contract_passed"]
    assert audit_native_report(report, binding) == {
        "schema_valid": True,
        "candidate_contract_passed": True,
        "physical_passed": False,
        "error": None,
    }
    assert not report["physical_passed"] and not report["physical_execution_verified"]
    assert not any(report["physical_gates"].values())
    record = report["records"][0]
    assert all(v is None for v in record["transport"].values())
    assert len(record["native"]["robots"]) == 2
    for robot in record["native"]["robots"]:
        assert robot["rows"] and "clf" in robot
        assert all(row["unit"] in ("m/s^2", "rad/s^2") for row in robot["rows"])
        assert all(
            row["residual"] == pytest.approx(row["solver_residual"], abs=1e-12)
            for row in robot["rows"]
        )
    assert "native_planning_budget_retained" not in report["required_gates"]
    assert binding["protocol"]["required_clearance_m"] == 0.020


@pytest.fixture(scope="module")
def poly_report():
    config = configuration("poly_cbf")
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    collector.append(session.observe(ORIGIN, source_states(config), ORIGIN))
    report = collector.report()
    save_case("poly_native_candidate_report", report)
    return report, collector.binding


@pytest.fixture(scope="module")
def partial_local_report():
    """Retain one current real local QP followed by an explicit synthetic failure."""
    config = configuration()
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)

    class FailedSecondLocal:
        def solve(self, *args):
            raise RuntimeError("synthetic second local failure")

    session.local_filters = (session.local_filters[0], FailedSecondLocal())
    collector = NativeCandidateCollector(session)
    step = session.observe(ORIGIN, source_states(config), ORIGIN)
    collector.append(step)
    report = collector.report()
    save_case("partial_local_computation_failure", report)
    return report, collector.binding, step


def coordinated_qp_tamper(original, change):
    """Coordinate fields around current actual QP output, without external bytes."""
    from distributed_controller.fleet_policy import NominalContext

    report = deepcopy(original)
    record = report["records"][0]
    context = NominalContext.from_common(report["binding"]["config"]["common"])
    for i, robot in enumerate(record["native"]["robots"]):
        if change == "enlarged_raw_and_net_boxes":
            state, drive = State(*record["observation"]["observed_states"][i]), context.drives[i]
            for key, delta in (("lower", -3), ("upper", 3)):
                bound = [value + delta for value in robot["raw_box"][key]]
                robot["raw_box"][key] = bound
                robot["net_box"][key] = drive.net_acceleration(state, bound).tolist()
        elif change == "removed_all_native_rows":
            robot["rows"] = []
            robot["native_row_count"] = 0
            robot["native_solution_labels"] = []
            robot["native_maximum_slack"] = 0
        elif change == "replaced_native_rows":
            for j, row in enumerate(robot["rows"]):
                row.update(
                    {
                        "row_index": j,
                        "label": f"fabricated_wall_{j}",
                        "family": "wall",
                        "normal": [0, 0],
                        "offset": 1,
                        "residual": 1,
                        "solver_residual": 1,
                        "slack": 0,
                        "unit": "m/s^2",
                    }
                )
            robot["native_row_count"] = len(robot["rows"])
            robot["native_solution_labels"] = [row["label"] for row in robot["rows"]]
            robot["native_maximum_slack"] = 0
        else:
            raise ValueError(f"Unknown coordinated QP mutation: {change}")
    return report


def test_poly_report_has_native_qp_rows_and_no_full_sqrt_gate(poly_report):
    report, binding = poly_report
    assert report["candidate_contract_passed"]
    assert "full_braking_fields_finite" not in report["required_gates"]
    assert audit_native_report(report, binding)["schema_valid"]
    assert all(
        "parallel" not in [r["family"] for r in robot["rows"]]
        for robot in report["records"][0]["native"]["robots"]
    )


def test_synthetic_dmpc_report_keeps_all_categories_round_hold_and_fallback(monkeypatch):
    fake_dmpc_factory(monkeypatch, rejected=True)
    config = configuration("dmpc")
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    for k in range(6):
        epoch = ORIGIN + k * CONTROL_NS
        collector.append(session.observe(epoch, source_states(config), epoch))
    report = collector.report()
    assert report["candidate_contract_passed"]
    assert audit_native_report(report, collector.binding)["schema_valid"]
    assert report["binding"]["protocol"]["planning_budget_s"] == 0.1
    assert report["binding"]["protocol"]["hold_budget_s"] == 0.02
    assert "full_braking_fields_finite" not in report["required_gates"]
    assert "qp_relaxed_rows_and_clf_retained" not in report["required_gates"]
    for record in report["records"]:
        metrics = record["native"]["native_metrics"]
        assert all(d["attempted"]["dynamics_position_m"] == 0.009 for d in metrics["diagnostics"])
        assert all(len(d["applied"]) == 11 for d in metrics["diagnostics"])
        assert all(
            robot["native_tier"] == 2 and "rows" not in robot
            for robot in record["native"]["robots"]
        )
        assert not record["physical_execution_verified"]
    assert not report["physical_passed"]
    save_case(
        "synthetic_dmpc_candidate_report",
        {
            "source_fixture": "fake native filter; no OCP, plant or performance evidence",
            "report": report,
        },
    )


@pytest.mark.parametrize(
    "change",
    [
        "method",
        "backend",
        "task",
        "binding_version",
        "audit_15mm",
        "physical_pass",
        "physical_bool",
        "physical_gate",
        "transport_apply",
        "transport_publish",
        "missing_gate",
        "gate_int",
        "gate_duplicate",
        "native_raw",
        "native_net",
        "raw_box",
        "row_residual",
        "row_slack",
        "row_unit",
        "clf_residual",
        "noise_active_int",
        "noise_values",
        "source_epoch",
        "policy_raw",
        "policy_modes",
        "record_version",
        "native_tier_bool",
        "missing_native_rows",
    ],
)
def test_qp_report_rejects_changed_bindings_units_data_gates_and_physical_upgrade(
    full_report, change
):
    original, binding = full_report
    report = deepcopy(original)
    record = report["records"][0]
    robot = record["native"]["robots"][0]
    if change == "method":
        report["binding"]["method"]["name"] = "poly_cbf"
    elif change == "backend":
        report["binding"]["backend"] = "native_dmpc_owner"
    elif change == "task":
        report["binding"]["task"]["goals"][0][0] = 8
    elif change == "binding_version":
        report["binding"]["configuration_version"] += 1
    elif change == "audit_15mm":
        report["binding"]["protocol"]["required_clearance_m"] = 0.015
    elif change == "physical_pass":
        report["physical_passed"] = True
    elif change == "physical_bool":
        report["physical_execution_verified"] = 0
    elif change == "physical_gate":
        report["physical_gates"][next(iter(report["physical_gates"]))] = True
    elif change == "transport_apply":
        record["transport"]["applied_epoch_ns"] = ORIGIN
    elif change == "transport_publish":
        record["transport"]["published_net_controls"] = record["candidate_net_controls"]
    elif change == "missing_gate":
        del report["gates"]["native_boxes_respected"]
    elif change == "gate_int":
        report["gates"]["native_boxes_respected"] = 1
    elif change == "gate_duplicate":
        report["required_gates"].append(report["required_gates"][0])
    elif change == "native_raw":
        robot["computed_raw_control"][0] += 0.1
    elif change == "native_net":
        robot["computed_net_control"][0] += 0.1
    elif change == "raw_box":
        robot["raw_box"]["lower"] = [9, 9]
    elif change == "row_residual":
        robot["rows"][0]["solver_residual"] += 0.1
    elif change == "row_slack":
        robot["rows"][0]["slack"] = -1
    elif change == "row_unit":
        robot["rows"][0]["unit"] = "mm"
    elif change == "clf_residual":
        robot["clf"]["residual"] += 0.1
    elif change == "noise_active_int":
        record["observation"]["noise_active"] = 0
    elif change == "noise_values":
        record["observation"]["injected_states"][0][0] += 0.1
    elif change == "source_epoch":
        record["source_epoch_ns"] += 1
    elif change == "policy_raw":
        record["policy"]["raw_nominal_controls"][0][0] += 0.1
    elif change == "policy_modes":
        record["policy"]["effective_modes"][0] = "YIELD_HOLD"
    elif change == "record_version":
        record["configuration_version"] += 1
    elif change == "native_tier_bool":
        robot["native_tier"] = True
    elif change == "missing_native_rows":
        del robot["rows"]
    audit = audit_native_report(report, binding)
    assert not audit["schema_valid"] and not audit["physical_passed"], (change, audit)
    save_case(f"rejected_qp_tamper_{change}", {"change": change, "report": report, "audit": audit})


@pytest.mark.parametrize(
    "change",
    [
        "round_gate",
        "hold_gate",
        "round_budget",
        "hold_budget",
        "native_parameter",
        "category",
        "category_unit",
        "accepted_int",
        "physical_metric",
        "hold_as_round",
    ],
)
def test_dmpc_report_rejects_removed_budgets_categories_and_wrong_native_semantics(
    monkeypatch, change
):
    fake_dmpc_factory(monkeypatch)
    config = configuration("dmpc")
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    for k in range(2):
        epoch = ORIGIN + k * CONTROL_NS
        collector.append(session.observe(epoch, source_states(config), epoch))
    report = collector.report()
    binding = collector.binding
    record = report["records"][1 if change == "hold_as_round" else 0]
    metrics = record["native"]["native_metrics"]
    if change in ("round_gate", "hold_gate"):
        del report["gates"][
            "native_planning_budget_retained"
            if change == "round_gate"
            else "native_hold_budget_retained"
        ]
    elif change == "round_budget":
        metrics["native_round_deadline_s"] = 0.02
    elif change == "hold_budget":
        metrics["hold_deadline_s"] = 0.1
    elif change == "native_parameter":
        metrics["native_parameters"]["horizon_steps"] = 10
    elif change == "category":
        del metrics["diagnostics"][0]["applied"]["geometry_m"]
    elif change == "category_unit":
        metrics["diagnostics"][0]["applied"]["geometry_mm"] = metrics["diagnostics"][0][
            "applied"
        ].pop("geometry_m")
    elif change == "accepted_int":
        metrics["diagnostics"][0]["accepted"] = 1
    elif change == "physical_metric":
        metrics["physical_execution_verified"] = True
    else:
        metrics["replanning"] = True
    assert not audit_native_report(report, binding)["schema_valid"]
    save_case(
        f"rejected_dmpc_tamper_{change}",
        {"change": change, "report": report, "audit": audit_native_report(report, binding)},
    )


def test_rejected_source_is_preserved_in_the_denominator_and_has_no_candidate():
    config = configuration()
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    rejected = session.observe(ORIGIN + CONTROL_NS, source_states(config), ORIGIN + CONTROL_NS)
    collector.append(rejected)
    report = collector.report()
    assert len(report["records"]) == 1 and report["records"][0]["status"] == "rejected_gap"
    assert report["records"][0]["candidate_net_controls"] is None
    assert not report["candidate_contract_passed"] and not report["physical_passed"]
    assert audit_native_report(report, collector.binding)["schema_valid"]
    save_case("source_failure_candidate_report", report)


@pytest.mark.parametrize(
    "change",
    [
        "drop_middle",
        "policy_counter",
        "call_counter",
        "clock_bool",
        "removed_rows",
        "row_labels",
        "local_backend",
        "local_method",
        "local_timing",
        "policy_timing",
        "missing_clock",
        "missing_source_snapshot",
        "slack_unit",
    ],
)
def test_saved_qp_records_cannot_hide_missing_source_epochs_or_native_work(full_report, change):
    original, binding = full_report
    report = deepcopy(original)
    record = report["records"][0]
    robot = record["native"]["robots"][0]
    if change == "drop_middle":
        record["clock"]["before"]["expected_ns"] += CONTROL_NS
    elif change == "policy_counter":
        record["clock"]["after"]["policy_steps"] = 9
    elif change == "call_counter":
        record["clock"]["after"]["local_qp_calls"][0] = 9
    elif change == "clock_bool":
        record["clock"]["after"]["local_qp_calls"][0] = True
    elif change == "removed_rows":
        robot["rows"].clear()
    elif change == "row_labels":
        robot["rows"][0]["label"] = "relabelled"
    elif change == "local_backend":
        robot["native_metrics"]["backend"] = "native_dmpc_owner"
    elif change == "local_method":
        robot["native_metrics"]["method"] = "poly_cbf"
    elif change == "local_timing":
        robot["native_metrics"]["qp_seconds"] = -1
    elif change == "policy_timing":
        record["timing"]["policy_seconds"] = 100
    elif change == "missing_clock":
        del record["clock"]
    elif change == "missing_source_snapshot":
        del record["source_snapshot"]
    else:
        robot["native_maximum_slack_unit"] = "mm"
    audit = audit_native_report(report, binding)
    assert not audit["schema_valid"], (change, audit)
    save_case(
        f"rejected_work_tamper_{change}", {"change": change, "report": report, "audit": audit}
    )


def test_dmpc_trace_cannot_drop_an_intermediate_source_epoch(monkeypatch):
    fake_dmpc_factory(monkeypatch)
    config = configuration("dmpc")
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    for k in range(3):
        epoch = ORIGIN + k * CONTROL_NS
        collector.append(session.observe(epoch, source_states(config), epoch))
    report = collector.report()
    del report["records"][1]
    audit = audit_native_report(report, collector.binding)
    assert not audit["schema_valid"] and "clock transition" in audit["error"]
    save_case("rejected_dropped_source_record", {"report": report, "audit": audit})


@pytest.mark.parametrize("name", ["full_v3_core", "dmpc"])
def test_explicit_recovery_keeps_prior_fault_and_original_clock_in_report(monkeypatch, name):
    fake_dmpc_factory(monkeypatch)
    config = configuration(name)
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    states = source_states(config)
    collector.append(session.observe(ORIGIN, states, ORIGIN))
    collector.append(session.observe(ORIGIN + 2 * CONTROL_NS, states, ORIGIN + 2 * CONTROL_NS))
    session.recover(ORIGIN + 5 * CONTROL_NS)
    collector.append(session.observe(ORIGIN + 5 * CONTROL_NS, states, ORIGIN + 5 * CONTROL_NS))
    report = collector.report()
    assert audit_native_report(report, collector.binding)["schema_valid"]
    assert not report["candidate_contract_passed"] and not report["physical_passed"]
    assert report["records"][1]["source_snapshot"] == [list(s.as_array()) for s in states]
    assert report["records"][2]["clock"]["recovery_epoch_ns"] == ORIGIN + 5 * CONTROL_NS
    changed = deepcopy(report)
    del changed["records"][1]
    assert not audit_native_report(changed, collector.binding)["schema_valid"]
    save_case(f"recorded_original_recovery_{name}", report)


def test_second_local_failure_retains_first_computation_and_requires_full_fleet_brake(
    partial_local_report,
):
    report, binding, step = partial_local_report
    assert step.status == "native_call_failed" and len(step.local_steps) == 1
    assert step.candidate_net_controls is None and step.transport_brake_required
    assert len(report["records"][0]["native"]["robots"]) == 1
    assert report["records"][0]["clock"]["after"]["local_qp_calls"] == [1, 1]
    assert audit_native_report(report, binding)["schema_valid"]
    assert not report["candidate_contract_passed"] and not report["physical_passed"]


@pytest.mark.parametrize("method", ["full", "poly"])
@pytest.mark.parametrize(
    "change",
    ["enlarged_raw_and_net_boxes", "removed_all_native_rows", "replaced_native_rows"],
)
def test_current_actual_qp_rejects_coordinated_boxes_or_complete_rows(
    full_report, poly_report, method, change
):
    from distributed_controller.native_validation import _derive_gates

    original, binding = full_report if method == "full" else poly_report
    assert original["candidate_contract_passed"]
    report = coordinated_qp_tamper(original, change)
    expected = "raw input box" if change == "enlarged_raw_and_net_boxes" else "native QP rows"
    with pytest.raises(ValueError, match=expected):
        _derive_gates(report["records"], binding)
    audit = audit_native_report(report, binding)
    assert not audit["schema_valid"] and not audit["candidate_contract_passed"]
    assert expected in audit["error"]
    save_case(
        f"rejected_current_coordinated_{method}_{change}",
        {
            "change": change,
            "source_fixture": "current actual Full/Poly one-observation QP output; no external evidence dependency",
            "report": report,
            "audit": audit,
        },
    )


@pytest.mark.parametrize("method", ["full", "poly"])
@pytest.mark.parametrize(
    "change",
    ["enlarged_raw_and_net_boxes", "removed_all_native_rows", "replaced_native_rows"],
)
def test_preserved_coordinated_counterexamples_are_rejected_by_native_reconstruction(
    method, change
):
    path = (
        ROOT
        / "results/review_f1_resume_20261118/f2b_shared_task_collector_v1/counterexamples_v0"
        / f"{method}_{change}.json"
    )
    if not path.is_file():
        pytest.skip(
            "External saved development counterexample absent; current actual QP coordinated regression remains required"
        )
    data = path.read_bytes()
    counterexample = json.loads(data)
    assert counterexample["record_rehashed"] and counterexample["gates_rederived"]
    assert counterexample["audit"]["schema_valid"]
    assert counterexample["audit"]["candidate_contract_passed"]
    report = counterexample["report"]
    audit = audit_native_report(report, report["binding"])
    assert not audit["schema_valid"] and not audit["candidate_contract_passed"]
    expected = "raw input box" if change == "enlarged_raw_and_net_boxes" else "native QP rows"
    assert expected in audit["error"]
    save_case(
        f"fixed_coordinated_{method}_{change}",
        {
            "counterexample_path": path.relative_to(ROOT).as_posix(),
            "vulnerable_audit": counterexample["audit"],
            "fixed_audit": audit,
            "source_fixture": "preserved real short QP reports; offline decoder recheck, no new native execution",
        },
    )


@pytest.mark.parametrize("method", ["full", "poly"])
@pytest.mark.parametrize(
    "change", ["row_coefficients", "row_reorder", "barrier_values", "snapshot_interfaces"]
)
def test_rehashed_qp_metadata_must_match_the_actual_native_snapshot(
    full_report, poly_report, method, change
):
    original, binding = full_report if method == "full" else poly_report
    report = deepcopy(original)
    record = report["records"][0]
    robot = record["native"]["robots"][0]
    if change == "row_coefficients":
        row = robot["rows"][0]
        row["normal"] = [0, 0]
        row["offset"] = row["residual"] = row["solver_residual"] = 1
        row["slack"] = 0
        robot["native_maximum_slack"] = max(r["slack"] for r in robot["rows"])
    elif change == "row_reorder":
        robot["rows"].reverse()
        for j, row in enumerate(robot["rows"]):
            row["row_index"] = j
        robot["native_solution_labels"] = [row["label"] for row in robot["rows"]]
    elif change == "barrier_values":
        robot["barrier_fields"]["minimum_wall_h"] += 0.1
    else:
        robot["snapshot_interfaces"]["selected_branches"] = {"(0, 1)": "invented"}
    audit = audit_native_report(report, binding)
    assert not audit["schema_valid"] and not audit["candidate_contract_passed"]
    save_case(
        f"rejected_reconstructed_{method}_{change}",
        {"change": change, "report": report, "audit": audit},
    )


@pytest.mark.parametrize("method", ["full", "poly"])
def test_native_snapshot_audit_retains_local_call_semantics_without_optimizing(
    full_report, poly_report, monkeypatch, method
):
    from python_sim.baselines.poly_cbf import PolyCBF
    from python_sim.controller import DistributedSafetyFilter
    from python_sim.core.lexicographic_hocbf_qp import LexicographicQP

    report, binding = full_report if method == "full" else poly_report
    implementation = DistributedSafetyFilter if method == "full" else PolyCBF
    original = implementation.constraints
    calls = []

    def constraints(controller, *args, **kwargs):
        calls.append(kwargs.get("local_index"))
        return original(controller, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("An offline contract audit must not optimize")

    monkeypatch.setattr(implementation, "constraints", constraints)
    monkeypatch.setattr(LexicographicQP, "solve", forbidden)
    audit = audit_native_report(report, binding)
    assert audit["candidate_contract_passed"]
    assert calls == ([0, 1] if method == "full" else [None, None])
    save_case(f"offline_reconstruction_no_qp_{method}", {"audit": audit, "local_indices": calls})


@pytest.mark.parametrize("name", ["full_v3_core", "poly_cbf"])
@pytest.mark.parametrize("mode", ["YIELD_BRAKE", "YIELD_HOLD"])
def test_local_record_uses_the_original_stopping_or_hold_box(name, mode):
    from distributed_controller.fleet_policy import NominalContext

    config = configuration(name)
    speed, rate = (0.01, 0.01) if mode == "YIELD_BRAKE" else (0, 0)
    config["scenario"]["initial_states"] = [
        [*goal, speed, rate] for goal in config["scenario"]["goals"]
    ]
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    collector.append(session.observe(ORIGIN, source_states(config), ORIGIN))
    report = collector.report()
    assert report["records"][0]["policy"]["effective_modes"] == [mode, mode]
    assert audit_native_report(report, collector.binding)["candidate_contract_passed"]
    changed = deepcopy(report)
    record = changed["records"][0]
    context = NominalContext.from_common(collector.binding["config"]["common"])
    for i, robot in enumerate(record["native"]["robots"]):
        drive, state = context.drives[i], State(*record["observation"]["observed_states"][i])
        for key, sign in (("lower", -1), ("upper", 1)):
            net_bound = sign * drive.parameters.net_limits
            robot["net_box"][key] = net_bound.tolist()
            robot["raw_box"][key] = drive.raw_control(state.nu, net_bound).tolist()
    audit = audit_native_report(changed, collector.binding)
    assert not audit["schema_valid"] and "raw input box" in audit["error"]
    save_case(
        f"original_stopping_box_{name}_{mode.lower()}",
        {"report": report, "expanded_report": changed, "expanded_audit": audit},
    )


def test_synthetic_dmpc_boxes_follow_current_velocity_and_do_not_build_an_ocp(monkeypatch):
    from python_sim.baselines import dmpc

    fake_dmpc_factory(monkeypatch)
    config = configuration("dmpc")
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    collector = NativeCandidateCollector(session)
    states = list(source_states(config))
    states[0] = State(*states[0].q, 0.6, 0.6)
    states[1] = State(*states[1].q, -0.1, -0.6)
    collector.append(session.observe(ORIGIN, states, ORIGIN))

    def forbidden(*args, **kwargs):
        raise AssertionError("An offline DMPC box audit must not construct an OCP")

    monkeypatch.setattr(dmpc.DMPC, "__init__", forbidden)
    monkeypatch.setattr(dmpc, "build_problem", forbidden)
    report = collector.report()
    assert audit_native_report(report, collector.binding)["candidate_contract_passed"]
    robots = report["records"][0]["native"]["robots"]
    assert robots[0]["net_box"]["upper"] == pytest.approx([0, 0])
    assert robots[1]["net_box"]["lower"] == pytest.approx([0, 0])
    changed = deepcopy(report)
    record = changed["records"][0]
    for i, robot in enumerate(record["native"]["robots"]):
        drive = session.owner.controller.drives[i]
        for key, sign in (("lower", -1), ("upper", 1)):
            bound = sign * drive.parameters.net_limits
            robot["net_box"][key] = bound.tolist()
            robot["raw_box"][key] = drive.raw_control(states[i].nu, bound).tolist()
    audit = audit_native_report(changed, collector.binding)
    assert not audit["schema_valid"] and "raw input box" in audit["error"]
    save_case(
        "synthetic_dmpc_current_velocity_box",
        {
            "report": report,
            "expanded_report": changed,
            "expanded_audit": audit,
            "source_fixture": "fake native filter with actual native applied-box method; no OCP or physical task",
        },
    )


def test_partial_local_failure_evidence_also_rejects_fabricated_native_rows(partial_local_report):
    original, binding, _ = partial_local_report
    report = deepcopy(original)
    assert audit_native_report(report, binding)["schema_valid"]
    robot = report["records"][0]["native"]["robots"][0]
    robot["rows"] = []
    robot["native_row_count"] = 0
    robot["native_solution_labels"] = []
    robot["native_maximum_slack"] = 0
    audit = audit_native_report(report, binding)
    assert not audit["schema_valid"] and "native QP rows" in audit["error"]
    save_case("rejected_partial_native_row_omission", {"report": report, "audit": audit})


def test_preserved_local_duration_counterexample_is_rejected_by_session_timing():
    path = (
        ROOT
        / "results/review_f1_resume_20261118/f2b_shared_task_collector_v1/timing_counterexample_v0"
        / "full_local_duration_exceeds_session.json"
    )
    if not path.is_file():
        pytest.skip(
            "External saved development timing counterexample absent; current sequential timing regression remains required"
        )
    data = path.read_bytes()
    counterexample = json.loads(data)
    assert counterexample["record_rehashed"] and counterexample["gates_rederived"]
    assert counterexample["audit"]["candidate_contract_passed"]
    report = counterexample["report"]
    audit = audit_native_report(report, report["binding"])
    assert not audit["schema_valid"] and not audit["candidate_contract_passed"]
    assert "durations plus policy exceed" in audit["error"]
    save_case(
        "fixed_preserved_local_duration",
        {
            "counterexample_path": path.relative_to(ROOT).as_posix(),
            "vulnerable_audit": counterexample["audit"],
            "fixed_audit": audit,
        },
    )


@pytest.mark.parametrize(
    "change",
    ["one_local_exceeds_session", "local_total", "policy_plus_local_total", "partial_local"],
)
def test_enclosing_session_contains_all_sequential_local_and_policy_work(
    full_report, partial_local_report, change
):
    if change == "partial_local":
        original, binding, _ = partial_local_report
        report = deepcopy(original)
    else:
        original, binding = full_report
        report = deepcopy(original)
    record = report["records"][0]
    if change == "one_local_exceeds_session":
        record["native"]["robots"][0]["native_metrics"]["complete_seconds"] = (
            record["timing"]["complete_candidate_seconds"] + 10
        )
    else:
        record["timing"]["complete_candidate_seconds"] = 1.0
        record["timing"]["policy_seconds"] = 0.0 if change == "local_total" else 0.75
        for robot in record["native"]["robots"]:
            robot["native_metrics"]["complete_seconds"] = (
                0.2 if change == "policy_plus_local_total" else 0.75
            )
            assert robot["native_metrics"]["complete_seconds"] < 1.0
    audit = audit_native_report(report, binding)
    assert not audit["schema_valid"] and "durations plus policy exceed" in audit["error"]
    save_case(
        f"rejected_sequential_timing_{change}",
        {"change": change, "report": report, "audit": audit},
    )
