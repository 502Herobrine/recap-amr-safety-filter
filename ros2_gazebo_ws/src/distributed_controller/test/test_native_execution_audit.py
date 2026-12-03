"""Offline native metadata and transport counterexamples; no Gazebo plant."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from distributed_controller.native_certificate_audit import (
    NativeFullCertificateAudit,
    audit_native_row_group,
    model_binding,
)
from distributed_controller.native_execution_audit import (
    IMPLEMENTATION,
    NATIVE_VALIDATION_GATES,
    _startup_pose_motion,
    actual_applied_requests,
    audit_native_execution,
    audit_peer_epochs,
    audit_recording_readiness,
    audit_startup_clock,
    startup_contract_manifest,
    timing_summary,
)

from python_sim.core._polytope import feasible_polygon
from python_sim.core.clearance_budget import apply_clearance_budget
from python_sim.core.decoupled_responsibility import RobustnessBounds, allocate_row_group
from python_sim.core.pair_braking_continuation import pair_endpoint_certificate
from python_sim.core.sampled_separation import frozen_axis_cycle_rows
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import State


def numeric(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: numeric(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [numeric(item) for item in value]
    return value


def evaluation(value, *, cycle=False):
    result = {key: numeric(getattr(value, key)) for key in ("h", "hdot", "lf2", "drift", "gains")}
    result.update(psi1=value.hdot if cycle else value.psi1, body_count=2, from_cycle=cycle,
                  required_acceleration=0.0, acceleration_error=0.0, remainder_rate=0.0,
                  dt=0.0, corners=[0, 0])
    if cycle:
        result.update(numeric(asdict(value)))
    return result


def allocation_record(item):
    return numeric({"gamma_i": item.gamma_i, "interval": [item.interval.lower, item.interval.upper],
        "margins": [item.margin_i, item.margin_j], "capacity": [item.capacity_i, item.capacity_j],
        "raw_gain_i": item.row_i.normal, "raw_gain_j": item.row_j.normal,
        "offset_i": item.row_i.offset, "offset_j": item.row_j.offset,
        "label_i": item.row_i.label, "label_j": item.row_j.label,
        "family_i": item.row_i.family, "family_j": item.row_j.family,
        "parallel_box_fallback_i": item.parallel_box_fallback_i,
        "parallel_box_fallback_j": item.parallel_box_fallback_j})


def certificate_candidate(config, *, source=0, frozen=False, complete=False, witness=False):
    """Real Python geometric rows in a synthetic transport-only log schema."""
    context = NativeFullCertificateAudit(config)
    states = [State(*body) for body in config["scenario"]["initial_states"]]
    nets = [net_input_box(body, MotionMode.CRUISE, drive, context.stopping)
            for body, drive in zip(states, context.drives, strict=True)]
    boxes = [drive.actuator_box_for_net(body, net) for body, drive, net in zip(states, context.drives, nets, strict=True)]
    static_rows, static_proofs = context._static(states, nets, boxes)
    period = frozen_axis_cycle_rows(states, [context.shape] * 2, context.drives, [1.0, 0.0],
        context.geometry.pair_clearance - context.reserve, context.stopping.dt, nets)
    endpoint = pair_endpoint_certificate(period, states, [context.shape] * 2, context.drives,
                                           nets, context.reserve, context.braking)
    assert period.admissible and endpoint.admissible
    pair = {"pair": [0, 1], "axis": period.axis.tolist(), "selected_branch": "frozen_axis:0" if frozen or complete else "sat"}
    ordinary = context._ordinary(pair, states)
    options = dict(priority=0.5, fixed_k2=context.braking.k2, dt=context.stopping.dt,
        bounds_i=context.robustness, bounds_j=context.robustness,
        input_gains_i=context.drives[0].parameters.gains, input_gains_j=context.drives[1].parameters.gains)
    ordinary_label = "pair:0:1:frozen_axis:0" if frozen else "pair:0:1"
    first, admitted, _, _ = allocate_row_group(ordinary, *boxes, label=ordinary_label,
        static_i=static_rows[0], static_j=static_rows[1],
        residual_i=context.drives[0].parameters.residual_bounds,
        residual_j=context.drives[1].parameters.residual_bounds, **options)
    assert admitted
    prefixes = [[*static_rows[0], *(item.row_i for item in first)],
                [*static_rows[1], *(item.row_j for item in first)]]
    polygons = [feasible_polygon(box, prefix) for box, prefix in zip(boxes, prefixes, strict=True)]
    margin = sum(context.robustness.margin(box, context.stopping.dt, fixed_k2=context.braking.k2) for box in boxes)
    proofs, retained = [], []
    for index, row in enumerate(endpoint.rows):
        item = row.allocation_row
        lo = [float(np.min(polygon @ gain)) for polygon, gain in zip(polygons, item.gains, strict=True)]
        hi = [float(np.max(polygon @ gain)) for polygon, gain in zip(polygons, item.gains, strict=True)]
        offset = item.drift - margin
        guard = 32 * np.finfo(float).eps * (1 + abs(offset) + sum(max(abs(a), abs(b)) for a, b in zip(lo, hi, strict=True)))
        redundant = bool(offset + sum(lo) >= guard) and not complete
        proofs.append({"row_index": index, "corners": list(item.corners), "redundant": redundant,
                       "support_available": not complete, "minimum_support": lo if not complete else [0.0, 0.0],
                       "maximum_support": hi if not complete else [0.0, 0.0],
                       "offset": offset if not complete else 0.0, "guard": guard if not complete else 0.0})
        if not redundant:
            retained.append(item)
    evaluated = [*ordinary, *retained]
    order = list(range(len(evaluated))) if witness or not complete else [*range(len(ordinary), len(evaluated)), *range(len(ordinary))]
    shared = np.zeros((2, 2)) if witness else None
    if complete:
        allocations, admitted, _, _ = allocate_row_group(evaluated, *boxes,
            static_i=static_rows[0], static_j=static_rows[1],
            label="pair:0:1:complete_order", row_order=order, shared_raw_control=shared, **options)
    else:
        latter, admitted, _, _ = allocate_row_group(retained, *boxes, static_i=prefixes[0], static_j=prefixes[1],
                                                    label="pair:0:1:cycle", **options)
        allocations = (*first, *latter)
    assert admitted
    lower = endpoint.minimum_endpoint_lower(np.zeros((2, 2)), context.braking)
    records = [allocation_record(item) for item in allocations]
    zero_count = sum(item.drift == 0 for item in evaluated)
    signed = [item.drift - sum(record["margins"]) for item, record in zip(evaluated, records, strict=True)]
    witness_prefix = [item.residual(np.zeros(2)) for prefix in static_rows for item in prefix]
    pair.update(admitted=True, history_axis=False, period_rows=16, endpoint_rows=16,
        endpoint_h=lower[0], endpoint_d=lower[1], endpoint_psi=lower[2],
        minimum_residual=min(item.allocation_row.residual(np.zeros((2, 2))) - margin for item in endpoint.rows),
        allocations=records,
        evaluations=[evaluation(item, cycle=index >= len(ordinary)) for index, item in enumerate(evaluated)],
        period_certificate=numeric({**asdict(period), "rows": [asdict(item) for item in period.rows]}),
        endpoint_certificate=numeric({**asdict(endpoint), "reason": 0}),
        prefix_acceptance={"original_prefix_counts": list(map(len, static_rows)),
            "period_prefix_counts": list(map(len, static_rows)) if complete else [len(prefix) for prefix in prefixes],
            "ordinary_count": len(ordinary), "complete_group": complete, "row_proofs": proofs,
            "allocation_order": order, "shared_witness_available": witness, "witness_status": 7 if witness else 0,
            "shared_raw_witness": [[0.0, 0.0], [0.0, 0.0]],
            "witness_minimum_residual": min([*witness_prefix, *signed]) if witness else None,
            "witness_affine_rows": sum(map(len, static_rows)) + len(evaluated) + zero_count if witness else 0,
            "witness_zero_drift_rows": zero_count if witness else 0})
    robots = []
    for side in range(2):
        robots.append({"raw_control": [0.0, 0.0], "net_control": [0.0, 0.0],
            "input_box_lower": boxes[side].lower.tolist(), "input_box_upper": boxes[side].upper.tolist(),
            "net_box_lower": nets[side].lower.tolist(), "net_box_upper": nets[side].upper.tolist(),
            "tier": 1, "maximum_slack": 0.0, "algebraic_feasible": True,
            "execution_qualified": True, "coverage_complete": True,
            "wall_cycle_lower_bound": numeric(static_proofs[side]["wall_cycle_lower_bound"]),
            "wall_start_budget": numeric(static_proofs[side]["wall_start_budget"]),
            "rows": [*[numeric(asdict(item)) for item in static_rows[side]],
                     *[numeric(asdict(item.row_i if side == 0 else item.row_j)) for item in allocations]]})
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"source_epoch_ns": source, "epoch_ns": source, "sequence": source // 20_000_000 + 1,
        "count": 2, "source_states": config["scenario"]["initial_states"], "configuration_version": config["common"].get("configuration_version", 0),
        "effective_modes": ["CRUISE", "CRUISE"], "effective_priorities": [[0.0, 0.5], [0.0, 0.0]],
        "robots": robots, "pairs": [pair], "qualified": True, "history_input_entries": [],
        "history_pending_entries": [{"pair": [0, 1], "axis": period.axis.tolist()}],
        "history_pending_epoch": source + 20_000_000,
        "history_context_accepted": True, "history_status": "initial"}, canonical


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def native_audit_fixture(directory):
    states = [[-1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]
    config = {
        "common": {"shape": {"half_length": 0.5, "half_width": 0.3}, "drive": {}},
        "scenario": {"initial_states": states, "goals": [q[:3] for q in states],
                     "world": {"type": "corridor", "width": 6.0, "x_min": -4.0, "x_max": 4.0}},
        "plant": {"execution_delay": 0.0}, "observation": {"position_error_m": 0.0, "yaw_error_rad": 0.0},
        "runtime": {"implementation": "cpp", "execution_protocol": "synchronous"},
        "method": {"name": "full_local_static_core"},
    }
    write_json(directory / "manifest.json", {"controller_implementation": IMPLEMENTATION,
        "task_guidance_implementation": IMPLEMENTATION, "exact_F1_plant_authority": False, "config": config})
    original, canonical = certificate_candidate(config)
    telemetry = []
    for source in (0, 20_000_000):
        telemetry.append({"kind": "observation", "stamp_ns": source, "states": np.ravel(states).tolist()})
    names = ("stamp_ns x y z qx qy qz qw v omega measured_interval_source_ns body_contacts peer_contacts "
             "wall_contacts roll pitch fault_code wheel_saturated_l wheel_saturated_r slip_l slip_r").split()
    for i in range(2):
        controls, reports, events = [], [], []
        for cycle, source in enumerate((0, 20_000_000), 1):
            wall = 1_000_000_000 + source
            candidate = deepcopy(original)
            candidate.update(epoch_ns=source, sequence=cycle,
                             history_pending_epoch=source + 20_000_000,
                             history_input_entries=[] if cycle == 1 else candidate["history_pending_entries"],
                             history_status="initial" if cycle == 1 else "accepted_previous_epoch")
            controls.append({**candidate,
                "backend": IMPLEMENTATION, "task_policy_implementation": IMPLEMENTATION,
                "source_epoch_ns": source, "robot_id": i,
                "cycle_index": cycle, "cold_start": cycle == 1, "command_brake": False,
                "session_generation": 1, "session_barrier_steady_ns": 900_000_000,
                "receipt_steady_ns": wall + 1_000_000, "publish_steady_ns": wall + 2_050_000,
                "history_input_epoch": -1 if cycle == 1 else source,
                "pair_continuation_history_input_epoch": -1 if cycle == 1 else source,
                "full_online_chain_s": 0.0025, "receipt_to_command_s": 0.002,
                "callback_s": 0.0015, "guidance_s": 0.0005,
                # Explicit synthetic phase measurements for this offline
                # fixture; these are not ROS or Gazebo timing evidence.
                "decode_s": 0.00005, "geometry_s": 0.0001,
                "constraints_s": 0.0002, "responsibility_s": 0.0001,
                "qp_s": 0.0001, "qualification_s": 0.0001,
                "publish_s": 0.00005, "filter_s": 0.0011,
                "dmpc_replanning": False, "dmpc_single_car_ocp_s": None,
                "dmpc_fleet_ocp_sum_s": 0.0, "dmpc_replan_round_s": None,
            })
            base = {"robot_id": i, "source_epoch_ns": source, "sequence": cycle,
                "receipt_ns": source, "publish_ns": source, "planned_apply_ns": source, "apply_ns": source, "hold_end_ns": source + 20_000_000,
                "hold_until_ns": source + 20_000_000, "raw_control": [0.0, 0.0], "requested_net": [0.0, 0.0],
                "maximum_net_error": [0.0, 0.0], "apply_state": states[i], "end_state": states[i],
                "measurement_available": True, "measurement_gap": False, "physical_fault": False,
                "valid": True, "complete": True, "brake": False, "watchdog": False,
                "source_steady_ns": wall, "publish_steady_ns": wall + 2_000_000,
                "command_receipt_steady_ns": wall + 3_000_000, "apply_steady_ns": wall + 4_000_000,
                "hold_end_steady_ns": wall + 20_000_000}
            reports.extend([{**base, "phase": 1, "complete": False}, {**base, "phase": 2}])
            events.append({"source_epoch_ns": source, "history_event": "actual_complete_fleet_hold", "history_committed": True,
                           "pair_history_committed": True, "history_target_epoch_ns": source + 20_000_000,
                           "session_generation": 1, "session_barrier_steady_ns": 900_000_000,
                           "history_configuration_version": original["configuration_version"], "history_axes": original["history_pending_entries"]})
            telemetry.append({"kind": "command", "topic": "net_command", "robot_id": i,
                              "source_epoch_ns": source, "sequence": cycle, "receipt_ns": source,
                              "receipt_steady_ns": wall + 1_000_000, "publish_ns": source,
                              "publish_steady_ns": wall + 2_000_000, "not_before_ns": source, "not_after_ns": source,
                              "hold_until_ns": source + 20_000_000,
                              "raw_control": [0.0, 0.0], "net": [0.0, 0.0], "qualified": True, "brake": False})
        write_rows(directory / f"amr_{i}_native_control.jsonl", controls)
        write_rows(directory / f"amr_{i}_native_execution.jsonl", events)
        write_rows(directory / f"amr_{i}_execution.jsonl", reports)
        write_json(directory / f"amr_{i}_controller_status.json", {
            "model_canonical_json": canonical, "configuration_version": original["configuration_version"],
            "cycles": 2, "unpublished_metrics": 0, "missing_control_frames": 0,
            "missing_execution_events": 0, "unpublished_execution_events": 0, "published_execution_events": 2})
        trace = np.zeros((41, len(names)))
        trace[:, names.index("stamp_ns")] = np.arange(41) * 1_000_000
        trace[:, names.index("x")] = states[i][0]
        trace[:, names.index("qw")] = 1.0
        trace[21:, names.index("measured_interval_source_ns")] = 20_000_000
        np.savetxt(directory / f"amr_{i}_physics.csv", trace, delimiter=",", header=",".join(names),
                   comments="", fmt="%.17g")
    write_rows(directory / "telemetry.jsonl", telemetry)


def test_native_audit_joins_original_candidates_with_every_actual_hold_and_preserves_bytes(tmp_path):
    native_audit_fixture(tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    report = audit_native_execution(tmp_path)
    assert report["passed"], report["failures"]
    assert all(report["gates"].values())
    assert report["execution"]["0"]["passed_holds"] == 2
    assert report["timing"]["0"]["cold"]["cycles"] == 1
    assert report["timing"]["0"]["warm"]["cycles"] == 1
    assert report["timing"]["0"]["normal_publication_cycles"]["all"]["cycles"] == 2
    assert report["timing"]["0"]["brake_only_cycles"]["all"]["cycles"] == 0
    assert report["timing"]["0"]["unpublished_or_unknown_cycles"]["all"]["cycles"] == 0
    session = report["timing"]["0"]["sessions"]["1:900000000"]
    assert session["cold"]["cycles"] == 2 and session["warm"]["cycles"] == 0
    spans = report["execution"]["0"]["source_end_to_end_ms"]
    assert spans["source_to_publish_start"]["percentiles"]["p50"] == 2.0
    assert spans["source_to_publish_return"]["percentiles"]["p50"] == 2.05
    assert spans["source_to_online_end"]["percentiles"]["p50"] == 3.0
    assert spans["source_to_apply"]["percentiles"]["p99"] == 4.0
    assert spans["source_to_apply"]["over_20ms"] == 0
    assert spans["source_to_apply"]["actual_apply_commands"] == 2
    assert spans["source_to_apply"]["missing_same_host_samples"] == 0
    assert not spans["source_to_hold_end"]["twenty_ms_is_apply_deadline"]
    pair = report["execution"]["0"]["full_pair_certificate_audit"]["checks"][0]["pairs"][0]
    assert pair["period_rows_checked"] == pair["endpoint_rows_checked"] == 16
    assert pair["legally_redundant_rows"] == 16 and pair["ordinary_rows_checked"] == 1
    assert {name: (tmp_path / name).read_bytes() for name in before} == before


def test_diagnostic_complete_hold_keeps_actual_request_without_restoring_original_gate(tmp_path):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_execution.jsonl"
    rows = read_rows(path)
    for row in rows:
        if row["source_epoch_ns"] == 0 and row["phase"] in (1, 2):
            row.update(diagnostic_execution=True, diagnostic_original20ms_gate_passed=False,
                       apply_reference_reset_observed=True, source_apply_reference_pre_equal=False)
    write_rows(path, rows)
    assert actual_applied_requests(rows)[0] == [0.0, 0.0]
    report = audit_native_execution(tmp_path)
    assert report["gates"]["native:full_pair_certificate_and_prefix_reconstructed"]
    assert not report["gates"]["native:actual_apply_hold_contract"]
    assert not report["gates"]["native:history_from_complete_actual_holds"]
    first = report["execution"]["0"]["holds"][0]
    assert "diagnostic_actual_hold_failed_original_source20ms_gate" in first["failures"]


@pytest.mark.parametrize("mutation,reason", [
    ("measurement", "actual_apply_and_hold_end_states_unavailable"),
    ("apply", "actual_source_apply_hold_or_original_command_mismatch"),
    ("raw", "actual_source_apply_hold_or_original_command_mismatch"),
    ("wall_deadline", "synchronous_20ms_actual_apply_deadline_exceeded"),
])
def test_native_audit_rejects_timing_only_or_mismatched_execution_evidence(tmp_path, mutation, reason):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_execution.jsonl"
    rows = read_rows(path)
    if mutation == "measurement":
        rows[1]["measurement_available"] = False
    elif mutation == "apply":
        rows[1]["apply_ns"] += 1_000_000
    elif mutation == "raw":
        rows[1]["raw_control"][0] = 0.01
    else:
        rows[0]["apply_steady_ns"] = rows[0]["source_steady_ns"] + 20_000_001
        rows[1]["hold_end_steady_ns"] = rows[0]["apply_steady_ns"] + 20_000_000
    write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["passed"]
    assert not report["gates"]["native:actual_apply_hold_contract"]
    assert reason in report["execution"]["0"]["holds"][0]["failures"]


def test_native_audit_rejects_peer_responsibility_difference(tmp_path):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_1_native_control.jsonl"
    rows = read_rows(path)
    rows[0]["pairs"][0]["allocations"][0]["gamma_i"] = 0.4
    write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:peer_epoch_and_responsibility_consistent"]


def test_peer_coverage_projection_of_real_clean_extra_3520ms_brake_epoch():
    """Minimal original clean projection; hashes cover the complete semantics.

    The 3.520 s robot-1 row was cycle 161, command_brake=true and
    fault_reason=actual_execution_mismatch, with only an emergency-stop
    publication. Original normal/apply/complete-hold sources were 0.320 s.
    """
    shared = {
        320_000_000: "68b4ef92012f80c41201efcb7a7eb78b41055863903b4b96adccedc2e9d0eb41",
        3_500_000_000: "a608dfa6bd5a69cbd8d5921683e5ddbfae1d9590fc6a23d9559d71e725a20b29",
    }
    snapshots = [shared, {**shared, 3_520_000_000:
                         "56cf7ec8377527d23decc6a4d2e38c6c1b6411185ff06d1caa23176cbd46fda4"}]
    kinds = [{source: {"command_brake": source != 320_000_000, "error": False}
              for source in snapshot} for snapshot in snapshots]
    issued = [{320_000_000}, {320_000_000}]
    result = audit_peer_epochs(snapshots, kinds, [set(snapshot) for snapshot in snapshots],
                               issued, issued, issued)
    assert result["passed"]
    assert not result["peer_all_candidate_epoch_coverage_equal"]
    assert result["compared_common_candidate_epochs_ns"] == sorted(shared)
    assert result["coverage_difference"]["1"]["extra_unissued_brake_epochs_ns"] == [3_520_000_000]
    assert result["coverage_difference"]["0"]["missing_candidate_epochs_ns"] == [3_520_000_000]
    assert not result["issued_epoch_missing_full_peers"]


def append_unissued_candidate(directory, robot, *, error=False, full_online_s=0.0025):
    path = directory / f"amr_{robot}_native_control.jsonl"
    rows = read_rows(path)
    extra = deepcopy(rows[0])
    extra.update(source_epoch_ns=40_000_000, epoch_ns=40_000_000, sequence=3,
                 cycle_index=3, cold_start=False, command_brake=not error,
                 history_input_epoch=-1, pair_continuation_history_input_epoch=-1,
                 history_input_entries=[], history_status="initial",
                 history_pending_epoch=60_000_000, full_online_chain_s=full_online_s)
    if error:
        extra.update(robots=[], pairs=[], qualified=False, error="unused_frame_error")
    else:
        extra["fault_reason"] = "actual_execution_mismatch"
    write_rows(path, [*rows, extra])
    status_path = directory / f"amr_{robot}_controller_status.json"
    status = json.loads(status_path.read_text())
    status["cycles"] = 3
    write_json(status_path, status)
    telemetry_path = directory / "telemetry.jsonl"
    telemetry = read_rows(telemetry_path)
    if not any(row.get("kind") == "observation" and row["stamp_ns"] == 40_000_000 for row in telemetry):
        telemetry.append({"kind": "observation", "stamp_ns": 40_000_000,
                          "states": np.ravel(extra["source_states"]).tolist()})
        write_rows(telemetry_path, telemetry)


@pytest.mark.parametrize("error", [False, True])
def test_native_audit_retains_extra_unissued_brake_or_error_cycle_and_its_deadline_failure(tmp_path, error):
    native_audit_fixture(tmp_path)
    append_unissued_candidate(tmp_path, 1, error=error, full_online_s=0.03)
    report = audit_native_execution(tmp_path)
    assert report["gates"]["native:peer_epoch_and_responsibility_consistent"]
    assert not report["peer_all_candidate_epoch_coverage_equal"]
    kind = "error" if error else "brake"
    assert report["peer_epoch_diagnostics"]["coverage_difference"]["1"][f"extra_unissued_{kind}_epochs_ns"] == [40_000_000]
    assert report["gates"]["native:cycle_and_event_accounting"]
    assert report["gates"]["native:actual_apply_hold_contract"]
    assert report["gates"]["native:history_from_complete_actual_holds"]
    assert report["execution"]["1"]["passed_holds"] == 2
    assert report["timing"]["1"]["all"]["cycles"] == 3
    assert report["timing"]["1"]["all"]["complete_timing_samples"] == 3
    assert report["timing"]["1"]["all"]["over_20ms_fraction"] == pytest.approx(1 / 3)
    assert not report["gates"]["native:full_online_p99_within_20ms"]
    assert not report["passed"]


@pytest.mark.parametrize("source_evidence", ["normal_publication", "fake_candidate_brake", "actual_phase_despite_fake_publication_brake"])
def test_native_audit_requires_missing_motion_peer_even_when_diagnostics_claim_brake(tmp_path, source_evidence):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_1_native_control.jsonl"
    write_rows(path, read_rows(path)[:1])
    status_path = tmp_path / "amr_1_controller_status.json"
    status = json.loads(status_path.read_text())
    status["cycles"] = 1
    write_json(status_path, status)
    if source_evidence != "normal_publication":
        path = tmp_path / "amr_0_native_control.jsonl"
        rows = read_rows(path)
        rows[1]["command_brake"] = True
        write_rows(path, rows)
    if source_evidence == "actual_phase_despite_fake_publication_brake":
        path = tmp_path / "telemetry.jsonl"
        rows = read_rows(path)
        for row in rows:
            if row.get("kind") == "command" and row["source_epoch_ns"] == 20_000_000:
                row["brake"] = True
        write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:peer_epoch_and_responsibility_consistent"]
    peer = report["peer_epoch_diagnostics"]
    assert peer["issued_epoch_missing_full_peers"] == [{"source_epoch_ns": 20_000_000, "missing_robot_ids": [1]}]
    assert peer["coverage_difference"]["0"]["extra_unissued_brake_epochs_ns"] == []
    assert peer["actual_application_epochs_ns"]["0"] == [0, 20_000_000]
    assert not report["gates"]["native:actual_apply_hold_contract"]


def test_native_audit_compares_common_brake_semantics_even_without_motion_publications(tmp_path):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        append_unissued_candidate(tmp_path, robot)
    path = tmp_path / "amr_1_native_control.jsonl"
    rows = read_rows(path)
    rows[-1]["pairs"][0]["allocations"][0]["gamma_i"] = 0.4
    write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert report["peer_all_candidate_epoch_coverage_equal"]
    assert not report["gates"]["native:peer_epoch_and_responsibility_consistent"]
    assert [row["source_epoch_ns"] for row in report["peer_epoch_diagnostics"]["common_semantic_mismatches"]] == [40_000_000]


def test_native_audit_fake_brake_cannot_hide_originally_published_control_outside_input_box(tmp_path):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        path = tmp_path / f"amr_{robot}_native_control.jsonl"
        rows = read_rows(path)
        rows[0]["command_brake"] = True
        rows[0]["robots"][0]["raw_control"][0] = 10.0
        write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert report["gates"]["native:peer_epoch_and_responsibility_consistent"]
    assert not report["gates"]["native:published_original_domain"]
    assert not report["gates"]["native:actual_apply_hold_contract"]


def test_native_audit_refuses_missing_physics_tick_and_forged_history_commit(tmp_path):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_physics.csv"
    lines = path.read_text().splitlines()
    del lines[11]
    path.write_text("\n".join(lines) + "\n")
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:physical_fault_records"]
    assert not report["gates"]["native:actual_apply_hold_contract"]
    assert not report["gates"]["native:history_from_complete_actual_holds"]


@pytest.mark.parametrize("column,value,reason", [
    ("body_contacts", 1.0, "actual_illegal_contact_in_held_physics"),
])
def test_native_audit_uses_direct_physics_for_body_contacts(tmp_path, column, value, reason):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_physics.csv"
    lines = path.read_text().splitlines()
    names = lines[0].split(",")
    row = lines[11].split(",")
    row[names.index(column)] = str(value)
    lines[11] = ",".join(row)
    path.write_text("\n".join(lines) + "\n")
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:actual_apply_hold_contract"]
    assert reason in report["execution"]["0"]["holds"][0]["failures"]


def test_native_hold_records_drive_residual_without_a_zero_error_gate(tmp_path):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_physics.csv"
    lines = path.read_text().splitlines()
    names = lines[0].split(",")
    row = lines[11].split(",")
    row[names.index("v")] = "0.001"
    lines[11] = ",".join(row)
    path.write_text("\n".join(lines) + "\n")
    report = audit_native_execution(tmp_path)
    hold = report["execution"]["0"]["holds"][0]
    assert hold["passed"], hold["failures"]
    assert hold["measurements"]["maximum_NET_error"][0] > 0


def test_native_audit_does_not_hide_failed_last_history_commit(tmp_path):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        path = tmp_path / f"amr_{robot}_native_execution.jsonl"
        rows = read_rows(path)
        rows[-1]["history_committed"] = False
        rows[-1]["history_failure_reason"] = "actual_source_apply_hold_or_original_command_mismatch"
        write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:actual_apply_hold_contract"]
    assert not report["gates"]["native:history_from_complete_actual_holds"]


def test_native_timing_keeps_failed_cold_cycle_and_full_online_cost_in_denominator():
    timing = timing_summary([
        {"cold_start": True, "error": "deadline", "full_online_chain_s": 0.020001, "callback_s": 0.019},
        {"cold_start": False, "full_online_chain_s": 0.01, "callback_s": 0.009},
    ])
    assert timing["all"]["cycles"] == timing["all"]["complete_timing_samples"] == 2
    assert timing["all"]["over_20ms"] == 1
    assert timing["all"]["over_20ms_fraction"] == 0.5
    assert timing["cold"]["full_online_chain_ms"]["max"] == 20.001
    assert timing["cold"]["callback_ms"]["max"] == 19.0


def test_native_timing_excludes_holding_ocp_zeros_and_nulls_from_every_population():
    timing = timing_summary([
        {"cold_start": True, "full_online_chain_s": 0.020001, "dmpc_replanning": True,
         "dmpc_single_car_ocp_s": 0.012, "dmpc_fleet_ocp_sum_s": 0.027,
         "dmpc_replan_round_s": 0.029, "dmpc_control_hold_s": 0.02},
        {"cold_start": False, "full_online_chain_s": 0.001, "dmpc_replanning": False,
         "dmpc_single_car_ocp_s": None, "dmpc_fleet_ocp_sum_s": 0.0,
         "dmpc_replan_round_s": None, "dmpc_control_hold_s": 0.02},
    ])
    assert timing["all"]["cycles"] == 2 and timing["all"]["over_20ms_fraction"] == 0.5
    assert timing["all"]["dmpc_single_car_ocp_ms"]["p50"] == 12.0
    assert timing["all"]["dmpc_fleet_ocp_sum_ms"]["p50"] == 27.0
    assert timing["all"]["dmpc_replan_round_ms"]["p50"] == 29.0
    assert timing["warm"]["dmpc_fleet_ocp_sum_ms"] is None
    assert timing["warm"]["sample_counts"]["dmpc_fleet_ocp_sum_s"]["inactive_cycles"] == 1
    assert timing["all"]["sample_counts"]["dmpc_single_car_ocp_s"]["expected_samples"] == 1
    assert timing["all"]["sample_counts"]["dmpc_single_car_ocp_s"]["measured_samples"] == 1
    assert timing["dmpc_control_hold_s"] == [0.02]


@pytest.mark.parametrize("value", [None, True, False, -0.001, float("nan"), float("inf"), "0.001", 10 ** 400, 1e306])
def test_native_timing_preserves_missing_or_invalid_full_cycle_in_denominator(value):
    timing = timing_summary([
        {"full_online_chain_s": 0.021, "cold_start": True},
        {"full_online_chain_s": value, "cold_start": False},
    ])
    assert timing["all"]["cycles"] == 2
    assert timing["all"]["complete_timing_samples"] == 1
    assert timing["all"]["missing_full_online_timing_samples"] == 1
    assert timing["all"]["over_20ms"] == 1
    assert timing["all"]["over_20ms_fraction"] is None
    assert timing["all"]["over_20ms_fraction_of_measured_samples"] == 1.0
    assert not timing["all"]["timing_samples_valid"]


@pytest.mark.parametrize("field", ["decode_s", "constraints_s", "qp_s", "filter_s", "publish_s",
    "callback_s", "receipt_to_command_s", "full_online_chain_s", "guidance_s", "geometry_s",
    "responsibility_s", "qualification_s", "dmpc_replanning"])
def test_native_timing_gate_rejects_cpp_stage_or_replanning_flag_missing(tmp_path, field):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_native_control.jsonl"
    rows = read_rows(path)
    del rows[0][field]
    write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:full_online_p99_within_20ms"]
    assert not report["timing"]["0"]["all"]["timing_samples_valid"]
    assert any(failure["reason"] == "native_complete_timing_samples_invalid" for failure in report["failures"])


def install_synthetic_recorder_evidence(directory, manifest, control_rows):
    """Synthetic byte/transport evidence only; no physical acceptance claim."""
    version = manifest["config"].get("common", {}).get("configuration_version", 0)
    topics = ["/fleet/observation", "/fleet/events"]
    for robot in range(len(manifest["config"]["scenario"]["initial_states"])):
        topics += [f"/amr_{robot}/{topic}" for topic in (
            "net_command", "emergency_stop", "execution_report", "controller_metrics", "execution_metrics", "ground_truth",
        )]
    common = {"kind": "recording_readiness", "schema_version": 2, "ready": True,
        "recorder_id": "1234567890abcdef1234567890abcdef", "configuration_version": version,
        "output_directory": str(directory.resolve()),
        "publisher_matches": {topic: 1 for topic in topics},
        "publisher_match_api": "rcl_subscription_get_publisher_count"}
    age = manifest["config"].get("runtime", {}).get("max_observation_age_s", 0.1)
    manifest["recorder_contract"] = {"schema_version": 2, "required": True,
        "topic": "/fleet/recording_readiness", "configuration_version": version,
        "output_directory": str(directory.resolve()),
        "minimum_command_readers": 2, "maximum_declaration_age_s": age,
        "publisher_match_api": "rcl_subscription_get_publisher_count"}
    manifest["configuration_source"] = manifest["config"]
    declarations = []
    for rows in control_rows:
        barrier = rows[0]["session_barrier_steady_ns"]
        admission = {**deepcopy(common), "steady_ns": barrier + 1_000_000}
        declarations.append(admission)
        for row in rows:
            receipt, publish = row["receipt_steady_ns"], row["publish_steady_ns"]
            # A heartbeat may arrive after observation receipt while /clock
            # or history completion is pending. Admission remains earlier.
            identity = {**deepcopy(common), "steady_ns": receipt + 100_000}
            declarations.append(identity)
            row.update(require_recorder=True, recorder_binding_valid=True,
                recorder_readiness_lost=False, net_command_reader_count=2,
                emergency_stop_reader_count=2, recorder_publisher_count=1,
                recorder_identity=identity, recorder_received_steady_ns=receipt + 200_000,
                recorder_snapshot_steady_ns=publish - 100_000,
                recorder_admission_binding_valid=True, recorder_admission_identity=deepcopy(admission),
                recorder_admission_received_steady_ns=barrier + 2_000_000,
                recorder_admission_snapshot_steady_ns=barrier + 3_000_000,
                recorder_admission_net_command_reader_count=2,
                recorder_admission_emergency_stop_reader_count=2,
                recorder_admission_publisher_count=1)
    write_json(directory / "manifest.json", manifest)
    return declarations


def synthetic_recording_fixture(directory):
    manifest = {"config": {"scenario": {"initial_states": [[0.0] * 5] * 2},
                           "runtime": {"max_observation_age_s": 0.1}}}
    controls = [[{"robot_id": robot, "source_epoch_ns": source, "command_brake": False,
        "session_generation": 1, "session_barrier_steady_ns": 900_000_000,
        "receipt_steady_ns": 1_001_000_000 + source, "publish_steady_ns": 1_002_050_000 + source}
        for source in (0, 20_000_000)] for robot in range(2)]
    declarations = install_synthetic_recorder_evidence(directory, manifest, controls)
    return manifest, controls, declarations


def test_recording_readiness_accepts_actual_admission_and_later_pending_heartbeat(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert result["passed"], result["failures"]
    assert len(result["checks"]) == 4
    assert all(row["recorder_received_steady_ns"] > row["receipt_steady_ns"] for rows in controls for row in rows)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("mutation", ["contract_missing", "contract_schema_bool", "contract_disabled", "contract_api",
    "configuration_version", "output_directory", "robot_count", "robot_id", "require_false",
    "reader_only_plugin", "emergency_reader_bool", "recorder_publisher_two", "identity_schema_bool",
    "identity_uuid", "identity_not_ready", "identity_missing_topic", "identity_extra_topic", "identity_bool_count",
    "identity_api", "identity_configuration_version", "declaration_unrecorded", "declaration_before_session", "declaration_stale",
    "declaration_after_received", "snapshot_before_received", "snapshot_after_publish", "snapshot_before_receipt",
    "admission_missing", "admission_binding_false", "admission_reader_one", "admission_publisher_two",
    "admission_after_receipt", "admission_changed_in_session", "fleet_recorder_changed"])
def test_recording_readiness_rejects_unbound_or_stale_transport_evidence(tmp_path, mutation):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    row = controls[0][0]
    if mutation == "contract_missing":
        del manifest["recorder_contract"]
    elif mutation == "contract_schema_bool":
        manifest["recorder_contract"]["schema_version"] = True
    elif mutation == "contract_disabled":
        manifest["recorder_contract"]["required"] = False
    elif mutation == "contract_api":
        manifest["recorder_contract"]["publisher_match_api"] = "count_publishers"
    elif mutation == "configuration_version":
        manifest["recorder_contract"]["configuration_version"] += 1
    elif mutation == "output_directory":
        manifest["recorder_contract"]["output_directory"] = str(tmp_path.parent)
    elif mutation == "robot_count":
        controls.pop()
    elif mutation == "robot_id":
        row["robot_id"] = 1
    elif mutation == "require_false":
        row["require_recorder"] = False
    elif mutation == "reader_only_plugin":
        row["net_command_reader_count"] = 1
    elif mutation == "emergency_reader_bool":
        row["emergency_stop_reader_count"] = True
    elif mutation == "recorder_publisher_two":
        row["recorder_publisher_count"] = 2
    elif mutation == "identity_schema_bool":
        row["recorder_identity"]["schema_version"] = True
    elif mutation == "identity_uuid":
        row["recorder_identity"]["recorder_id"] = "recorder"
    elif mutation == "identity_not_ready":
        row["recorder_identity"]["ready"] = False
    elif mutation == "identity_missing_topic":
        del row["recorder_identity"]["publisher_matches"]["/amr_0/net_command"]
    elif mutation == "identity_extra_topic":
        row["recorder_identity"]["publisher_matches"]["/extra"] = 1
    elif mutation == "identity_bool_count":
        row["recorder_identity"]["publisher_matches"]["/amr_0/net_command"] = True
    elif mutation == "identity_api":
        row["recorder_identity"]["publisher_match_api"] = "count_publishers"
    elif mutation == "identity_configuration_version":
        row["recorder_identity"]["configuration_version"] += 1
    elif mutation == "declaration_unrecorded":
        declarations = []
    elif mutation == "declaration_before_session":
        row["recorder_identity"]["steady_ns"] = row["session_barrier_steady_ns"] - 1
    elif mutation == "declaration_stale":
        row["recorder_identity"]["steady_ns"] = row["session_barrier_steady_ns"]
    elif mutation == "declaration_after_received":
        row["recorder_identity"]["steady_ns"] = row["recorder_received_steady_ns"] + 1
    elif mutation == "snapshot_before_received":
        row["recorder_snapshot_steady_ns"] = row["recorder_received_steady_ns"] - 1
    elif mutation == "snapshot_after_publish":
        row["recorder_snapshot_steady_ns"] = row["publish_steady_ns"] + 1
    elif mutation == "snapshot_before_receipt":
        row["recorder_snapshot_steady_ns"] = row["receipt_steady_ns"] - 1
    elif mutation == "admission_missing":
        del row["recorder_admission_identity"]
    elif mutation == "admission_binding_false":
        row["recorder_admission_binding_valid"] = False
    elif mutation == "admission_reader_one":
        row["recorder_admission_net_command_reader_count"] = 1
    elif mutation == "admission_publisher_two":
        row["recorder_admission_publisher_count"] = 2
    elif mutation == "admission_after_receipt":
        row["recorder_admission_snapshot_steady_ns"] = row["receipt_steady_ns"] + 1
    elif mutation == "admission_changed_in_session":
        controls[0][1]["recorder_admission_snapshot_steady_ns"] += 1
    else:
        for peer in controls[1]:
            peer["recorder_identity"]["recorder_id"] = "0" * 32
            peer["recorder_admission_identity"]["recorder_id"] = "0" * 32
        declarations += [deepcopy(controls[1][0]["recorder_admission_identity"])]
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert not result["passed"], mutation
    assert result["failures"], mutation


def test_native_audit_requires_first_recorded_admission_without_rewriting_legacy_schema(tmp_path):
    native_audit_fixture(tmp_path)
    legacy = audit_native_execution(tmp_path, write=False)
    assert "recording_readiness_audit" not in legacy
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    controls = [read_rows(tmp_path / f"amr_{robot}_native_control.jsonl") for robot in range(2)]
    declarations = install_synthetic_recorder_evidence(tmp_path, manifest, controls)
    for robot, rows in enumerate(controls):
        write_rows(tmp_path / f"amr_{robot}_native_control.jsonl", rows)
    write_rows(tmp_path / "telemetry.jsonl", [*read_rows(tmp_path / "telemetry.jsonl"), *declarations])
    result = audit_native_execution(tmp_path, write=False)
    assert result["recording_readiness_audit"]["passed"], result["recording_readiness_audit"]["failures"]
    assert result["passed"], result["failures"]
    write_rows(tmp_path / "telemetry.jsonl", [row for row in read_rows(tmp_path / "telemetry.jsonl")
                                             if row.get("kind") != "recording_readiness"])
    refused = audit_native_execution(tmp_path, write=False)
    assert not refused["gates"]["native:raw_artifacts_complete"]
    assert not refused["recording_readiness_audit"]["passed"]


def synthetic_recorded_publications(controls):
    return {(row["robot_id"], row["source_epoch_ns"]): {
        "robot_id": row["robot_id"], "source_epoch_ns": row["source_epoch_ns"],
        "receipt_steady_ns": row["receipt_steady_ns"], "publish_steady_ns": row["publish_steady_ns"] - 50_000,
        "brake": False,
    } for rows in controls for row in rows}


def test_recording_readiness_cannot_downgrade_admission_or_reader_only_proof_to_legacy(tmp_path):
    manifest, controls, _ = synthetic_recording_fixture(tmp_path)
    del manifest["recorder_contract"]
    for rows in controls:
        for row in rows:
            del row["require_recorder"], row["recorder_identity"]
    result = audit_recording_readiness(tmp_path, manifest, controls, [])
    assert not result["passed"]
    assert result["failures"] == [{"reason": "original_recorder_contract_missing"}]


def test_recording_readiness_checks_normal_publication_even_when_final_frame_is_brake(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    publications = synthetic_recorded_publications(controls)
    controls[0][1]["command_brake"] = True
    del controls[0][1]["recorder_identity"]
    # A pure brake needs no normal-command recorder qualification. The real
    # publication facts distinguish a command followed by deadline braking.
    assert audit_recording_readiness(tmp_path, manifest, controls, declarations)["passed"]
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations, publications=publications)
    assert not result["passed"]
    check = next(item for item in result["checks"] if item["robot_id"] == 0 and item["source_epoch_ns"] == 20_000_000)
    assert check["normal_publication_recorded"] and not check["passed"]


def test_recorder_snapshot_precedes_original_normal_publication_not_later_brake_time(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    publications = synthetic_recorded_publications(controls)
    row = controls[0][1]
    row["command_brake"] = True
    row["recorder_snapshot_steady_ns"] = publications[(0, 20_000_000)]["publish_steady_ns"] + 1
    row["publish_steady_ns"] += 5_000_000
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations, publications=publications)
    assert not result["passed"]
    assert any(item["reason"] == "recorder_declaration_outside_original_session_or_age" for item in result["failures"])


@pytest.mark.parametrize("mutation", ["new_generation_same_barrier", "same_generation_new_barrier",
    "new_generation_older_barrier", "returned_old_generation"])
def test_recording_readiness_rejects_coordinated_reuse_or_reordering_of_session(tmp_path, mutation):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    row = controls[0][1]
    if mutation == "new_generation_same_barrier":
        row["session_generation"] = 2
    elif mutation == "same_generation_new_barrier":
        row["session_barrier_steady_ns"] += 1
    elif mutation == "new_generation_older_barrier":
        row["session_generation"] = 2
        row["session_barrier_steady_ns"] -= 1
    else:
        row["session_generation"] = 2
        row["session_barrier_steady_ns"] += 1
        returned = deepcopy(controls[0][0])
        returned["source_epoch_ns"] = 40_000_000
        controls[0].append(returned)
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert not result["passed"]
    assert any(item["reason"] == "recorder_session_generation_and_barrier_not_monotone_or_one_to_one"
               for item in result["failures"])


def test_recording_readiness_rejects_new_generation_and_barrier_reusing_old_admission(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    controls[0][1]["session_generation"] = 2
    controls[0][1]["session_barrier_steady_ns"] += 1
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert not result["passed"]
    assert any(item["reason"] == "recorder_new_session_barrier_precedes_previous_recorded_control"
               for item in result["failures"])


def test_recording_readiness_accepts_fresh_admission_after_actual_session_reset(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    for rows in controls:
        row = rows[1]
        barrier = rows[0]["publish_steady_ns"] + 4_000_000
        admission = deepcopy(row["recorder_admission_identity"])
        admission["steady_ns"] = barrier + 1_000_000
        row.update(session_generation=2, session_barrier_steady_ns=barrier,
            recorder_admission_identity=admission,
            recorder_admission_received_steady_ns=barrier + 2_000_000,
            recorder_admission_snapshot_steady_ns=barrier + 3_000_000)
        declarations.append(deepcopy(admission))
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations,
                                       publications=synthetic_recorded_publications(controls))
    assert result["passed"], result["failures"]
    assert all(item["first_candidate_of_session"] for item in result["checks"])


def test_recording_new_session_follows_previous_explicit_brake_even_when_brake_checks_are_exempt(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    rows = controls[0]
    rows[1]["command_brake"] = True
    resumed = deepcopy(rows[1])
    barrier = rows[1]["publish_steady_ns"] - 1
    resumed.update(source_epoch_ns=40_000_000, command_brake=False,
        session_generation=2, session_barrier_steady_ns=barrier,
        receipt_steady_ns=1_041_000_000, publish_steady_ns=1_042_050_000,
        recorder_received_steady_ns=1_041_200_000, recorder_snapshot_steady_ns=1_041_950_000,
        recorder_admission_received_steady_ns=barrier + 2_000_000,
        recorder_admission_snapshot_steady_ns=barrier + 3_000_000)
    resumed["recorder_identity"]["steady_ns"] = 1_041_100_000
    resumed["recorder_admission_identity"]["steady_ns"] = barrier + 1_000_000
    declarations += [deepcopy(resumed["recorder_identity"]), deepcopy(resumed["recorder_admission_identity"])]
    rows.append(resumed)
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert not result["passed"]
    assert any(item["reason"] == "recorder_new_session_barrier_precedes_previous_recorded_control"
               for item in result["failures"])


@pytest.mark.parametrize("field", ["receipt_steady_ns", "publish_steady_ns"])
@pytest.mark.parametrize("invalid", ["missing", None, True, -1, 1.5])
def test_recording_new_session_cannot_skip_missing_or_invalid_brake_time(tmp_path, field, invalid):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    rows = controls[0]
    rows[1]["command_brake"] = True
    resumed = deepcopy(rows[1])
    # This fabricated barrier follows the normal command but precedes the
    # original brake; missing brake times cannot establish a new boundary.
    barrier = rows[0]["publish_steady_ns"] + 4_000_000
    resumed.update(source_epoch_ns=40_000_000, command_brake=False,
        session_generation=2, session_barrier_steady_ns=barrier,
        receipt_steady_ns=1_041_000_000, publish_steady_ns=1_042_050_000,
        recorder_received_steady_ns=1_041_200_000, recorder_snapshot_steady_ns=1_041_950_000,
        recorder_admission_received_steady_ns=barrier + 2_000_000,
        recorder_admission_snapshot_steady_ns=barrier + 3_000_000)
    resumed["recorder_identity"]["steady_ns"] = 1_041_100_000
    resumed["recorder_admission_identity"]["steady_ns"] = barrier + 1_000_000
    declarations += [deepcopy(resumed["recorder_identity"]), deepcopy(resumed["recorder_admission_identity"])]
    if invalid == "missing":
        del rows[1][field]
    else:
        rows[1][field] = invalid
    rows.append(resumed)
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert not result["passed"]
    assert any(item["reason"] == "recorded_control_causal_timestamps_missing_invalid_or_reversed"
               for item in result["failures"])


def test_recording_brake_causal_time_order_is_required_without_normal_publication(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    row = controls[0][1]
    row["command_brake"] = True
    row["publish_steady_ns"] = row["receipt_steady_ns"] - 1
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert not result["passed"]
    assert any(item["reason"] == "recorded_control_causal_timestamps_missing_invalid_or_reversed"
               for item in result["failures"])


def test_recording_fresh_session_after_brake_retains_boundary_without_brake_qualification(tmp_path):
    manifest, controls, declarations = synthetic_recording_fixture(tmp_path)
    rows = controls[0]
    rows[1]["command_brake"] = True
    resumed = deepcopy(rows[1])
    barrier = rows[1]["publish_steady_ns"] + 4_000_000
    resumed.update(source_epoch_ns=40_000_000, command_brake=False,
        session_generation=2, session_barrier_steady_ns=barrier,
        receipt_steady_ns=1_041_000_000, publish_steady_ns=1_042_050_000,
        recorder_received_steady_ns=1_041_200_000, recorder_snapshot_steady_ns=1_041_950_000,
        recorder_admission_received_steady_ns=barrier + 2_000_000,
        recorder_admission_snapshot_steady_ns=barrier + 3_000_000)
    resumed["recorder_identity"]["steady_ns"] = 1_041_100_000
    resumed["recorder_admission_identity"]["steady_ns"] = barrier + 1_000_000
    declarations += [deepcopy(resumed["recorder_identity"]), deepcopy(resumed["recorder_admission_identity"])]
    rows.append(resumed)
    del rows[1]["recorder_identity"]
    result = audit_recording_readiness(tmp_path, manifest, controls, declarations)
    assert result["passed"], result["failures"]
    assert len(result["causal_boundary_checks"]) == 5
    assert all(item["passed"] for item in result["causal_boundary_checks"])


@pytest.mark.parametrize("mutation", ["source_wall_unavailable", "source_wall_bool", "source_wall_float",
    "publish_return_bool", "online_null", "online_bool"])
def test_native_source_timing_missing_sample_keeps_actual_apply_denominator(tmp_path, mutation):
    native_audit_fixture(tmp_path)
    if mutation in ("source_wall_unavailable", "source_wall_bool", "source_wall_float"):
        path = tmp_path / "amr_0_execution.jsonl"
        rows = read_rows(path)
        rows[0]["source_steady_ns"] = rows[1]["source_steady_ns"] = {
            "source_wall_unavailable": -1, "source_wall_bool": True, "source_wall_float": 1_000_000_000.5,
        }[mutation]
    else:
        path = tmp_path / "amr_0_native_control.jsonl"
        rows = read_rows(path)
        if mutation == "publish_return_bool":
            rows[0]["publish_steady_ns"] = True
        else:
            rows[0]["receipt_to_command_s"] = None if mutation == "online_null" else True
    write_rows(path, rows)
    result = audit_native_execution(tmp_path, write=False)
    assert not result["gates"]["native:same_host_timing_covered"]
    for summary in result["execution"]["0"]["source_end_to_end_ms"].values():
        assert summary["actual_apply_commands"] == 2
        assert summary["complete_same_host_samples"] == 1
        assert summary["missing_same_host_samples"] == 1
        assert summary["over_20ms_fraction"] is None
        assert summary["over_20ms_fraction_of_measured_samples"] == 0.0


@pytest.mark.parametrize("missing", ["terminal", "observation"])
def test_native_same_host_gate_rejects_one_missing_application_dependency(tmp_path, missing):
    native_audit_fixture(tmp_path)
    if missing == "terminal":
        path = tmp_path / "amr_0_execution.jsonl"
        rows = read_rows(path)
        rows = [row for row in rows if not (row["source_epoch_ns"] == 0 and row["phase"] == 2)]
    else:
        path = tmp_path / "telemetry.jsonl"
        rows = [row for row in read_rows(path) if not (row.get("kind") == "observation" and row["stamp_ns"] == 0)]
    write_rows(path, rows)
    result = audit_native_execution(tmp_path, write=False)
    assert not result["gates"]["native:same_host_timing_covered"]
    span = result["execution"]["0"]["source_end_to_end_ms"]["source_to_apply"]
    assert span["actual_apply_commands"] == 2 and span["complete_same_host_samples"] == 1
    assert span["over_20ms_fraction"] is None
    assert any(item["reason"] == "same_host_timing_samples_do_not_cover_all_actual_applications"
               for item in result["failures"])


def test_native_timing_classifies_unrecorded_motion_separately_from_explicit_braking(tmp_path):
    native_audit_fixture(tmp_path)
    append_unissued_candidate(tmp_path, 0, error=True, full_online_s=0.003)
    result = audit_native_execution(tmp_path, write=False)
    timing = result["timing"]["0"]
    assert timing["all"]["cycles"] == 3
    assert timing["normal_publication_cycles"]["all"]["cycles"] == 2
    assert timing["brake_only_cycles"]["all"]["cycles"] == 0
    assert timing["unpublished_or_unknown_cycles"]["all"]["cycles"] == 1


@pytest.mark.parametrize("period", ["missing", None, True, 0.0, -0.02, 0.01, 0.1,
                                    float("nan"), float("inf"), 1e306])
def test_native_replan_timing_requires_reported_finite_positive_control_hold(tmp_path, period):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_native_control.jsonl"
    rows = read_rows(path)
    rows[0].update(dmpc_replanning=True, dmpc_single_car_ocp_s=0.001,
                   dmpc_fleet_ocp_sum_s=0.0015, dmpc_replan_round_s=0.002)
    if period != "missing":
        rows[0]["dmpc_control_hold_s"] = period
    # JSON constants are rejected while reading original logs. Preserve that
    # path for nonfinite values; the shared helper also rejects them directly.
    path.write_text("".join(json.dumps(row, allow_nan=True) + "\n" for row in rows))
    result = audit_native_execution(tmp_path, write=False)
    assert not result["gates"]["native:full_online_p99_within_20ms"]
    if not (isinstance(period, float) and not np.isfinite(period)):
        metadata = result["timing"]["0"]["all"]["dmpc_control_hold_summary"]
        assert metadata["expected_samples"] == 1
        assert metadata["measured_samples"] == 0 and metadata["values_s"] == []
        assert metadata["invalid_sample_count"] == 1 and not metadata["valid"]


@pytest.mark.parametrize("mutation", ["period_corner", "period_omission", "endpoint_coefficient",
    "prefix_boundary", "guard", "allocation_mapping", "source_state", "net_box", "pending_history"])
def test_native_audit_rejects_coordinated_complete_certificate_tampering_even_when_peers_agree(tmp_path, mutation):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        path = tmp_path / f"amr_{robot}_native_control.jsonl"
        rows = read_rows(path)
        row, pair = rows[0], rows[0]["pairs"][0]
        if mutation == "period_corner":
            pair["period_certificate"]["rows"][1]["corners"] = [0, 0]
        elif mutation == "period_omission":
            pair["period_certificate"]["rows"].pop()
        elif mutation == "endpoint_coefficient":
            endpoint = pair["endpoint_certificate"]["rows"][0]["allocation_row"]
            endpoint["required_acceleration"] += 0.01
            endpoint["drift"] -= 0.01
        elif mutation == "prefix_boundary":
            pair["prefix_acceptance"]["period_prefix_counts"][0] += 1
        elif mutation == "guard":
            pair["prefix_acceptance"]["row_proofs"][0]["guard"] = 0.0
        elif mutation == "allocation_mapping":
            pair["allocations"][0]["offset_i"] += 0.1
            row["robots"][0]["rows"][pair["prefix_acceptance"]["original_prefix_counts"][0]]["offset"] += 0.1
        elif mutation == "source_state":
            row["source_states"][0][0] += 0.001
        elif mutation == "net_box":
            row["robots"][0]["net_box_upper"][0] += 0.001
        else:
            row["history_pending_entries"][0]["axis"] = [0.0, 1.0]
        write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert report["gates"]["native:peer_epoch_and_responsibility_consistent"]
    assert not report["gates"]["native:full_pair_certificate_and_prefix_reconstructed"]
    assert not report["gates"]["native:published_original_domain"]
    assert report["execution"]["0"]["full_pair_certificate_audit"]["checks"][0]["failures"]


@pytest.mark.parametrize("mutation", ["model", "target", "axis", "pair_commit"])
def test_native_audit_binds_actual_history_model_target_and_axes_not_just_commit_flag(tmp_path, mutation):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        path = tmp_path / f"amr_{robot}_native_execution.jsonl"
        rows = read_rows(path)
        if mutation == "model":
            rows[0]["history_configuration_version"] = 1
        elif mutation == "target":
            rows[0]["history_target_epoch_ns"] += 20_000_000
        elif mutation == "axis":
            rows[0]["history_axes"][0]["axis"] = [0.0, 1.0]
        else:
            rows[0]["pair_history_committed"] = False
        write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:history_from_complete_actual_holds"]
    assert not report["gates"]["native:actual_apply_hold_contract"]


@pytest.mark.parametrize("witness", [False, True])
def test_native_audit_replays_actual_complete_group_order_and_shared_raw_witness(tmp_path, witness):
    native_audit_fixture(tmp_path)
    config = json.loads((tmp_path / "manifest.json").read_text())["config"]
    row, _ = certificate_candidate(config, complete=True, witness=witness)
    context = NativeFullCertificateAudit(config)
    report = context.audit(row, shared_states=config["scenario"]["initial_states"], configuration_version=row["configuration_version"])
    assert report["passed"], report["failures"]
    assert report["pairs"][0]["ordinary_rows_checked"] == report["pairs"][0]["retained_endpoint_rows"] == 16
    assert report["pairs"][0]["shared_raw_witness_checked"] is witness
    damaged = deepcopy(row)
    if witness:
        damaged["pairs"][0]["prefix_acceptance"]["shared_raw_witness"][0][0] = 10.0
    else:
        damaged["pairs"][0]["prefix_acceptance"]["allocation_order"][0] = 0
    rejected = context.audit(damaged, shared_states=config["scenario"]["initial_states"], configuration_version=row["configuration_version"])
    assert not rejected["passed"]
    assert any("witness" in reason or "permutation" in reason for reason in rejected["failures"])


def test_native_audit_hashes_native_model_bytes_and_compares_their_values_with_original_config(tmp_path):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        path = tmp_path / f"amr_{robot}_controller_status.json"
        status = json.loads(path.read_text())
        decoded = json.loads(status["model_canonical_json"])
        decoded["common"]["braking"] = {"a_eff": 0.5}
        status["model_canonical_json"] = json.dumps(decoded, sort_keys=True, separators=(",", ":"))
        status["configuration_version"] = 0
        write_json(path, status)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:raw_artifacts_complete"]
    assert not report["gates"]["native:full_pair_certificate_and_prefix_reconstructed"]


def native_metadata(index):
    """Read a saved native record for value and behavior comparisons."""
    path = Path(__file__).parent / "data" / "native_metadata" / f"sample_{index}.json"
    return json.loads(path.read_text())


def bounded_input_audit(residual):
    config = native_metadata(0)["reference"]["input"]["config"]
    config["common"]["drive"] = {"residual_v_bound": residual[0], "residual_omega_bound": residual[1]}
    config.setdefault("runtime", {})["robust_control"] = {
        "reserve_residual_in_raw_authority": False, "speed_tube_v": .03, "speed_tube_w": .02,
        "linear_slew_limit_mps2": .3, "angular_slew_limit_radps2": .3,
    }
    config["method"]["slew_aware_capture"] = True
    return NativeFullCertificateAudit(config)


def independent_future_ramp(previous, residual, change, dt):
    return dt * sum(max(0., residual - previous - step * change) for step in range(1, 101))


@pytest.mark.parametrize("residual", [(1.1, .8), (.5, .3)])
def test_independent_physical_input_box_vertices_keep_all_disturbed_velocity_and_request_endpoints(residual):
    from itertools import product

    audit = bounded_input_audit(residual)
    state, previous = State(0., 0., .2, .25, .05), np.array([0., 0.])
    box = audit._net_box(state, MotionMode.CRUISE, audit.drives[0], previous)
    bounds = [(-.03, .6), (-.6, .6)]
    for controls in product(*zip(box.lower, box.upper)):
        raw = audit.drives[0].raw_control(state.nu, controls)
        assert np.all(abs(np.asarray(controls) - previous) <= .3 + 1e-12)
        assert audit.drives[0].parameters.a_min <= raw[0] <= audit.drives[0].parameters.a_max
        assert abs(raw[1]) <= audit.drives[0].parameters.alpha_max
        for errors in product(*[(-value, value) for value in residual]):
            next_velocity = state.nu + audit.stopping.dt * (np.asarray(controls) + errors)
            for axis, (lower, upper) in enumerate(bounds):
                reserve_low = independent_future_ramp(controls[axis], residual[axis], .3, audit.stopping.dt)
                reserve_high = independent_future_ramp(-controls[axis], residual[axis], .3, audit.stopping.dt)
                assert next_velocity[axis] - lower >= reserve_low - 1e-12
                assert upper - next_velocity[axis] >= reserve_high - 1e-12


def test_independent_slew_capture_vertices_keep_the_actual_memory_envelope_nonexpanding():
    from itertools import product

    audit = bounded_input_audit((1.1, .8))
    state, previous = State(0., 0., -.1, .35, .2), np.array([-.1, .05])
    box = audit._net_box(state, MotionMode.YIELD_BRAKE, audit.drives[0], previous)
    for axis in range(2):
        residual, authority = audit.drives[0].parameters.residual_bounds[axis], audit.drives[0].parameters.net_limits[axis]
        reserve = lambda value: independent_future_ramp(value, residual, .3, audit.stopping.dt)
        floor = max(audit.tubes[axis], .5 * reserve(-max(authority, residual + .3)))
        source = max(floor, reserve(previous[axis]) - state.nu[axis], reserve(-previous[axis]) + state.nu[axis])
        for control, error in product((box.lower[axis], box.upper[axis]), (-residual, residual)):
            velocity = state.nu[axis] + audit.stopping.dt * (control + error)
            continuation = max(floor, reserve(control) - velocity, reserve(-control) + velocity)
            assert continuation <= source + 1e-12
            assert abs(control - previous[axis]) <= .3 + 1e-12


def test_original_no_slew_input_box_is_exact_and_new_slew_requires_actual_predecessor():
    config = native_metadata(0)["reference"]["input"]["config"]
    audit, state = NativeFullCertificateAudit(config), State(0., 0., .2, .2, .1)
    original = net_input_box(state, MotionMode.CRUISE, audit.drives[0], audit.stopping)
    rebuilt = audit._net_box(state, MotionMode.CRUISE, audit.drives[0], None)
    assert np.array_equal(rebuilt.lower, original.lower) and np.array_equal(rebuilt.upper, original.upper)
    bounded = bounded_input_audit((1.1, .8))
    with pytest.raises(ValueError, match="native_actual_preceding_request_missing"):
        bounded._net_box(state, MotionMode.CRUISE, bounded.drives[0], None)


@pytest.mark.parametrize("phase", (1, 2))
def test_actual_slew_request_survives_failed_source_pre_proof(phase):
    source = 11_200_000_000
    report = {"source_epoch_ns": source, "apply_ns": source, "phase": phase,
              "complete": phase == 2, "brake": False, "watchdog": False,
              "apply_reference_reset_observed": True, "source_apply_reference_pre_equal": False,
              "requested_net": [.18, -.04], "valid": False}
    memory = actual_applied_requests([report])
    assert memory[source] == [.18, -.04]
    audit = bounded_input_audit((1.1, .8))
    state = State(0., 0., 0., .348745827286216, .000067772757281)
    box = audit._net_box(state, MotionMode.CRUISE, audit.drives[0], memory[source])
    assert np.all(box.lower >= np.asarray(memory[source]) - .3 - 1e-12)
    assert np.all(box.upper <= np.asarray(memory[source]) + .3 + 1e-12)
    for mutation in ({"brake": True}, {"watchdog": True}, {"apply_ns": source + 20_000_000},
                     {"apply_reference_reset_observed": False}, {"phase": 3}):
        assert actual_applied_requests([{**report, **mutation}]) == {}


def test_native_full_audit_accepts_preserved_real_cpp_complete_geometric_snapshot():
    sample = native_metadata(0)
    inputs, actual = sample["reference"]["input"], sample["native"]["actual"]
    # The core emits epoch_ns; the ROS diagnostic wrapper aliases that exact
    # native source epoch as source_epoch_ns. Keep the preserved file intact.
    row = {**actual["native_control_audit"],
           "source_epoch_ns": actual["native_control_audit"]["epoch_ns"],
           "configuration_version": inputs["config"]["common"].get("configuration_version", 0)}
    report = NativeFullCertificateAudit(inputs["config"]).audit(row,
        shared_states=inputs["states"], configuration_version=row["configuration_version"])
    assert report["passed"], report["failures"]
    pair = report["pairs"][0]
    assert pair["period_rows_checked"] == pair["endpoint_rows_checked"] == 16
    assert pair["ordinary_rows_checked"] == 1 and pair["legally_redundant_rows"] == 16
    assert [proof["static_rows_reconstructed"] for proof in report["static"]] == [16, 16]
    assert all(len(proof["entities"]) == 4 and all(entity["geometric_rows_checked"] == 4
               for entity in proof["entities"]) for proof in report["static"])


@pytest.mark.parametrize("mutation", ["wall_offset", "wall_omission"])
def test_native_full_audit_rejects_actual_saved_nonbinding_wall_prefix_mutations(mutation):
    sample = native_metadata(0)
    inputs = sample["reference"]["input"]
    row = {**sample["native"]["actual"]["native_control_audit"],
           "source_epoch_ns": sample["native"]["actual"]["native_control_audit"]["epoch_ns"],
           "configuration_version": inputs["config"]["common"].get("configuration_version", 0)}
    assert row["robots"][0]["rows"][0]["label"] == "wall:c0"
    if mutation == "wall_offset":
        row["robots"][0]["rows"][0]["offset"] += 1.0
    else:
        row["robots"][0]["rows"].pop(0)
        row["pairs"][0]["prefix_acceptance"]["original_prefix_counts"][0] -= 1
        row["pairs"][0]["prefix_acceptance"]["period_prefix_counts"][0] -= 1
    report = NativeFullCertificateAudit(inputs["config"]).audit(row,
        shared_states=inputs["states"], configuration_version=row["configuration_version"])
    assert not report["passed"]
    assert any("original_static" in failure for failure in report["failures"])


@pytest.mark.parametrize("field,value", [("raw_control", [0.1, 0.0]), ("requested_net", [0.1, 0.0]),
    ("sequence", 100), ("valid", False), ("brake", True), ("planned_apply_ns", 1), ("publish_steady_ns", 1_002_000_001)])
def test_native_audit_rejects_phase1_identity_even_when_terminal_hold_is_correct(tmp_path, field, value):
    native_audit_fixture(tmp_path)
    path = tmp_path / "amr_0_execution.jsonl"
    rows = read_rows(path)
    rows[0][field] = value
    write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:actual_apply_hold_contract"]
    assert "actual_application_phase_not_bound_to_original_command_plan_and_terminal_hold" in report["execution"]["0"]["holds"][0]["failures"]


@pytest.mark.parametrize("witness", [True, False])
def test_native_row_group_audit_accepts_original_753_prefixes_and_cpp_allocations(witness):
    sample = native_metadata(1 if witness else 2)
    report = audit_native_row_group(sample["reference"]["input"], sample["native"]["actual"], witness=witness)
    assert report["passed"], report["failures"]
    assert not report["source_geometry_reconstructed"]
    assert report["original_prefix_counts"] == [18, 17]
    assert report["original_mixed_rows"] == 32 and report["original_joint_shape"] == [67, 4]
    assert report["drift_sign_counts"] == {"positive": 29, "negative": 3, "exact_zero": 0}


@pytest.mark.parametrize("mutation", ["joint_row_omission", "witness", "raw_box", "fixed_margin",
                                       "order", "allocation_omission", "prefix_omission"])
def test_native_row_group_audit_rejects_original_753_complete_domain_tampering(mutation):
    sample = native_metadata(1)
    inputs, actual = sample["reference"]["input"], sample["native"]["actual"]
    if mutation == "joint_row_omission":
        actual["joint_A"].pop()
    elif mutation == "witness":
        actual["raw_control"][0][0] = 2.0
    elif mutation == "raw_box":
        inputs["boxes"][0]["upper"][0] = actual["raw_control"][0][0] - 0.01
    elif mutation == "fixed_margin":
        inputs["extra_margins"][0][0] += 0.1
    elif mutation == "order":
        inputs["row_order"] = [0] * len(inputs["evaluations"])
    elif mutation == "prefix_omission":
        inputs["prefixes"][0].pop()
    else:
        actual["allocations"].pop()
    report = audit_native_row_group(inputs, actual, witness=True)
    assert not report["passed"] and report["failures"]


def test_native_exact_zero_drift_witness_requires_both_original_local_rows():
    boxes = [InputBox([-1.0, -1.0], [1.0, 1.0])] * 2
    bounds = [RobustnessBounds(drift_error=0.2)] * 2
    evaluation = SimpleNamespace(gains=np.array([[1.0, 0.0], [1.0, 0.0]]), drift=0.0)
    shared = np.array([[0.5, 0.0], [0.5, 0.0]])
    group, admitted, _, _ = allocate_row_group([evaluation], *boxes,
        bounds_i=bounds[0], bounds_j=bounds[1], label="exact_zero", shared_raw_control=shared)
    assert admitted
    item = group[0]
    inputs = numeric({"boxes": [asdict(box) for box in boxes], "prefixes": [[], []],
        "evaluations": [{"gains": evaluation.gains, "drift": evaluation.drift}],
        "bounds": [asdict(bound) for bound in bounds], "dt": 0.02, "fixed_k2": 2.0,
        "priority": 0.5, "label": "exact_zero", "project": True})
    actual = numeric({"admitted": True, "status": "accepted", "affine_rows": 2, "zero_drift_rows": 1,
        "raw_control": shared, "joint_A": [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        "joint_b": [-0.1, -0.1], "minimum_residual": 0.4,
        "allocations": [{"gamma_i": item.gamma_i,
            "interval": [item.interval.lower, item.interval.upper], "interval_feasible": bool(item.interval.feasible),
            "capacity_i": item.capacity_i, "capacity_j": item.capacity_j,
            "margin_i": item.margin_i, "margin_j": item.margin_j,
            "row_i": asdict(item.row_i), "row_j": asdict(item.row_j),
            "parallel_box_fallback_i": False, "parallel_box_fallback_j": False}]})
    report = audit_native_row_group(inputs, actual, witness=True)
    assert report["passed"], report["failures"]
    assert report["original_joint_shape"] == [2, 4] and report["drift_sign_counts"]["exact_zero"] == 1
    damaged = deepcopy(actual)
    damaged["raw_control"] = [[-0.1, 0.0], [0.9, 0.0]]
    assert sum(control[0] for control in damaged["raw_control"]) + sum(damaged["joint_b"]) > 0
    rejected = audit_native_row_group(inputs, damaged, witness=True)
    assert not rejected["passed"]
    assert rejected["failures"] == ["native_original_row_group_joint_residual_rejected"]


@pytest.mark.parametrize("mutation", ["source", "publish", "history_generation", "history_barrier"])
def test_native_audit_rejects_prior_session_timestamp_or_history_evidence(tmp_path, mutation):
    native_audit_fixture(tmp_path)
    for robot in range(2):
        if mutation in ("source", "publish"):
            path = tmp_path / f"amr_{robot}_execution.jsonl"
            rows = read_rows(path)
            for row in rows[:2]:
                row[f"{mutation}_steady_ns"] = 899_999_999
        else:
            path = tmp_path / f"amr_{robot}_native_execution.jsonl"
            rows = read_rows(path)
            rows[0]["session_generation" if mutation == "history_generation" else "session_barrier_steady_ns"] += 1
        write_rows(path, rows)
    report = audit_native_execution(tmp_path)
    assert not report["gates"]["native:actual_apply_hold_contract"]
    if mutation.startswith("history"):
        assert not report["gates"]["native:history_from_complete_actual_holds"]


def test_native_model_binding_checks_exact_source_then_normalized_runtime_conditions():
    source = {"common": {"shape": {"half_length": 0.5, "half_width": 0.3}, "drive": {}},
              "observation": {"position_error_m": 0.001}, "resolved_output": "/original/run"}
    canonical = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False)
    status = {"model_canonical_json": canonical, "configuration_version": source["common"].get("configuration_version", 0)}
    effective = deepcopy(source)
    effective["common"] = apply_clearance_budget(effective["common"])
    effective["observation"]["seed"] = 11
    effective["resolved_output"] = "/actual/run"
    assert model_binding(status, effective, source) == (0, None)
    source_mismatch = deepcopy(source)
    source_mismatch["observation"]["position_error_m"] = 0.002
    assert model_binding(status, effective, source_mismatch)[1] == "native_model_bytes_do_not_bind_original_configuration_source"
    runtime_mismatch = deepcopy(effective)
    runtime_mismatch["observation"]["position_error_m"] = 0.002
    assert model_binding(status, runtime_mismatch, source)[1] == "native_source_config_and_resolved_physical_conditions_differ"


def startup_clock_fixture(*, admission_ns=120_000_000, last_ns=160_000_000, completed_at=None):
    """Direct plugin-shaped records, with 101 supported ticks from 20 to 120 ms."""
    config = {"scenario": {"initial_states": [[0.0] * 5, [0.0] * 5], "max_time": 90.0},
              "runtime": {"implementation": "cpp", "execution_protocol": "synchronous"}}
    manifest = {"controller_implementation": IMPLEMENTATION, "execution_protocol": "synchronous",
                "config": config, "configuration_source": deepcopy(config),
                "startup_contract": startup_contract_manifest()}
    names = (
        "stamp_ns qx qy qz qw v omega vx vy vz wx wy wz rim_velocity_l rim_velocity_r "
        "left_ground_support right_ground_support ground_contacts body_contacts peer_contacts wall_contacts "
        "roll pitch synchronous_control integrating source_epoch_ns applied_ns startup_rest startup_stable_ns "
        "startup_admitted startup_admission_ns startup_stable_at_admission_ns startup_first_physics_ns "
        "startup_elapsed_ns task_elapsed_ns"
    ).split()
    trace = np.zeros(last_ns // 1_000_000 + 1, dtype=[(name, float) for name in names])
    stamps = np.arange(len(trace)) * 1_000_000
    trace["stamp_ns"], trace["qw"] = stamps, 1.0
    supported, admitted = stamps >= 20_000_000, stamps >= admission_ns
    trace["left_ground_support"] = trace["right_ground_support"] = supported.astype(int)
    trace["ground_contacts"] = 2 * supported.astype(int)
    trace["startup_rest"], trace["synchronous_control"] = 1, 1
    trace["startup_stable_ns"] = np.maximum(0, stamps - 20_000_000)
    trace["startup_admitted"] = admitted.astype(int)
    trace["startup_admission_ns"] = np.where(admitted, admission_ns, -1)
    trace["startup_stable_at_admission_ns"] = np.where(admitted, admission_ns - 20_000_000, -1)
    trace["startup_elapsed_ns"] = np.minimum(stamps, admission_ns)
    trace["task_elapsed_ns"] = np.where(admitted, stamps - admission_ns, -1)
    trace["source_epoch_ns"] = np.where(admitted, admission_ns, -1)
    trace["applied_ns"] = np.where(admitted, admission_ns, -1)
    trace["integrating"] = admitted.astype(int)
    traces = [trace.copy(), trace]
    candidate_epochs = [{admission_ns}, {admission_ns}]
    observations = {admission_ns: {"stamp_ns": admission_ns, "frame_id": "world"}}
    publications = {(robot, admission_ns): {"topic": "net_command", "frame_id": f"amr_{robot}/base_link"}
                    for robot in range(2)}
    applications = [{admission_ns: {"apply_ns": admission_ns}} for _ in range(2)]
    completions = [set(), set()]
    if completed_at is not None:
        for robot in range(2):
            candidate_epochs[robot].add(completed_at)
            completions[robot].add(completed_at)
        observations[completed_at] = {"stamp_ns": completed_at, "frame_id": "world"}
    return manifest, traces, candidate_epochs, observations, publications, applications, completions


def test_startup_is_independently_accepted_when_original_task_remains_incomplete():
    inputs = startup_clock_fixture()
    report = audit_startup_clock(*inputs)
    assert report["startup"]["passed"], report
    assert report["task_clock"]["passed"] and report["task_clock"]["status"] == "incomplete"
    assert report["task_clock"]["fleet_completion_source_ns"] is None
    assert report["task_clock"]["recorded_elapsed_s"] == 0.04
    for robot in report["startup"]["robots"].values():
        assert robot["admission_window_records"] == 101
        assert robot["admission_window_first_ns"] == 20_000_000
        assert robot["admission_window_last_ns"] == 120_000_000
        assert robot["reconstructed_stable_ns"] == 100_000_000
        assert robot["startup_elapsed_ns"] == 120_000_000


@pytest.mark.parametrize("channel", ["vx", "vy", "vz", "wx", "wy", "wz", "rim_velocity_l", "rim_velocity_r"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_startup_preserves_original_exact_rest_bound_on_every_channel_and_sign(channel, sign):
    inputs = startup_clock_fixture()
    trace = inputs[1][0]
    prefix = trace["stamp_ns"] <= 120_000_000
    trace[channel][prefix] = sign * 0.001
    if channel in ("vx", "wz"):
        trace["v" if channel == "vx" else "omega"][prefix] = sign * 0.001
    accepted = audit_startup_clock(*inputs)
    assert accepted["startup"]["passed"], accepted
    trace[channel][prefix] = sign * np.nextafter(0.001, np.inf)
    if channel in ("vx", "wz"):
        trace["v" if channel == "vx" else "omega"][prefix] = sign * np.nextafter(0.001, np.inf)
    rejected = audit_startup_clock(*inputs)
    assert not rejected["startup"]["passed"]
    assert "startup_rest_marker_differs_from_original_six_dimensional_and_rim_predicate" in rejected["startup"]["robots"]["0"]["failures"]
    assert "startup_requires_101_supported_rest_records_spanning_original_100ms" in rejected["startup"]["robots"]["0"]["failures"]


def test_startup_rotates_original_world_velocities_to_relative_components_and_keeps_norms_diagnostic():
    inputs = startup_clock_fixture()
    trace = inputs[1][0]
    trace["qz"], trace["qw"] = np.sin(np.pi / 8), np.cos(np.pi / 8)
    trace["vy"], trace["wy"] = np.sqrt(2) * 0.0009, np.sqrt(2) * 0.0009
    trace["v"], trace["omega"], trace["wz"] = 0.0009, 0.0009, 0.0009
    result = audit_startup_clock(*inputs)
    assert result["startup"]["passed"], result
    measured = result["startup"]["robots"]["0"]["admission_window_velocity"]
    assert np.allclose(measured["relative_linear_component_abs_max_mps"], [0.0009, 0.0009, 0])
    assert measured["linear_norm_max_mps"] > 0.001
    assert measured["angular_norm_max_radps"] > 0.001
    assert measured["linear_world_relative_norm_difference_max_mps"] < 1e-18
    # Both original world XY components fit 1 mm/s, but relative X does not.
    trace["vx"], trace["vy"], trace["v"] = 0.0009, 0.0009, np.sqrt(2) * 0.0009
    rejected = audit_startup_clock(*inputs)
    assert not rejected["startup"]["passed"]
    assert "startup_requires_101_supported_rest_records_spanning_original_100ms" in rejected["startup"]["robots"]["0"]["failures"]


def test_startup_rejects_coherent_logged_rest_failure_without_relying_on_stable_flags():
    inputs = startup_clock_fixture()
    trace = inputs[1][0]
    disturbed = trace["stamp_ns"] == 70_000_000
    trace["vz"][disturbed], trace["startup_rest"][disturbed] = 0.0011, 0
    trace["startup_stable_ns"][disturbed] = 0
    later = trace["stamp_ns"] > 70_000_000
    trace["startup_stable_ns"][later] = trace["stamp_ns"][later] - 71_000_000
    trace["startup_stable_at_admission_ns"][trace["stamp_ns"] >= 120_000_000] = 49_000_000
    report = audit_startup_clock(*inputs)
    errors = report["startup"]["robots"]["0"]["failures"]
    assert errors == ["startup_requires_101_supported_rest_records_spanning_original_100ms"]


@pytest.mark.parametrize("mutation,reason", [
    ("left_only", "startup_requires_101_supported_rest_records_spanning_original_100ms"),
    ("right_only", "startup_requires_101_supported_rest_records_spanning_original_100ms"),
    ("one_contact_forged_both", "startup_requires_101_supported_rest_records_spanning_original_100ms"),
    ("nonboolean_support", "startup_wheel_support_marker_is_not_boolean"),
    ("contact", "startup_requires_101_supported_rest_records_spanning_original_100ms"),
    ("nan", "nonfinite_or_incomplete_1ms_startup_physics"),
    ("infinite_rim", "nonfinite_or_incomplete_1ms_startup_physics"),
    ("missing_tick", "nonfinite_or_incomplete_1ms_startup_physics"),
    ("duplicate_tick", "nonfinite_or_incomplete_1ms_startup_physics"),
    ("only_100_rest_records", "startup_requires_101_supported_rest_records_spanning_original_100ms"),
    ("stable_flag", "startup_stable_marker_differs_from_reconstructed_physical_interval"),
    ("stable_at_admission", "startup_stable_at_admission_marker_is_not_original_interval"),
    ("admission_marker", "startup_admission_or_elapsed_markers_do_not_match_original_epochs"),
    ("first_physics", "startup_admission_or_elapsed_markers_do_not_match_original_epochs"),
    ("startup_elapsed", "startup_admission_or_elapsed_markers_do_not_match_original_epochs"),
    ("task_elapsed", "task_elapsed_marker_is_not_original_admission_clock"),
    ("pre_admission_motion", "actual_motion_before_startup_admission"),
    ("world_frame", "startup_world_to_relative_velocity_frame_inconsistent"),
    ("nonunit_quaternion", "startup_coordinate_transform_has_nonunit_quaternion"),
])
def test_startup_rejects_original_physics_and_marker_counterexamples(mutation, reason):
    inputs = list(startup_clock_fixture())
    trace = inputs[1][0]
    admitted = trace["stamp_ns"] >= 120_000_000
    if mutation == "left_only":
        trace["right_ground_support"] = 0
    elif mutation == "right_only":
        trace["left_ground_support"] = 0
    elif mutation == "one_contact_forged_both":
        trace["ground_contacts"] = 1
    elif mutation == "nonboolean_support":
        trace["left_ground_support"] = 2
    elif mutation == "contact":
        trace["body_contacts"][70] = 1
    elif mutation == "nan":
        trace["wy"][70] = np.nan
    elif mutation == "infinite_rim":
        trace["rim_velocity_r"][70] = np.inf
    elif mutation == "missing_tick":
        inputs[1][0] = np.delete(trace, 70)
    elif mutation == "duplicate_tick":
        inputs[1][0] = np.insert(trace, 70, trace[70])
    elif mutation == "only_100_rest_records":
        trace["left_ground_support"][20] = 0
        trace["startup_stable_ns"] = np.maximum(0, trace["stamp_ns"] - 21_000_000)
        trace["startup_stable_at_admission_ns"][admitted] = 99_000_000
    elif mutation == "stable_flag":
        trace["startup_stable_ns"][120] += 1_000_000
    elif mutation == "stable_at_admission":
        trace["startup_stable_at_admission_ns"][admitted] += 1_000_000
    elif mutation == "admission_marker":
        trace["startup_admission_ns"][admitted] += 20_000_000
    elif mutation == "first_physics":
        trace["startup_first_physics_ns"] = 1_000_000
    elif mutation == "startup_elapsed":
        trace["startup_elapsed_ns"][admitted] = 0
    elif mutation == "task_elapsed":
        trace["task_elapsed_ns"][admitted] = 0
    elif mutation == "pre_admission_motion":
        trace["integrating"][100] = 1
    elif mutation == "world_frame":
        trace["v"] = 0.0005
    elif mutation == "nonunit_quaternion":
        trace["qw"] = 0
    report = audit_startup_clock(*inputs)
    assert not report["startup"]["passed"]
    assert reason in report["startup"]["robots"]["0"]["failures"]
    if mutation == "task_elapsed":
        assert not report["task_clock"]["passed"]


@pytest.mark.parametrize("column", ["left_ground_support", "wx", "rim_velocity_r", "task_elapsed_ns"])
def test_declared_startup_cannot_fall_back_to_legacy_when_new_columns_are_removed(column):
    inputs = list(startup_clock_fixture())
    trace = inputs[1][0]
    inputs[1][0] = trace[[name for name in trace.dtype.names if name != column]]
    report = audit_startup_clock(*inputs)
    assert report["applicable"] and report["status"] == "audited"
    assert not report["startup"]["passed"]
    assert report["startup"]["robots"]["0"]["missing_columns"] == [column]


@pytest.mark.parametrize("which", ["observation", "candidate", "publication", "application", "apply_physics", "observation_frame", "command_frame"])
def test_startup_common_admission_is_bound_to_first_original_source_and_actual_apply(which):
    inputs = list(startup_clock_fixture())
    epoch = 120_000_000
    if which == "observation":
        inputs[3] = {epoch + 20_000_000: {"stamp_ns": epoch + 20_000_000, "frame_id": "world"}}
    elif which == "candidate":
        inputs[2][0] = {epoch + 20_000_000}
    elif which == "publication":
        inputs[4][(0, epoch + 20_000_000)] = inputs[4].pop((0, epoch))
    elif which == "application":
        inputs[5][0][epoch + 20_000_000] = inputs[5][0].pop(epoch)
    elif which == "apply_physics":
        inputs[5][0][epoch]["apply_ns"] += 1_000_000
    elif which == "observation_frame":
        inputs[3][epoch]["frame_id"] = "amr_0/base_link"
    else:
        inputs[4][(0, epoch)]["frame_id"] = "world"
    report = audit_startup_clock(*inputs)
    assert not report["startup"]["passed"], report


@pytest.mark.parametrize("mutation", ["empty", "schema", "rest_limit", "async"])
def test_startup_manifest_has_fixed_schema_and_original_bound(mutation):
    inputs = startup_clock_fixture()
    manifest = inputs[0]
    if mutation == "empty":
        manifest["startup_contract"] = {}
    elif mutation == "schema":
        manifest["startup_contract"]["schema_version"] = 2
    elif mutation == "rest_limit":
        manifest["startup_contract"]["linear_component_limit_mps"] = 0.002
    else:
        manifest["execution_protocol"] = "asynchronous"
    report = audit_startup_clock(*inputs)
    assert report["applicable"] and not report["startup"]["passed"]


@pytest.mark.parametrize("late_ns", [0, 1_000_000])
def test_original_90s_task_deadline_includes_endpoint_and_rejects_late_completion(late_ns):
    completion = 120_000_000 + 90_000_000_000 + late_ns
    inputs = startup_clock_fixture(last_ns=completion + 1_000_000, completed_at=completion)
    report = audit_startup_clock(*inputs)
    assert report["startup"]["passed"], report
    clock = report["task_clock"]
    assert clock["deadline_ns"] == 90_120_000_000
    assert clock["passed"] == (late_ns == 0)
    if late_ns:
        assert "native_fleet_completion_after_original_task_deadline" in clock["failures"]
    else:
        assert clock["completion_elapsed_s"] == 90.0


def test_original_90s_task_clock_starts_at_late_physical_admission():
    admission = 2_000_000_000
    inputs = startup_clock_fixture(admission_ns=admission, last_ns=92_001_000_000, completed_at=92_000_000_000)
    report = audit_startup_clock(*inputs)
    assert report["startup"]["passed"] and report["task_clock"]["passed"], report
    assert report["task_clock"]["completion_elapsed_s"] == 90.0
    assert report["task_clock"]["origin_ns"] == admission
    assert report["startup"]["robots"]["0"]["startup_elapsed_ns"] == 2_000_000_000


def test_valid_startup_does_not_hide_task_timeout_or_extended_effective_horizon():
    inputs = startup_clock_fixture(last_ns=90_121_000_000)
    report = audit_startup_clock(*inputs)
    assert report["startup"]["passed"]
    assert not report["task_clock"]["passed"]
    assert "original_task_deadline_reached_without_fleet_completion" in report["task_clock"]["failures"]
    inputs[0]["config"]["scenario"]["max_time"] = 100.0
    rejected = audit_startup_clock(*inputs)
    assert not rejected["task_clock"]["passed"]
    assert "task_horizon_not_bound_to_original_positive_max_time" in rejected["task_clock"]["failures"]


def test_task_completion_requires_original_observation_candidate_and_complete_physical_coverage():
    inputs = startup_clock_fixture(completed_at=90_120_000_000)
    report = audit_startup_clock(*inputs)
    assert report["startup"]["passed"]
    assert "native_completion_not_covered_by_complete_original_fleet_physics" in report["task_clock"]["failures"]
    inputs[2][0].remove(90_120_000_000)
    rejected = audit_startup_clock(*inputs)
    assert "robot_0_completion_has_no_original_common_observation_and_candidate" in rejected["task_clock"]["failures"]


def test_undeclared_legacy_run_has_independent_not_applicable_startup_and_original_gate_values(tmp_path):
    native_audit_fixture(tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    original = audit_native_execution(tmp_path, write=False)
    assert set(original["gates"]) == NATIVE_VALIDATION_GATES
    assert all(original["gates"].values())
    startup = original["startup_and_task_clock"]
    assert startup["status"] == startup["startup"]["status"] == startup["task_clock"]["status"] == "not_applicable"
    assert startup["gates"] == {} and startup["startup"]["passed"] is None
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["startup_contract"] = startup_contract_manifest()
    manifest["execution_protocol"] = "synchronous"
    write_json(path, manifest)
    declared = audit_native_execution(tmp_path, write=False)
    assert not declared["gates"]["native:startup_rest_and_common_admission"]
    assert {key: value for key, value in declared["gates"].items() if key in NATIVE_VALIDATION_GATES} == original["gates"]
    assert declared["timing"] == original["timing"] and declared["execution"] == original["execution"]
    assert "wx" in declared["startup_and_task_clock"]["startup"]["robots"]["0"]["missing_columns"]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.name != "manifest.json"} == {
        name: digest for name, digest in before.items() if name != "manifest.json"}


def schema2_startup_fixture(**options):
    """Static poses with independent logged zero increments and original clock."""
    inputs = list(startup_clock_fixture(**options))
    inputs[0]["startup_contract"] = startup_contract_manifest(schema_version=2)
    additional = (
        "x y z startup_motion_schema_version startup_motion_valid startup_motion_previous_stamp_ns "
        "startup_motion_dt_ns startup_motion_vx startup_motion_vy startup_motion_vz "
        "startup_motion_wx startup_motion_wy startup_motion_wz raw_relative_vx raw_relative_vy "
        "raw_relative_vz raw_relative_wx raw_relative_wy raw_relative_wz "
        "startup_raw_velocity_finite startup_quaternion_unit"
    ).split()
    traces = []
    for old in inputs[1]:
        trace = np.zeros(len(old), dtype=[(name, float) for name in (*old.dtype.names, *additional)])
        for name in old.dtype.names:
            trace[name] = old[name]
        trace["startup_motion_schema_version"] = 2
        trace["startup_motion_valid"] = 1
        trace["startup_motion_valid"][0] = trace["startup_rest"][0] = 0
        trace["startup_motion_previous_stamp_ns"] = np.r_[-1, old["stamp_ns"][:-1]]
        trace["startup_motion_dt_ns"] = np.r_[0, np.diff(old["stamp_ns"])]
        trace["startup_raw_velocity_finite"] = trace["startup_quaternion_unit"] = 1
        traces.append(trace)
    inputs[1] = traces
    return inputs


def schema2_impulse(inputs, axis, speed):
    """One independently specified pose excursion and return at 70/71 ms."""
    trace = inputs[1][0]
    if axis < 3:
        trace[("x", "y", "z")[axis]][70] = speed * 0.001
    else:
        trace[("qx", "qy", "qz")[axis - 3]][70] = np.sin(speed * 0.001 / 2)
        trace["qw"][70] = np.cos(speed * 0.001 / 2)
    column = ("startup_motion_vx", "startup_motion_vy", "startup_motion_vz",
              "startup_motion_wx", "startup_motion_wy", "startup_motion_wz")[axis]
    trace[column][70], trace[column][71] = speed, -speed
    if abs(speed) > 0.001:
        trace["startup_rest"][70:72] = trace["startup_stable_ns"][70:72] = 0
        trace["startup_stable_ns"][72:] = trace["stamp_ns"][72:] - 72_000_000
        trace["startup_stable_at_admission_ns"][trace["stamp_ns"] >= 120_000_000] = 48_000_000


def test_schema2_accepts_supported_static_pose_with_finite_engine_vertical_velocity():
    inputs = schema2_startup_fixture()
    for trace in inputs[1]:
        trace["vz"] = trace["raw_relative_vz"] = -0.064
    report = audit_startup_clock(*inputs)
    assert report["startup"]["passed"] and report["task_clock"]["passed"], report
    assert report["task_clock"]["status"] == "incomplete"
    for robot in report["startup"]["robots"].values():
        assert robot["admission_window_records"] == 101
        assert robot["admission_window_anchor_records"] == 1
        assert robot["admission_window_anchor_ns"] == 19_000_000
        assert robot["admission_window_velocity"]["pose_linear_component_abs_max_mps"] == [0, 0, 0]
        assert robot["admission_window_velocity"]["raw_relative_linear_component_abs_max_mps"][2] == 0.064
    # The same raw channels remain rejected by explicitly selected schema 1.
    inputs[0]["startup_contract"] = startup_contract_manifest(schema_version=1)
    original = audit_startup_clock(*inputs)
    assert not original["startup"]["passed"]
    assert "fixed_schema_1" in original and "fixed_schema_2" not in original


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("sign", [-1, 1])
def test_schema2_checks_each_translation_and_rotation_component_at_original_bound(axis, sign):
    accepted_inputs = schema2_startup_fixture()
    schema2_impulse(accepted_inputs, axis, sign * 0.001)
    accepted = audit_startup_clock(*accepted_inputs)
    assert accepted["startup"]["passed"], accepted
    rejected_inputs = schema2_startup_fixture()
    schema2_impulse(rejected_inputs, axis, sign * 0.0011)
    rejected = audit_startup_clock(*rejected_inputs)
    assert not rejected["startup"]["passed"]
    assert "startup_requires_101_supported_se3_increments_and_original_pose_anchor_spanning_100ms" in rejected["startup"]["robots"]["0"]["failures"]


@pytest.mark.parametrize("axis,source", [("vx", "v"), ("wz", "omega")])
@pytest.mark.parametrize("sign", [-1, 1])
def test_schema2_static_pose_still_requires_original_controller_source_state_rest(axis, source, sign):
    inputs = schema2_startup_fixture()
    trace = inputs[1][0]
    trace[axis] = trace[f"raw_relative_{axis}"] = trace[source] = sign * 0.001
    assert audit_startup_clock(*inputs)["startup"]["passed"]
    trace[axis] = trace[f"raw_relative_{axis}"] = trace[source] = sign * np.nextafter(0.001, np.inf)
    trace["startup_rest"] = trace["startup_stable_ns"] = 0
    trace["startup_stable_at_admission_ns"][trace["stamp_ns"] >= 120_000_000] = 0
    result = audit_startup_clock(*inputs)
    assert not result["startup"]["passed"]
    assert result["startup"]["robots"]["0"]["admission_window_velocity"]["pose_linear_component_abs_max_mps"] == [0, 0, 0]


def test_schema2_rotates_translation_in_previous_body_frame_and_uses_component_limits():
    inputs = schema2_startup_fixture()
    trace = inputs[1][0]
    trace["qz"], trace["qw"] = np.sin(np.pi/8), np.cos(np.pi/8)
    trace["x"][70] = np.sqrt(2) * 0.0009 * 0.001
    trace["startup_motion_vx"][70:72] = [0.0009, -0.0009]
    trace["startup_motion_vy"][70:72] = [-0.0009, 0.0009]
    accepted = audit_startup_clock(*inputs)
    assert accepted["startup"]["passed"], accepted
    assert accepted["startup"]["robots"]["0"]["admission_window_velocity"]["linear_norm_max_mps"] > 0.001
    trace["x"][70] = trace["y"][70] = 0.0009 * 0.001
    trace["startup_motion_vx"][70:72] = [np.sqrt(2)*0.0009, -np.sqrt(2)*0.0009]
    trace["startup_motion_vy"][70:72] = 0
    result = audit_startup_clock(*inputs)
    assert not result["startup"]["passed"]


def test_schema2_shortest_rotation_log_treats_quaternion_sign_change_as_same_pose():
    inputs = schema2_startup_fixture()
    for trace in inputs[1]:
        trace["qw"][1::2] = -1
    result = audit_startup_clock(*inputs)
    assert result["startup"]["passed"], result
    assert result["startup"]["robots"]["0"]["admission_window_velocity"]["pose_angular_component_abs_max_radps"] == [0, 0, 0]


@pytest.mark.parametrize("column", ["vx", "vy", "vz", "wx", "wy", "wz",
    "raw_relative_vx", "raw_relative_vy", "raw_relative_vz", "raw_relative_wx", "raw_relative_wy", "raw_relative_wz"])
def test_schema2_rejects_nonfinite_in_every_original_world_or_relative_velocity_channel(column):
    inputs = schema2_startup_fixture()
    inputs[1][0][column][70] = np.nan
    result = audit_startup_clock(*inputs)
    assert not result["startup"]["passed"]
    assert "nonfinite_or_incomplete_1ms_startup_physics" in result["startup"]["robots"]["0"]["failures"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "rollback", "nonfinite"])
def test_schema2_entire_csv_integrity_is_required_after_a_valid_admission_window(mutation):
    inputs = schema2_startup_fixture()
    trace = inputs[1][0]
    if mutation == "missing":
        inputs[1][0] = np.delete(trace, 140)
    elif mutation == "duplicate":
        inputs[1][0] = np.insert(trace, 140, trace[140])
    elif mutation == "rollback":
        trace["stamp_ns"][140] = trace["stamp_ns"][139] - 1_000_000
    else:
        trace["z"][140] = np.inf
    result = audit_startup_clock(*inputs)
    assert not result["startup"]["passed"]
    assert "nonfinite_or_incomplete_1ms_startup_physics" in result["startup"]["robots"]["0"]["failures"]


@pytest.mark.parametrize("column", ["x", "y", "z", "startup_motion_schema_version", "startup_motion_valid",
    "startup_motion_previous_stamp_ns", "startup_motion_dt_ns", "startup_motion_vx", "startup_motion_vy", "startup_motion_vz",
    "startup_motion_wx", "startup_motion_wy", "startup_motion_wz", "raw_relative_vx", "raw_relative_vy", "raw_relative_vz",
    "raw_relative_wx", "raw_relative_wy", "raw_relative_wz", "startup_raw_velocity_finite", "startup_quaternion_unit"])
def test_schema2_declaration_rejects_missing_motion_or_raw_channels_without_legacy_fallback(column):
    inputs = schema2_startup_fixture()
    trace = inputs[1][0]
    inputs[1][0] = trace[[name for name in trace.dtype.names if name != column]]
    result = audit_startup_clock(*inputs)
    assert result["applicable"] and "fixed_schema_2" in result
    assert not result["startup"]["passed"]
    assert result["startup"]["robots"]["0"]["missing_columns"] == [column]


@pytest.mark.parametrize("mutation", ["first_valid", "first_rest", "previous", "dt", "version", "valid", "raw_finite",
    "quaternion_unit", "omit_vertical", "omit_roll", "omit_pitch", "raw_frame", "source_observation", "stable", "one_wheel"])
def test_schema2_rejects_forged_validity_components_source_or_stable_markers(mutation):
    inputs = schema2_startup_fixture()
    trace = inputs[1][0]
    if mutation == "first_valid":
        trace["startup_motion_valid"][0] = 1
    elif mutation == "first_rest":
        trace["startup_rest"][0] = 1
    elif mutation == "previous":
        trace["startup_motion_previous_stamp_ns"][70] -= 1_000_000
    elif mutation == "dt":
        trace["startup_motion_dt_ns"][70] = 2_000_000
    elif mutation == "version":
        trace["startup_motion_schema_version"][70] = 1
    elif mutation == "valid":
        trace["startup_motion_valid"][70] = 0
    elif mutation == "raw_finite":
        trace["startup_raw_velocity_finite"][70] = 0
    elif mutation == "quaternion_unit":
        trace["startup_quaternion_unit"][70] = 0
    elif mutation == "omit_vertical":
        trace["z"][70] = 0.00001
    elif mutation in ("omit_roll", "omit_pitch"):
        trace["qx" if mutation == "omit_roll" else "qy"][70] = np.sin(0.00001/2)
        trace["qw"][70] = np.cos(0.00001/2)
    elif mutation == "raw_frame":
        trace["raw_relative_vz"][70] = 0.002
    elif mutation == "source_observation":
        trace["v"][70] = 0.002
    elif mutation == "stable":
        trace["startup_stable_ns"][120] += 1_000_000
    else:
        trace["right_ground_support"][70] = 0
    result = audit_startup_clock(*inputs)
    assert not result["startup"]["passed"], result


def test_schema2_keeps_original_norm_not_norm_squared_quaternion_unit_comparison():
    inputs = schema2_startup_fixture()
    inputs[1][0]["qw"] = 1 + 0.75e-8
    assert audit_startup_clock(*inputs)["startup"]["passed"]
    inputs[1][0]["qw"][70] = 1 + 1.1e-8
    result = audit_startup_clock(*inputs)
    assert not result["startup"]["passed"]
    assert "startup_coordinate_transform_has_nonunit_quaternion" in result["startup"]["robots"]["0"]["failures"]


@pytest.mark.parametrize("mutation", ["first_pose_missing", "only_100_increments", "source_mismatch", "late_completion", "extended_horizon"])
def test_schema2_keeps_pose_anchor_common_source_and_original_90s_clock(mutation):
    inputs = schema2_startup_fixture()
    trace = inputs[1][0]
    if mutation == "first_pose_missing":
        inputs[1][0] = trace[1:]
    elif mutation == "only_100_increments":
        trace["left_ground_support"][20] = 0
        trace["startup_stable_ns"] = np.maximum(0, trace["stamp_ns"] - 21_000_000)
        trace["startup_stable_at_admission_ns"][trace["stamp_ns"] >= 120_000_000] = 99_000_000
    elif mutation == "source_mismatch":
        inputs[2][0] = {140_000_000}
    elif mutation == "late_completion":
        inputs = schema2_startup_fixture(last_ns=90_121_000_000, completed_at=90_121_000_000)
    else:
        inputs[0]["config"]["scenario"]["max_time"] = 120.0
    result = audit_startup_clock(*inputs)
    if mutation in ("late_completion", "extended_horizon"):
        assert not result["task_clock"]["passed"]
    else:
        assert not result["startup"]["passed"]


def test_explicit_schema2_manifest_keeps_all_original_limits_and_source_state_channels():
    original, current = startup_contract_manifest(schema_version=1), startup_contract_manifest(schema_version=2)
    assert startup_contract_manifest() == original
    assert original["schema_version"] == 1 and current["schema_version"] == 2
    assert current["linear_component_limit_mps"] == current["angular_component_limit_radps"] == current["rim_speed_limit_mps"] == 0.001
    assert current["source_state_rest_channels"] == ["raw_relative_vx", "raw_relative_wz"]
    assert current["source_state_linear_limit_mps"] == current["source_state_angular_limit_radps"] == 0.001
    assert current["stable_record_count"] == 101 and current["stable_pose_record_count"] == 102
    assert current["stable_duration_ns"] == 100_000_000
    with pytest.raises(ValueError):
        startup_contract_manifest(schema_version=3)


@pytest.mark.parametrize("position0,quaternion0,position1,quaternion1,expected", [
    ([1.8712965646837354, 2.03276947931381, 3.236611134239146],
     [0.50347719231509, -0.5964473830608843, 0.5208219027277874, -0.34569608284929093],
     [1.871296710954754, 2.032769296137693, 3.2366094715871276],
     [0.5034771923045559, -0.5964473834137425, 0.5208219025278534, -0.3456960825570468],
     [-4.7504128430127364e-05, 0.0015856380896999969, 0.0005503232149331456,
      -8.930459705069893e-07, 4.022282507065711e-07, 2.016967148854576e-07]),
    ([0.5896105193615417, -2.507522594260081, -0.8755900004227675],
     [0.5804801873560377, -0.23148664437224592, -0.569505073946295, -0.5339669056353604],
     [0.5896105193615417, -2.507522594260081, -0.8755900004227675],
     [0.5804801873560377, -0.23148664437224592, -0.569505073946295, -0.5339669056353604],
     [0, 0, 0, 0, 0, 0]),
    ([-3.2237707404961657, -2.3829640886023045, -1.9630489403629836],
     [0.6131853860280575, -0.054175806423932146, -0.7837114253762629, 0.08285569440083708],
     [-3.223772289638857, -2.382962534284695, -1.9630488183815666],
     [-0.613185386028023, 0.05417580642391734, 0.7837114253762925, -0.08285569440082255],
     [-5.834228471979611e-05, -0.0015993623083058305, 0.0015064070365312873,
      -1.4307999229856705e-11, -8.94926494021675e-11, -4.206357484548562e-11]),
])
def test_schema2_matches_actual_cpp_binary64_pose_increment_references(position0, quaternion0, position1, quaternion1, expected):
    """Actual GCC11 tracker exports: fixed-seed cases 59, 64 and 105."""
    trace = np.zeros(2, dtype=[(name, float) for name in ("stamp_ns", "x", "y", "z", "qx", "qy", "qz", "qw")])
    trace["stamp_ns"] = [1_000_000_000, 1_001_000_000]
    for axis, name in enumerate(("x", "y", "z")):
        trace[name] = [position0[axis], position1[axis]]
    for axis, name in enumerate(("qx", "qy", "qz", "qw")):
        trace[name] = [quaternion0[axis], quaternion1[axis]]
    result = _startup_pose_motion(trace)
    assert result["valid"][1] and result["unit"].all()
    assert np.array_equal(result["motion"][1].view(np.uint64), np.asarray(expected, dtype=np.float64).view(np.uint64))
