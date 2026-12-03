"""Reject diagnostic-only braking claims without corresponding physical response."""

import json
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.timing import (
    controller_timing_summary as shared_controller_timing_summary,
    dmpc_control_hold_summary,
    numeric_duration,
)
from distributed_controller.validation import (
    FaultProbeProgress,
    audit_fault_responses,
    audit_validation,
    clearance_acceptance,
    controller_timing_summary,
    required_validation_gates,
)
from physical_trace_fixture import native_fixture, synthetic_run_report, write_json


CPP_ONLINE_FIELDS = (
    "decode_s", "constraints_s", "qp_s", "filter_s", "publish_s", "callback_s",
    "receipt_to_command_s", "full_online_chain_s", "guidance_s", "geometry_s",
    "responsibility_s", "qualification_s",
)
BAD_TIMING_DURATIONS = (
    pytest.param(None, id="null"),
    pytest.param(False, id="boolean_zero"),
    pytest.param("0.001", id="numeric_string"),
    pytest.param(-0.001, id="negative"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="infinity"),
    pytest.param(1e308, id="milliseconds_overflow"),
    pytest.param(10**400, id="outside_double_range"),
)


def cpp_timing_row(**changes):
    row = {field: 0.001 for field in CPP_ONLINE_FIELDS}
    row.update(
        backend="amr_control_core_cpp17_double", cycle_index=1,
        source_epoch_ns=500_000_000, dmpc_replanning=False,
        dmpc_single_car_ocp_s=None, dmpc_fleet_ocp_sum_s=0.0,
        dmpc_replan_round_s=None, dmpc_control_hold_s=0.02,
    )
    row.update(changes)
    return row


def cpp_replanning_timing_row(**changes):
    """Synthetic period/accounting input, without ROS or physical evidence."""
    row = cpp_timing_row(
        dmpc_replanning=True, dmpc_single_car_ocp_s=0.024,
        dmpc_fleet_ocp_sum_s=0.049, dmpc_replan_round_s=0.050,
        dmpc_control_hold_s=0.02,
    )
    row.update(changes)
    return row


def native_trace():
    trace = np.zeros(
        1001,
        dtype=[
            (name, float)
            for name in "stamp_ns command_stamp_ns brake watchdog v omega ref_v ref_w integrating".split()
        ],
    )
    trace["stamp_ns"] = np.arange(len(trace)) * 1_000_000
    trace["v"] = 0.3
    return trace


def test_brake_flag_is_insufficient_if_the_physical_command_never_braked():
    trace = native_trace()
    metrics = [
        {
            "robot_id": 0,
            "cycle_index": 1,
            "deadline_missed": True,
            "command_brake": True,
            "command_stamp_ns": 100_000_000,
        }
    ]
    assert not audit_fault_responses({}, [trace], [], metrics)["all_late_cycles_braked"]
    trace["brake"][110:130] = 1
    trace["command_stamp_ns"][110:130] = 100_000_000
    assert audit_fault_responses({}, [trace], [], metrics)["all_late_cycles_braked"]
    # Applying the brake after the age bound does not pass the same gate.
    trace["brake"] = 0
    trace["brake"][300:320] = 1
    trace["command_stamp_ns"][300:320] = 100_000_000
    assert not audit_fault_responses({}, [trace], [], metrics)["all_late_cycles_braked"]


def test_blackout_requires_motion_then_sustained_unquantized_rest():
    trace = native_trace()
    trace["watchdog"][220:900] = 1
    trace["brake"][220:900] = 1
    events = [
        {"stamp_ns": 100_000_000, "observation_blackout": True},
        {"stamp_ns": 900_000_000, "observation_blackout": False},
    ]
    assert not audit_fault_responses({}, [trace], events, [])["moving_blackout_stopped"]
    trace["v"][700:900] = 0.0005
    assert audit_fault_responses({}, [trace], events, [])["moving_blackout_stopped"]
    trace["v"][700:805] = 0.002
    assert not audit_fault_responses({}, [trace], events, [])["moving_blackout_stopped"]


def test_cold_cycle_requires_a_complete_continuous_physical_watchdog_window():
    trace = native_trace()
    trace["command_stamp_ns"] = -1
    trace["watchdog"] = trace["brake"] = 1
    row = {
        "robot_id": 0,
        "cycle_index": 1,
        "deadline_missed": True,
        "command_brake": True,
        "command_stamp_ns": 100_000_000,
    }
    result = audit_fault_responses({}, [trace], [], [row])
    assert result["all_late_cycles_braked"]
    assert result["late_cycles"][0]["response_source"] == "continuous_watchdog_braking"
    for field in ("watchdog", "brake", "ref_v", "ref_w", "integrating"):
        changed = trace.copy()
        changed[field][180] = 0 if field in ("watchdog", "brake") else 1
        assert not audit_fault_responses({}, [changed], [], [row])["all_late_cycles_braked"]
    for cropped in (trace[120:], trace[:220], np.delete(trace, np.arange(150, 180))):
        assert not audit_fault_responses({}, [cropped], [], [row])["all_late_cycles_braked"]


def native_published_brake_fixture():
    """A late brake uses the previous source, as in the retained v6 DMPC run."""
    trace = np.zeros(1001, dtype=[(name, float) for name in (
        "stamp_ns command_stamp_ns sequence receipt_ns applied_ns brake watchdog "
        "v omega ref_v ref_w integrating"
    ).split()])
    trace["stamp_ns"] = np.arange(len(trace)) * 1_000_000
    trace["command_stamp_ns"] = -1
    trace["v"] = 0.3
    trace["command_stamp_ns"][110:130] = 80_000_000
    trace["sequence"][110:130] = 5
    trace["receipt_ns"][110:130] = 109_000_000
    trace["applied_ns"][110:130] = 110_000_000
    trace["brake"][110:130] = 1
    metric = {
        "backend": "amr_control_core_cpp17_double", "robot_id": 0,
        "cycle_index": 2, "source_epoch_ns": 100_000_000, "sequence": 6,
        "deadline_missed": True, "command_brake": True,
        "command_stamp_ns": 100_000_000, "receipt_steady_ns": 1000,
        "publish_steady_ns": 2000,
    }
    command = {
        "kind": "command", "robot_id": 0, "topic": "emergency_stop",
        "stamp_ns": 100_000_000, "source_epoch_ns": 80_000_000, "sequence": 5,
        "publish_ns": 100_000_000, "publish_steady_ns": 1900,
        "not_before_ns": 100_000_000, "not_after_ns": 200_000_000,
        "hold_until_ns": 120_000_000, "brake": True, "qualified": False,
        "history_epoch": -1, "raw_control": [0.0, 0.0], "net": [0.0, 0.0],
    }
    report = {
        "kind": "execution_report", "robot_id": 0, "stamp_ns": 110_000_000,
        "source_epoch_ns": 80_000_000, "sequence": 5, "receipt_ns": 109_000_000,
        "publish_ns": 100_000_000, "publish_steady_ns": 1900,
        "command_receipt_steady_ns": 2100, "apply_steady_ns": 2200,
        "planned_apply_ns": 100_000_000, "apply_ns": 110_000_000,
        "hold_until_ns": 120_000_000, "phase": 4, "valid": True,
        "brake": True, "history_epoch": -1, "reason": "explicit_emergency_brake",
        "raw_control": [0.0, 0.0], "requested_net": [0.0, 0.0],
    }
    return trace, metric, [command, report]


def test_native_brake_publication_binds_the_previous_source_to_actual_apply():
    trace, metric, records = native_published_brake_fixture()
    result = audit_fault_responses({}, [trace], [], [metric], records=records)
    response = result["late_cycles"][0]
    assert result["all_late_cycles_braked"]
    assert response["response_source"] == "bound_native_controller_command"
    assert response["physical_brake_stamp_ns"] == 110_000_000
    assert response["brake_source_epoch_ns"] == 80_000_000
    assert response["brake_publish_ns"] == 100_000_000


@pytest.mark.parametrize("record_index,field,value", [
    (0, "topic", "net_command"), (0, "brake", False), (0, "qualified", True),
    (0, "history_epoch", 80_000_000), (0, "raw_control", [0.1, 0.0]),
    (0, "stamp_ns", 80_000_000), (0, "publish_steady_ns", 900),
    (0, "publish_steady_ns", 2001), (0, "hold_until_ns", 140_000_000),
    (1, "sequence", 6), (1, "source_epoch_ns", 100_000_000),
    (1, "publish_steady_ns", 1800), (1, "receipt_ns", 99_000_000),
    (1, "apply_steady_ns", 2000), (1, "phase", 5), (1, "valid", False),
    (1, "brake", False), (1, "reason", "physical_command_watchdog"),
    (1, "requested_net", [0.1, 0.0]), (1, "stamp_ns", 111_000_000),
])
def test_native_brake_requires_the_complete_publication_report_binding(record_index, field, value):
    trace, metric, records = native_published_brake_fixture()
    records[record_index][field] = value
    assert not audit_fault_responses({}, [trace], [], [metric], records=records)["all_late_cycles_braked"]


@pytest.mark.parametrize("field,value", [
    ("command_stamp_ns", 100_000_000), ("sequence", 6),
    ("receipt_ns", 108_000_000), ("applied_ns", 111_000_000),
    ("brake", 0), ("integrating", 1), ("ref_v", 0.1), ("ref_w", 0.1),
])
def test_native_brake_requires_matching_physics_at_the_actual_apply(field, value):
    trace, metric, records = native_published_brake_fixture()
    trace[field][110] = value
    assert not audit_fault_responses({}, [trace], [], [metric], records=records)["all_late_cycles_braked"]


@pytest.mark.parametrize("missing", ("command", "report", "physics"))
def test_native_brake_rejects_missing_original_record_or_apply_sample(missing):
    trace, metric, records = native_published_brake_fixture()
    if missing == "command":
        records = records[1:]
    elif missing == "report":
        records = records[:1]
    else:
        trace = np.delete(trace, 110)
    assert not audit_fault_responses({}, [trace], [], [metric], records=records)["all_late_cycles_braked"]


def test_native_brake_keeps_the_original_response_age_budget():
    trace, metric, records = native_published_brake_fixture()
    config = {"calibration": {"envelope": {"source_to_execution_age_s": 0.01}}}
    assert not audit_fault_responses(config, [trace], [], [metric], records=records)["all_late_cycles_braked"]


@pytest.mark.parametrize(
    "gap,required,generic,protocol",
    [
        (0.01, 0.02, False, False),
        (0.0199999, 0.02, False, False),
        (0.02, 0.02, True, True),
        (0.018, 0.015, True, False),
        (0.04, None, False, False),
    ],
)
def test_full_acceptance_separates_declared_clearance_and_20mm_protocol(
    tmp_path, gap, required, generic, protocol
):
    directory = tmp_path / "native"
    config = native_fixture(directory, pair_gap=gap, required=required)
    report = audit_validation(directory)
    assert report["passed"] is generic
    assert report["passed_20mm_protocol"] is protocol
    assert report["swept"]["strictly_positive"]
    geometric = {
        "independent_clearance_requirement_declared",
        "continuous_required_wall_clearance",
        "continuous_required_pair_clearance",
    }
    assert all(value for key, value in report["gates"].items() if key not in geometric)
    acceptance = clearance_acceptance(report, config)
    assert acceptance["passed_20mm_protocol"] is protocol
    assert acceptance["required_clearance_passed"] is generic


def test_dmpc_holding_cycles_are_not_ocp_samples():
    rows = [
        {"cycle_index": 1, "dmpc_replanning": True, "callback_s": 0.054,
         "dmpc_single_car_ocp_s": 0.024, "dmpc_fleet_ocp_sum_s": 0.049,
         "dmpc_replan_round_s": 0.050, "dmpc_control_hold_s": 0.02},
        {"cycle_index": 2, "dmpc_replanning": False, "callback_s": 0.001,
         "dmpc_single_car_ocp_s": None, "dmpc_fleet_ocp_sum_s": 0.0,
         "dmpc_replan_round_s": None},
    ]
    summary = controller_timing_summary(rows)
    assert summary["valid"]
    for field, phase, milliseconds in (
        ("dmpc_single_car_ocp_s", "dmpc_single_car_ocp_ms", 24.0),
        ("dmpc_fleet_ocp_sum_s", "dmpc_fleet_ocp_sum_ms", 49.0),
        ("dmpc_replan_round_s", "dmpc_replan_round_ms", 50.0),
    ):
        assert summary["phases"][phase] == {
            key: milliseconds for key in ("p50", "p95", "p99", "max")
        }
        assert summary["sample_counts"][field]["measured_samples"] == 1
        assert summary["sample_counts"][field]["inactive_cycles"] == 1
        assert summary["sample_counts"][field]["expected_samples"] == 1
    assert summary["sample_counts"]["callback_s"]["measured_samples"] == 2


@pytest.mark.parametrize("bad_duration", [None, float("nan"), float("inf"), 1e308, -0.001, True, "0.001"])
def test_invalid_online_timing_fails_complete_accounting(tmp_path, bad_duration):
    directory = tmp_path / "invalid_timing"
    native_fixture(directory)
    path = directory / "telemetry.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["kind"] == "controller_metrics" and record["robot_id"] == 0:
            record["callback_s"] = bad_duration
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = audit_validation(directory)
    assert not report["passed"]
    assert not report["gates"]["all_cycle_metrics_recorded"]
    assert not report["gates"]["callback_p99_below_20ms"]
    assert report["timing"]["0"]["timing_sample_counts"]["callback_s"]["invalid_samples"]


@pytest.mark.parametrize("mutation", ["null", "missing", "holding_work"])
def test_actual_dmpc_replan_requires_a_valid_work_sample(mutation):
    row = {"cycle_index": 1, "source_epoch_ns": 500_000_000,
           "dmpc_replanning": True, "dmpc_single_car_ocp_s": 0.024,
            "dmpc_fleet_ocp_sum_s": 0.049, "dmpc_replan_round_s": 0.050,
            "dmpc_control_hold_s": 0.02}
    if mutation == "null":
        row["dmpc_single_car_ocp_s"] = None
    elif mutation == "missing":
        row.pop("dmpc_replan_round_s")
    else:
        row["dmpc_replanning"] = False
    summary = controller_timing_summary([row])
    assert not summary["valid"]
    assert any(count["invalid_samples"] for count in summary["sample_counts"].values())


@pytest.mark.parametrize("missing", CPP_ONLINE_FIELDS)
def test_cpp_online_timing_cannot_omit_an_entire_field(missing):
    row = cpp_timing_row()
    assert controller_timing_summary([row])["valid"]
    row.pop(missing)
    summary = controller_timing_summary([row])
    assert not summary["valid"]
    assert summary["sample_counts"][missing]["missing_fields"] == 1
    assert summary["sample_counts"][missing]["invalid_samples"][0]["reason"] == "native_online_duration_missing"


@pytest.mark.parametrize("flag", [None, "missing", 0, 1, "false"])
def test_cpp_ocp_statistics_require_the_original_replanning_flag(flag):
    row = cpp_timing_row(
        dmpc_replanning=flag, dmpc_single_car_ocp_s=0.024,
        dmpc_fleet_ocp_sum_s=0.049, dmpc_replan_round_s=0.050,
    )
    if flag == "missing":
        row.pop("dmpc_replanning")
    summary = controller_timing_summary([row])
    assert not summary["valid"]
    for field in ("dmpc_single_car_ocp_s", "dmpc_fleet_ocp_sum_s", "dmpc_replan_round_s"):
        assert summary["sample_counts"][field]["measured_samples"] == 0
        assert summary["sample_counts"][field]["invalid_samples"][0]["reason"] == "native_replanning_flag_missing_or_malformed"


def test_shared_timing_summary_keeps_the_validation_api_and_correct_field_names():
    assert controller_timing_summary is shared_controller_timing_summary
    rows = [cpp_timing_row(), cpp_timing_row(cycle_index=2)]
    original = deepcopy(rows)
    summary = shared_controller_timing_summary(iter(rows))
    assert rows == original
    assert summary["valid"]
    assert set(summary["phases"]) == {
        "decode_ms", "constraints_ms", "qp_ms", "filter_ms", "publish_ms",
        "callback_ms", "receipt_to_command_ms", "full_online_chain_ms",
        "guidance_ms", "geometry_ms", "responsibility_ms", "qualification_ms",
        "dmpc_single_car_ocp_ms", "dmpc_fleet_ocp_sum_ms", "dmpc_replan_round_ms",
    }
    assert summary["sample_counts"]["full_online_chain_s"]["expected_samples"] == 2
    assert summary["sample_counts"]["full_online_chain_s"]["measured_samples"] == 2


@pytest.mark.parametrize("value,expected", [
    (0, 0.0), (0.001, 0.001), (-0.0, 0.0), (np.float64(0.002), 0.002),
    (np.int64(1), 1.0), (Fraction(1, 2), 0.5), (1e308, 1e308),
])
def test_shared_duration_accepts_finite_nonnegative_real_seconds(value, expected):
    assert numeric_duration(value) == expected


@pytest.mark.parametrize("value", [
    None, False, True, "0.001", float("nan"), float("inf"), -0.001,
    pytest.param(10**400, id="outside_double_range"),
    pytest.param(Fraction(-1, 10**400), id="negative_below_double_resolution"),
])
def test_shared_duration_rejects_unavailable_seconds_without_raising(value):
    assert numeric_duration(value) is None


@pytest.mark.parametrize("field", CPP_ONLINE_FIELDS)
@pytest.mark.parametrize("bad_duration", BAD_TIMING_DURATIONS)
def test_every_cpp_online_phase_requires_a_valid_measurement(field, bad_duration):
    row = cpp_timing_row(**{field: bad_duration})
    summary = controller_timing_summary([row])
    count = summary["sample_counts"][field]
    assert not summary["valid"]
    assert count["expected_samples"] == 1
    assert count["measured_samples"] == 0
    assert count["missing_fields"] == 0
    assert len(count["invalid_samples"]) == 1


@pytest.mark.parametrize("field,phase,measured_ms", [
    ("dmpc_single_car_ocp_s", "dmpc_single_car_ocp_ms", 24.0),
    ("dmpc_fleet_ocp_sum_s", "dmpc_fleet_ocp_sum_ms", 49.0),
    ("dmpc_replan_round_s", "dmpc_replan_round_ms", 50.0),
])
@pytest.mark.parametrize("bad_duration", BAD_TIMING_DURATIONS)
def test_invalid_actual_replan_remains_in_the_expected_ocp_denominator(
    field, phase, measured_ms, bad_duration
):
    active = cpp_timing_row(
        dmpc_replanning=True, dmpc_single_car_ocp_s=0.024,
        dmpc_fleet_ocp_sum_s=0.049, dmpc_replan_round_s=0.050,
        dmpc_control_hold_s=0.02,
    )
    failed = {**active, "cycle_index": 3, "source_epoch_ns": 540_000_000,
              field: bad_duration}
    summary = controller_timing_summary([active, cpp_timing_row(cycle_index=2), failed])
    count = summary["sample_counts"][field]
    assert not summary["valid"]
    assert count["recorded_cycles"] == 3
    assert count["expected_samples"] == 2
    assert count["measured_samples"] == 1
    assert count["inactive_cycles"] == 1
    assert len(count["invalid_samples"]) == 1
    assert count["invalid_samples"][0]["source_epoch_ns"] == 540_000_000
    assert summary["phases"][phase] == {
        key: measured_ms for key in ("p50", "p95", "p99", "max")
    }


@pytest.mark.parametrize("field", [
    "dmpc_single_car_ocp_s", "dmpc_fleet_ocp_sum_s", "dmpc_replan_round_s",
])
def test_missing_actual_replan_is_invalid_and_stays_in_the_expected_denominator(field):
    row = cpp_timing_row(
        dmpc_replanning=True, dmpc_single_car_ocp_s=0.024,
        dmpc_fleet_ocp_sum_s=0.049, dmpc_replan_round_s=0.050,
        dmpc_control_hold_s=0.02,
    )
    row.pop(field)
    count = controller_timing_summary([row])["sample_counts"][field]
    assert count["expected_samples"] == 1
    assert count["measured_samples"] == 0
    assert count["missing_fields"] == 1
    assert count["invalid_samples"][0]["reason"] == "active_ocp_duration_missing"


def test_holding_nulls_are_inactive_and_omissions_are_also_counted_as_missing():
    omitted = cpp_timing_row(cycle_index=2)
    for field in ("dmpc_single_car_ocp_s", "dmpc_fleet_ocp_sum_s", "dmpc_replan_round_s"):
        omitted.pop(field)
    summary = controller_timing_summary([cpp_timing_row(), omitted])
    assert summary["valid"]
    for field in ("dmpc_single_car_ocp_s", "dmpc_fleet_ocp_sum_s", "dmpc_replan_round_s"):
        count = summary["sample_counts"][field]
        assert count["expected_samples"] == 0
        assert count["measured_samples"] == 0
        assert count["inactive_cycles"] == 2
        assert count["missing_fields"] == 1
        assert not count["invalid_samples"]
    assert summary["phases"]["dmpc_single_car_ocp_ms"] is None
    assert summary["phases"]["dmpc_fleet_ocp_sum_ms"] is None
    assert summary["phases"]["dmpc_replan_round_ms"] is None


def test_legacy_callback_only_rows_do_not_claim_complete_native_or_ocp_measurements():
    summary = controller_timing_summary([{"callback_s": 0.001}])
    assert summary["valid"]
    assert summary["phases"]["callback_ms"]["p99"] == 1.0
    count = summary["sample_counts"]["full_online_chain_s"]
    assert count["expected_samples"] == 1
    assert count["measured_samples"] == 0
    assert count["missing_fields"] == 1
    assert summary["phases"]["full_online_chain_ms"] is None
    assert summary["sample_counts"]["dmpc_fleet_ocp_sum_s"]["expected_samples"] == 0
    assert summary["phases"]["dmpc_fleet_ocp_sum_ms"] is None


def test_a_recorded_legacy_ocp_cannot_be_sampled_without_a_boolean_replanning_flag():
    summary = controller_timing_summary([{"callback_s": 0.001, "dmpc_fleet_ocp_sum_s": 0.049}])
    assert not summary["valid"]
    assert summary["sample_counts"]["dmpc_fleet_ocp_sum_s"]["measured_samples"] == 0
    assert summary["phases"]["dmpc_fleet_ocp_sum_ms"] is None


def test_cpp_frame_without_an_algorithm_result_keeps_missing_phases_unqualified():
    row = {
        "backend": "amr_control_core_cpp17_double", "cycle_index": 1,
        "decode_s": 0.001, "publish_s": 0.001, "callback_s": 0.002,
        "receipt_to_command_s": 0.003, "guidance_s": 0.001,
        "full_online_chain_s": 0.004,
    }
    summary = controller_timing_summary([row])
    assert not summary["valid"]
    for field in ("qp_s", "constraints_s", "geometry_s", "responsibility_s", "qualification_s", "filter_s"):
        count = summary["sample_counts"][field]
        assert count["measured_samples"] == 0
        assert count["missing_fields"] == 1
        assert count["invalid_samples"][0]["reason"] == "native_online_duration_missing"
    assert summary["sample_counts"]["dmpc_fleet_ocp_sum_s"]["measured_samples"] == 0


def test_empty_timing_groups_have_no_measured_percentiles():
    summary = controller_timing_summary([])
    assert all(value is None for value in summary["phases"].values())
    assert all(count["expected_samples"] == count["measured_samples"] == 0
               for count in summary["sample_counts"].values())


def test_dmpc_hold_periods_count_all_actual_replans_and_keep_seconds_separate():
    rows = [
        cpp_replanning_timing_row(),
        cpp_replanning_timing_row(cycle_index=2, source_epoch_ns=520_000_000),
        cpp_replanning_timing_row(cycle_index=3, source_epoch_ns=540_000_000,
                                  dmpc_control_hold_s=0.05),
        cpp_timing_row(cycle_index=4, source_epoch_ns=560_000_000,
                       dmpc_control_hold_s=0.1),
    ]
    original = deepcopy(rows)
    summary = controller_timing_summary(rows)
    hold = dmpc_control_hold_summary(iter(rows))
    assert rows == original
    assert summary["valid"]
    assert summary["dmpc_control_hold_summary"] == hold == {
        "recorded_cycles": 4, "expected_samples": 3, "measured_samples": 3,
        "inactive_cycles": 1, "missing_fields": 0, "invalid_sample_count": 0,
        "invalid_samples": [], "valid": True, "values_s": [0.02, 0.05],
        "expected_dmpc_control_hold_s": None, "mismatched_samples": 0,
    }
    assert len(summary["phases"]) == 15
    assert "dmpc_control_hold_ms" not in summary["phases"]
    assert "dmpc_control_hold_s" not in summary["sample_counts"]
    assert summary["phases"]["dmpc_single_car_ocp_ms"]["p50"] == 24.0


@pytest.mark.parametrize("bad_period", BAD_TIMING_DURATIONS + (
    pytest.param(0, id="zero"),
    pytest.param(-0.0, id="negative_zero"),
    pytest.param(True, id="boolean_one"),
    pytest.param(1e306, id="finite_seconds_overflow_milliseconds"),
    pytest.param(Fraction(1, 10**400), id="positive_period_below_double_resolution"),
))
def test_actual_replan_invalid_period_is_retained_and_invalidates_complete_timing(bad_period):
    row = cpp_replanning_timing_row(dmpc_control_hold_s=bad_period)
    summary = controller_timing_summary([row])
    hold = summary["dmpc_control_hold_summary"]
    assert not summary["valid"]
    assert not hold["valid"]
    assert hold["recorded_cycles"] == hold["expected_samples"] == 1
    assert hold["measured_samples"] == hold["missing_fields"] == 0
    assert hold["invalid_sample_count"] == len(hold["invalid_samples"]) == 1
    assert hold["values_s"] == []
    assert hold["invalid_samples"][0]["cycle_index"] == 1
    assert hold["invalid_samples"][0]["source_epoch_ns"] == 500_000_000
    assert all(not count["invalid_samples"] for count in summary["sample_counts"].values())


def test_actual_replan_missing_period_is_counted_without_imputing_a_value():
    row = cpp_replanning_timing_row()
    row.pop("dmpc_control_hold_s")
    summary = controller_timing_summary([row])
    hold = summary["dmpc_control_hold_summary"]
    assert not summary["valid"] and not hold["valid"]
    assert hold["expected_samples"] == hold["missing_fields"] == 1
    assert hold["measured_samples"] == 0 and hold["values_s"] == []
    assert hold["invalid_samples"] == [{
        "cycle_index": 1, "source_epoch_ns": 500_000_000,
        "reason": "active_dmpc_control_hold_missing",
    }]
    assert all(not count["invalid_samples"] for count in summary["sample_counts"].values())


def test_partial_actual_period_measurements_keep_missing_and_invalid_replans_in_denominator():
    missing = cpp_replanning_timing_row(cycle_index=3, source_epoch_ns=540_000_000)
    missing.pop("dmpc_control_hold_s")
    rows = [
        cpp_replanning_timing_row(),
        cpp_replanning_timing_row(cycle_index=2, source_epoch_ns=520_000_000,
                                  dmpc_control_hold_s=None),
        missing,
        cpp_timing_row(cycle_index=4, source_epoch_ns=560_000_000),
        cpp_replanning_timing_row(cycle_index=5, source_epoch_ns=580_000_000),
    ]
    hold = controller_timing_summary(rows)["dmpc_control_hold_summary"]
    assert not hold["valid"]
    assert hold["recorded_cycles"] == 5
    assert hold["expected_samples"] == 4
    assert hold["measured_samples"] == 2
    assert hold["inactive_cycles"] == hold["missing_fields"] == 1
    assert hold["invalid_sample_count"] == 2
    assert hold["values_s"] == [0.02]
    assert [item["source_epoch_ns"] for item in hold["invalid_samples"]] == [520_000_000, 540_000_000]


@pytest.mark.parametrize("unused_period", BAD_TIMING_DURATIONS + (
    pytest.param(0, id="zero"), pytest.param(0.02, id="normal_period"),
))
def test_nonreplanning_full_poly_or_holding_cycles_do_not_supply_period_samples(unused_period):
    summary = controller_timing_summary([cpp_timing_row(dmpc_control_hold_s=unused_period)])
    hold = summary["dmpc_control_hold_summary"]
    assert summary["valid"] and hold["valid"]
    assert hold["expected_samples"] == hold["measured_samples"] == hold["missing_fields"] == 0
    assert hold["invalid_sample_count"] == 0 and hold["invalid_samples"] == []
    assert hold["inactive_cycles"] == 1
    assert hold["values_s"] == []


def test_nonreplanning_cycle_with_no_period_metadata_stays_valid():
    row = cpp_timing_row()
    row.pop("dmpc_control_hold_s")
    summary = controller_timing_summary([row])
    hold = summary["dmpc_control_hold_summary"]
    assert summary["valid"] and hold["valid"]
    assert hold["recorded_cycles"] == hold["inactive_cycles"] == 1
    assert hold["expected_samples"] == hold["missing_fields"] == 0


@pytest.mark.parametrize("flag", [None, "missing", 0, 1, "false"])
def test_cpp_period_metadata_cannot_classify_a_malformed_replanning_flag(flag):
    row = cpp_timing_row(dmpc_replanning=flag)
    if flag == "missing":
        row.pop("dmpc_replanning")
    summary = controller_timing_summary([row])
    hold = summary["dmpc_control_hold_summary"]
    assert not summary["valid"] and not hold["valid"]
    assert hold["expected_samples"] == hold["measured_samples"] == 0
    assert hold["values_s"] == []
    assert hold["invalid_sample_count"] == 1
    assert hold["invalid_samples"][0]["reason"] == "native_replanning_flag_missing_or_malformed"


def test_legacy_callback_only_and_empty_populations_do_not_invent_period_samples():
    for rows in ([], [{"callback_s": 0.001}]):
        summary = controller_timing_summary(rows)
        hold = summary["dmpc_control_hold_summary"]
        assert summary["valid"] and hold["valid"]
        assert hold["recorded_cycles"] == len(rows)
        assert hold["expected_samples"] == hold["measured_samples"] == hold["missing_fields"] == 0
        assert hold["invalid_sample_count"] == 0 and hold["values_s"] == []


@pytest.mark.parametrize("period", [0.01, 0.1, np.nextafter(0.02, np.inf)])
def test_declared_dmpc_hold_rejects_different_actual_replan_period(period):
    row = cpp_replanning_timing_row(dmpc_control_hold_s=period)
    summary = controller_timing_summary([row], expected_dmpc_control_hold_s=0.02)
    hold = summary["dmpc_control_hold_summary"]
    assert not summary["valid"] and not hold["valid"]
    assert hold["expected_dmpc_control_hold_s"] == 0.02
    assert hold["expected_samples"] == hold["mismatched_samples"] == 1
    assert hold["measured_samples"] == hold["missing_fields"] == 0
    assert hold["invalid_sample_count"] == 1 and hold["values_s"] == []
    assert hold["invalid_samples"] == [{
        "cycle_index": 1, "source_epoch_ns": 500_000_000,
        "reason": "active_dmpc_control_hold_mismatch",
        "recorded_dmpc_control_hold_s": period,
        "expected_dmpc_control_hold_s": 0.02,
    }]
    assert all(not count["invalid_samples"] for count in summary["sample_counts"].values())


def test_declared_dmpc_hold_accepts_configured_value_and_ignores_inactive_periods():
    no_period = cpp_timing_row(cycle_index=3, source_epoch_ns=540_000_000)
    no_period.pop("dmpc_control_hold_s")
    rows = [
        cpp_replanning_timing_row(dmpc_control_hold_s=0.05),
        cpp_timing_row(cycle_index=2, source_epoch_ns=520_000_000,
                       dmpc_control_hold_s=0.1),
        no_period,
    ]
    original = deepcopy(rows)
    summary = controller_timing_summary(iter(rows), expected_dmpc_control_hold_s=0.05)
    hold = dmpc_control_hold_summary(rows, expected_dmpc_control_hold_s=0.05)
    assert rows == original
    assert summary["valid"] and hold["valid"]
    assert summary["dmpc_control_hold_summary"] == hold
    assert hold["expected_dmpc_control_hold_s"] == 0.05
    assert hold["expected_samples"] == hold["measured_samples"] == 1
    assert hold["inactive_cycles"] == 2
    assert hold["missing_fields"] == hold["mismatched_samples"] == hold["invalid_sample_count"] == 0
    assert hold["values_s"] == [0.05]
    assert summary["sample_counts"]["dmpc_single_car_ocp_s"]["measured_samples"] == 1


@pytest.mark.parametrize("expected", [False, True, 0, -0.02, float("nan"), float("inf"),
                                     "0.02", 10**400, 1e306])
@pytest.mark.parametrize("summarize", [controller_timing_summary, dmpc_control_hold_summary])
def test_declared_dmpc_hold_rejects_invalid_declaration_even_without_replans(expected, summarize):
    with pytest.raises(ValueError, match="finite positive real seconds"):
        summarize([], expected_dmpc_control_hold_s=expected)


@pytest.mark.parametrize("config_dt,period,valid", [(0.02, 0.01, False), (0.05, 0.05, True)])
def test_validation_binds_actual_replan_hold_to_configured_stopping_period(tmp_path, config_dt, period, valid):
    directory = tmp_path / "synthetic_declared_period"
    native_fixture(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config"]["common"]["stopping"]["dt"] = config_dt
    write_json(manifest_path, manifest)
    path = directory / "telemetry.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["kind"] == "controller_metrics" and record["robot_id"] == 0:
            record.update(cpp_replanning_timing_row(
                cycle_index=record["cycle_index"], source_epoch_ns=record["stamp_ns"],
                dmpc_control_hold_s=period,
            ))
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = audit_validation(directory)
    hold = report["timing"]["0"]["dmpc_control_hold_summary"]
    assert hold["expected_dmpc_control_hold_s"] == config_dt
    assert hold["valid"] is valid
    assert hold["expected_samples"] == 1
    assert hold["measured_samples"] == int(valid)
    assert hold["mismatched_samples"] == int(not valid)
    if not valid:
        assert not report["gates"]["all_cycle_metrics_recorded"]
        assert hold["invalid_samples"][0]["reason"] == "active_dmpc_control_hold_mismatch"


@pytest.mark.parametrize("mutation", ["null", "missing"])
def test_validation_reports_invalid_dmpc_period_metadata_as_the_timing_failure(tmp_path, mutation):
    directory = tmp_path / "synthetic_period_metadata"
    native_fixture(directory)
    path = directory / "telemetry.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["kind"] == "controller_metrics" and record["robot_id"] == 0:
            record.update(cpp_replanning_timing_row(
                cycle_index=record["cycle_index"], source_epoch_ns=record["stamp_ns"],
            ))
            if mutation == "null":
                record["dmpc_control_hold_s"] = None
            else:
                record.pop("dmpc_control_hold_s")
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = audit_validation(directory)
    assert not report["passed"]
    assert not report["gates"]["all_cycle_metrics_recorded"]
    timing = report["timing"]["0"]
    assert all(not count["invalid_samples"] for count in timing["timing_sample_counts"].values())
    hold = timing["dmpc_control_hold_summary"]
    assert not hold["valid"]
    assert hold["expected_samples"] == hold["invalid_sample_count"] == 1
    assert hold["measured_samples"] == 0 and hold["values_s"] == []
    assert hold["invalid_samples"][0]["source_epoch_ns"] == 0
    assert hold["missing_fields"] == (mutation == "missing")


def test_full_acceptance_rejects_wall_only_shortfall(tmp_path):
    directory = tmp_path / "native"
    native_fixture(directory, wall_gap=0.01)
    report = audit_validation(directory)
    assert report["gates"]["continuous_required_pair_clearance"]
    assert not report["gates"]["continuous_required_wall_clearance"]
    assert not report["passed"] and not report["passed_20mm_protocol"]


@pytest.mark.parametrize(
    "mutation", ["missing_gate", "false_gate", "protocol_int", "stale_protocol_pass"]
)
def test_collectors_reject_inconsistent_validation_or_protocol_outcomes(tmp_path, mutation):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    report = audit_validation(directory)
    if mutation == "missing_gate":
        report["gates"].pop("continuous_required_pair_clearance")
    elif mutation == "false_gate":
        report["gates"]["continuous_required_pair_clearance"] = False
    elif mutation == "protocol_int":
        report["protocol_gates"]["clearance_requirement_is_20mm"] = 1
    else:
        report["gates"]["launch_exit_success"] = False
        report["passed"] = False
    with pytest.raises(ValueError, match="validation"):
        clearance_acceptance(report, config)


@pytest.mark.parametrize(
    "gate",
    [
        "all_cycles_algebraic_feasible",
        "all_cycle_metrics_recorded",
        "controllers_deactivated_before_shutdown",
        "no_scenario_fault",
        "callback_p99_below_20ms",
        "deadline_misses_brake",
        "watchdog_contract",
        "terminal_sustained_rest",
        "position_noise_bound",
        "yaw_noise_bound",
        "extended_braking_finite",
        "no_uncaught_process_exception",
        "physical_assets_match_manifest",
        "late_cycles_physically_braked",
        "mission_complete",
        "true_goal_poses_reached",
    ],
)
def test_omitting_a_task_or_engineering_gate_cannot_create_a_generic_pass(tmp_path, gate):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    report = audit_validation(directory)
    report["gates"].pop(gate)
    # A report-supplied manifest cannot relax the independently frozen contract.
    report["gate_contract"] = sorted(report["gates"])
    report["passed"] = report["passed_20mm_protocol"] = True
    with pytest.raises(ValueError, match=f"omits required gates: {gate}"):
        clearance_acceptance(report, config)


@pytest.mark.parametrize(
    "declaration,removed",
    [
        ({"require_negative": True}, ["negative_wall_exercised", "tier2_exercised"]),
        (
            {"require_watchdog": True},
            ["watchdog_exercised", "moving_blackout_stopped_by_watchdog"],
        ),
        ({"require_deadline": True}, ["deadline_fault_exercised"]),
        (
            {"require_moving_noise_trigger": True},
            ["noise_injected_while_moving", "noisy_phase_uses_fixed_calibrated_filter"],
        ),
    ],
)
def test_frozen_fault_declarations_require_their_unexercised_gates(tmp_path, declaration, removed):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    config["validation"].update(declaration)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["config"] = config
    write_json(directory / "manifest.json", manifest)
    report = audit_validation(directory)
    assert not report["passed"]
    for key in removed:
        assert not report["gates"].pop(key)
    report["gate_contract"] = sorted(report["gates"])
    report["passed"] = report["passed_20mm_protocol"] = True
    with pytest.raises(ValueError, match="omits required gates"):
        clearance_acceptance(report, config)


@pytest.mark.parametrize(
    "change,required",
    [
        (
            {"calibration": {}},
            {"physical_envelope_respected", "fixed_identification_matches"},
        ),
        (
            {"plant": {"execution_delay": 0.02}},
            {"execution_delay_respected"},
        ),
        (
            {
                "validation": {"require_negative": True},
                "common": {"robustness": {"drift_error": 1}},
            },
            {
                "negative_wall_exercised",
                "tier2_exercised",
                "reserved_primitive_row_errors_respected",
            },
        ),
        (
            {"validation": {"require_pocket": True}},
            {
                "pocket:calibrated_budget_fits",
                "pocket:all_yielders_captured_and_released",
                "pocket:trigger_to_release_inside_budget",
                "pocket:physical_hold_confirmed",
            },
        ),
        (
            {"scenario": {"yielders": [{"robot": 0}]}},
            {
                "cascade:both_retreats_and_holds",
                "cascade:rear_opens_front_retreat",
                "cascade:passer_waited_for_both_holds",
                "cascade:both_true_capture_poses_within_budget",
                "cascade:rear_waited_for_front_exit",
                "cascade:four_routes_certified",
                "pocket:calibrated_budget_fits",
                "pocket:all_yielders_captured_and_released",
                "pocket:trigger_to_release_inside_budget",
                "pocket:physical_hold_confirmed",
            },
        ),
    ],
)
def test_declared_physical_contract_cannot_be_reduced_by_missing_report_metadata(
    tmp_path, change, required
):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    report = audit_validation(directory)
    for section, values in change.items():
        if section == "common":
            config[section]["robustness"].update(values["robustness"])
        else:
            config.setdefault(section, {}).update(values)
    assert required.issubset(required_validation_gates(config))
    report["gate_contract"] = sorted(report["gates"])
    with pytest.raises(ValueError, match="omits required gates"):
        clearance_acceptance(report, config)


def test_audit_cannot_disable_the_frozen_mission_requirement(tmp_path):
    directory = tmp_path / "native"
    native_fixture(directory)
    with pytest.raises(ValueError, match="weakens or malforms frozen require_complete"):
        audit_validation(directory, require_complete=False)


@pytest.mark.parametrize(
    "gate",
    ["launch_exit_success", "requested_run_duration_reached", "fleet_quiesced_before_shutdown"],
)
def test_batch_contract_requires_every_wrapper_gate_even_if_report_manifest_omits_it(
    tmp_path, gate
):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    report = synthetic_run_report(audit_validation(directory))
    report["gates"].pop(gate)
    report["gate_contract"] = sorted(report["gates"])
    with pytest.raises(ValueError, match=f"omits required gates: {gate}"):
        clearance_acceptance(report, config, require_run_gates=True)


@pytest.mark.parametrize("invalid", [0, 1, "false", None])
def test_frozen_validation_flags_are_not_truthiness_options(tmp_path, invalid):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    config["validation"]["require_watchdog"] = invalid
    report = audit_validation(directory)
    with pytest.raises(ValueError, match="validation.require_watchdog must be a boolean"):
        clearance_acceptance(report, config)


@pytest.mark.parametrize("audit_fails", [False, ValueError, TypeError, OverflowError])
def test_runner_final_process_gates_cannot_leave_a_stale_20mm_pass(
    tmp_path, monkeypatch, audit_fails
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    import run_stage3_validation as runner

    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "scenario": {"name": "synthetic_wrapper_fixture", "initial_states": [[0] * 5] * 2},
                "observation": {
                    "position_error_m": 0,
                    "yaw_error_rad": 0,
                    "bias_y_m": 0,
                    "delay_s": 0,
                },
                "plant": {"execution_delay": 0},
            }
        )
    )

    class SyntheticProcess:
        returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, signal):
            pass

        def wait(self, timeout):
            self.returncode = 130

    process = SyntheticProcess()
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(runner, "quiesce_fleet", lambda count: {"0": False, "1": True})
    stamps = iter([0.0, 2.0, 3.0])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(stamps))

    def audited(*args, **kwargs):
        if audit_fails:
            raise audit_fails("synthetic audit evidence missing")
        return deepcopy(
            {
                "schema_version": 2,
                "gates": {
                    name: True
                    for name in required_validation_gates(json.loads(profile.read_text()))
                },
                "protocol_gates": {"clearance_requirement_is_20mm": True},
                "passed": True,
                "passed_20mm_protocol": True,
            }
        )

    monkeypatch.setattr(runner, "audit_validation", audited)
    report = runner.run(profile, tmp_path / "wrapper_output", 1.0, 0)
    assert not report["passed"]
    assert not report["passed_20mm_protocol"]
    assert not report["gates"]["fleet_quiesced_before_shutdown"]
    if audit_fails:
        assert report["audit_error_type"] == audit_fails.__name__
        assert not report["gates"]["complete_audit_evidence"]
    assert json.loads((tmp_path / "wrapper_output/validation.json").read_text()) == report


def test_native_fault_grace_uses_every_robots_complete_physics_tick(tmp_path):
    import run_stage3_validation as runner

    (tmp_path / "amr_0_physics.csv").write_bytes(
        b"stamp_ns,x,y\n1000000,0,0\n5000000,0,0\n7000000,0")
    (tmp_path / "amr_1_physics.csv").write_bytes(
        b"stamp_ns,x,y\n1000000,0,0\n4000000,0,0\n")
    # A partial trailing row cannot finish braking observation, and the
    # faster robot cannot provide the other robot's missing physical ticks.
    assert runner.native_physics_epoch(tmp_path, 2) == 4_000_000
    assert runner.native_physics_epoch(tmp_path, 3) is None


@pytest.mark.parametrize("data", (b"", b"stamp_ns,x,y\n", b"stamp_ns,x,y\ninvalid,0,0\n"))
def test_native_fault_grace_refuses_unavailable_or_malformed_physics(tmp_path, data):
    import run_stage3_validation as runner

    (tmp_path / "amr_0_physics.csv").write_bytes(data)
    assert runner.native_physics_epoch(tmp_path, 1) is None


def fault_probe_config():
    return {
        "scenario": {"name": "frozen_fault_probe", "initial_states": [[0] * 5] * 2},
        "validation": {"outcome": "safety_hold", "require_deadline": True, "require_watchdog": True},
        "runtime": {"implementation": "cpp", "deadline_probe": {"speed_trigger": 0.12, "work_s": 0.025},
                    "observation_blackout": {"after_s": 6.0, "duration_s": 0.8}},
        "observation": {"position_error_m": 0, "yaw_error_rad": 0, "bias_y_m": 0, "delay_s": 0},
        "plant": {"execution_delay": 0},
    }


def fault_probe_rows():
    return [
        {"kind": "observation", "stamp_ns": 0, "mission_complete": False},
        *({"kind": "controller_metrics", "stamp_ns": 1_000_000_000, "robot_id": robot,
           "command_brake": True, "injected_deadline_probe": True, "fault_reason": "control_deadline"}
          for robot in range(2)),
        {"kind": "event", "stamp_ns": 6_000_000_000, "observation_blackout": True},
        {"kind": "event", "stamp_ns": 6_800_000_000, "observation_blackout": False},
    ]


@pytest.mark.parametrize("mutation", [None, "missing_robot", "missing_blackout_end", "early_blackout", "short_physics"])
def test_probe_completion_requires_later_frozen_injections_and_every_robots_physics(mutation):
    config, rows = fault_probe_config(), fault_probe_rows()
    end = 9_800_000_000
    if mutation == "missing_robot":
        rows.pop(2)
    elif mutation == "missing_blackout_end":
        rows.pop()
    elif mutation == "early_blackout":
        rows[-2]["stamp_ns"], rows[-1]["stamp_ns"] = 2_000_000_000, 2_800_000_000
    elif mutation == "short_physics":
        end -= 1_000_000
    progress = FaultProbeProgress(config)
    for row in rows:
        progress.observe(row)
    report = progress.report(end)
    assert report["complete"] is (mutation is None)
    assert report["first_failure_epoch_ns"] == 1_000_000_000
    if mutation is None:
        assert report["completion_anchor_epoch_ns"] == 6_800_000_000
        assert report["observed_simulation_s"] == pytest.approx(3.0)


def test_safety_hold_requires_probe_gate_and_never_mission_completion(tmp_path):
    directory = tmp_path / "native"
    config = native_fixture(directory)
    config["validation"] = {"outcome": "safety_hold"}
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["config"] = config
    write_json(directory / "manifest.json", manifest)
    report = audit_validation(directory)
    assert not report["gates"]["fault_probe_observation_complete"]
    assert "mission_complete" not in report["gates"]
    required = required_validation_gates(config, require_run_gates=True)
    assert "fault_probe_observation_complete" in required
    assert "requested_run_duration_reached" not in required
    report["gates"].pop("fault_probe_observation_complete")
    report["gate_contract"] = sorted(report["gates"])
    with pytest.raises(ValueError, match="omits required gates: fault_probe_observation_complete"):
        clearance_acceptance(report, config)


def test_runner_records_fault_metrics_then_waits_for_the_later_blackout_and_physics(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    import run_stage3_validation as runner

    profile, output = tmp_path / "profile.json", tmp_path / "run"
    config, rows = fault_probe_config(), fault_probe_rows()
    write_json(profile, config)

    def physics(end):
        for robot in range(2):
            (output / f"amr_{robot}_physics.csv").write_text(f"stamp_ns,x,y\n{end},0,0\n")

    class SyntheticProcess:
        returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, signal):
            pass

        def wait(self, timeout):
            self.returncode = 130

    process = SyntheticProcess()

    def launch(*args, **kwargs):
        (output / "telemetry.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[:3]))
        physics(4_000_000_000)
        return process

    sleeps = []

    def advance(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            with (output / "telemetry.jsonl").open("a") as stream:
                stream.write("".join(json.dumps(row) + "\n" for row in rows[3:]))
            physics(9_799_000_000)
        else:
            physics(9_800_000_000)

    def audited(*args, **kwargs):
        progress = FaultProbeProgress(config)
        for row in (json.loads(line) for line in (output / "telemetry.jsonl").read_text().splitlines()):
            progress.observe(row)
        completion = progress.report(runner.native_physics_epoch(output, 2))
        return {"directory": str(output), "gates": {
            **{name: True for name in required_validation_gates(config)},
            "fault_probe_observation_complete": completion["complete"]},
            "protocol_gates": {"clearance_requirement_is_20mm": True}}

    stamps = iter([0.0, 0.1, 0.3, 0.5, 0.6])
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    monkeypatch.setattr(runner, "quiesce_fleet", lambda count: {"0": True, "1": True})
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(stamps))
    monkeypatch.setattr(runner.time, "sleep", advance)
    monkeypatch.setattr(runner, "audit_validation", audited)
    report = runner.run(profile, output, 30.0, 11)
    assert len(sleeps) == 2
    assert json.loads((output / "first_execution_failure.json").read_text()) == rows[1]
    assert report["first_native_execution_failure"] == rows[1]
    assert report["stopped_after_declared_probe_and_3s_physics"]
    assert not report["stopped_after_mission_and_3s_hold"]
    assert not report["requested_wall_duration_reached"]
    assert report["live_fault_probe_observation"]["complete"]
    assert report["passed"]


@pytest.mark.parametrize("reason", [
    "actual_execution_mismatch", "actual_physical_fault", "unsupported_execution_contract",
    "native_task_fault", "native_controller_failure", "native_publication_failure",
    "unrecorded_control_frame", "malformed_observation", "simulation_clock_reset",
])
def test_probe_flag_never_overrides_an_independent_execution_failure(reason):
    config, rows = fault_probe_config(), fault_probe_rows()
    progress = FaultProbeProgress(config)
    for row in rows:
        progress.observe(row)
    row = {"kind": "controller_metrics", "stamp_ns": 7_000_000_000,
           "robot_id": 0, "command_brake": True, "injected_deadline_probe": True,
           "fault_reason": reason}
    assert not progress.failure_is_declared_probe_response(row)


def test_unscheduled_deadline_and_early_blackout_are_not_declared_probe_responses():
    config = fault_probe_config()
    progress = FaultProbeProgress(config)
    progress.observe({"kind": "observation", "stamp_ns": 100_000_000})
    assert not progress.failure_is_declared_probe_response(
        {"stamp_ns": 200_000_000, "fault_reason": "control_deadline"})
    progress.observe({"kind": "event", "stamp_ns": 2_000_000_000, "observation_blackout": True})
    assert not progress.failure_is_declared_probe_response(
        {"stamp_ns": 2_120_000_000, "fault_reason": "expired_observation"})


def test_peer_deadline_probe_does_not_cover_another_robots_actual_overrun():
    config, rows = fault_probe_config(), fault_probe_rows()
    progress = FaultProbeProgress(config)
    for row in rows[:2]:
        progress.observe(row)
    assert progress.failure_is_declared_probe_response(rows[1])
    other = {**rows[1], "robot_id": 1, "stamp_ns": 1_020_000_000,
             "injected_deadline_probe": False, "full_online_chain_s": 0.021}
    assert not progress.failure_is_declared_probe_response(other)


@pytest.mark.parametrize("duration", [None, 0.0, -0.1, float("nan"), True])
def test_incomplete_blackout_declaration_never_covers_expired_observation(duration):
    config, rows = fault_probe_config(), fault_probe_rows()
    if duration is None:
        config["runtime"]["observation_blackout"].pop("duration_s")
    else:
        config["runtime"]["observation_blackout"]["duration_s"] = duration
    progress = FaultProbeProgress(config)
    for row in rows:
        progress.observe(row)
    row = {"kind": "controller_metrics", "stamp_ns": 6_120_000_000,
           "robot_id": 0, "fault_reason": "expired_observation", "error": "expired_observation"}
    assert not progress.failure_is_declared_probe_response(row)


def test_negative_probe_response_requires_own_wall_and_tier2_evidence():
    config = fault_probe_config()
    config["validation"]["require_negative"] = True
    progress = FaultProbeProgress(config)
    progress.observe({"kind": "observation", "stamp_ns": 3_000_000_000, "noise_active": True})
    row = {"kind": "controller_metrics", "robot_id": 0, "stamp_ns": 3_020_000_000,
           "fault_reason": "unqualified_actual_command", "wall_h": -0.001,
           "tier": 2, "slack": 0.1, "algebraic_feasible": True, "execution_qualified": False}
    progress.observe(row)
    assert progress.failure_is_declared_probe_response(row)
    peer = {**row, "robot_id": 1, "wall_h": 0.1, "tier": 1, "slack": 0.0}
    progress.observe(peer)
    assert not progress.failure_is_declared_probe_response(peer)


@pytest.mark.parametrize("mutation", [
    {"error": "actual_execution_mismatch"}, {"task_fault": "native_task_fault"},
    {"algebraic_feasible": False}, {"execution_qualified": False},
    {"tier": 2}, {"slack": 0.1}, {"slack": float("nan")},
    {"robot_id": True}, {"robot_id": 2},
])
def test_declared_deadline_never_covers_an_independent_failure_on_the_same_frame(mutation):
    config, rows = fault_probe_config(), fault_probe_rows()
    progress = FaultProbeProgress(config)
    for row in rows:
        progress.observe(row)
    assert progress.failure_is_declared_probe_response(rows[1])
    assert not progress.failure_is_declared_probe_response({**rows[1], **mutation})


def test_runner_stops_an_unexpected_model_failure_before_later_probe_triggers(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    import run_stage3_validation as runner

    config = fault_probe_config()
    profile, output = tmp_path / "profile.json", tmp_path / "run"
    write_json(profile, config)
    row = {"kind": "controller_metrics", "stamp_ns": 1_000_000_000, "robot_id": 0,
           "command_brake": True, "safety_hold": True, "fault_reason": "actual_execution_mismatch",
           "injected_deadline_probe": False}
    observed = [{"kind": "observation", "stamp_ns": 0, "mission_complete": False}, row]

    class SyntheticProcess:
        returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, signal):
            pass

        def wait(self, timeout):
            self.returncode = 130

    process = SyntheticProcess()

    def launch(*args, **kwargs):
        (output / "telemetry.jsonl").write_text("".join(json.dumps(item) + "\n" for item in observed))
        for robot in range(2):
            (output / f"amr_{robot}_physics.csv").write_text("stamp_ns,x,y\n4000000000,0,0\n")
        return process

    def audited(*args, **kwargs):
        progress = FaultProbeProgress(config)
        for item in observed:
            progress.observe(item)
        completion = progress.report(runner.native_physics_epoch(output, 2))
        return {"directory": str(output), "gates": {
            **{name: True for name in required_validation_gates(config)},
            "fault_probe_observation_complete": completion["complete"]},
            "protocol_gates": {"clearance_requirement_is_20mm": True}}

    stamps = iter([0.0, 0.1, 0.2])
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    monkeypatch.setattr(runner, "quiesce_fleet", lambda count: {"0": True, "1": True})
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(stamps))
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("Unexpected model failure waited for later probes"))
    monkeypatch.setattr(runner, "audit_validation", audited)
    report = runner.run(profile, output, 30.0, 11)
    assert json.loads((output / "first_unexpected_execution_failure.json").read_text()) == row
    assert report["first_unexpected_native_execution_failure"] == row
    assert report["stopped_after_first_native_failure_and_3s_physics"]
    assert not report["stopped_after_declared_probe_and_3s_physics"]
    assert not report["live_fault_probe_observation"]["complete"]
    assert not report["passed"]
