"""Software rejections and bound actual_v2 slices; no fixture grants live acceptance."""

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from distributed_controller.motor_calibration_audit import (
    Group,
    _geometry,
    _pulse,
    _source_apply,
    angle_close,
    c01_motion_report_coverage,
    classify_post_shutdown_report,
    hold_indices,
    load_jsonl,
    numeric_columns_finite,
    orphan_motion_reports,
    pose_increment,
    post_shutdown_context,
    reconstruct_hold,
    recorded_guard_padding,
    recorded_yaw,
    recording_birth_window,
    row_state,
    source_sequence_window,
    state_close,
    terminal_contract_checks,
    timed_apply_candidates,
)
from distributed_controller.motor_calibration_evidence import GROUPS, SCOPE, validate_audit_document
from distributed_controller.motor_calibration_profiles import all_profiles, read_confirmation_model

PROFILE = all_profiles()[0]
MODEL_VERSION = 1


def test_physics_numeric_check_preserves_metadata_code_and_rejects_bad_measurements():
    row = {"v": "0.02", "plant_model_version": "1", "main_metadata_binding_code": "Missing",
           "calibration_session_id": "session", "calibration_profile_id": PROFILE["id"]}
    assert numeric_columns_finite(row)
    assert not numeric_columns_finite({**row, "v": "nan"})
    with pytest.raises(ValueError):
        numeric_columns_finite({**row, "v": "Missing"})


def current_fixture_metadata(value):
    """Read old measured fixtures with an explicit test model version."""
    if isinstance(value, list):
        return [current_fixture_metadata(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key == "plant_model_digest":
            result["plant_model_version"] = MODEL_VERSION if item else 0
        elif key == "actuator_model_digest_present":
            result["actuator_model_version_present"] = item
        else:
            result[key] = current_fixture_metadata(item)
    return result


def load_fixture_csv(path):
    import csv
    with Path(path).open(newline="") as stream:
        return current_fixture_metadata(list(csv.DictReader(stream)))


def hold_rows():
    # Deliberately alternating1ms acceleration. Mean0.2 differs from max1.2.
    rows = []; velocity = 0.0
    for index in range(21):
        rows.append({"stamp_ns": str(20_000_000 + index * 1_000_000),
            "v": str(velocity), "omega": "0", "motor_torque_l": str(999 if index == 20 else index)})
        velocity += 0.0012 if index % 2 == 0 else -0.0008
    return rows


def rejection_fixture():
    # Complete-looking metadata only; no raw bindings, and cannot be accepted.
    groups = {name: {"executed": True, "passed": True, "failure_count": 0} for name in GROUPS}
    groups["recording"].update(common_samples=241, missing_common_epochs=0, birth_windows={str(robot): {
        "passed": True, "first_memory_anchor_valid": True, "first_pose_anchor_valid": True,
        "contiguous1ms_from_birth": True, "covered_to_finish": True} for robot in (0, 1)})
    groups["pulse_hold"].update(robot_id=PROFILE["active_robot_id"], source_epoch_ns=120_000_000,
        apply_epoch_ns=120_000_000, hold_end_epoch_ns=140_000_000, last_force_epoch_ns=139_000_000,
        endpoint_epoch_ns=140_000_000, force_rows=20, measured_intervals=20, **{key: True for key in
            ("terminal_identity_bound", "terminal_memory_bound", "terminal_states_bound", "terminal_faults_clear",
             "terminal_authority_clear", "terminal_timing_bound", "terminal_guard_valid")})
    groups["online_guard"].update(abort_samples=0, cal_execution_rows=40)
    groups["source_apply"].update(actual_applies=14, cal_commands=14, rejected_watchdog_or_invalid_brake_events=0,
        atomic_sources=7, expected_atomic_sources=7, contiguous_source_cover=True, first_source_epoch_ns=120_000_000,
        admission_epoch_ns=120_000_000, last_source_epoch_ns=240_000_000, source_period_ns=20_000_000,
        orphan_phase1_phase2_reports=0, phase1_motion_reports=1, phase2_complete_reports=1)
    geometric = {"required_clearance_m": 0.020, "lower_bound_m": 0.020, "intervals": 120}
    groups["swept"].update(walls={"0": dict(geometric), "1": dict(geometric)}, pairs={"0,1": dict(geometric)})
    rest = {"longest_window_ns": 100_000_000, "required_window_ns": 100_000_000, "rest_limit": 0.001}
    groups["actual_braking"].update(windows={"0": dict(rest), "1": dict(rest)})
    return {"schema_version": 3, "scope": SCOPE, "profile_id": PROFILE["id"], "phase": PROFILE["phase"],
        "seed": PROFILE["seed"], "active_robot_id": PROFILE["active_robot_id"], "plant_model_version": MODEL_VERSION,
        "throughpass": True, "C01_physical_excitation_valid": True, "candidate": None,
        "original_qualified": False, "original_history_committed": False, "exact_HOLD_granted": False,
        "original_control_contract_status": "not_granted_cal_only", "main_task_passed": False,
        "C02_C05_implemented": False, "C06_full_matrix_confirmed": False,
        "independent_gain_supported": False, "pointwise_supported": False, "finite_supported": False,
        "required_clearance_m": 0.020, "physics_step_ns": 1_000_000, "actual_braking_audit_passed": True,
        "groups": groups, "raw_physical_statistics": {k: 0 for k in ("actual_raw_saturation_samples",
            "actual_wheel_saturation_samples", "contacts", "original_tilt_fault_samples", "c01_abort_samples")}, "artifacts": {}}


def validate(document):
    return validate_audit_document(document, profile_id=PROFILE["id"], model_version=MODEL_VERSION, expected_profile=PROFILE)


def test_force_endpoint_excludes_successor_brake_and_mean_is_not_max():
    result = reconstruct_hold(hold_rows(), 20_000_000, 40_000_000, [0.0, 0.0])
    assert len(result["force_rows"]) == len(result["increments"]) == 20
    assert result["last_force_epoch_ns"] == 39_000_000
    assert result["endpoint_epoch_ns"] == 40_000_000
    assert all(row["motor_torque_l"] != "999" for row in result["force_rows"])
    assert result["mean_net"][0] == pytest.approx(0.2)
    assert result["maximum_sample_net_error"][0] == pytest.approx(1.2)


def test_missing_or_duplicate1ms_epoch_is_rejected():
    rows = hold_rows(); del rows[7]
    with pytest.raises(ValueError, match="Incomplete original20ms hold"):
        hold_indices(rows, 20_000_000, 40_000_000)
    rows = hold_rows(); rows[7]["stamp_ns"] = rows[6]["stamp_ns"]
    with pytest.raises(ValueError, match="Incomplete original20ms hold"):
        hold_indices(rows, 20_000_000, 40_000_000)


def test_unexecuted_or_failed_braking_group_cannot_pass():
    group = Group()
    assert group.document()["executed"] is False
    assert group.document()["passed"] is False
    group.executed = True; group.require(False, "synthetic_failure")
    assert group.document()["passed"] is False
    document = rejection_fixture(); document["groups"]["actual_braking"]["executed"] = False
    with pytest.raises(ValueError, match="unexecuted"):
        validate(document)


def test_timed_apply_ignores_only_invalid_shutdown_tail():
    source = 20_000_000
    actual = {"phase": 4, "reason": "explicit_emergency_brake", "valid": True,
        "execution_scope": 1, "source_epoch_ns": source, "apply_ns": source}
    tail = dict(actual, reason="fleet_deactivated", valid=False, stamp_ns=140_000_000)
    assert timed_apply_candidates([actual, tail], {"brake": True}, source) == [actual]
    duplicate = dict(actual)
    assert len(timed_apply_candidates([actual, duplicate, tail], {"brake": True}, source)) == 2


def test_forged_scope_phase_line_and_authority_are_rejected():
    for key, value in (("throughpass", False), ("phase", "confirm"), ("seed", 4111),
            ("active_robot_id", 1 - PROFILE["active_robot_id"]), ("finite_supported", True),
            ("exact_HOLD_granted", True), ("candidate", {})):
        document = rejection_fixture(); document[key] = value
        with pytest.raises(ValueError, match="identity/scope/authority/throughpass"):
            validate(document)
    document = rejection_fixture()
    document["groups"]["swept"]["walls"]["0"]["lower_bound_m"] = 0.019999999999999997
    with pytest.raises(ValueError, match="swept20mm"):
        validate(document)
    document = rejection_fixture(); document["groups"]["pulse_hold"]["last_force_epoch_ns"] = 40_000_000
    with pytest.raises(ValueError, match="recording/phase/apply"):
        validate(document)
    with pytest.raises(ValueError, match="raw artifact bindings"):
        validate(rejection_fixture())


def test_confirmation_outer72_success_bits_need_actual_audit_content(tmp_path):
    audit = tmp_path / "success_bit.json"
    audit.write_text(json.dumps({"C01_physical_excitation_valid": True}))
    model = {"scope": "C01_phase_identity_freeze_v1", "plant_model_version": MODEL_VERSION,
        "fit_evidence": [{"profile_id": profile["id"], "C01_physical_excitation_valid": True,
            "audit_path": str(audit)} for profile in all_profiles() if profile["phase"] == "fit"],
        "independent_gain_supported": False, "pointwise_supported": False, "finite_supported": False}
    path = tmp_path / "outer_model.json"; path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="identity/scope/authority/throughpass"):
        read_confirmation_model(path)


def terminal_fixture():
    # Original v2 synthetic counterexample bytes are preserved unchanged.
    # Add the native fields absent from that deliberately minimal fixture.
    fixture = current_fixture_metadata(json.loads((Path(__file__).parent / "fixtures/c01_minimal_phase2.json").read_text()))
    fixture["config"].update(plant_model_version=MODEL_VERSION, calibration_session_id="b" * 32)
    for row in fixture["rows"]:
        # Adapt this legacy synthetic input in memory; its archived bytes stay
        # unchanged. Real CSV fixtures below never have a yaw column added.
        yaw = float(row["yaw"])
        row.update(qx="0", qy="0", qz=str(math.sin(yaw / 2)), qw=str(math.cos(yaw / 2)))
        row.update(source_steady_ns="0", slip_l="0", slip_r="0",
            c01_guard_pair_projection_lower_m="5", c01_guard_wall0_lower_m="0.39", c01_guard_wall1_lower_m="0.39",
            c01_guard_tilt0_padding_m="0", c01_guard_tilt1_padding_m="0")
    fixture["terminal"].update(physics_fault_code=0, c01_guard_tilt_padding_m=[0.0, 0.0], maximum_abs_slip=[0.0, 0.0])
    return fixture


def terminal_checks(fixture):
    return terminal_contract_checks(fixture["terminal"], fixture["command"], fixture["rows"][0],
        fixture["rows"][-1], fixture["config"], 0, 20_000_000, 40_000_000)


def test_synthetic_pulse_preserves_endpoint_rule_and_full_terminal_binding():
    fixture = terminal_fixture()
    assert all(terminal_checks(fixture).values())
    groups = {"pulse_hold": Group()}
    result = _pulse([fixture["rows"], []], [(0, 20_000_000, fixture["command"])],
        {(0, 2, 2): [fixture["terminal"]]}, fixture["config"], groups)
    assert groups["pulse_hold"].document()["passed"] is True
    assert result["main_contract_status"] == "not_granted_cal_only"
    assert len(reconstruct_hold(fixture["rows"], 20_000_000, 40_000_000, [-.02, 0])["force_rows"]) == 20


@pytest.mark.parametrize("field,value", [
    ("source_epoch_ns", 20_000_001), ("robot_id", 1), ("sequence", 3), ("execution_scope", 0),
    ("plant_model_version", "c" * 64), ("plant_session_generation", 2), ("calibration_session_id", "c" * 32),
    ("calibration_profile_id", "other"), ("source_memory_last_force_epoch_ns", 20_000_000),
    ("apply_memory_last_force_epoch_ns", 20_000_000), ("apply_memory_phase", 0),
    ("apply_motor_memory_pre_nm", [1.0, 0.0]), ("source_motor_memory_pre_nm", [1.0, 0.0]),
    ("source_apply_memory_bound", False), ("apply_state", [-3.0, 0, 0, 1.0, 0]),
    ("end_state", [-3.0, 0, 0, 99.0, 0]), ("finite_supported", True), ("pointwise_supported", True),
    ("independent_gain_supported", True), ("original_qualified", True), ("history_epoch", 0),
    ("physical_fault", True), ("measurement_gap", True), ("physical_contact_fault", True),
    ("motor_fault", True), ("tilt_fault", True), ("wheel_saturated", [True, False]),
    ("body_contacts", 1), ("ground_contacts", 0), ("physics_fault_code", 2),
    ("hold_end_steady_ns", 299), ("apply_steady_ns", 20_000_001), ("c01_abort", True),
    ("c01_guard_epoch_ns", 20_000_000), ("c01_guard_pair_projection_lower_m", .019),
])
def test_full_terminal_single_field_mutations_are_rejected(field, value):
    fixture = terminal_fixture(); fixture["terminal"][field] = value
    assert not all(terminal_checks(fixture).values())


def test_nonfinite_terminal_guard_is_rejected_without_a_report_summary():
    fixture = terminal_fixture(); fixture["terminal"]["c01_guard_pair_projection_lower_m"] = float("inf")
    with pytest.raises(ValueError, match="Nonfinite"):
        terminal_checks(fixture)


def birth_rows():
    first = {"stamp_ns": "400000000", "memory_phase": "1", "memory_valid": "0",
        "memory_last_force_epoch_ns": "-1", "next_force_epoch_ns": "400000000", "next_force_dt_ns": "0",
        "motor_memory_pre_l": "0", "motor_memory_pre_r": "0", "startup_first_physics_ns": "400000000",
        "startup_motion_schema_version": "2", "startup_motion_valid": "0",
        "startup_motion_previous_stamp_ns": "-1", "startup_motion_dt_ns": "0", "startup_admitted": "0",
        "startup_admission_ns": "-1"}
    rows = [first]
    for index in (1, 2):
        row = dict(first, stamp_ns=str(400_000_000 + index * 1_000_000), memory_valid="1",
            memory_last_force_epoch_ns=str(399_000_000 + index * 1_000_000), startup_motion_valid="1",
            startup_motion_previous_stamp_ns=str(399_000_000 + index * 1_000_000))
        rows.append(row)
    return rows


def test_real_birth_after_activation_is_accepted_without_synthetic_pre_spawn_rows():
    assert recording_birth_window(birth_rows(), 402_000_000)["passed"] is True


def test_prefix_suffix_duplicate_and_forged_first_pose_anchor_are_rejected():
    original = birth_rows()
    assert recording_birth_window(original[1:], 402_000_000)["passed"] is False
    assert recording_birth_window(original[:-1], 402_000_000)["passed"] is False
    rows = deepcopy(original); rows[1]["stamp_ns"] = rows[0]["stamp_ns"]
    assert recording_birth_window(rows, 402_000_000)["passed"] is False
    rows = deepcopy(original); rows[0]["startup_motion_previous_stamp_ns"] = "399000000"
    assert recording_birth_window(rows, 402_000_000)["passed"] is False


def test_full20ms_source_sequence_requires_original_admission_and_finish():
    sources = [520_000_000, 540_000_000, 560_000_000]
    assert source_sequence_window(sources, 0, 560_000_000, 520_000_000)["contiguous_source_cover"] is True
    for changed in (sources[1:], sources[:-1], [sources[0], sources[-1]]):
        assert source_sequence_window(changed, 0, 560_000_000, 520_000_000)["contiguous_source_cover"] is False


def test_orphan_motion_apply_and_complete_hold_cannot_hide_in_shutdown_tail():
    fixture = terminal_fixture(); command = fixture["command"]
    applied = dict(fixture["terminal"], phase=1, hold_end_ns=-1)
    commands = {(0, 20_000_000): command}
    assert orphan_motion_reports([[applied, fixture["terminal"]], []], commands)[0] == []
    orphan = dict(fixture["terminal"], sequence=3, source_epoch_ns=40_000_000, apply_ns=40_000_000)
    assert len(orphan_motion_reports([[applied, fixture["terminal"], orphan], []], commands)[0]) == 1
    assert len(orphan_motion_reports([[applied, fixture["terminal"]], []], {})[0]) == 2
    rejected_brake = dict(fixture["terminal"], phase=3, valid=False, reason="fleet_deactivated")
    assert timed_apply_candidates([rejected_brake], {"brake": True}, 20_000_000) == []


def test_same_source_invalid_or_duplicate_phase1_cannot_escape_by_timed_filter():
    fixture = terminal_fixture(); command = fixture["command"]
    applied = dict(fixture["terminal"], phase=1, stamp_ns=20_000_000, hold_end_ns=-1, reason="actual_apply")
    commands = {(0, 20_000_000): command}
    assert c01_motion_report_coverage([[applied, fixture["terminal"]], []], commands)[2] is True
    for valid in (False, True):
        extra = dict(applied, valid=valid)
        reports = [applied, extra, fixture["terminal"]]
        if not valid:
            assert timed_apply_candidates(reports, command, 20_000_000) == [applied]
        orphaned, counts, complete = c01_motion_report_coverage([reports, []], commands)
        assert orphaned == []
        assert counts == {1: 2, 2: 1}
        assert complete is False


def test_confirmation_rejects_old_schema_and_incomplete_full_contract_metrics():
    old = rejection_fixture(); old.update(schema_version=2, scope="C01_cal_only_physical_audit_v2")
    with pytest.raises(ValueError, match="identity/scope/authority"):
        validate(old)
    for group, field, value in (("pulse_hold", "terminal_memory_bound", False),
            ("source_apply", "contiguous_source_cover", False), ("source_apply", "orphan_phase1_phase2_reports", 1)):
        document = rejection_fixture(); document["groups"][group][field] = value
        with pytest.raises(ValueError, match="terminal identity or original source"):
            validate(document)


def test_startup_increment_uses_full_pose_and_quaternion_sign_identity():
    first = {"x": 0, "y": 0, "z": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1}
    after = dict(first, z=0.000002, qw=-1)
    assert pose_increment(first, after) == pytest.approx([0, 0, .002, 0, 0, 0])


def actual_quaternion_fixture(include_shutdown_tail=False):
    directory = Path(__file__).parent / "fixtures/c01_actual_v2_quaternion"
    rows = [load_fixture_csv(directory / f"amr_{robot}_physics.csv") for robot in (0, 1)]
    if include_shutdown_tail:
        tail = directory.parent / "c01_actual_v2_shutdown_tail"
        for robot in (0, 1):
            by_epoch = {int(row["stamp_ns"]): row for row in rows[robot]}
            for row in load_fixture_csv(tail / f"amr_{robot}_physics.csv"):
                epoch = int(row["stamp_ns"])
                if epoch in by_epoch:
                    assert by_epoch[epoch] == row
                by_epoch[epoch] = row
            rows[robot] = [by_epoch[epoch] for epoch in sorted(by_epoch)]
    return (directory, rows,
        current_fixture_metadata(load_jsonl(directory / "telemetry.jsonl")),
        [current_fixture_metadata(load_jsonl(directory / f"amr_{robot}_execution.jsonl")) for robot in (0, 1)],
        current_fixture_metadata(json.loads((directory / "effective_calibration_config.json").read_text())),
        json.loads((directory / "collector_result.json").read_text()))


def test_measured_fixture_uses_quaternions_without_added_yaw():
    _, rows, *_ = actual_quaternion_fixture()
    assert all("yaw" not in row and all(key in row for key in ("qx", "qy", "qz", "qw")) for robot_rows in rows for row in robot_rows)


def test_original_shutdown_tail_joins_without_added_yaw():
    _, rows, *_ = actual_quaternion_fixture(include_shutdown_tail=True)
    assert all(len(robot_rows) == 272 for robot_rows in rows)
    assert all("yaw" not in row for robot_rows in rows for row in robot_rows)
    assert all(int(robot_rows[0]["stamp_ns"]) == 499_000_000 and int(robot_rows[-1]["stamp_ns"]) == 770_000_000 for robot_rows in rows)


def test_actual_v2_source_states_match_quaternion_reconstruction_for_both_robots():
    _, rows, telemetry, *_ = actual_quaternion_fixture()
    lookups = [{int(row["stamp_ns"]): row for row in robot_rows} for robot_rows in rows]
    compared = 0
    for record in telemetry:
        if record.get("kind") == "calibration_observation":
            for sample in record["plants"]:
                raw = lookups[sample["robot_id"]][sample["stamp_ns"]]
                assert state_close(sample["state"], row_state(raw))
                compared += 1
    assert compared == 14


def test_actual_v2_geometry_and_online_guard_reach_original20mm_checks():
    _, rows, *_ = actual_quaternion_fixture()
    groups = {name: Group() for name in GROUPS}
    _geometry(rows, groups)
    assert groups["swept"].document()["passed"] is True
    assert groups["online_guard"].document()["passed"] is True
    assert groups["swept"].metrics["required_clearance_m"] == .020
    assert groups["swept"].metrics["minimum_swept_clearance_lower_bound_m"] >= .020


def test_actual_v2_source_apply_keeps_real_terminal_rejections_and_pulse_binding():
    _, rows, telemetry, reports, config, collector = actual_quaternion_fixture(include_shutdown_tail=True)
    groups = {name: Group() for name in GROUPS}
    pulses, index = _source_apply(rows, telemetry, reports, config, collector, groups)
    assert len(pulses) == 1
    source = groups["source_apply"].document()
    assert source["executed"] is True and source["passed"] is False
    assert source["cal_commands"] == 14 and source["actual_applies"] == 12
    assert source["rejected_watchdog_or_invalid_brake_events"] == 4
    missing = [item for item in source["examples"] if item["code"] == "missing_or_duplicate_actual_apply"]
    assert len(missing) == 2 and all(item["source_ns"] == 620_000_000 for item in missing)
    assert source["failure_count"] == 6
    assert source["classified_shutdown_tail_events"] == 16
    assert source["post_shutdown_watchdog_events"] == 2
    assert len(source["post_shutdown_events"]) == 18
    watchdogs = [item for item in source["post_shutdown_events"] if item["classification"] == "post_shutdown_MAIN_watchdog_120ms"]
    assert len(watchdogs) == 2 and all(item["original_event"]["stamp_ns"] == 741_000_000 for item in watchdogs)
    assert all(item["original_event"]["execution_scope"] == 0 and item["original_event"]["sequence"] == 0 for item in source["post_shutdown_events"])
    assert not any(item.get("reason") == "physical_command_watchdog" for item in source["examples"])
    diagnostic = _pulse(rows, pulses, index, config, groups)
    assert groups["pulse_hold"].document()["passed"] is True
    assert groups["pulse_hold"].metrics["terminal_states_bound"] is True
    assert diagnostic["main_contract_status"] == "not_granted_cal_only"


@pytest.mark.parametrize("robot", (0, 1))
def test_original_post_shutdown_context_binds_main_apply_and_original120ms_watchdog(robot):
    _, rows, telemetry, reports, config, collector = actual_quaternion_fixture(include_shutdown_tail=True)
    context = post_shutdown_context(rows[robot], telemetry, reports[robot], config, collector, robot)
    assert context["passed"] is True and all(context["checks"].values())
    assert context["post_apply_rows"] == 151
    classifications = [classify_post_shutdown_report(report, context, index + 1) for index, report in enumerate(reports[robot])]
    assert classifications.count("post_shutdown_MAIN_emergency_apply") == 1
    assert classifications.count("post_shutdown_MAIN_deactivation_brake") == 7
    assert classifications.count("post_shutdown_MAIN_watchdog_120ms") == 1
    watchdog = reports[robot][context["watchdog_record_number"] - 1]
    assert watchdog["stamp_ns"] - watchdog["source_epoch_ns"] == 121_000_000
    assert context["_raw_by_epoch"][740_000_000]["watchdog"] == "0"
    assert context["_raw_by_epoch"][741_000_000]["watchdog"] == "1"


@pytest.mark.parametrize("mutation", ("missing_shutdown", "duplicate_shutdown", "shutdown_time", "unfinished", "deadline", "watchdog", "hold", "missing1ms", "contact", "guard", "nonzero_command", "authority", "duplicate_watchdog"))
def test_tail_classification_requires_explicit_lifecycle_original_limits_and_direct_braking(mutation):
    _, rows, telemetry, reports, config, collector = actual_quaternion_fixture(include_shutdown_tail=True)
    main = next(report for report in reports[0] if report["phase"] == 4 and report["execution_scope"] == 0 and report["valid"])
    if mutation == "missing_shutdown":
        telemetry = [record for record in telemetry if record.get("action") != "shutdown_safely"]
    elif mutation == "duplicate_shutdown":
        telemetry.append(deepcopy(next(record for record in telemetry if record.get("action") == "shutdown_safely")))
    elif mutation == "shutdown_time":
        collector["shutdown_steady_ns"] += 1
    elif mutation == "unfinished":
        collector["collector_complete"] = False
    elif mutation in ("deadline", "watchdog", "hold"):
        config["limits"][{"deadline": "online_deadline_s", "watchdog": "watchdog_s", "hold": "hold_s"}[mutation]] += .001
    elif mutation == "missing1ms":
        rows[0] = [row for row in rows[0] if row["stamp_ns"] != "700000000"]
    elif mutation in ("contact", "guard", "nonzero_command"):
        row = next(row for row in rows[0] if row["stamp_ns"] == "700000000")
        row[{"contact": "body_contacts", "guard": "c01_guard_wall0_lower_m", "nonzero_command": "controller_raw_v"}[mutation]] = {"contact": "1", "guard": "0.019", "nonzero_command": "0.000001"}[mutation]
    elif mutation == "authority":
        main["finite_supported"] = True
    elif mutation == "duplicate_watchdog":
        reports[0].append(deepcopy(next(report for report in reports[0] if report["phase"] == 5)))
    context = post_shutdown_context(rows[0], telemetry, reports[0], config, collector, 0)
    assert context["passed"] is False
    assert all(classify_post_shutdown_report(report, context, index + 1) is None for index, report in enumerate(reports[0]))


@pytest.mark.parametrize("mutation", ("active_CAL_watchdog", "late_CAL_watchdog", "late_CAL_explicit_brake", "physical_fault", "motor_fault", "tilt_fault", "wheel_saturation", "guard", "early_watchdog", "late_watchdog"))
def test_cal_watchdog_late_cal_and_fault_events_never_receive_shutdown_exception(mutation):
    _, rows, telemetry, reports, config, collector = actual_quaternion_fixture(include_shutdown_tail=True)
    if mutation in ("active_CAL_watchdog", "late_CAL_watchdog", "late_CAL_explicit_brake"):
        changed = deepcopy(next(report for report in reports[0] if report["phase"] == 4 and report["execution_scope"] == 1 and report["valid"] is False))
        changed.update(stamp_ns=760_000_000, reason="explicit_emergency_brake", phase=4, valid=False)
        if mutation in ("active_CAL_watchdog", "late_CAL_watchdog"):
            changed.update(stamp_ns=600_000_000 if mutation == "active_CAL_watchdog" else 741_000_000,
                phase=5, reason="physical_command_watchdog", watchdog=True, physics_fault_code=4)
    else:
        changed = next(report for report in reports[0] if report["phase"] == 5)
        if mutation in ("physical_fault", "motor_fault", "tilt_fault"):
            changed[mutation] = True
        elif mutation == "wheel_saturation":
            changed["wheel_saturated"] = [True, False]
        elif mutation == "guard":
            changed["c01_guard_wall_lower_m"][0] = .019
        elif mutation in ("early_watchdog", "late_watchdog"):
            changed["stamp_ns"] += -1_000_000 if mutation == "early_watchdog" else 1_000_000
    if mutation in ("active_CAL_watchdog", "late_CAL_watchdog", "late_CAL_explicit_brake"):
        reports[0].append(changed)
    context = post_shutdown_context(rows[0], telemetry, reports[0], config, collector, 0)
    record_number = next(index + 1 for index, report in enumerate(reports[0]) if report is changed)
    assert classify_post_shutdown_report(changed, context, record_number) is None
    groups = {name: Group() for name in GROUPS}
    _source_apply(rows, telemetry, reports, config, collector, groups)
    source = groups["source_apply"].document()
    assert source["passed"] is False and source["failure_count"] >= 7
    assert any(item.get("robot") == 0 and item.get("phase") == changed["phase"] and item.get("epoch_ns") == changed["stamp_ns"] for item in source["examples"])


def test_actual_v2_quaternion_sign_keeps_yaw_and_guard_padding():
    _, rows, *_ = actual_quaternion_fixture()
    for robot_rows in rows:
        for original in (robot_rows[0], robot_rows[21], robot_rows[-1]):
            changed = dict(original, **{key: str(-float(original[key])) for key in ("qx", "qy", "qz", "qw")})
            assert angle_close(recorded_yaw(original), recorded_yaw(changed))
            assert state_close(row_state(original), row_state(changed))
            assert recorded_guard_padding(original) == recorded_guard_padding(changed)


@pytest.mark.parametrize("yaw", [0.0, math.pi, -math.pi, math.nextafter(math.pi, 0.0),
    math.nextafter(-math.pi, 0.0), math.pi - 1e-8, -math.pi + 1e-8])
def test_quaternion_yaw_branch_boundaries_keep_original_scalar_tolerance(yaw):
    _, rows, *_ = actual_quaternion_fixture()
    row = dict(rows[0][0], qx="0", qy="0", qz=str(math.sin(yaw / 2)), qw=str(math.cos(yaw / 2)))
    reconstructed = recorded_yaw(row)
    assert angle_close(reconstructed, yaw)
    first = row_state(row); second = list(first); second[2] += math.tau
    assert state_close(first, second)
    second[2] += 1e-9
    assert not state_close(first, second)


@pytest.mark.parametrize("change", [{"qw": "0", "qx": "0", "qy": "0", "qz": "0"},
    {"qw": "nan"}, {"qz": "inf"}, {"qw": "1.001", "qx": "0", "qy": "0", "qz": "0"}])
def test_invalid_actual_quaternion_cannot_be_replaced_by_a_yaw_field(change):
    _, rows, *_ = actual_quaternion_fixture()
    row = dict(rows[0][0], yaw="0", **change)
    with pytest.raises(ValueError, match="Nonunit|Nonfinite"):
        recorded_yaw(row)
    with pytest.raises(ValueError, match="Nonunit|Nonfinite"):
        row_state(row)


def test_missing_quaternion_field_is_rejected_even_with_legacy_yaw():
    _, rows, *_ = actual_quaternion_fixture()
    row = dict(rows[0][0], yaw="0"); del row["qw"]
    with pytest.raises(KeyError, match="qw"):
        recorded_yaw(row)


def test_angle_equivalence_does_not_relax_position_velocity_or_angle_tolerance():
    first = [-3.0, 0.0, math.pi, 0.0, 0.0]
    assert state_close(first, [-3.0, 0.0, -math.pi, 0.0, 0.0])
    for axis in (0, 1, 3, 4):
        changed = list(first); changed[axis] += 1e-9
        assert not state_close(first, changed)
    assert not angle_close(0.0, 2e-12)
    assert not angle_close(math.pi, math.pi + 4e-12)
    assert not angle_close(float("nan"), 0.0)


def test_native_pitch_singularity_keeps_full_so3_padding_and_physical_line():
    _, rows, *_ = actual_quaternion_fixture()
    row = dict(rows[0][0], qx="0", qy=str(math.sqrt(.5)), qz="0", qw=str(math.sqrt(.5)))
    assert recorded_yaw(row) == 0.0  # Ignition Euler convention, not a missing-data default.
    assert recorded_guard_padding(row) > .39 - .020
