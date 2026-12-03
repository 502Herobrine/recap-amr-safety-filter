"""Stdlib-only confirmation reader for concrete, separately frozen C01 audits."""

from __future__ import annotations

import json
import math
from pathlib import Path

SCOPE = "C01_cal_only_physical_audit_v3"
STEP_NS = 1_000_000
PERIOD_NS = 20_000_000
REST_WINDOW_NS = 100_000_000
AUTHORITY_FIELDS = ("independent_gain_supported", "pointwise_supported", "finite_supported")
REQUIRED_ARTIFACTS = ("manifest.json", "original_calibration_config.json", "effective_calibration_config.json",
    "generated.world", "amr_0.urdf", "amr_1.urdf", "collector_result.json", "telemetry.jsonl",
    "amr_0_physics.csv", "amr_1_physics.csv", "amr_0_execution.jsonl", "amr_1_execution.jsonl")
GROUPS = ("identity", "recording", "startup", "online_guard", "swept", "force_iir", "source_apply", "pulse_hold", "actual_braking")


def load_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value):
    return type(value) is int


def validate_audit_document(document, *, profile_id, model_version, expected_profile):
    """Reject success bits without their actual groups, profile and raw bindings.

    This reads recorded evidence; it does not recompute the physical audit or
    grant a plant, within-step pointwise, exact-HOLD or MAIN/history model.
    """
    if (not isinstance(document, dict) or not isinstance(expected_profile, dict) or
        expected_profile.get("id") != profile_id or type(model_version) is not int or not 0 < model_version < 2**64 or
        document.get("schema_version") != 3 or document.get("scope") != SCOPE or
        document.get("profile_id") != profile_id or document.get("plant_model_version") != model_version or
        any(document.get(key) != expected_profile.get(key) for key in ("phase", "seed", "active_robot_id")) or
        document.get("required_clearance_m") != 0.020 or document.get("physics_step_ns") != STEP_NS or
        document.get("throughpass") is not True or document.get("C01_physical_excitation_valid") is not True or
        document.get("candidate") is not None or document.get("original_qualified") is not False or
        document.get("original_history_committed") is not False or document.get("exact_HOLD_granted") is not False or
        document.get("main_task_passed") is not False or document.get("C02_C05_implemented") is not False or
        document.get("C06_full_matrix_confirmed") is not False or
        document.get("original_control_contract_status") != "not_granted_cal_only" or
        any(document.get(k) is not False for k in AUTHORITY_FIELDS)):
        raise ValueError("Recorded C01 audit identity/scope/authority/throughpass mismatch")
    groups = document.get("groups", {})
    if (not isinstance(groups, dict) or set(groups) != set(GROUPS) or
        any(not isinstance(g, dict) or g.get("executed") is not True or g.get("passed") is not True or
            type(g.get("failure_count")) is not int or g["failure_count"] != 0 for g in groups.values())):
        raise ValueError("Recorded C01 audit has missing, unexecuted or failed concrete groups")
    recording, pulse, online, braking = (groups[k] for k in ("recording", "pulse_hold", "online_guard", "actual_braking"))
    source = pulse.get("source_epoch_ns"); end = pulse.get("hold_end_epoch_ns")
    if (not _integer(source) or not _integer(end) or source < STEP_NS or source % PERIOD_NS != 0 or
        not _integer(recording.get("common_samples")) or recording["common_samples"] < 2 or
        recording.get("missing_common_epochs") != 0 or pulse.get("robot_id") != expected_profile["active_robot_id"] or
        pulse.get("force_rows") != 20 or pulse.get("measured_intervals") != 20 or
        pulse.get("apply_epoch_ns") != source or end != source + PERIOD_NS or
        pulse.get("last_force_epoch_ns") != end - STEP_NS or pulse.get("endpoint_epoch_ns") != end or
        online.get("abort_samples") != 0 or not _integer(online.get("cal_execution_rows")) or online["cal_execution_rows"] < 40 or
        groups["source_apply"].get("actual_applies") != groups["source_apply"].get("cal_commands") or
        not _integer(groups["source_apply"].get("cal_commands")) or groups["source_apply"]["cal_commands"] < 2 or
        groups["source_apply"].get("rejected_watchdog_or_invalid_brake_events") != 0 or
        document.get("actual_braking_audit_passed") is not True):
        raise ValueError("Recorded C01 concrete recording/phase/apply/braking metrics do not pass")
    source_apply = groups["source_apply"]
    if (any(pulse.get(key) is not True for key in ("terminal_identity_bound", "terminal_memory_bound", "terminal_states_bound",
            "terminal_faults_clear", "terminal_authority_clear", "terminal_timing_bound", "terminal_guard_valid")) or
        source_apply.get("contiguous_source_cover") is not True or source_apply.get("first_source_epoch_ns") != source or
        source_apply.get("admission_epoch_ns") != source or
        source_apply.get("source_period_ns") != PERIOD_NS or source_apply.get("orphan_phase1_phase2_reports") != 0 or
        source_apply.get("phase1_motion_reports") != 1 or source_apply.get("phase2_complete_reports") != 1 or
        not _integer(source_apply.get("atomic_sources")) or source_apply["atomic_sources"] < 2 or
        source_apply.get("expected_atomic_sources") != source_apply["atomic_sources"] or
        source_apply["cal_commands"] != 2 * source_apply["atomic_sources"]):
        raise ValueError("Recorded C01 full terminal identity or original source/apply coverage does not pass")
    births = recording.get("birth_windows", {})
    if set(births) != {"0", "1"} or any(not isinstance(window, dict) or
        any(window.get(key) is not True for key in ("passed", "first_memory_anchor_valid", "first_pose_anchor_valid",
            "contiguous1ms_from_birth", "covered_to_finish")) for window in births.values()):
        raise ValueError("Recorded C01 original birth anchors or finished1ms suffix are incomplete")
    swept = groups["swept"]
    if set(swept.get("walls", {})) != {"0", "1"} or set(swept.get("pairs", {})) != {"0,1"}:
        raise ValueError("Recorded C01 swept identities are incomplete")
    for value in [*swept["walls"].values(), *swept["pairs"].values()]:
        if (value.get("required_clearance_m") != 0.020 or not _finite(value.get("lower_bound_m")) or
            value["lower_bound_m"] < 0.020 or not _integer(value.get("intervals")) or value["intervals"] < 1):
            raise ValueError("Recorded C01 swept20mm line does not pass")
    if (set(braking.get("windows", {})) != {"0", "1"} or
        any(not _integer(w.get("longest_window_ns")) or w["longest_window_ns"] < REST_WINDOW_NS or
            w.get("required_window_ns") != REST_WINDOW_NS or w.get("rest_limit") != 0.001 for w in braking["windows"].values())):
        raise ValueError("Recorded C01 actual1ms engineering braking window does not pass")
    statistics = document.get("raw_physical_statistics", {})
    if any(statistics.get(k) != 0 for k in ("actual_raw_saturation_samples", "actual_wheel_saturation_samples",
            "contacts", "original_tilt_fault_samples", "c01_abort_samples")):
        raise ValueError("Recorded C01 recorded physical/saturation fault does not pass")
    artifacts = document.get("artifacts", {})
    if not isinstance(artifacts, dict) or set(artifacts) != set(REQUIRED_ARTIFACTS):
        raise ValueError("Recorded C01 raw artifact bindings are incomplete")
    for name, expected in artifacts.items():
        path = Path(expected["path"])
        if path.name != name or not path.is_file():
            raise ValueError("Recorded C01 actual audit raw artifact is missing")
    config = load_json(artifacts["effective_calibration_config.json"]["path"])
    manifest = load_json(artifacts["manifest.json"]["path"])
    collector = load_json(artifacts["collector_result.json"]["path"])
    if (config.get("profile") != expected_profile or config.get("plant_model_version") != model_version or
        config.get("seed") != config.get("gazebo_seed") or config.get("seed") != expected_profile["seed"] or
        config.get("calibration_session_id") != document.get("calibration_session_id") or
        manifest.get("config") != config or manifest.get("plant_model_version") != model_version or
        collector.get("collector_complete") is not True or collector.get("C01_abort_seen") is not False or
        collector.get("candidate") is not None or collector.get("original_history_committed") is not False or
        any(collector.get(k) is not False for k in AUTHORITY_FIELDS)):
        raise ValueError("Recorded C01 actual raw identity or collector changed")
    finish = collector.get("finished_sim_epoch_ns"); activation = collector.get("activation_clock_epoch_ns")
    if (not _integer(finish) or not _integer(activation) or activation < 0 or finish < source or finish % PERIOD_NS != 0 or
        recording.get("required_finish_ns") != finish or recording.get("collector_activation_epoch_ns") != activation or
        source_apply.get("last_source_epoch_ns") != finish or source_apply["atomic_sources"] != (finish - source) // PERIOD_NS + 1 or
        braking.get("brake_start_ns") != end or braking.get("finish_epoch_ns") != finish or
        groups["startup"].get("activation_clock_epoch_ns") != activation):
        raise ValueError("Recorded C01 recording/source endpoints differ from the actual collector")
    admissions = groups["startup"].get("admissions", {})
    if set(admissions) != {"0", "1"}:
        raise ValueError("Recorded C01 complete original startup admissions are missing")
    for robot in ("0", "1"):
        birth, admission = births[robot], admissions[robot]
        if (not _integer(birth.get("birth_epoch_ns")) or birth["birth_epoch_ns"] < 0 or
            birth["birth_epoch_ns"] % STEP_NS != 0 or birth.get("required_finish_ns") != finish or
            birth.get("collector_activation_epoch_ns") != activation or
            birth.get("pre_birth_after_activation_ns") != max(0, birth["birth_epoch_ns"] - activation) or
            recording.get("robot" + robot + "_start_ns") != birth["birth_epoch_ns"] or
            recording.get("robot" + robot + "_end_ns") != birth.get("recorded_end_ns") or
            not _integer(birth.get("recorded_end_ns")) or birth["recorded_end_ns"] < finish or
            admission.get("admission_epoch_ns") != source or not _integer(admission.get("rest_window_ns")) or
            admission["rest_window_ns"] < REST_WINDOW_NS or admission.get("required_rest_window_ns") != REST_WINDOW_NS or
            not _integer(admission.get("rest_since_ns")) or source - admission["rest_since_ns"] != admission["rest_window_ns"] or
            admission.get("pose_anchor_epoch_ns") != admission["rest_since_ns"] - STEP_NS or
            admission["pose_anchor_epoch_ns"] < birth["birth_epoch_ns"]):
            raise ValueError("Recorded C01 original startup rest or birth/finish coverage changed")
    diagnostic = document.get("original_NET_diagnostic")
    if (not isinstance(diagnostic, dict) or
        diagnostic.get("main_contract_status") != "not_granted_cal_only" or
        diagnostic.get("measured_scope") != "20 separate1ms mean accelerations; no within-step pointwise bound" or
        any(not isinstance(diagnostic.get(key), list) or len(diagnostic[key]) != 2 or
            any(not _finite(value) for value in diagnostic[key]) for key in
            ("requested_net", "measured_mean_net", "maximum_sample_net_error", "endpoint_mean_error")) or
        any(value < 0 for key in ("maximum_sample_net_error", "endpoint_mean_error") for value in diagnostic[key])):
        raise ValueError("Recorded C01 separate mean/max diagnostic is incomplete")
    identity = groups["identity"].get("physical_identity", {})
    if (not isinstance(identity, dict) or identity.get("passed") is not True or identity.get("failure_count") != 0 or
            identity.get("authority_granted") is not False or identity.get("plant_model_version") != model_version):
        raise ValueError("Configured physical identity is missing or mismatched")
    return document


def read_confirmable_audit(path, *, profile_id, model_version, expected_profile):
    return validate_audit_document(load_json(path), profile_id=profile_id,
        model_version=model_version, expected_profile=expected_profile)
