"""Native calibration joins independently constructed1ms holds and logs."""

import csv
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from distributed_controller.calibration import (
    calibrate_envelope,
    check_physical_envelope,
    constraint_error_measurements,
    fixed_robustness_from_measurements,
    native_physical_measurements,
    physical_measurements,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive




def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def native_run(tmp_path, *, delay=0.0, old_bound=False):
    root = Path(__file__).resolve().parents[1]
    if not (root / "config/exp1.json").is_file():
        root = Path.cwd() / "ros2_gazebo_ws/src/distributed_controller"
    config = json.loads((root / "config/exp1.json").read_text())
    config["runtime"].update(implementation="cpp", execution_protocol="synchronous" if delay == 0 else "asynchronous")
    config["plant"]["execution_delay"] = delay
    config["common"]["drive"] = {"residual_v_bound": 0.0 if old_bound else 0.5, "residual_omega_bound": 0.0 if old_bound else 0.2}
    config["observation"].update(position_error_m=0.03, yaw_error_rad=math.radians(1.5), noise_mode="source_epoch_v1")
    source, apply = 20_000_000, 20_000_000 + round(delay * 1e9)
    end = apply + 20_000_000
    stamps = np.arange(0, end + 180_000_000 + 1, 1_000_000, dtype=np.int64)
    manifest = {"schema_version": 2, "controller_implementation": "amr_control_core_cpp17_double", "config": config,
                }
    urdf = '<robot><gazebo><plugin filename="libamr_net_drive.so"><wheel_radius>0.12</wheel_radius><wheel_separation>0.48</wheel_separation><motor_time_constant>0.02</motor_time_constant></plugin></gazebo></robot>'
    all_states, all_raw = [], []
    for robot in range(2):
        poses = []
        x, y, theta = -4.0 if robot == 0 else 4.0, 0.335 if robot == 0 else -0.335, 0.0 if robot == 0 else math.pi
        speeds = []
        for stamp in stamps:
            hold_index = (stamp - apply) // 1_000_000
            prefix_v = 0.0002 * min(hold_index, 20 - hold_index) if 0 <= hold_index <= 20 else 0.0
            stop_progress = np.clip((stamp - end) / 30_000_000, 0, 1)
            v, omega = 0.2 * (1 - stop_progress) + prefix_v, 0.2 * (1 - stop_progress)
            if poses:
                prior_v, prior_w = speeds[-1]
                theta_mid = theta + 0.0005 * prior_w
                x += 0.0005 * (prior_v + v) * math.cos(theta_mid)
                y += 0.0005 * (prior_v + v) * math.sin(theta_mid)
                theta += 0.0005 * (prior_w + omega)
            poses.append([x, y, math.atan2(math.sin(theta), math.cos(theta))]); speeds.append([v, omega])
        states = np.column_stack([poses, speeds]); all_states.append(states)
        observed = states[np.searchsorted(stamps, source)]
        raw = DifferentialDrive().raw_control(observed[3:], [0, 0]); all_raw.append(raw.tolist())
        path = tmp_path / f"amr_{robot}.urdf"; path.write_text(urdf)
        motor = np.zeros(2); records = []
        for index, stamp in enumerate(stamps):
            active, integrating = stamp >= apply, apply <= stamp < end
            requested = np.array([5.0, 4.0]) if active else np.zeros(2)
            motor += -math.expm1(-0.001 / 0.02) * (requested - motor)
            joint = np.minimum(motor, [3.0, 3.5])
            measured = stamp > apply and stamp <= end
            state = states[index]
            quat = [0, 0, math.sin(state[2] / 2), math.cos(state[2] / 2)]
            row = {"stamp_ns": int(stamp), "x": state[0], "y": state[1], "z": 0.25,
                   **dict(zip(("qx", "qy", "qz", "qw"), quat)), "v": state[3], "omega": state[4],
                   "vx": state[3] * math.cos(state[2]), "vy": state[3] * math.sin(state[2]),
                   "a": 0, "alpha": 0, "raw_v": 0.5 if active else 0, "raw_w": 0.05 if active else 0,
                   "controller_raw_v": raw[0] if active else 0, "controller_raw_w": raw[1] if active else 0,
                   "requested_net_a": 0, "requested_net_alpha": 0, "measured_requested_a": 0, "measured_requested_alpha": 0,
                   "command_stamp_ns": source if active else -1, "source_epoch_ns": source if active else 0,
                   "sequence": 2 if active else 0, "watchdog": 0, "brake": int(stamp > end), "integrating": int(integrating),
                   "receipt_ns": source if active else -1, "applied_ns": apply if active else -1,
                   "measured_interval_source_ns": source if measured else -1,
                   "assembled_mass": 180.0, "assembled_yaw_inertia": 20.0,
                   "body_contacts": 0, "peer_contacts": 0, "wall_contacts": 0,
                   "raw_saturated_v": 0, "raw_saturated_w": 0}
            for i, side in enumerate(("l", "r")):
                row.update({f"requested_torque_{side}": requested[i], f"motor_torque_{side}": motor[i],
                            f"joint_torque_{side}": joint[i], f"reaction_torque_{side}": 0.99 * joint[i],
                            f"effort_limit_{side}": [3.0, 3.5][i], f"wheel_saturated_{side}": int(joint[i] != motor[i]),
                            f"slip_{side}": [0.01, -0.02][i] if active else 0})
            records.append(row)
        with (tmp_path / f"amr_{robot}_physics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    observation = {"kind": "observation", "stamp_ns": source,
                   "states": [float(value) for states in all_states for value in states[np.searchsorted(stamps, source)]]}
    own = []
    for raw in all_raw:
        own.append({"raw_control": raw, "net_control": [0, 0], "input_box_lower": [-1.8, -1.3],
                    "input_box_upper": [1.8, 1.3], "tier": 1, "maximum_slack": 0,
                    "algebraic_feasible": True, "execution_qualified": True, "coverage_complete": True,
                    "effective_mode": "YIELD_BRAKE", "terminal": {"finite_accepted": True, "finite_lambda": 0.7},
                    "rows": [{"normal": [1, 0], "offset": 10, "family": "wall", "label": "wall:0:0"}]})
    telemetry = [observation]
    wall = [1_000_000_000, 1_001_000_000, 1_002_000_000, 1_003_000_000, 1_004_000_000, 1_024_000_000]
    session = {"session_generation": 1, "session_barrier_steady_ns": wall[0] - 1_000_000}
    observation["source_steady_ns"] = wall[0]
    for robot in range(2):
        control = {"backend": "amr_control_core_cpp17_double", "source_epoch_ns": source, "epoch_ns": source,
                   "robot_id": robot,
                   "sequence": 2, "count": 2, "robots": deepcopy(own), "pairs": [], "qualified": True,
                   "history_input_epoch": -1, "history_pending_epoch": end,
                   "command_brake": False, "receipt_ns": source, "publish_ns": source,
                   "receipt_steady_ns": wall[1], "publish_steady_ns": wall[2] + 50_000, **session}
        report = {"robot_id": robot, "source_epoch_ns": source, "sequence": 2, "receipt_ns": source, "publish_ns": source,
                  "apply_ns": apply, "planned_apply_ns": apply, "hold_until_ns": end, "hold_end_ns": end,
                  "raw_control": all_raw[robot], "requested_net": [0, 0], "phase": 2,
                  "valid": True, "complete": True, "brake": False, "watchdog": False,
                  "measurement_available": True, "measurement_gap": False, "physical_fault": False,
                  "apply_state": all_states[robot][np.searchsorted(stamps, apply)].tolist(),
                  "end_state": all_states[robot][np.searchsorted(stamps, end)].tolist(),
                  "maximum_net_error": [0.20000000000000573, 0],
                  "source_steady_ns": wall[0], "command_receipt_steady_ns": wall[3],
                  "publish_steady_ns": wall[2], "apply_steady_ns": wall[4], "hold_end_steady_ns": wall[5]}
        dv = np.diff(all_states[robot][np.searchsorted(stamps, apply):np.searchsorted(stamps, end) + 1, 3:], axis=0) / 0.001
        report["maximum_net_error"] = np.max(abs(dv), axis=0).tolist()
        application = {**report, "phase": 1, "complete": False, "measurement_available": False}
        event = {"source_epoch_ns": source, "history_event": "actual_complete_fleet_hold", "history_committed": True, **session}
        write_rows(tmp_path / f"amr_{robot}_native_control.jsonl", [control])
        write_rows(tmp_path / f"amr_{robot}_native_execution.jsonl", [event])
        write_rows(tmp_path / f"amr_{robot}_execution.jsonl", [application, report])
        telemetry.append({"kind": "command", "robot_id": robot, "source_epoch_ns": source, "sequence": 2,
                          "raw_control": all_raw[robot], "net": [0, 0], "qualified": True, "brake": False,
                          "not_before_ns": apply, "not_after_ns": apply, "hold_until_ns": end,
                          "receipt_ns": source, "publish_ns": source,
                          "receipt_steady_ns": wall[1], "publish_steady_ns": wall[2]})
    write_json(tmp_path / "manifest.json", manifest)
    write_rows(tmp_path / "telemetry.jsonl", telemetry)
    return config


def test_prefix_residual_cannot_disappear_when_every20ms_endpoint_cancels(tmp_path):
    native_run(tmp_path)
    measured = native_physical_measurements(tmp_path)
    robot = measured["robots"][0]
    assert robot["net_model_residual_max"][0] == pytest.approx(0.2)
    assert robot["integrated_model_velocity_error_20ms_max"][0] == pytest.approx(0.002)
    assert robot["integrated_model_velocity_endpoint_error_20ms_max"][0] == pytest.approx(0)
    assert robot["raw_input_max"][0] != robot["wheel_end"]["inner_raw_abs_max"][0]
    assert measured["native_execution"]["calibration_excitation_holds"] == 2
    assert measured["native_execution"]["accepted_execution_holds"] == 2
    assert measured["native_execution"]["holds"][0]["terminal"]["finite_lambda"] == 0.7


@pytest.mark.parametrize("mutation", ["missing", "zero_generation", "future_barrier", "publication_before_source"])
def test_original_active_session_is_required_for_native_calibration(tmp_path, mutation):
    native_run(tmp_path)
    path = tmp_path / "amr_0_native_control.jsonl"
    control = json.loads(path.read_text())
    if mutation == "missing":
        control.pop("session_generation")
        control.pop("session_barrier_steady_ns")
    elif mutation == "zero_generation":
        control["session_generation"] = 0
    elif mutation == "future_barrier":
        control["session_barrier_steady_ns"] = 1_000_000_001
    else:
        control["publish_steady_ns"] = 999_999_999
        report_path = tmp_path / "amr_0_execution.jsonl"
        reports = [json.loads(line) for line in report_path.read_text().splitlines()]
        for report in reports:
            report["publish_steady_ns"] = control["publish_steady_ns"]
        write_rows(report_path, reports)
    write_rows(path, [control])
    measured = native_physical_measurements(tmp_path)
    hold = measured["native_execution"]["holds"][0]
    assert not hold["calibration_excitation_valid"] and not hold["contract_valid"]
    assert "actual_command_source_or_publication_outside_active_session" in hold["failures"]


def test_actual_application_phase_cannot_use_a_different_raw_command(tmp_path):
    native_run(tmp_path)
    path = tmp_path / "amr_0_execution.jsonl"
    reports = [json.loads(line) for line in path.read_text().splitlines()]
    reports[0]["raw_control"][0] += 0.01
    write_rows(path, reports)
    measured = native_physical_measurements(tmp_path)
    hold = measured["native_execution"]["holds"][0]
    assert not hold["calibration_excitation_valid"] and not hold["contract_valid"]
    assert "actual_application_phase_not_bound_to_original_command_plan_and_terminal_hold" in hold["failures"]


def test_actual_history_commit_must_match_original_active_session(tmp_path):
    native_run(tmp_path)
    path = tmp_path / "amr_0_native_execution.jsonl"
    event = json.loads(path.read_text())
    event["session_generation"] += 1
    write_rows(path, [event])
    measured = native_physical_measurements(tmp_path)
    hold = measured["native_execution"]["holds"][0]
    assert hold["calibration_excitation_valid"] and not hold["contract_valid"]
    assert "actual_hold_history_session_does_not_match_original_candidate" in hold["failures"]


def test_command_publish_start_is_separate_from_frame_publish_return(tmp_path):
    native_run(tmp_path)
    measured = native_physical_measurements(tmp_path)
    hold = measured["native_execution"]["holds"][0]
    assert hold["contract_valid"]
    assert hold["command_publish_start_steady_ns"] == 1_002_000_000
    assert hold["frame_publish_return_steady_ns"] == 1_002_050_000
    assert hold["node_publication_span_s"] == pytest.approx(0.00005)
    assert hold["wall_timestamps_ns"][2] == hold["command_publish_start_steady_ns"]


def test_actual_apply_report_cannot_replace_original_publish_start_with_frame_return(tmp_path):
    native_run(tmp_path)
    control = json.loads((tmp_path / "amr_0_native_control.jsonl").read_text())
    path = tmp_path / "amr_0_execution.jsonl"
    reports = [json.loads(line) for line in path.read_text().splitlines()]
    for report in reports:
        report["publish_steady_ns"] = control["publish_steady_ns"]
    write_rows(path, reports)
    hold = native_physical_measurements(tmp_path)["native_execution"]["holds"][0]
    assert not hold["calibration_excitation_valid"] and not hold["contract_valid"]
    assert "actual_application_phase_not_bound_to_original_command_plan_and_terminal_hold" in hold["failures"]


def test_wheel_request_motor_joint_reaction_and_slip_are_measured_separately(tmp_path):
    native_run(tmp_path)
    left, right = physical_measurements(tmp_path)["robots"][0]["wheel_end"]["wheels"]
    assert left["requested_torque_abs_max_Nm"] == 5
    assert left["joint_input_torque_abs_max_Nm"] == 3
    assert left["reaction_torque_abs_max_Nm"] == pytest.approx(2.97)
    assert right["joint_input_torque_abs_max_Nm"] == 3.5
    assert left["saturated_1ms_samples"] > 0 and right["saturated_1ms_samples"] > 0
    assert left["identified_motor_time_constant_s"] == pytest.approx(0.02, abs=1e-14)
    assert right["identified_motor_time_constant_s"] == pytest.approx(0.02, abs=1e-14)
    assert left["maximum_abs_slip_m_s"] == 0.01 and right["maximum_abs_slip_m_s"] == 0.02


def test_actual_source_apply_age_is_separate_from20ms_hold(tmp_path):
    native_run(tmp_path, delay=0.01)
    measured = physical_measurements(tmp_path)
    hold = measured["native_execution"]["holds"][0]
    assert measured["robots"][0]["execution_source_age_max_s"] == pytest.approx(0.01)
    assert hold["simulation_stage_ages_s"][-1] == pytest.approx(0.02)
    assert hold["wall_stage_ages_s"] == pytest.approx([0.001, 0.001, 0.001, 0.001, 0.02])


def test_identification_retains_residuals_without_zero_NET_bound_rejection(tmp_path):
    config = native_run(tmp_path, old_bound=True)
    measured = physical_measurements(tmp_path)
    assert measured["native_execution"]["calibration_excitation_holds"] == 2
    assert measured["native_execution"]["accepted_execution_holds"] == 2
    assert measured["native_execution"]["all_execution_contracts_passed"]
    report = calibrate_envelope([tmp_path], config)
    assert report["envelope"]["model_acceleration_error"][0] >= 0.25
    assert report["envelope"]["model_velocity_error_20ms"][0] >= 0.0025
    assert report["envelope"]["source_to_execution_age_s"] == 0
    assert report["execution_contracts_passed_in_identification"]
    assert report["rho_inputs"]["velocity_prefix_rho_m"] > 0


def test_tampered_actual_raw_command_is_not_calibration_excitation(tmp_path):
    native_run(tmp_path)
    path = tmp_path / "amr_0_execution.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["raw_control"][0] += 0.01
    write_rows(path, rows)
    measured = physical_measurements(tmp_path)
    assert measured["robots"][0]["calibration_excitation_holds"] == 0
    assert measured["robots"][0]["net_model_residual_max"] is None
    assert not measured["native_execution"]["all_execution_contracts_passed"]


def test_original_native_artifact_is_required_without_legacy_fallback(tmp_path):
    native_run(tmp_path)
    (tmp_path / "amr_0_native_execution.jsonl").unlink()
    with pytest.raises(ValueError, match="Original native calibration artifact missing"):
        physical_measurements(tmp_path)


def test_missing1ms_sample_is_rejected_and_original_bytes_are_retained(tmp_path):
    native_run(tmp_path)
    path = tmp_path / "amr_0_physics.csv"
    lines = path.read_text().splitlines(); lines.pop(31); path.write_text("\n".join(lines) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Missing, duplicate or reversed1 ms|Missing, duplicate or reversed 1 ms"):
        physical_measurements(tmp_path)
    assert path.read_bytes() == before


def test_duplicate_original_epoch_cannot_be_overwritten_into_a_valid_join(tmp_path):
    native_run(tmp_path)
    path = tmp_path / "amr_0_native_control.jsonl"
    path.write_text(path.read_text() * 2)
    measured = physical_measurements(tmp_path)
    assert measured["robots"][0]["calibration_excitation_holds"] == 0
    assert any(item["reason"] == "duplicate_native_control_epoch" for item in measured["native_execution"]["failures"])


def test_missing_valid_native_hold_fails_envelope_check_with_explicit_checks(tmp_path):
    config = native_run(tmp_path)
    envelope = calibrate_envelope([tmp_path], config)["envelope"]
    path = tmp_path / "amr_0_execution.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["raw_control"][0] += 0.01
    write_rows(path, rows)
    checked = check_physical_envelope(physical_measurements(tmp_path), envelope)
    assert not checked["passed"]
    assert not checked["checks"]["robot_0:measured_native_holds"]
    assert not checked["checks"]["native:original_actual_execution_contracts"]


def test_native_row_errors_do_not_construct_a_LocalFilter_when_replay_is_missing(tmp_path, monkeypatch):
    import distributed_controller.runtime as runtime

    native_run(tmp_path)
    monkeypatch.setattr(runtime, "build_filter", lambda *args: pytest.fail("native calibration called LocalFilter"))
    with pytest.raises(ValueError, match="explicit installed native_replay"):
        constraint_error_measurements(tmp_path)


def protocol_replay(monkeypatch, tmp_path, mutation=None, *, expected_config=None):
    """Adapter protocol fixture only; it supplies no C++ algorithm acceptance."""
    import subprocess
    import distributed_controller.runtime as runtime

    binary = tmp_path / "replay_protocol_fixture"
    binary.write_bytes(b"protocol fixture; not a native controller binary\n")
    monkeypatch.setattr(runtime, "build_filter", lambda *args: pytest.fail("native row measurement called LocalFilter"))

    def run(command, **kwargs):
        input_path = Path(command[command.index("--input") + 1])
        output_path = Path(command[command.index("--output") + 1])
        bundle = json.loads(input_path.read_text())
        records = []
        for case in bundle["cases"]:
            context = case["input"]
            if expected_config is not None:
                assert json.dumps(context["config"], sort_keys=True, separators=(",", ":")) == json.dumps(
                    expected_config, sort_keys=True, separators=(",", ":"))
            value = {"accepted": True, "rebuild_only": True, "solve_performed": False, "context_matched": True,
                     "source_epoch_ns": context["source_epoch_ns"],
                     "configuration_version": context["config"]["common"].get("configuration_version", 0),
                     "robots": deepcopy(context["recorded_snapshot"]["robots"]),
                     "pairs": deepcopy(context["recorded_snapshot"]["pairs"])}
            for own in value["robots"]:
                for row in own["rows"]:
                    row["units"] = {"offset": "m/s^2", "normal": ["1", "m/rad"], "control": ["m/s^2", "rad/s^2"]}
                    if case["id"].endswith("/observed"):
                        row["normal"][1] += 0.02
                        row["offset"] += 0.05
            record = {"id": case["id"], "operation": "constraint_snapshot", "status": "ok", "actual": value}
            if mutation:
                mutation(record)
            records.append(record)
        write_json(output_path, {"cases": records})
        return subprocess.CompletedProcess(command, 0, "protocol stdout\n", "protocol stderr\n")

    monkeypatch.setattr(subprocess, "run", run)
    return binary


def test_native_row_adapter_pairs_original_truth_observed_and_projects_residual(tmp_path, monkeypatch):
    native_run(tmp_path)
    binary = protocol_replay(monkeypatch, tmp_path)
    report = constraint_error_measurements(tmp_path, native_replay=binary)
    assert report["identified"] and report["robust_margin_eligible"]
    assert report["compared_rows"] == 2
    assert report["gain_error"] == pytest.approx([0, 0.02])
    assert report["drift_error"] == pytest.approx(0.05)
    assert report["projected_model_error"] == pytest.approx(0.2)
    assert report["by_units"][0]["units"]["offset"] == "m/s^2"
    assert not report["physical_or_task_acceptance"]
    bundle = Path(report["rebuild_bundle"])
    assert (bundle / "measurement.json").is_file()
    assert (bundle / "stdout.log").read_text() == "protocol stdout\n"
    assert json.loads((bundle / "native.json").read_text())["cases"]


def test_native_row_adapter_uses_recorded_node_input_before_manifest_enrichment(tmp_path, monkeypatch):
    original = native_run(tmp_path)
    original["observation"].pop("seed", None)
    write_json(tmp_path / "source_profile.json", original)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest.update(configuration_source=deepcopy(original))
    manifest["config"]["observation"]["seed"] = 11
    manifest["config"]["resolved_clearance_budget"] = {"rho_m": 0.0}
    manifest["config"]["resolved_method_options"] = {"sampled_separation": True}
    write_json(tmp_path / "manifest.json", manifest)
    original_bytes = {path.name: (path).read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    binary = protocol_replay(monkeypatch, tmp_path, expected_config=original)
    report = constraint_error_measurements(tmp_path, native_replay=binary)
    assert report["identified"] and report["robust_margin_eligible"]
    assert report["configuration_identity"] == {
        "scope": "recorded_native_node_input",
        "manifest_enrichment_used_as_native_input": False,
    }
    assert all((tmp_path / name).read_bytes() == value for name, value in original_bytes.items())


@pytest.mark.parametrize("mutation", ["model_version", "manifest_source", "invalid_source"])
def test_native_row_adapter_rejects_changed_original_configuration(tmp_path, monkeypatch, mutation):
    original = native_run(tmp_path)
    write_json(tmp_path / "source_profile.json", original)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest.update(configuration_source=deepcopy(original))
    if mutation == "model_version":
        manifest["configuration_source"]["common"]["configuration_version"] = 1
    elif mutation == "manifest_source":
        manifest["configuration_source"]["plant"]["motor_time_constant"] = 0.03
    else:
        manifest["configuration_source"] = "invalid"
    write_json(tmp_path / "manifest.json", manifest)
    binary = protocol_replay(monkeypatch, tmp_path)
    artifacts = {path.name: (path).read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="Native original replay configuration"):
        constraint_error_measurements(tmp_path, native_replay=binary)
    assert all((tmp_path / name).read_bytes() == value for name, value in artifacts.items())


def mutate_protocol(record, kind):
    value = record["actual"]
    if kind == "operation":
        value.update(accepted=False, reason="unsupported_constraint_snapshot_operation")
    elif kind == "version":
        value["configuration_version"] += 1
    elif kind == "epoch":
        value["source_epoch_ns"] += 1
    elif kind == "solve":
        value["solve_performed"] = True
    elif kind == "family":
        value["robots"][0]["rows"][0]["family"] = "new_family"
    elif kind == "units":
        value["robots"][0]["rows"][0]["units"]["normal"] = ["1", "1"]
    elif kind == "terminal":
        value["robots"][0].pop("terminal")
    elif kind == "original_row" and record["id"].endswith("/original"):
        value["robots"][0]["rows"][0]["offset"] += 0.000001
    elif kind == "branch" and record["id"].endswith("/truth"):
        value["pairs"] = [{"pair": [0, 1], "selected_branch": "different", "axis": [1, 0], "history_axis": False}]


@pytest.mark.parametrize("kind", ["operation", "version", "epoch", "solve", "family", "units", "terminal", "original_row", "branch"])
def test_native_row_rejection_preserves_evidence_and_cannot_define_a_margin(tmp_path, monkeypatch, kind):
    native_run(tmp_path)
    artifacts = {path.name: (path).read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    binary = protocol_replay(monkeypatch, tmp_path, lambda record: mutate_protocol(record, kind))
    report = constraint_error_measurements(tmp_path, native_replay=binary)
    assert not report["identified"] and not report["robust_margin_eligible"]
    assert report["refusals"] and report["gain_error"] is None and report["drift_error"] is None
    with pytest.raises(ValueError, match="Rejected or dimensionally incomplete"):
        fixed_robustness_from_measurements([report], 0)
    assert all((tmp_path / name).read_bytes() == value for name, value in artifacts.items())
    bundle = Path(report["rebuild_bundle"])
    assert all((bundle / name).is_file() for name in ("input.json", "native.json", "stdout.log", "stderr.log", "measurement.json"))


def test_native_replay_launch_failure_is_saved_without_zero_error_bound(tmp_path):
    native_run(tmp_path)
    binary = tmp_path / "not_executable"; binary.write_text("not executable\n")
    report = constraint_error_measurements(tmp_path, native_replay=binary)
    assert not report["identified"] and not report["robust_margin_eligible"]
    assert any(refusal["reason"] == "native_rebuild_process_unavailable" for refusal in report["refusals"])
    assert Path(report["rebuild_bundle"], "stderr.log").read_text()
