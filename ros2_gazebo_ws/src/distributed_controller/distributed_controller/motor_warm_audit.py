"""Physical C02 audit: fixed warm holds, one transition, then observed stop."""
from pathlib import Path

from . import motor_calibration_audit as cal
from .motor_warm_profiles import validate_config, schedule


def audit_c02(directory):
    directory = Path(directory).resolve(strict=True)
    groups = {name: cal.Group() for name in cal.GROUPS}
    config = collector = {}; diagnostics = []; statistics = {}; artifacts = {}
    brake_response = None
    try:
        artifacts = {name: cal.file_record(directory / name) for name in cal.REQUIRED_ARTIFACTS}
        manifest = cal.load_json(directory / "manifest.json")
        config = validate_config(cal.load_json(directory / "effective_calibration_config.json"))
        collector = cal.load_json(directory / "collector_result.json")
        cal._identity(directory, manifest, config, collector, groups, configuration_check=validate_config)
        rows = [cal.load_csv(directory / f"amr_{robot}_physics.csv") for robot in (0, 1)]
        telemetry = cal.load_jsonl(directory / "telemetry.jsonl")
        reports = [cal.load_jsonl(directory / f"amr_{robot}_execution.jsonl") for robot in (0, 1)]
        statistics = cal._physics(rows, config, groups, collector)
        cal._geometry(rows, groups)
        expected = schedule(config["profile"])
        motion_count = sum(not row["brake"] for row in expected)
        commands, report_index = cal._source_apply(rows, telemetry, reports, config, collector, groups,
                                                  expected_motion_count=motion_count)
        source = collector["pulse_source_epoch_ns"]
        all_commands = {(row["robot_id"], row["source_epoch_ns"]): row for row in telemetry
                        if row.get("kind") == "calibration_command"}
        active = config["profile"]["active_robot_id"]
        warm = groups["pulse_hold"]
        warm.require(len(commands) == motion_count and collector["profile_holds_issued"] == 11
                     and collector["measured_holds_received"] == motion_count,
                     "C02_fixed_warm_and_transition_coverage")
        for index, intent in enumerate(expected):
            epoch = source + index * cal.PERIOD_NS
            for robot in (0, 1):
                command = all_commands.get((robot, epoch))
                target = intent if robot == active else {"net": [0.0, 0.0], "brake": True}
                warm.require(command is not None and command["net"] == target["net"]
                             and command["brake"] is target["brake"], "C02_warm_or_transition_changed",
                             robot=robot, source_epoch_ns=epoch)
            if not intent["brake"] and (active, epoch) in all_commands:
                diagnostic = cal._pulse(rows, [(active, epoch, all_commands[(active, epoch)])], report_index,
                                        config, groups, declared_net=intent["net"])
                diagnostics.append({"profile_index": index, "source_epoch_ns": epoch,
                                    "stage": "warm" if index < 10 else "transition", **diagnostic})
        if expected[-1]["brake"]:
            warm.require(collector["transition_brake_ack_received"] is True, "C02_transition_brake_ACK_missing")
            start, end = source + 10 * cal.PERIOD_NS, source + 11 * cal.PERIOD_NS
            first, last = cal.hold_indices(rows[active], start, end)
            segment = rows[active][first:last + 1]
            warm.require(all(cal.bit(row, "brake") and not cal.bit(row, "integrating") for row in segment),
                         "C02_brake_transition_released")
            brake_response = {"source_epoch_ns": start, "end_epoch_ns": end,
                              "start_speed": [cal.number(segment[0], k) for k in ("v", "omega")],
                              "end_speed": [cal.number(segment[-1], k) for k in ("v", "omega")],
                              "memory_pre_nm": [cal.number(segment[0], k) for k in ("motor_memory_pre_l", "motor_memory_pre_r")],
                              "measurement_scope": "original bounded brake; direct20ms state response, no phase2 NET grant"}
        else:
            warm.require(collector["transition_brake_ack_received"] is False, "unexpected_C02_brake_transition_ACK")
        brake_start = source + motion_count * cal.PERIOD_NS
        cal._startup_and_braking(rows, telemetry, collector, commands, groups, brake_start_override=brake_start)
        groups["online_guard"].require(all(statistics[name] == 0 for name in
            ("actual_raw_saturation_samples", "actual_wheel_saturation_samples", "contacts", "original_tilt_fault_samples", "c01_abort_samples")),
            "C02_physical_or_saturation_abort")
        warm.metrics.update(complete_motion_holds=motion_count, warm_holds=10,
                            transition=config["profile"]["transition"], transition_source_epoch_ns=source + 10 * cal.PERIOD_NS)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError) as error:
        groups["recording"].require(False, "C02_audit_input_or_schema_failure", detail=str(error))
    documents = {name: group.document() for name, group in groups.items()}
    valid = all(row["passed"] for row in documents.values()) and collector.get("collector_complete") is True
    return {"schema_version": 1, "scope": "C02_warm_transition_physical_audit_v1",
            "profile_id": config.get("profile", {}).get("id"), "phase": "fit", "seed": config.get("seed"),
            "calibration_session_id": config.get("calibration_session_id"), "plant_model_version": config.get("plant_model_version"),
            "C02_physical_excitation_valid": valid, "groups": documents, "artifacts": artifacts,
            "hold_diagnostics": diagnostics, "transition_brake_response": brake_response,
            "raw_physical_statistics": statistics, "main_task_acceptance": False,
            "independent_gain_supported": False, "pointwise_supported": False, "finite_supported": False,
            "original_history_committed": False}
