"""Live native C++ lifecycle, finite diagnostics and emergency DDS contracts.

This test has no Gazebo plant; it establishes transport behavior separately
from a physical apply/hold acknowledgement or a physical safety claim.
"""

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from amr_interfaces.msg import ExecutionReport, FleetObservation, NetCommand
from distributed_controller.recorder_contract import (
    RECORDING_READINESS_TOPIC,
    MatchedPublisherCount,
    recorder_contract,
    recorder_required_topics,
    recording_readiness,
)
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock as ClockMessage
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from tests.method_fixtures import METHOD_FIXTURES


@pytest.fixture
def native_node(tmp_path, request):
    config = json.loads((Path(__file__).resolve().parents[1] / "config/exp1.json").read_text())
    config["method"] = {
        "name": "full_local_static_core",
        **METHOD_FIXTURES["full_local_static_core"],
    }
    config["runtime"]["deadline_probe"] = {"speed_trigger": 0.12, "work_s": 0.025}
    fixture_options = dict(getattr(request, "param", {}))
    use_sim_time = fixture_options.pop("_use_sim_time", False)
    require_recorder = fixture_options.pop("_require_recorder", False)
    terminal_recovery = fixture_options.pop("_terminal_recovery", None)
    if terminal_recovery is not None:
        # Independent ROS branch probes may shorten the observation history;
        # the repository's physical task profile and control period stay fixed.
        config["scenario"]["terminal_recovery"] = dict(terminal_recovery)
    config["common"]["drive"].update(fixture_options)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    executable = (
        Path(get_package_prefix("distributed_controller"))
        / "lib/distributed_controller/safety_filter_native"
    )
    assert executable.is_file(), "The registered native ROS test requires a built native node"
    output = tmp_path / "node.log"
    with output.open("w") as stream:
        process = subprocess.Popen(
            [
                str(executable),
                "--ros-args",
                "-r",
                "__ns:=/amr_0",
                "-p",
                f"config:={config_path}",
                "-p",
                f"output_dir:={tmp_path}",
                "-p",
                "autostart:=false",
                # Transport-only fixtures opt out explicitly. Physical launch
                # defaults to a real byte-bound recorder requirement.
                "-p",
                f"require_recorder:={str(require_recorder).lower()}",
                "-p",
                f"use_sim_time:={str(use_sim_time).lower()}",
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        rclpy.init(args=[])
        probe = Node(
            "native_contract_probe",
            parameter_overrides=[Parameter("use_sim_time", value=use_sim_time)],
        )
        executor = SingleThreadedExecutor()
        executor.add_node(probe)
        commands, metrics = [], []
        probe.create_subscription(NetCommand, "/amr_0/net_command", commands.append, 128)
        probe.create_subscription(NetCommand, "/amr_0/emergency_stop", commands.append, 128)
        probe.create_subscription(
            String,
            "/amr_0/controller_metrics",
            lambda msg: metrics.append(json.loads(msg.data)),
            1000,
        )
        publisher = probe.create_publisher(FleetObservation, "/fleet/observation", 1)
        change = probe.create_client(ChangeState, "/amr_0/safety_filter/change_state")
        state = probe.create_client(GetState, "/amr_0/safety_filter/get_state")
        reset = probe.create_client(Trigger, "/amr_0/safety_filter/reset_fault")

        def spin_until(condition, timeout=5.0):
            until = time.monotonic() + timeout
            while not condition() and time.monotonic() < until:
                assert process.poll() is None, output.read_text()
                executor.spin_once(timeout_sec=0.01)
            assert condition(), output.read_text()

        def transition(value):
            request = ChangeState.Request()
            request.transition.id = value
            future = change.call_async(request)
            spin_until(future.done)
            assert future.result().success

        try:
            spin_until(
                lambda: (
                    change.service_is_ready()
                    and state.service_is_ready()
                    and reset.service_is_ready()
                )
            )
            transition(Transition.TRANSITION_CONFIGURE)
            transition(Transition.TRANSITION_ACTIVATE)
            spin_until(
                lambda: (
                    publisher.get_subscription_count() == 1
                    and all(
                        probe.count_publishers(topic) == 1
                        for topic in (
                            "/amr_0/net_command",
                            "/amr_0/emergency_stop",
                            "/amr_0/controller_metrics",
                        )
                    )
                )
            )
            # Give all command and diagnostic readers time to match before the
            # first finite source sample. This is a transport test lead-in.
            until = time.monotonic() + 0.15
            while time.monotonic() < until:
                executor.spin_once(timeout_sec=0.01)
            yield (
                probe,
                executor,
                publisher,
                commands,
                metrics,
                spin_until,
                transition,
                reset,
                tmp_path,
            )
        finally:
            executor.shutdown()
            executor.remove_node(probe)
            probe.destroy_node()
            rclpy.shutdown()
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            archive = os.environ.get("AMR_NATIVE_TEST_ARCHIVE_DIR")
            if archive:
                destination = Path(archive) / request.node.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(tmp_path, destination)


def observation(probe, *, speed=0.0):
    message = FleetObservation()
    message.header.frame_id = "world"
    message.header.stamp = probe.get_clock().now().to_msg()
    message.states = [-3.0, -0.345, 0.0, speed, 0.0, 3.0, 0.345, math.pi, speed, 0.0]
    message.references = [0.2, 0.0, 0.2, 0.0]
    message.modes = ["CRUISE", "CRUISE"]
    message.priority = 0.5
    return message


def publish_matching_observation(publisher, message, commands, metrics, spin_until, *, after_cycle=None,
                                 after_session=None):
    """Wait for this source's diagnostic and its actual published command."""
    source = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
    if after_cycle is None:
        after_cycle = max((row.get("cycle_index", 0) for row in metrics), default=0)
    publisher.publish(message)

    def matching():
        return [row for row in metrics if row.get("source_epoch_ns") == source and
                row.get("cycle_index", 0) > after_cycle and
                (after_session is None or row.get("session_generation", 0) > after_session)]

    spin_until(lambda: bool(matching()))
    result = matching()[-1]

    def command_matches(command):
        stamp = command.header.stamp.sec * 1_000_000_000 + command.header.stamp.nanosec
        return (stamp == result["command_stamp_ns"] and command.brake == result["command_brake"] and
                command.receipt_steady_ns >= result["session_barrier_steady_ns"] and
                command.publish_steady_ns >= command.receipt_steady_ns and
                (command.brake or (command.source_epoch_ns == source and command.sequence == source // 20_000_000 + 1)))

    spin_until(lambda: any(command_matches(command) for command in commands))
    issued = next(command for command in reversed(commands) if command_matches(command))
    return issued, result


def test_native_real_cpp_command_then_deadline_and_inactive_emergency(native_node):
    probe, executor, publisher, commands, metrics, spin_until, transition, reset, _ = native_node
    issued, first = publish_matching_observation(publisher, observation(probe), commands, metrics, spin_until)
    assert first["backend"] == "amr_control_core_cpp17_double"
    assert first["algebraic_feasible"] and first["tier"] == 1
    assert first["execution_qualified"]
    assert first["pair_continuation_history_committed"] is False
    assert issued.qualified == (not first["command_brake"])
    if not first["command_brake"]:
        assert list(issued.acceleration) == first["net"]
        assert issued.hold_until_ns - issued.not_before_ns == 20_000_000
    commands.clear()
    metrics.clear()
    # The first command has no actual execution acknowledgement. A new source
    # must use a new sequence slot; retain its actual clock stamp and state.
    first_sequence = first["source_epoch_ns"] // 20_000_000 + 1
    spin_until(lambda: probe.get_clock().now().nanoseconds // 20_000_000 + 1 > first_sequence)
    deadline_message = observation(probe, speed=0.15)
    deadline_source = deadline_message.header.stamp.sec * 1_000_000_000 + deadline_message.header.stamp.nanosec
    assert deadline_source // 20_000_000 + 1 > first_sequence
    brake, deadline = publish_matching_observation(publisher, deadline_message, commands, metrics,
        spin_until, after_cycle=first["cycle_index"])
    assert deadline["injected_deadline_probe"]
    assert deadline["callback_s"] >= 0.025
    assert deadline["deadline_missed"] and deadline["command_brake"]
    assert brake.brake
    # Recovery cannot use the zero/quantized observation as physical rest.
    future = reset.call_async(Trigger.Request())
    spin_until(future.done)
    assert not future.result().success
    commands.clear()
    transition(Transition.TRANSITION_DEACTIVATE)
    spin_until(lambda: commands)
    assert commands[-1].brake


@pytest.mark.parametrize("native_node", [{"_use_sim_time": True, "_require_recorder": True}], indirect=True)
def test_native_recorder_admission_records_first_command_and_revokes_lifecycle_and_disconnect(native_node):
    """Real rclcpp gate and real telemetry, with transport-only plant publishers.

    The probe's original command readers stand in for the plugin. Placeholder
    publishers supply the declared physics topics, without apply/hold evidence
    or a physical success claim.
    """
    from distributed_controller.telemetry_node import TelemetryNode

    probe, executor, publisher, commands, metrics, spin_until, transition, _, directory = native_node
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    contract = recorder_contract(config["common"].get("configuration_version", 0), directory, 0.1, required=True)
    topics = recorder_required_topics(2)
    ready = []
    probe.create_subscription(Bool, "/amr_0/ready", lambda msg: ready.append(msg.data),
                              QoSProfile(depth=128, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    clock = probe.create_publisher(ClockMessage, "/clock", 10)
    tick = ClockMessage()
    tick.clock.nanosec = 200_000_000

    def clock_received():
        clock.publish(tick)
        return probe.get_clock().now().nanoseconds == 200_000_000 and ready and not ready[-1]

    spin_until(lambda: clock.get_subscription_count() >= 2)
    spin_until(clock_received)

    def spin_for(duration):
        until = time.monotonic() + duration
        while time.monotonic() < until:
            executor.spin_once(timeout_sec=0.005)

    # Plugin/probe alone has just one matched command reader. An asynchronous
    # observation before recorder admission produces braking, no candidate,
    # and no startup latch that could prevent later real admission.
    publisher.publish(observation(probe))
    spin_until(lambda: commands)
    assert all(command.brake for command in commands) and not metrics
    assert ready and not any(ready)
    commands.clear()

    existing = {
        "/amr_0/net_command", "/amr_0/emergency_stop", "/amr_0/controller_metrics",
        "/fleet/observation", "/fleet/events",
    }

    def topic_type_qos(topic):
        if topic.endswith("/ground_truth"):
            return Odometry, qos_profile_sensor_data
        if topic.endswith("/execution_report"):
            return ExecutionReport, QoSProfile(depth=128)
        if topic.endswith(("/net_command", "/emergency_stop")):
            return NetCommand, QoSProfile(depth=128)
        if topic == "/fleet/observation":
            return FleetObservation, QoSProfile(depth=100)
        return String, QoSProfile(depth=1000, durability=(
            DurabilityPolicy.TRANSIENT_LOCAL if topic.endswith("/controller_metrics")
            else DurabilityPolicy.VOLATILE
        ))

    placeholders = []
    for topic in topics:
        if topic not in existing:
            message_type, qos = topic_type_qos(topic)
            placeholders.append(probe.create_publisher(message_type, topic, qos))
    binding_probe = Node("recorder_binding_probe")
    executor.add_node(binding_probe)
    binding_readers = {}
    for topic in topics:
        message_type, qos = topic_type_qos(topic)
        binding_readers[topic] = binding_probe.create_subscription(message_type, topic, lambda _: None, qos)
    binding_publisher = binding_probe.create_publisher(
        String, RECORDING_READINESS_TOPIC,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    matched_publisher_count = MatchedPublisherCount()
    telemetry = None
    try:
        spin_until(lambda: binding_publisher.get_subscription_count() == 1 and
                   all(matched_publisher_count(reader) >= 1 for reader in binding_readers.values()))

        def wrong_binding_is_denied(field, value):
            before = len(commands)
            until = time.monotonic() + 0.12
            while time.monotonic() < until:
                declaration = recording_readiness(
                    contract, "3" * 32,
                    {topic: matched_publisher_count(reader) for topic, reader in binding_readers.items()},
                    time.monotonic_ns(), topics,
                )
                declaration[field] = value
                binding_publisher.publish(String(data=json.dumps(declaration)))
                executor.spin_once(timeout_sec=0.005)
            assert ready and not any(ready), field
            publisher.publish(observation(probe))
            spin_until(lambda: len(commands) > before)
            assert commands[-1].brake and not metrics

        wrong_binding_is_denied("output_directory", str(directory / "another_run"))
        wrong_binding_is_denied("configuration_version", contract["configuration_version"] + 1)
        executor.remove_node(binding_probe)
        binding_probe.destroy_node()
        binding_probe = None
        spin_until(lambda: probe.count_publishers(RECORDING_READINESS_TOPIC) == 0)

        telemetry = TelemetryNode(parameter_overrides=[
            Parameter("native_control", value=True), Parameter("require_recorder", value=True),
            Parameter("config", value=str(config_path)), Parameter("output_dir", value=str(directory)),
            Parameter("use_sim_time", value=True),
        ])
        executor.add_node(telemetry)
        spin_until(lambda: ready and ready[-1] and telemetry.last_recording_readiness is not None and
                   telemetry.last_recording_readiness["ready"])
        issued, first = publish_matching_observation(
            publisher, observation(probe), commands, metrics, spin_until,
        )
        assert not issued.brake and issued.qualified and first["execution_qualified"]
        assert first["require_recorder"] and first["recorder_binding_valid"]
        assert first["net_command_reader_count"] >= 2 and first["emergency_stop_reader_count"] >= 2
        assert first["recorder_publisher_count"] == 1
        assert first["recorder_identity"]["recorder_id"] == telemetry.recorder_id
        assert first["recorder_identity"]["configuration_version"] == contract["configuration_version"]
        assert first["recorder_identity"]["output_directory"] == str(directory)
        assert (first["session_barrier_steady_ns"] <= first["recorder_identity"]["steady_ns"] <=
                first["recorder_received_steady_ns"] <= first["recorder_snapshot_steady_ns"] <=
                first["publish_steady_ns"])
        assert first["receipt_steady_ns"] <= first["recorder_snapshot_steady_ns"]
        assert first["recorder_admission_binding_valid"]
        assert first["recorder_admission_net_command_reader_count"] >= 2
        assert first["recorder_admission_emergency_stop_reader_count"] >= 2
        assert first["recorder_admission_publisher_count"] == 1
        admission = first["recorder_admission_identity"]
        assert (first["session_barrier_steady_ns"] <= admission["steady_ns"] <=
                first["recorder_admission_received_steady_ns"] <=
                first["recorder_admission_snapshot_steady_ns"] <= first["receipt_steady_ns"])
        for field in ("recorder_id", "configuration_version", "output_directory"):
            assert admission[field] == first["recorder_identity"][field]

        def raw_records():
            telemetry.stream.flush()
            return [json.loads(line) for line in (directory / "telemetry.jsonl").read_text().splitlines()]

        spin_until(lambda: any(row.get("kind") == "command" and row.get("topic") == "net_command" and
                              row.get("source_epoch_ns") == issued.source_epoch_ns and
                              row.get("publish_steady_ns") == issued.publish_steady_ns
                              for row in raw_records()))
        assert any(row.get("kind") == "recording_readiness" and row.get("ready") and
                   row.get("recorder_id") == telemetry.recorder_id and
                   row.get("steady_ns") == first["recorder_identity"]["steady_ns"]
                   for row in raw_records())
        assert any(row.get("kind") == "recording_readiness" and row.get("ready") and
                   row.get("recorder_id") == telemetry.recorder_id and row.get("steady_ns") == admission["steady_ns"]
                   for row in raw_records())

        ready.clear()
        commands.clear()
        transition(Transition.TRANSITION_DEACTIVATE)
        spin_until(lambda: ready and not ready[-1] and commands and commands[-1].brake)
        telemetry.recording_timer.cancel()
        old_declaration = dict(telemetry.last_recording_readiness)
        ready.clear()
        transition(Transition.TRANSITION_ACTIVATE)
        spin_until(lambda: ready and not ready[-1])
        # Re-receiving the previous session's transient-local declaration is
        # insufficient, even with current matching and identical sim source.
        telemetry.recording_publisher.publish(String(data=json.dumps(old_declaration)))
        spin_for(0.04)
        assert ready and not any(ready)
        prior_cycles = len(metrics)
        commands.clear()
        publisher.publish(observation(probe))
        spin_until(lambda: commands)
        assert commands[-1].brake and len(metrics) == prior_cycles
        telemetry.recording_timer.reset()
        spin_until(lambda: ready and ready[-1])
        current, after = publish_matching_observation(
            publisher, observation(probe), commands, metrics, spin_until,
            after_cycle=first["cycle_index"], after_session=first["session_generation"],
        )
        assert not current.brake and after["recorder_binding_valid"]
        assert after["session_generation"] > first["session_generation"]
        assert after["recorder_identity"]["steady_ns"] >= after["session_barrier_steady_ns"]
        assert after["recorder_admission_binding_valid"]
        assert (after["session_barrier_steady_ns"] <= after["recorder_admission_identity"]["steady_ns"] <=
                after["recorder_admission_received_steady_ns"] <= after["recorder_admission_snapshot_steady_ns"] <=
                after["receipt_steady_ns"])
        assert after["recorder_admission_snapshot_steady_ns"] > first["recorder_admission_snapshot_steady_ns"]

        # The actual recorder's shutdown declaration and DDS disconnection
        # revoke an already-admitted node and preserve emergency braking.
        ready.clear()
        commands.clear()
        executor.remove_node(telemetry)
        telemetry.destroy_node()
        telemetry = None
        spin_until(lambda: ready and not ready[-1] and commands and commands[-1].brake)
    finally:
        if telemetry is not None:
            executor.remove_node(telemetry)
            telemetry.destroy_node()
        if binding_probe is not None:
            executor.remove_node(binding_probe)
            binding_probe.destroy_node()
        for placeholder in placeholders:
            probe.destroy_publisher(placeholder)


def test_native_expired_source_is_recorded_and_rejected(native_node):
    probe, _, publisher, commands, metrics, spin_until, _, _, _ = native_node
    message = observation(probe)
    message.header.stamp.sec -= 1
    publisher.publish(message)
    spin_until(lambda: commands and metrics)
    assert commands[-1].brake and not commands[-1].qualified
    assert metrics[-1]["expired_motion_rejected"]
    assert metrics[-1]["fault_reason"] == "expired_observation"
    assert "error" in metrics[-1]


def test_native_malformed_frame_has_finite_failure_diagnostics(native_node):
    probe, _, publisher, commands, metrics, spin_until, _, _, directory = native_node
    message = observation(probe)
    message.header.frame_id = "robot_local"
    publisher.publish(message)
    spin_until(lambda: commands and metrics)
    assert commands[-1].brake
    assert metrics[-1]["fault_reason"] == "malformed_observation"
    assert "Atomic native observation" in metrics[-1]["error"]
    assert metrics[-1]["receipt_to_command_s"] >= 0
    assert metrics[-1]["has_result"] is False
    # The node is still active: the failure must be readable before shutdown.
    record = json.loads((directory / "amr_0_native_control.jsonl").read_text().splitlines()[-1])
    assert record["has_result"] is False and record["error"] == metrics[-1]["error"]


def test_native_physical_fault_reports_do_not_create_an_emergency_feedback_loop(native_node):
    probe, executor, publisher, commands, metrics, spin_until, _, _, _ = native_node
    physical = probe.create_publisher(ExecutionReport, "/amr_0/execution_report", 128)
    spin_until(lambda: physical.get_subscription_count() == 1)
    publisher.publish(observation(probe))
    spin_until(lambda: commands and metrics)
    commands.clear()
    report = ExecutionReport()
    report.header.frame_id = "world"
    report.robot_id = 0
    report.phase = 4
    report.brake = report.physical_contact_fault = report.physical_fault = True
    report.body_contacts = report.peer_contacts = 1
    report.physics_fault_code = 7
    report.reason = "physical_illegal_contact"
    physical.publish(report)
    spin_until(lambda: commands)
    assert commands[-1].brake
    commands.clear()
    for _ in range(4):
        physical.publish(report)
        executor.spin_once(timeout_sec=0.001)
    # A brake acknowledgement preserves the existing physical fault; it must
    # not produce a new emergency that would cause another acknowledgement.
    until = time.monotonic() + 0.01
    while time.monotonic() < until:
        executor.spin_once(timeout_sec=0.001)
    assert not commands
    metrics.clear()
    publisher.publish(observation(probe))
    spin_until(lambda: metrics and commands)
    assert metrics[-1]["fault_reason"] == "actual_physical_fault"
    assert metrics[-1]["command_brake"]


def test_native_terminal_report_without_actual_plant_measurements_is_rejected(native_node):
    probe, _, publisher, commands, metrics, spin_until, _, _, _ = native_node
    physical = probe.create_publisher(ExecutionReport, "/amr_0/execution_report", 128)
    events = []
    probe.create_subscription(String, "/fleet/events", lambda msg: events.append(json.loads(msg.data)), 100)
    spin_until(lambda: physical.get_subscription_count() == 1)
    publisher.publish(observation(probe))
    spin_until(lambda: commands and metrics)
    issued = commands[-1]
    report = ExecutionReport()
    report.header.frame_id = "world"
    report.robot_id = 0
    report.sequence = issued.sequence
    report.source_epoch_ns = issued.source_epoch_ns
    report.receipt_ns = issued.receipt_ns
    report.apply_ns = issued.not_before_ns
    report.hold_until_ns = report.hold_end_ns = issued.hold_until_ns
    report.raw_control = issued.raw_control
    report.requested_net = issued.acceleration
    report.source_steady_ns = issued.receipt_steady_ns
    report.publish_steady_ns = issued.publish_steady_ns
    report.phase = 2
    report.valid = report.complete = True
    # A timing-valid terminal acknowledgement cannot substitute for the
    # plugin's actual apply/end measurements, even when its numbers are zero.
    report.measurement_available = False
    commands.clear()
    events.clear()
    physical.publish(report)
    spin_until(lambda: commands and events)
    assert commands[-1].brake and not commands[-1].qualified
    rejected = events[-1]
    assert rejected["history_event"] == "rejected_execution_evidence"
    assert rejected["history_failure_reason"] == "missing_actual_apply_end_measurement"
    assert rejected["source_epoch_ns"] == report.source_epoch_ns
    assert not rejected["history_committed"]
    assert not rejected["measurement_available"]
    commands.clear()
    metrics.clear()
    publisher.publish(observation(probe))
    spin_until(lambda: commands and metrics)
    assert metrics[-1]["fault_reason"] == "actual_execution_mismatch"
    assert metrics[-1]["command_brake"]


@pytest.mark.parametrize("native_node", [{"residual_v_bound": 0.01, "residual_omega_bound": 0.01}], indirect=True)
def test_native_residual_budget_cruise_publishes_a_matched_qualified_cpp_command(native_node):
    probe, _, publisher, commands, metrics, spin_until, _, _, _ = native_node
    message = observation(probe)
    issued, result = publish_matching_observation(publisher, message, commands, metrics, spin_until)
    assert result["backend"] == "amr_control_core_cpp17_double"
    assert result["mode"] == "CRUISE"
    assert result["algebraic_feasible"] and result["tier"] == 1 and result["slack"] == 0.0
    assert result["execution_qualified"] and not result["command_brake"]
    assert not issued.brake and issued.qualified
    assert list(issued.acceleration) == result["net"]
    assert list(issued.raw_control) == result["raw"]
    assert issued.hold_until_ns - issued.not_before_ns == 20_000_000
    assert result["source_states"] == [list(message.states[:5]), list(message.states[5:])]
    assert result["pair_continuation_history_committed"] is False
    for robot in result["robots"]:
        assert robot["effective_mode"] == "CRUISE"
        assert robot["terminal"]["phase"] == "idle"
        assert robot["terminal"]["reference_attempted"] is False
        assert robot["coverage_complete"] and robot["execution_qualified"]
        assert robot["net_box_lower"][0] == 0.01


@pytest.mark.parametrize("native_node, unsupported_model", [
    pytest.param({"_use_sim_time": True, "_terminal_recovery": {"window_s": 0.02}}, False,
                 id="nominal_attempt"),
    pytest.param({"_use_sim_time": True, "_terminal_recovery": {"window_s": 0.02},
                  "residual_v_bound": 0.01, "residual_omega_bound": 0.01}, True,
                 id="residual_rejection"),
], indirect=["native_node"])
def test_native_eligible_reverse_keeps_original_reference_stop_model_gate(native_node, unsupported_model):
    """Two unexecuted source snapshots probe the real native Reverse branch.

    There is no plant or actual apply/hold evidence. The second source is 40 ms
    later, outside the first command's 20 ms hold and next-epoch pending gate;
    B/history remains uncommitted. Both model cases use the same source states
    and epochs, with only the declared residual bounds changed.
    """
    probe, _, publisher, commands, metrics, spin_until, _, _, _ = native_node
    clock = probe.create_publisher(ClockMessage, "/clock", 10)
    ready = []
    probe.create_subscription(Bool, "/amr_0/ready", lambda msg: ready.append(msg.data),
                              QoSProfile(depth=128, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    spin_until(lambda: clock.get_subscription_count() >= 2 and probe.count_publishers("/amr_0/ready") == 1)

    def snapshot(source_ns):
        tick = ClockMessage()
        tick.clock.nanosec = source_ns

        def ready_at_source():
            if clock.get_subscription_count() < 2 or probe.count_publishers("/amr_0/ready") != 1:
                return False
            # A volatile first clock sample may precede native DDS matching.
            # Repeat this exact stamp until actual ready receipt proves the
            # native clock and normal/emergency command readers are matched.
            clock.publish(tick)
            return probe.get_clock().now().nanoseconds == source_ns and ready and ready[-1]

        spin_until(ready_at_source)
        message = observation(probe)
        # The unchanged goal is [3.2, -.345, 0]. Its .15 m offset lies behind
        # this stopped heading, outside the original .08 m goal tolerance;
        # two stationary observations fill the fixture's recovery window.
        message.states = [3.35, -0.345, 0.0, 0.0, 0.0, -3.0, 0.345, math.pi, 0.0, 0.0]
        return message

    first_message = snapshot(200_000_000)
    first_command, first = publish_matching_observation(publisher, first_message, commands, metrics, spin_until)
    assert not first_command.brake and first_command.qualified and first["execution_qualified"]
    assert first["robots"][0]["terminal"]["phase"] == "idle"
    assert first["robots"][0]["terminal"]["reference_attempted"] is False
    assert first["source_states"] == [list(first_message.states[:5]), list(first_message.states[5:])]
    assert first["history_status"] == "initial" and first["history_input_entries"] == []
    assert first["pair_continuation_history_committed"] is False
    assert first["history_pending_epoch"] == first_command.hold_until_ns == 220_000_000

    second_message = snapshot(240_000_000)
    assert list(second_message.states) == list(first_message.states)
    assert second_message.header.stamp.nanosec > first_command.hold_until_ns
    issued, result = publish_matching_observation(publisher, second_message, commands, metrics, spin_until,
                                                 after_cycle=first["cycle_index"])
    assert result["pair_continuation_history_committed"] is False
    if unsupported_model:
        # The paired nominal case below exposes reference_attempted=true.
        # This exact error is thrown only after the same eligible Reverse
        # branch sets that bit; thrown callbacks do not export partial results.
        assert issued.brake and not issued.qualified and result["command_brake"]
        assert result["fault_reason"] == "unsupported_execution_contract"
        assert result["error"] == (
            "Original reference stop release requires its nominal synchronous complete-pair model"
        )
    else:
        terminal = result["robots"][0]["terminal"]
        assert terminal["entered"] and terminal["phase"] == "reverse"
        assert terminal["reference_attempted"] is True
        assert terminal["reference_geometry_qualified"] is False and terminal["reference_accepted"] is False
        assert terminal["reference_reason"] == "outside_original_position_budget"
        assert result["mode"] == "YIELD_REV_CRUISE" and result["execution_qualified"]
        assert not issued.brake and issued.qualified
        assert list(issued.acceleration) == result["net"]
        assert issued.hold_until_ns - issued.not_before_ns == 20_000_000
        assert result["source_states"] == first["source_states"]
        assert result["history_status"] == "initial" and result["history_input_entries"] == []


@pytest.mark.parametrize("native_node", [{"_use_sim_time": True}], indirect=True)
def test_native_reactivation_rejects_old_same_epoch_terminal_and_clears_dynamic_history(native_node):
    probe, _, publisher, commands, metrics, spin_until, transition, reset, _ = native_node
    clock = probe.create_publisher(ClockMessage, "/clock", 10)
    physical = probe.create_publisher(ExecutionReport, "/amr_0/execution_report", 128)
    peer = probe.create_publisher(ExecutionReport, "/amr_1/execution_report", 128)
    events = []
    ready = []
    probe.create_subscription(String, "/fleet/events", lambda msg: events.append(json.loads(msg.data)), 128)
    probe.create_subscription(Bool, "/amr_0/ready", lambda msg: ready.append(msg.data),
                              QoSProfile(depth=128, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    tick = ClockMessage()
    tick.clock.nanosec = 200_000_000
    spin_until(lambda: clock.get_subscription_count() >= 2 and physical.get_subscription_count() == 1
               and peer.get_subscription_count() == 1)
    clock.publish(tick)
    spin_until(lambda: probe.get_clock().now().nanoseconds == 200_000_000 and ready and ready[-1])
    message = observation(probe)
    old_source_wall = time.monotonic_ns()
    old_command, before = publish_matching_observation(publisher, message, commands, metrics, spin_until)
    assert not old_command.brake and before["execution_qualified"]
    ready.clear()
    transition(Transition.TRANSITION_DEACTIVATE)
    spin_until(lambda: ready and not ready[-1])
    ready.clear()
    transition(Transition.TRANSITION_ACTIVATE)
    clock.publish(tick)
    spin_until(lambda: ready and ready[-1])
    commands.clear(); metrics.clear(); events.clear()
    new_source_wall = time.monotonic_ns()
    # Reuse exactly the same sim source and sequence in the new activation.
    current, after = publish_matching_observation(publisher, message, commands, metrics, spin_until,
        after_cycle=before["cycle_index"], after_session=before["session_generation"])
    assert not current.brake and after["execution_qualified"]
    assert current.sequence == old_command.sequence and current.source_epoch_ns == old_command.source_epoch_ns
    assert after["session_generation"] > before["session_generation"]
    assert before["session_barrier_steady_ns"] <= old_source_wall < after["session_barrier_steady_ns"] <= new_source_wall
    assert after["history_status"] == "initial" and after["history_input_entries"] == []
    assert not after["mission_complete"] and after["robots"][0]["task"]["route_index"] == 0

    report = ExecutionReport()
    report.header.frame_id = "world"
    report.sequence = old_command.sequence
    report.source_epoch_ns = old_command.source_epoch_ns
    report.receipt_ns = old_command.receipt_ns
    report.apply_ns = old_command.not_before_ns
    report.hold_until_ns = report.hold_end_ns = old_command.hold_until_ns
    report.source_steady_ns = old_source_wall
    report.publish_steady_ns = old_command.publish_steady_ns
    report.hold_end_steady_ns = time.monotonic_ns()
    report.raw_control = old_command.raw_control
    report.requested_net = old_command.acceleration
    report.phase = 2
    report.valid = report.complete = report.measurement_available = True
    commands.clear(); events.clear()
    physical.publish(report)
    report.robot_id = 1
    peer.publish(report)
    spin_until(lambda: len(events) == 2)
    assert all(event["history_failure_reason"] == "execution_evidence_outside_active_session" and
               not event["history_committed"] and not event["pair_history_committed"] for event in events)
    assert not commands
    # A current-session invalid terminal retains ordinary fault braking.
    report.robot_id = 0
    report.source_steady_ns = new_source_wall
    report.publish_steady_ns = current.publish_steady_ns
    report.raw_control = current.raw_control
    report.requested_net = current.acceleration
    report.measurement_available = False
    events.clear()
    physical.publish(report)
    spin_until(lambda: commands and events)
    assert commands[-1].brake
    assert events[-1]["history_failure_reason"] == "missing_actual_apply_end_measurement"
    future = reset.call_async(Trigger.Request())
    spin_until(future.done)
    assert not future.result().success
