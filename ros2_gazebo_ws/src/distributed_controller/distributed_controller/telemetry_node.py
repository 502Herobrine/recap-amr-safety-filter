"""Dedicated raw recorder: preserves slow samples, truth, commands and failures."""

import json
import math
import os
import platform
import time
import uuid
from pathlib import Path

from amr_interfaces.msg import ExecutionReport, FleetObservation, NetCommand
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

import distributed_controller
import python_sim
from python_sim.acceleration import environment

from .ros_support import init_ros, odom_state, parameter, spin_node, stamp_ns
from .runtime import load_config
from .main_metadata_records import command_metadata_record, plant_metadata_record, report_metadata_record
from .recorder_contract import (
    MatchedPublisherCount,
    RECORDING_READINESS_TOPIC,
    recorder_contract,
    recorder_required_topics,
    recording_readiness,
)


class TelemetryNode(Node):
    def __init__(self, **node_options):
        super().__init__("telemetry", **node_options)
        self.native_control = parameter(self, "native_control", False, "Record the native C++ execution chain")
        self.main_actuator_metadata = parameter(
            self, "main_actuator_metadata", False, "Record optional MAIN actuator PRE diagnostics"
        )
        if self.main_actuator_metadata and not self.native_control:
            raise ValueError("MAIN actuator metadata requires the shared native physical task entry")
        config_path = parameter(self, "config", "", "Experiment JSON")
        config_source = parameter(self, "config_source", "", "Original launch configuration before method resolution")
        config_source = config_source or config_path
        require_recorder = parameter(self, "require_recorder", self.native_control,
                                     "Require a matched recorder for this configuration before motion")
        if self.native_control:
            from .physical_task_policy import load_physical_config

            config = load_physical_config(config_path)
        else:
            config = load_config(config_path)
        self.fleet_owner = parameter(
            self, "fleet_owner", bool(config["runtime"].get("fleet_owner", False)), "Record one common native fleet owner"
        )
        self.diagnostic_execution = parameter(
            self, "diagnostic_execution", bool(config["runtime"].get("diagnostic_execution", False)),
            "Explicit task/timing diagnostic with original failures retained",
        )
        if self.fleet_owner and not self.native_control:
            raise ValueError("Fleet recording requires the native C++ entry")
        if self.diagnostic_execution and not (
            self.native_control and self.fleet_owner and self.main_actuator_metadata
            and config["runtime"].get("execution_protocol") == "synchronous"
        ):
            raise ValueError("Diagnostic recording requires the same-source native fleet and MAIN metadata")
        for key, value in config["observation"].items():
            if key == "seed":
                continue
            config["observation"][key] = parameter(self, key, value, "Resolved observation setting")
        config["observation"]["seed"] = parameter(
            self, "seed", config["observation"].get("seed", 0), "Noise seed"
        )
        config["plant"]["execution_delay"] = parameter(
            self, "execution_delay_s", 0.0, "Resolved execution delay"
        )
        output = Path(parameter(self, "output_dir", "results/stage3/latest", "Raw run directory")).resolve()
        output.mkdir(parents=True, exist_ok=True)
        startup_declaration = {}
        self.recording_contract = None
        self.recording_subscriptions = {}
        self.last_recording_readiness = None
        self.recorder_id = uuid.uuid4().hex
        if self.native_control:
            self.recording_contract = recorder_contract(
                config["common"].get("configuration_version", 0), output,
                config["runtime"]["max_observation_age_s"],
                required=require_recorder,
            )
            startup_declaration["recorder_contract"] = self.recording_contract
            self.matched_publisher_count = MatchedPublisherCount()
            native_stem = "safety_filter_fleet_native" if self.fleet_owner else "safety_filter_native"
            if config["runtime"].get("execution_protocol") == "synchronous":
                from .native_execution_audit import startup_contract_manifest

                startup_declaration["startup_contract"] = startup_contract_manifest(schema_version=2)
        # Refuse to silently overwrite prior evidence.
        self.stream = (output / "telemetry.jsonl").open("x", buffering=1024 * 1024)
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 2 if self.native_control else 1,
                    "config": config,
                    "configuration_version": config["common"].get("configuration_version", 0),
                    "robot_descriptions": [path.name for path in sorted(output.glob("amr_*.urdf"))],
                    "world_file": "generated.world" if (output / "generated.world").exists() else None,
                    "configuration_source": json.loads(Path(config_path).read_text(encoding="utf-8")),
                    **({
                        "launch_configuration_source": json.loads(Path(config_source).read_text(encoding="utf-8")),
                    } if self.native_control else {}),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "hostname": platform.node(),
                    "python": platform.python_version(),
                    "backend": environment(),
                    "backend_scope": "python_reference_scenario_and_telemetry_tools",
                    "control_backend": "amr_control_core_cpp17_double" if self.native_control else "python_reference",
                    "fleet_owner": self.fleet_owner,
                    "native_executable": native_stem if self.native_control else "safety_filter",
                    "diagnostic_execution": self.diagnostic_execution,
                    "diagnostic_result_eligible_for_safety_acceptance": not self.diagnostic_execution,
                    "diagnostic_execution_scope": (
                        "original shared source and 20ms hold; Gazebo waits at that source for actual synchronous Full/Poly/DMPC work; "
                        "late same-epoch apply retains original deadline/qualification/actual-commit failures"
                        if self.diagnostic_execution else "disabled; original strict command admission"
                    ),
                    "diagnostic_history_scope": (
                        "named model-assumed original axes only after genuine terminal actual-commit failure; "
                        "rejected assumption may retire storage without granting actual execution or history"
                        if self.diagnostic_execution else "original actual-execution history"
                    ),
                    "controller_implementation": "amr_control_core_cpp17_double" if self.native_control else "python_reference",
                    "task_guidance_implementation": "amr_control_core_cpp17_double" if self.native_control else "python_reference",
                    "observation_reference_fields": (
                        "Compatibility placeholders; the C++ core computes effective task modes, references and priorities"
                        if self.native_control else "Python task-policy references and modes"
                    ),
                    "python_sim_import_path": str(Path(python_sim.__file__).resolve()),
                    "distributed_controller_import_path": str(Path(distributed_controller.__file__).resolve()),
                    "shared_auxiliaries": [
                        "fixed_task_and_right_hand_initial_lanes",
                        "original_straight_routes_without_circulation",
                        "shared_nominal_goal_reference",
                        "shared_signed_goal_stop_request",
                        "shared_same_source_diagnostic_physics_wait_original_20ms_gate_reported"
                        if self.diagnostic_execution else
                        "shared_synchronous_physics_barrier_20ms"
                        if config["runtime"].get("execution_protocol") == "synchronous"
                        else "independent_asynchronous_apply_and_hold",
                        *(["explicit_shared_same_epoch_diagnostic_wait_and_model_assumed_continuation"]
                          if self.diagnostic_execution else []),
                    ] if self.native_control and config["scenario"]["name"] == "exp1" else [],
                    "shared_guidance_difference_from_python_benchmark": (
                        "The C++ task policy computes the same straight-route nominal references "
                        "and signed goal-stop requests for Full, Poly-CBF and Shape-Aware DMPC, without circulation."
                        if self.native_control and config["scenario"]["name"] == "exp1" else None
                    ),
                    "dmpc_extra_clearance_m": {
                        "pair_margin": config.get("resolved_method_options", {}).get("dmpc", {}).get("pair_margin"),
                        "static_margin": config.get("resolved_method_options", {}).get("dmpc", {}).get("static_margin"),
                    },
                    "execution_protocol": config["runtime"].get("execution_protocol", "asynchronous"),
                    "clock_mode": config["runtime"].get("clock_mode", "source_deadline"),
                    "main_actuator_metadata": self.main_actuator_metadata,
                    "main_actuator_metadata_authority": {
                        "model_support_granted": False, "command_qualification_granted": False,
                        "history_granted": False, "independent_gain_supported": False,
                        "pointwise_supported": False, "finite_supported": False,
                    },
                    "main_actuator_metadata_source": (
                        "same-epoch optional plants attached before the original source+observation-delay publication"
                        if self.main_actuator_metadata else "disabled"
                    ),
                    **startup_declaration,
                    "velocity_observation_quantization": (
                        "none; native control receives the measured signed body speed and yaw rate"
                        if self.native_control else
                        "legacy rest quantization at runtime.stop_tolerance"
                    ),
                    "exact_F1_plant_authority": False if self.native_control else None,
                    "ros_distro": os.environ.get("ROS_DISTRO"),
                    "start_unix_s": time.time(),
                    "timing_scope": (
                        "original plugin common source_steady_ns through whole-fleet publication; source-to-receipt and actual "
                        "apply/hold/wait are recorded separately; missing source provenance stays unknown; shared compute is counted once"
                        if self.diagnostic_execution else
                        "native observation decode, C++ task guidance and complete qualification through command publish; "
                        "upstream source decode/noise processing is added once, while the C++ guidance span is already within the native receipt-to-publish interval"
                        if self.native_control else "desktop ROS Python reference callbacks"
                    ),
                },
                indent=2,
            )
            + "\n"
        )
        self.tf = TransformBroadcaster(self)
        for i in range(len(config["scenario"]["initial_states"])):
            for topic in ("controller_metrics", "execution_metrics"):
                self.recorded_subscription(
                    String,
                    f"/amr_{i}/{topic}",
                    lambda msg, i=i, topic=topic: self.write(topic, i, json.loads(msg.data)),
                    QoSProfile(depth=1000, durability=(
                        DurabilityPolicy.TRANSIENT_LOCAL if topic == "controller_metrics"
                        else DurabilityPolicy.VOLATILE
                    )),
                )
            self.recorded_subscription(
                Odometry,
                f"/amr_{i}/ground_truth",
                lambda msg, i=i: self.truth(i, msg),
                qos_profile_sensor_data,
            )
            for command_topic in ("net_command", "emergency_stop"):
                self.recorded_subscription(
                    NetCommand, f"/amr_{i}/{command_topic}",
                    lambda msg, i=i, topic=command_topic: self.command(i, topic, msg),
                    QoSProfile(depth=128),
                )
            if self.native_control:
                self.recorded_subscription(
                    ExecutionReport, f"/amr_{i}/execution_report",
                    lambda msg, i=i: self.execution_report(i, msg), QoSProfile(depth=128),
                )
        self.recorded_subscription(
            FleetObservation, "/fleet/observation", self.observation, QoSProfile(depth=100)
        )
        self.recorded_subscription(
            String,
            "/fleet/events",
            lambda msg: self.write("event", -1, json.loads(msg.data)),
            QoSProfile(depth=100),
        )
        self.create_timer(1.0, self.stream.flush)
        if self.native_control:
            required_topics = recorder_required_topics(len(config["scenario"]["initial_states"]))
            if set(self.recording_subscriptions) != set(required_topics):
                raise RuntimeError("Recorder subscription inventory differs from the declared native contract")
            self.recording_required_topics = required_topics
            self.recording_publisher = self.create_publisher(
                String, RECORDING_READINESS_TOPIC,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            # The synchronous physics barrier can stop /clock while waiting
            # for admission or the next command. This metadata heartbeat uses
            # steady time and never runs in the native control callback.
            self.recording_clock = Clock(clock_type=ClockType.STEADY_TIME)
            self.recording_timer = self.create_timer(
                0.01, self.publish_recording_readiness, clock=self.recording_clock,
            )
        self.get_logger().info(f"Raw telemetry: {output.resolve()}")

    def recorded_subscription(self, message_type, topic, callback, qos):
        subscription = self.create_subscription(message_type, topic, callback, qos)
        if self.native_control:
            if topic in self.recording_subscriptions:
                raise RuntimeError(f"Duplicate recorder subscription: {topic}")
            self.recording_subscriptions[topic] = subscription
        return subscription

    def publish_recording_readiness(self):
        publisher_matches = {
            topic: self.matched_publisher_count(subscription)
            for topic, subscription in self.recording_subscriptions.items()
        }
        declaration = recording_readiness(
            self.recording_contract, self.recorder_id, publisher_matches,
            time.monotonic_ns(), self.recording_required_topics,
        )
        self.last_recording_readiness = declaration
        # Preserve the original declaration before another process can use it
        # to admit the first command. Commands remain actual DDS callbacks.
        self.write("recording_readiness", -1, declaration)
        self.stream.flush()
        self.recording_publisher.publish(String(data=json.dumps(declaration, allow_nan=False)))

    def write(self, kind, robot, value):
        nonfinite = {}

        def finite_record(item, path):
            if isinstance(item, float) and not math.isfinite(item):
                nonfinite[path] = repr(item)
                return None
            if isinstance(item, dict):
                return {key: finite_record(part, f"{path}.{key}") for key, part in item.items()}
            if isinstance(item, (list, tuple)):
                return [finite_record(part, f"{path}[{i}]") for i, part in enumerate(item)]
            return item

        record = finite_record({"kind": kind, "robot_id": robot, **value}, "record")
        if nonfinite:
            record["nonfinite_fields"] = nonfinite
        self.stream.write(
            json.dumps(record, allow_nan=False) + "\n"
        )

    def observation(self, msg):
        self.write(
            "observation",
            -1,
            {
                "stamp_ns": stamp_ns(msg.header.stamp),
                "frame_id": msg.header.frame_id,
                "states": list(msg.states),
                "references": list(msg.references),
                "modes": list(msg.modes),
                "mission_complete": msg.mission_complete,
                "noise_active": msg.noise_active,
                "guidance_s": msg.guidance_s,
                "received_sim_ns": self.get_clock().now().nanoseconds,
                "observation_scope": getattr(msg, "observation_scope", 0),
                "main_actuator_metadata": self.main_actuator_metadata,
                "source_actuator_metadata_present": bool(getattr(msg, "plants", ())),
                "plants": [plant_metadata_record(plant) for plant in getattr(msg, "plants", ())],
            },
        )

    def command(self, i, topic, msg):
        self.write("command", i, {
            "topic": topic,
            "stamp_ns": stamp_ns(msg.header.stamp),
            "frame_id": msg.header.frame_id,
            "source_epoch_ns": msg.source_epoch_ns,
            "sequence": msg.sequence,
            "receipt_ns": msg.receipt_ns,
            "receipt_steady_ns": msg.receipt_steady_ns,
            "publish_ns": msg.publish_ns,
            "publish_steady_ns": msg.publish_steady_ns,
            "not_before_ns": msg.not_before_ns,
            "not_after_ns": msg.not_after_ns,
            "hold_until_ns": msg.hold_until_ns,
            "raw_control": list(msg.raw_control),
            "net": list(msg.acceleration),
            "brake": msg.brake,
            "qualified": msg.qualified,
            "history_epoch": msg.history_epoch,
            **command_metadata_record(msg),
        })

    def execution_report(self, i, msg):
        self.write("execution_report", i, {
            "stamp_ns": stamp_ns(msg.header.stamp),
            "frame_id": msg.header.frame_id,
            "source_epoch_ns": msg.source_epoch_ns,
            "sequence": msg.sequence,
            "receipt_ns": msg.receipt_ns,
            "publish_ns": msg.publish_ns,
            "planned_apply_ns": msg.planned_apply_ns,
            "apply_ns": msg.apply_ns,
            "hold_until_ns": msg.hold_until_ns,
            "hold_end_ns": msg.hold_end_ns,
            "source_steady_ns": msg.source_steady_ns,
            "command_receipt_steady_ns": msg.command_receipt_steady_ns,
            "publish_steady_ns": msg.publish_steady_ns,
            "apply_steady_ns": msg.apply_steady_ns,
            "hold_end_steady_ns": msg.hold_end_steady_ns,
            "raw_control": list(msg.raw_control),
            "requested_net": list(msg.requested_net),
            "measured_net_mean": list(msg.measured_net_mean),
            "maximum_net_error": list(msg.maximum_net_error),
            "apply_state": list(msg.apply_state),
            "end_state": list(msg.end_state),
            "measurement_available": msg.measurement_available,
            "ground_contacts": msg.ground_contacts,
            "body_contacts": msg.body_contacts,
            "peer_contacts": msg.peer_contacts,
            "wall_contacts": msg.wall_contacts,
            "roll": msg.roll,
            "pitch": msg.pitch,
            "wheel_saturated": list(msg.wheel_saturated),
            "maximum_abs_slip": list(msg.maximum_abs_slip),
            "measurement_gap": msg.measurement_gap,
            "physical_contact_fault": msg.physical_contact_fault,
            "motor_fault": msg.motor_fault,
            "tilt_fault": msg.tilt_fault,
            "physical_fault": msg.physical_fault,
            "physics_fault_code": msg.physics_fault_code,
            "phase": msg.phase,
            "valid": msg.valid,
            "complete": msg.complete,
            "brake": msg.brake,
            "watchdog": msg.watchdog,
            "history_epoch": msg.history_epoch,
            "reason": msg.reason,
            **report_metadata_record(msg),
        })

    def truth(self, i, msg):
        self.write(
            "truth",
            i,
            {
                "stamp_ns": stamp_ns(msg.header.stamp),
                "frame_id": msg.header.frame_id,
                "child_frame_id": msg.child_frame_id,
                "state": odom_state(msg).as_array().tolist(),
                "lateral_v": msg.twist.twist.linear.y,
            },
        )
        if stamp_ns(msg.header.stamp) % 20_000_000 == 0:
            transform = TransformStamped()
            transform.header, transform.child_frame_id = msg.header, msg.child_frame_id
            p = msg.pose.pose.position
            transform.transform.translation.x = p.x
            transform.transform.translation.y = p.y
            transform.transform.translation.z = p.z
            transform.transform.rotation = msg.pose.pose.orientation
            self.tf.sendTransform(transform)

    def destroy_node(self):
        if not self.stream.closed:
            if self.native_control and self.last_recording_readiness is not None:
                declaration = {
                    **self.last_recording_readiness,
                    "ready": False,
                    "steady_ns": time.monotonic_ns(),
                    "reason": "recorder_shutdown",
                }
                self.write("recording_readiness", -1, declaration)
                self.stream.flush()
                if self.context.ok():
                    self.recording_publisher.publish(String(data=json.dumps(declaration, allow_nan=False)))
            self.stream.close()
        return super().destroy_node()


def main():
    init_ros()
    spin_node(TelemetryNode())
