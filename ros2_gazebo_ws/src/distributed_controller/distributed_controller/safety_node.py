"""Lifecycle-managed local QP. An expired stream delegates braking to the plant."""

import json
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import rclpy
from amr_interfaces.msg import FleetObservation, NetCommand
from rclpy.duration import Duration
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State

from .ros_support import init_ros, parameter, spin_node, stamp_ns
from .runtime import LocalFilter, load_config


class SafetyNode(LifecycleNode):
    def __init__(self):
        super().__init__("safety_filter")
        self.config_path = parameter(self, "config", "", "Installed experiment JSON path")
        self.robot_id = parameter(self, "robot_id", 0, "Local robot index")
        self.output_dir = parameter(self, "output_dir", "", "Run directory for final cycle counts")
        self.autostart = parameter(self, "autostart", True, "Configure and activate at startup")
        self.enabled, self.last_stamp = False, -1
        self.pending = None
        self.metric_queue = deque()
        self.cycles = 0
        self.replaced_pending = 0
        self.command = self.create_lifecycle_publisher(
            NetCommand, "net_command", QoSProfile(depth=1, lifespan=Duration(seconds=0.1))
        )
        # Motion has latest-value semantics. Brakes need a distinct DDS history
        # so a motion burst cannot discard a brake before the plugin callback.
        self.emergency = self.create_lifecycle_publisher(
            NetCommand, "emergency_stop", QoSProfile(depth=128)
        )
        self.telemetry = self.create_publisher(
            String, "controller_metrics",
            QoSProfile(depth=1000, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.ready = self.create_publisher(
            Bool, "ready", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        self.create_subscription(
            FleetObservation, "/fleet/observation", self.receive, QoSProfile(depth=1)
        )
        self.create_timer(0.001, self.process_pending)
        self.create_timer(0.002, self.flush_metrics)
        self.create_timer(0.01, self.announce_ready)
        self.ready_announced = False

    def on_configure(self, state):
        try:
            self.config = load_config(self.config_path)
            self.local = LocalFilter(self.config, self.robot_id)
            self.lead_in_local = None
            if self.config["runtime"].get("nominal_lead_in", False):
                if self.config["observation"].get("start_after_s", 0.0) <= 0:
                    raise ValueError("A nominal lead-in needs a positive noise start time")
                lead_in = deepcopy(self.config)
                lead_in["common"]["robustness"].update(
                    gain_error=[0.0, 0.0], drift_error=0.0, temporal_lipschitz=0.0
                )
                self.lead_in_local = LocalFilter(lead_in, self.robot_id)
            self.noise_started = False
            self.count = len(self.config["scenario"]["initial_states"])
            self.max_age = self.config["runtime"]["max_observation_age_s"]
            self.safety_hold = False
            self.probe_done = False
            # Compile before activation; do not hide the first active sample in statistics.
            initial = [State(*s) for s in self.config["scenario"]["initial_states"]]
            self.local.solve(
                initial, [MotionMode.CRUISE] * self.count, np.zeros((self.count, 2)), 0.5
            )
            moving = [State(s.x, s.y, s.theta + 0.001, 0.15, 0.02) for s in initial]
            self.local.solve(
                moving, [MotionMode.CRUISE] * self.count, np.full((self.count, 2), 0.1), 0.5
            )
            if self.lead_in_local is not None:
                self.lead_in_local.solve(
                    initial, [MotionMode.CRUISE] * self.count, np.zeros((self.count, 2)), 0.5
                )
        except Exception as exc:
            self.local = None
            self.get_logger().error(f"Configuration failed: {exc}")
            return TransitionCallbackReturn.FAILURE
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state):
        result = super().on_activate(state)
        self.enabled, self.last_stamp = True, -1
        self.ready_announced = False
        return result

    def announce_ready(self):
        # Do not let the scenario send the first snapshot before the physical
        # command subscription has matched. A reliable writer can otherwise
        # report a first-cycle brake that no physical reader received.
        if (self.enabled and not self.ready_announced
                and self.command.get_subscription_count() > 0
                and self.emergency.get_subscription_count() > 0
                and self.get_clock().now().nanoseconds > 0):
            self.ready.publish(Bool(data=True))
            self.ready_announced = True

    def brake(self):
        msg = NetCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"amr_{self.robot_id}/base_link"
        msg.brake = True
        self.emergency.publish(msg)
        return stamp_ns(msg.header.stamp)

    def on_deactivate(self, state):
        self.brake()
        self.enabled = False
        self.pending = None
        self.flush_metrics()
        self.ready.publish(Bool(data=False))
        return super().on_deactivate(state)

    def on_cleanup(self, state):
        self.local = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state):
        if self.enabled:
            self.brake()
        self.enabled = False
        return super().on_shutdown(state)

    def destroy_node(self):
        if self.enabled and rclpy.ok():
            self.brake()
        if rclpy.ok(context=self.context):
            self.flush_metrics()
        if self.output_dir:
            path = Path(self.output_dir) / f"amr_{self.robot_id}_controller_status.json"
            path.write_text(json.dumps({
                "cycles": self.cycles,
                "replaced_pending_observations": self.replaced_pending,
                "unpublished_metrics": len(self.metric_queue),
                "deactivated_before_shutdown": not self.enabled,
            }, indent=2) + "\n")
        return super().destroy_node()

    def flush_metrics(self):
        # JSON encoding and DDS diagnostics run outside the control callback.
        while self.metric_queue:
            self.telemetry.publish(String(data=json.dumps(self.metric_queue.popleft(), allow_nan=False)))

    def receive(self, message):
        if not self.enabled:
            return
        if self.pending is not None:
            self.replaced_pending += 1
        self.pending = (message, time.perf_counter())
        self.process_pending()

    def process_pending(self):
        if not self.enabled or self.pending is None:
            return
        message, received = self.pending
        # /clock and observation travel on separate DDS topics. Wait for this
        # node's clock to catch up instead of treating a 1 ms reordering as stale.
        if (
            self.get_clock().now().nanoseconds < stamp_ns(message.header.stamp)
            and time.perf_counter() - received < self.max_age
        ):
            return
        self.pending = None
        begin = time.perf_counter()
        self.cycles += 1
        stamp = stamp_ns(message.header.stamp)
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        try:
            stale = stamp <= self.last_stamp or not 0 <= age <= self.max_age
            if stale:
                # Reject motion immediately. Still evaluate the finite snapshot
                # QP for algebraic diagnostics; its output is never executed.
                self.brake()
            if message.header.frame_id != "world":
                raise ValueError("Expected a world-frame fleet observation")
            states = [State(*row) for row in np.asarray(message.states).reshape(self.count, 5)]
            modes = [MotionMode(m) for m in message.modes]
            references = np.asarray(message.references).reshape(self.count, 2)
            decoded = time.perf_counter()
            self.noise_started |= message.noise_active
            local = self.local if self.noise_started or self.lead_in_local is None else self.lead_in_local
            net, metrics = local.solve(states, modes, references, message.priority)
            metrics["noise_active"] = message.noise_active
            metrics["filter_phase"] = (
                "clean_lead_in" if local is self.lead_in_local else
                "bounded_error" if self.config["common"]["robustness"]["drift_error"] > 0 else
                "nominal"
            )
            # Explicit one-shot deadline fault injection for physical watchdog tests.
            probe = self.config["runtime"].get("deadline_probe", {})
            if probe and not self.probe_done and states[self.robot_id].v >= probe["speed_trigger"]:
                until = time.perf_counter() + probe["work_s"]
                while time.perf_counter() < until:
                    pass
                self.probe_done = True
                metrics["injected_deadline_probe"] = True
            # Include computation in the age gate before handing a command to the plant.
            expired = (
                stale
                or (self.get_clock().now().nanoseconds - stamp) * 1e-9 > self.max_age
                or time.perf_counter() - received > self.max_age
            )
            command = NetCommand()
            command.header.stamp = message.header.stamp
            command.header.frame_id = f"amr_{self.robot_id}/base_link"
            command.acceleration = net.tolist()
            deadline = time.perf_counter() - received > 0.02
            if self.config["runtime"].get("hold_on_tier2", False) and metrics["tier"] == 2:
                self.safety_hold = True
            stopping = modes[self.robot_id] in (
                MotionMode.YIELD_BRAKE,
                MotionMode.YIELD_REV_STOP,
                MotionMode.YIELD_HOLD,
            )
            command.brake = (
                message.mission_complete or deadline or self.safety_hold or stopping or expired
            )
            if command.brake:
                command.header.stamp = self.get_clock().now().to_msg()
            publish_begin = time.perf_counter()
            (self.emergency if command.brake else self.command).publish(command)
            issued_stamp = stamp_ns(command.header.stamp)
            # Publishing can itself be descheduled across the deadline. Follow
            # immediately with a fresh brake, retaining the successful QP row.
            finished = time.perf_counter()
            if finished - received > 0.02 and not command.brake:
                issued_stamp = self.brake()
                command.brake = True
                finished = time.perf_counter()
            self.last_stamp = max(stamp, self.last_stamp)
            metrics.update(
                stamp_ns=stamp,
                observation_age_s=age,
                decode_s=decoded - begin,
                publish_s=finished - publish_begin,
                callback_s=finished - begin,
                receipt_to_command_s=finished - received,
                deadline_missed=finished - received > 0.02,
                mission_complete=message.mission_complete,
                command_brake=command.brake,
                command_stamp_ns=issued_stamp,
                safety_hold=self.safety_hold,
                expired_motion_rejected=expired,
                stale_observation=stale,
            )
        except Exception as exc:
            issued_stamp = self.brake()
            finished = time.perf_counter()
            metrics = dict(
                robot_id=self.robot_id,
                stamp_ns=stamp,
                error=str(exc),
                callback_s=finished - begin,
                receipt_to_command_s=finished - received,
                deadline_missed=finished - received > 0.02,
                observation_age_s=age,
                command_brake=True,
                command_stamp_ns=issued_stamp,
            )
            self.get_logger().error(str(exc), throttle_duration_sec=2.0)
        # Include bookkeeping and a late-publish brake in the full control
        # callback timing. The separate diagnostic timer drains the outbox.
        finished = time.perf_counter()
        if finished - received > 0.02 and not metrics["command_brake"]:
            metrics["command_stamp_ns"] = self.brake()
            metrics["command_brake"] = True
            finished = time.perf_counter()
        metrics.update(
            cycle_index=self.cycles,
            callback_s=finished - begin,
            receipt_to_command_s=finished - received,
            deadline_missed=finished - received > 0.02,
        )
        self.metric_queue.append(metrics)


def main():
    init_ros()
    node = SafetyNode()
    if node.autostart:
        if node.trigger_configure() != TransitionCallbackReturn.SUCCESS:
            node.destroy_node()
            rclpy.shutdown()
            raise RuntimeError("Safety filter configuration failed")
        node.trigger_activate()
    spin_node(node)
