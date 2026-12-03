"""Join source epochs, inject bounded noise/delay, publish one atomic snapshot."""

import json
import time
from collections import deque

import rclpy
from amr_interfaces.msg import FleetObservation
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import Bool, String
from std_srvs.srv import Empty

from python_sim.dynamics.diff_drive_2nd_order import State

from .ros_support import init_ros, odom_state, parameter, spin_node, stamp_ns
from .runtime import BoundedNoise, StampJoin, load_config, make_policy, quantize_rest
from .main_metadata_join import MainMetadataJoin


DIAGNOSTIC_METADATA_WAIT_NS = 20_000_000


class ScenarioNode(Node):
    def __init__(self):
        super().__init__("scenario")
        path = parameter(self, "config", "", "Experiment configuration")
        self.native_control = parameter(self, "native_control", False, "Use the shared C++ physical task source")
        self.main_actuator_metadata = parameter(
            self, "main_actuator_metadata", False, "Attach optional same-epoch MAIN actuator PRE diagnostics"
        )
        self.diagnostic_execution = parameter(
            self, "diagnostic_execution", False, "Explicit bounded same-epoch diagnostic metadata publication"
        )
        if self.main_actuator_metadata and not self.native_control:
            raise ValueError("MAIN actuator metadata requires the shared native physical task entry")
        if self.native_control:
            from .physical_task_policy import load_physical_config

            self.config = load_physical_config(path)
        else:
            self.config = load_config(path)
        if self.diagnostic_execution and (
            not self.native_control or not self.main_actuator_metadata
            or self.config["runtime"].get("diagnostic_execution") is not True
            or self.config["runtime"].get("execution_protocol") != "synchronous"
            or self.config["common"]["stopping"]["dt"] != 0.02
        ):
            raise ValueError("Explicit diagnostic metadata publication requires the native MAIN synchronous20ms entry")
        self.count = len(self.config["scenario"]["initial_states"])
        noise = self.config["observation"]
        self.noise = BoundedNoise(
            parameter(self, "seed", 0, "Noise seed"),
            parameter(self, "position_error_m", noise["position_error_m"], "Position norm bound"),
            parameter(self, "yaw_error_rad", noise["yaw_error_rad"], "Yaw error bound"),
            parameter(self, "bias_y_m", noise["bias_y_m"], "Lateral observation bias"),
            mode=noise.get("noise_mode", BoundedNoise.LEGACY),
        )
        if "stage_c" in self.config:
            from .stage_c_protocol import ProtocolNoise
            self.noise = ProtocolNoise(self.config)
        self.delay = parameter(self, "delay_s", noise["delay_s"], "Observation transport delay")
        self.pose_delay_ns = round(noise.get("pose_delay_s", 0.0) * 1e9)
        if self.pose_delay_ns and (not self.diagnostic_execution or self.delay != 0
                or self.pose_delay_ns not in (20_000_000, 40_000_000)):
            raise ValueError("Pose sensor delay requires the synchronous MAIN entry and one or two control periods")
        self.pose_samples = deque()
        self.noise_start = parameter(
            self,
            "start_after_s",
            noise.get("start_after_s", 0.0),
            "Simulation seconds of clean lead-in before bounded noise starts",
        )
        if not 0 <= self.delay <= 1.0:
            raise ValueError("delay_s must lie in [0, 1]")
        if not 0 <= self.noise_start < self.config["scenario"]["max_time"]:
            raise ValueError("Noise start must lie inside the experiment duration")
        if self.noise.mode == BoundedNoise.INDEXED:
            # Read these declarations from the same JSON as the recorder.
            # Readiness, callback ordering and lost samples cannot move onset.
            self.noise_clock_origin_ns = BoundedNoise._index(
                noise.get("source_clock_origin_ns", 0), "source_clock_origin_ns"
            )
            self.noise_onset_ns = self.noise_clock_origin_ns + round(self.noise_start * 1e9)
        self.policy = None
        self.native_completed = [False] * self.count
        if not self.native_control:
            # Compile only the historical reference policy/path kernels.
            warmup = make_policy(self.config)
            initial = [State(*row) for row in self.config["scenario"]["initial_states"]]
            warmup.step(initial, 0.0)
            warmup.step(initial, 0.02)
            self.policy = make_policy(self.config)
        self.join = StampJoin(count=self.count)
        self.metadata_join = MainMetadataJoin(
            self.count, enabled=self.main_actuator_metadata,
            synchronous=self.config["runtime"].get("execution_protocol") == "synchronous",
        )
        self.metadata_observations, self.metadata_cpu_s = {}, {}
        self.diagnostic_wait_epoch_ns, self.diagnostic_wait_first_due_steady_ns = -1, -1
        self.pending, self.fault, self.last_clock = deque(maxlen=100), None, -1
        self.ready = [False] * self.count
        self.bootstrap_client = (self.create_client(Empty, "/unpause_physics")
            if self.config["runtime"].get("clock_mode") == "lockstep" else None)
        self.bootstrap_request = None
        self.started_at = None
        self.blackout_active = False
        self.publisher = self.create_publisher(
            FleetObservation, "/fleet/observation", QoSProfile(depth=1)
        )
        self.observation_ready_publisher = (self.create_publisher(
            Bool, "/fleet/observation_ready",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            if self.diagnostic_execution else None)
        if self.observation_ready_publisher is not None:
            self.observation_ready_publisher.publish(Bool(data=False))
        self.events = self.create_publisher(String, "/fleet/events", QoSProfile(depth=100))
        for i in range(self.count):
            self.create_subscription(
                Bool,
                f"/amr_{i}/ready",
                lambda msg, i=i: self.receive_ready(i, msg),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            self.create_subscription(
                Odometry,
                f"/amr_{i}/odom",
                lambda msg, i=i: self.receive(i, msg),
                QoSProfile(depth=128) if self.diagnostic_execution else qos_profile_sensor_data,
            )
            if self.native_control:
                self.create_subscription(
                    String, f"/amr_{i}/controller_metrics",
                    lambda msg, i=i: self.receive_native_progress(i, msg),
                    QoSProfile(depth=1000, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                )
            if self.main_actuator_metadata:
                from amr_interfaces.msg import PlantSample

                self.create_subscription(
                    PlantSample, f"/amr_{i}/plant_sample",
                    lambda msg, i=i: self.receive_plant(i, msg), QoSProfile(depth=128),
                )
        if self.diagnostic_execution:
            from rclpy.clock import Clock, ClockType

            self.metadata_publication_clock = Clock(clock_type=ClockType.STEADY_TIME)
            self.flush_timer = self.create_timer(0.002, self.flush, clock=self.metadata_publication_clock)
        else:
            self.flush_timer = self.create_timer(0.002, self.flush)

    def reset_metadata(self):
        for out in self.metadata_observations.values():
            out.plants = []
        self.metadata_join.reset()
        self.metadata_observations.clear()
        self.metadata_cpu_s.clear()

    def receive_ready(self, robot_id, message):
        if self.main_actuator_metadata and self.ready[robot_id] != message.data:
            # This resets only optional plugin provenance; original admission,
            # observation join, pending publication and fault state are intact.
            self.reset_metadata()
        self.ready[robot_id] = message.data
        if self.observation_ready_publisher is not None:
            # The plugin waits for this acknowledgement before emitting the
            # first source, so cross-topic ready delivery cannot discard it.
            self.observation_ready_publisher.publish(Bool(data=all(self.ready)))

    def metadata_event(self, epoch, reason):
        self.events.publish(String(data=json.dumps({
            "stamp_ns": epoch, "main_actuator_metadata": True,
            "main_actuator_metadata_available": False, "main_actuator_metadata_reason": reason,
        })))

    def expire_metadata(self):
        now = self.get_clock().now().nanoseconds
        earliest = now - round(self.config["runtime"]["max_observation_age_s"] * 1e9)
        expired = self.metadata_join.expire_before(earliest)
        for epoch in expired:
            self.metadata_event(epoch, "source_metadata_expired_at_original_age")
        for epoch in tuple(self.metadata_observations):
            if epoch < earliest:
                self.metadata_observations[epoch].plants = []
                del self.metadata_observations[epoch]
        self.metadata_cpu_s = {e: value for e, value in self.metadata_cpu_s.items() if e >= earliest}

    def refuse_metadata(self, epoch, reason):
        # Refusal cannot enter receive()'s original fatal policy catch.
        self.metadata_join.discard(epoch)
        out = self.metadata_observations.get(epoch)
        if out is not None:
            out.plants = []
        self.metadata_event(epoch, reason)

    def drain_metadata(self):
        while True:
            try:
                out = self.metadata_join.pop_ready()
            except ValueError as exc:
                # A fleet-level refusal belongs to the oldest already-built
                # observation, without changing its original pending due time.
                epoch = self.metadata_join.oldest_observation_epoch()
                if epoch is None:
                    return
                self.refuse_metadata(epoch, str(exc))
                continue
            if out is None:
                return

    def account_metadata_cpu(self, epoch, elapsed):
        out = self.metadata_observations.get(epoch)
        if out is None:
            if len(self.metadata_cpu_s) < self.metadata_join.capacity or epoch in self.metadata_cpu_s:
                self.metadata_cpu_s[epoch] = self.metadata_cpu_s.get(epoch, 0.0) + elapsed
        else:
            out.guidance_s += elapsed

    def receive_plant(self, robot_id, message):
        if not self.main_actuator_metadata or self.fault or not all(self.ready):
            return
        begin = time.perf_counter()
        epoch = stamp_ns(message.header.stamp)
        try:
            self.expire_metadata()
            self.metadata_join.remember_plant(robot_id, message)
            self.drain_metadata()
        except ValueError as exc:
            self.refuse_metadata(epoch, str(exc))
        self.account_metadata_cpu(epoch, time.perf_counter() - begin)
        self.flush()

    def attach_metadata(self, out):
        if not self.main_actuator_metadata:
            return
        begin = time.perf_counter()
        epoch = stamp_ns(out.header.stamp)
        out.observation_scope, out.plants = 0, []
        try:
            self.expire_metadata()
            if len(self.metadata_observations) >= self.metadata_join.capacity:
                raise ValueError("metadata observation capacity exhausted")
            self.metadata_observations[epoch] = out
            out.guidance_s += self.metadata_cpu_s.pop(epoch, 0.0)
            self.metadata_join.remember_observation(out)
            self.drain_metadata()
        except ValueError as exc:
            self.refuse_metadata(epoch, str(exc))
        # Count active join CPU once. Time spent pending until E+delay is not
        # charged as a second policy invocation or a new source receipt time.
        out.guidance_s += time.perf_counter() - begin

    def receive_native_progress(self, robot_id, message):
        progress = json.loads(message.data)
        if progress.get("backend") != "amr_control_core_cpp17_double":
            raise ValueError("The native task source received another controller backend")
        self.native_completed[robot_id] = bool(progress.get("mission_complete", False))

    def diagnostic_metadata_due(self):
        """Retain the original source join after recording the20ms cutoff.

        The monotonic origin is this observation's first due check, never a
        replacement for the plugin source time. Active join CPU is charged
        once; the actual waiting wall time remains in source-to-receipt timing.
        """
        due, out = self.pending[0]
        epoch = stamp_ns(out.header.stamp)
        begin = time.perf_counter()
        checked_steady_ns = time.monotonic_ns()
        if self.diagnostic_wait_epoch_ns != epoch:
            self.diagnostic_wait_epoch_ns = epoch
            self.diagnostic_wait_first_due_steady_ns = -1
            self.diagnostic_wait_cutoff_epoch_ns = -1
        if len(out.plants) != self.count and self.diagnostic_wait_first_due_steady_ns < 0:
            self.diagnostic_wait_first_due_steady_ns = checked_steady_ns
        self.expire_metadata()
        self.drain_metadata()
        finished_steady_ns = time.monotonic_ns()
        first_due = self.diagnostic_wait_first_due_steady_ns
        waited_ns = finished_steady_ns - first_due if first_due >= 0 else 0
        age_expired = epoch < self.get_clock().now().nanoseconds - round(
            self.config["runtime"]["max_observation_age_s"] * 1e9
        )
        cutoff = age_expired or (first_due >= 0 and waited_ns >= DIAGNOSTIC_METADATA_WAIT_NS)
        if age_expired:
            self.refuse_metadata(epoch, "diagnostic_metadata_original_age_cutoff")
        elif len(out.plants) != self.count and not cutoff:
            out.guidance_s += time.perf_counter() - begin
            return False
        event = {
            "stamp_ns": epoch, "main_actuator_metadata": True, "diagnostic_execution": True,
            "metadata_publish_due_ns": due,
            "diagnostic_metadata_wait": {
                "clock": "observation_first_due_monotonic",
                "first_due_steady_ns": first_due, "finished_steady_ns": finished_steady_ns,
                "budget_ns": DIAGNOSTIC_METADATA_WAIT_NS, "elapsed_wall_ns": waited_ns,
                "cutoff": cutoff,
                "cutoff_reason": "original_source_age" if age_expired else "wait20ms" if cutoff else "",
                "cutoff_lateness_ns": max(0, waited_ns - DIAGNOSTIC_METADATA_WAIT_NS) if cutoff else 0,
                "plants_complete": len(out.plants) == self.count,
            },
        }
        if self.diagnostic_wait_cutoff_epoch_ns != epoch or len(out.plants) == self.count or age_expired:
            self.events.publish(String(data=json.dumps(event)))
        if cutoff:
            self.diagnostic_wait_cutoff_epoch_ns = epoch
        out.guidance_s += time.perf_counter() - begin
        if not age_expired and len(out.plants) != self.count:
            return False
        self.diagnostic_wait_epoch_ns, self.diagnostic_wait_first_due_steady_ns = -1, -1
        return True

    def receive(self, i, message):
        if self.fault or not all(self.ready):
            return
        begin = time.perf_counter()
        try:
            stamp = stamp_ns(message.header.stamp)
            states = self.join.add(i, stamp, odom_state(message))
            if states is None:
                return
            if self.get_clock().now().nanoseconds - stamp > round(
                self.config["runtime"]["max_observation_age_s"] * 1e9
            ):
                self.events.publish(
                    String(
                        data=json.dumps(
                            {"discarded_source_ns": stamp, "reason": "source_expired_before_policy"}
                        )
                    )
                )
                return
            if self.started_at is None:
                self.started_at = stamp
            task_origin = (
                self.noise_clock_origin_ns
                if self.noise.mode == BoundedNoise.INDEXED
                else self.started_at
            )
            elapsed = (stamp - task_origin) * 1e-9
            blackout = self.config["runtime"].get("observation_blackout", {})
            blocked = bool(
                blackout
                and blackout["after_s"] <= elapsed < blackout["after_s"] + blackout["duration_s"]
            )
            if blocked != self.blackout_active:
                self.blackout_active = blocked
                self.events.publish(
                    String(data=json.dumps({"stamp_ns": stamp, "observation_blackout": blocked}))
                )
            if blocked:
                self.pending.clear()
                if self.main_actuator_metadata:
                    self.reset_metadata()
                return
            completed = self.native_completed if self.native_control else self.policy.completed
            task_elapsed = (stamp - self.started_at) * 1e-9
            if task_elapsed > self.config["scenario"]["max_time"] and not all(completed):
                raise RuntimeError("Experiment reached the configured simulation time limit")
            noise_active = (
                stamp >= self.noise_onset_ns
                if self.noise.mode == BoundedNoise.INDEXED
                else elapsed >= self.noise_start
            )
            noisy = states
            if noise_active:
                noisy = (
                    self.noise.apply(states, source_epoch_ns=stamp, robot_ids=range(self.count))
                    if self.noise.mode == BoundedNoise.INDEXED
                    else self.noise.apply(states)
                )
            pose_source_ns = stamp
            if self.pose_delay_ns:
                self.pose_samples.append((stamp, noisy))
                due = stamp - self.pose_delay_ns
                while len(self.pose_samples) > 1 and self.pose_samples[1][0] <= due:
                    self.pose_samples.popleft()
                pose_source_ns, historical = self.pose_samples[0]
                # Before enough history exists, retain the admitted rest pose.
                # Current twist and actuator PRE still belong to this control tick.
                noisy = [State(old.x, old.y, old.theta, current.v, current.omega)
                         for old, current in zip(historical, states, strict=True)]
            observed = noisy if self.native_control else quantize_rest(
                noisy, self.config["runtime"]["stop_tolerance"]
            )
            if "stage_c" in self.config and stamp == self.started_at:
                from .stage_c_protocol import accept_startup
                admission = accept_startup(observed, self.config)
                self.events.publish(String(data=json.dumps({"stamp_ns": stamp, "stage_c_start_contract": admission})))
            out = FleetObservation()
            out.header = message.header
            out.states = [float(v) for s in observed for v in s.as_array()]
            if self.native_control:
                # C++ owns task guidance, terminal recovery and pocket/cascade
                # transitions. These compatibility fields are placeholders.
                out.references = [0.0] * (2 * self.count)
                out.modes = ["CRUISE"] * self.count
                out.priority = 0.5
                out.mission_complete = all(self.native_completed)
                policy_s = time.perf_counter() - begin
            else:
                begin = time.perf_counter()
                modes, refs, complete = self.policy.step(observed, stamp * 1e-9)
                if hasattr(self.policy, "pop_events"):
                    for event in self.policy.pop_events():
                        self.events.publish(
                            String(data=json.dumps({"stamp_ns": stamp, "cascade": event}))
                        )
                policy_s = time.perf_counter() - begin
                out.references = refs.ravel().tolist()
                out.modes = [m.value for m in modes]
                out.priority = 0.75 if self.policy.automaton else 0.5
                out.mission_complete = complete
            out.noise_active = noise_active
            out.guidance_s = policy_s
            self.attach_metadata(out)
            self.pending.append((stamp + round(self.delay * 1e9), out))
            event = {"stamp_ns": stamp, "policy_s": policy_s}
            if self.pose_delay_ns:
                event["pose_sensor"] = {"source_epoch_ns": pose_source_ns,
                    "control_epoch_ns": stamp, "age_ns": stamp - pose_source_ns,
                    "declared_delay_ns": self.pose_delay_ns, "twist_source_epoch_ns": stamp}
            if self.noise.mode == BoundedNoise.INDEXED:
                event["noise_index"] = {
                    "mode": self.noise.mode,
                    "seed": self.noise.seed,
                    "robot_ids": list(range(self.count)),
                    "source_epoch_ns": stamp,
                    "source_clock_origin_ns": self.noise_clock_origin_ns,
                    "onset_ns": self.noise_onset_ns,
                    "active": noise_active,
                }
            self.events.publish(String(data=json.dumps(event)))
            self.flush()
        except Exception as exc:
            if not rclpy.ok(context=self.context):
                return
            self.fault = str(exc)
            self.pending.clear()
            if self.main_actuator_metadata:
                self.reset_metadata()
            self.get_logger().error(self.fault)
            self.events.publish(String(data=json.dumps({"fault": self.fault})))
            if "stage_c" in self.config and stamp == self.started_at:
                raise RuntimeError("Stage C startup admission failed: " + self.fault) from exc

    def flush(self):
        if self.bootstrap_client is not None and all(self.ready):
            if self.bootstrap_request is None:
                if self.bootstrap_client.service_is_ready():
                    self.bootstrap_request = self.bootstrap_client.call_async(Empty.Request())
            elif self.bootstrap_request.done():
                self.bootstrap_request.result()
                self.events.publish(String(data=json.dumps({"event": "lockstep_bootstrap_unpaused",
                    "stamp_ns": self.get_clock().now().nanoseconds})))
                self.bootstrap_client = None
        now = self.get_clock().now().nanoseconds
        if now < self.last_clock:
            self.fault = "Simulation clock reset; restart the experiment"
            self.pending.clear()
            if self.main_actuator_metadata:
                self.reset_metadata()
            self.events.publish(String(data=json.dumps({"fault": self.fault})))
        self.last_clock = now
        while not self.fault and all(self.ready) and self.pending and self.pending[0][0] <= now:
            if self.diagnostic_execution and not self.diagnostic_metadata_due():
                return
            out = self.pending.popleft()[1]
            if self.main_actuator_metadata:
                begin = time.perf_counter()
                epoch = stamp_ns(out.header.stamp)
                if not self.diagnostic_execution:
                    self.expire_metadata()
                    self.drain_metadata()
                if not out.plants and not self.diagnostic_execution:
                    self.refuse_metadata(epoch, "metadata_unavailable_at_original_publish")
                self.events.publish(String(data=json.dumps({
                    "stamp_ns": epoch, "main_actuator_metadata": True,
                    "main_actuator_metadata_available": bool(out.plants),
                    "metadata_publish_due_ns": epoch + round(self.delay * 1e9),
                })))
                out.guidance_s += time.perf_counter() - begin
                self.metadata_observations.pop(epoch, None)
                self.metadata_cpu_s.pop(epoch, None)
            self.publisher.publish(out)


def main():
    init_ros()
    spin_node(ScenarioNode())
