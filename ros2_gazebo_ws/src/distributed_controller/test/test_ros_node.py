"""Live DDS lifecycle/stale-data contracts, without Gazebo or long rollouts."""

import json
import time
from pathlib import Path

import pytest
import rclpy
from amr_interfaces.msg import FleetObservation, NetCommand
from distributed_controller.ros_support import spin_node
from distributed_controller.safety_node import SafetyNode
from rclpy.executors import SingleThreadedExecutor
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String


def test_late_recorder_receives_initial_controller_cycle_metrics():
    rclpy.init(args=[])
    node = SafetyNode()
    node.metric_queue.extend([{"cycle_index": i} for i in range(1, 4)])
    node.flush_metrics()
    probe = Node("late_recorder")
    received = []
    probe.create_subscription(
        String, "/controller_metrics", lambda msg: received.append(json.loads(msg.data)),
        QoSProfile(depth=1000, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    try:
        until = time.monotonic() + 3
        while len(received) < 3 and time.monotonic() < until:
            executor.spin_once(timeout_sec=0.02)
        assert [r["cycle_index"] for r in received] == [1, 2, 3]
    finally:
        executor.shutdown()
        executor.remove_node(node)
        executor.remove_node(probe)
        node.destroy_node()
        probe.destroy_node()
        rclpy.shutdown()


def test_lifecycle_and_stale_observation_brake():
    config = Path(__file__).resolve().parents[1] / "config/exp1.json"
    rclpy.init(args=["--ros-args", "-p", f"config:={config}", "-p", "autostart:=false"])
    node, probe = SafetyNode(), Node("transport_probe")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    received = []
    metrics = []
    probe.create_subscription(
        String, "/controller_metrics", lambda msg: metrics.append(json.loads(msg.data)), 100
    )
    probe.create_subscription(NetCommand, "/net_command", received.append, 10)
    probe.create_subscription(NetCommand, "/emergency_stop", received.append, 128)
    publisher = probe.create_publisher(FleetObservation, "/fleet/observation", 1)

    def spin_until(condition):
        end = time.monotonic() + 5
        while not condition() and time.monotonic() < end:
            executor.spin_once(timeout_sec=0.01)
        assert condition()

    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert not node.enabled
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        spin_until(
            lambda: (
                publisher.get_subscription_count() == 1
                and node.command.get_subscription_count() == 1
                and node.emergency.get_subscription_count() == 1
            )
        )
        msg = FleetObservation()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.states = [-3.0, -0.345, 0.0, 0.0, 0.0, 3.0, 0.345, 3.141592653589793, 0.0, 0.0]
        msg.references = [0.2, 0.0, 0.2, 0.0]
        msg.modes = ["CRUISE", "CRUISE"]
        msg.priority = 0.5
        publisher.publish(msg)
        spin_until(lambda: len(received) > 0 and len(metrics) > 0)
        assert metrics[-1]["algebraic_feasible"]
        assert received[-1].brake == metrics[-1]["deadline_missed"]
        received.clear()
        metrics.clear()
        node.config["runtime"]["deadline_probe"] = {"speed_trigger": 0.12, "work_s": 0.025}
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.states[3] = 0.15
        publisher.publish(msg)
        spin_until(lambda: len(received) > 0 and len(metrics) > 0)
        assert metrics[-1]["injected_deadline_probe"]
        assert metrics[-1]["callback_s"] >= 0.025
        assert metrics[-1]["deadline_missed"] and metrics[-1]["command_brake"]
        assert received[-1].brake and metrics[-1]["algebraic_feasible"]
        received.clear()
        metrics.clear()
        msg.header.stamp.sec -= 1
        publisher.publish(msg)
        spin_until(lambda: len(received) > 0 and len(metrics) > 0)
        assert received[-1].brake
        assert metrics[-1]["algebraic_feasible"] and metrics[-1]["expired_motion_rejected"]
        received.clear()
        assert node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
        spin_until(lambda: len(received) > 0)
        assert received[-1].brake
        assert not node.enabled
    finally:
        executor.shutdown()
        node.destroy_node()
        probe.destroy_node()
        rclpy.shutdown()


def test_emergency_dds_history_survives_motion_burst_before_executor_resumes():
    """Exercise the queue-one overwrite that lost a brake in physical seed 1005."""
    rclpy.init(args=[])
    node, probe = SafetyNode(), Node("brake_history_probe")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(probe)
    brakes, motions = [], []
    probe.create_subscription(NetCommand, "/emergency_stop", brakes.append, 128)
    probe.create_subscription(NetCommand, "/net_command", motions.append, 1)
    try:
        node.command.on_activate(None)
        node.emergency.on_activate(None)
        until = time.monotonic() + 5
        while (node.command.get_subscription_count() != 1 or
               node.emergency.get_subscription_count() != 1) and time.monotonic() < until:
            executor.spin_once(timeout_sec=0.01)
        assert node.emergency.get_subscription_count() == 1
        target = node.brake()
        for _ in range(200):
            msg = NetCommand()
            msg.header.stamp = node.get_clock().now().to_msg()
            node.command.publish(msg)
        # The subscription executor did not take any sample during the burst.
        until = time.monotonic() + 3
        while (not brakes or not motions) and time.monotonic() < until:
            executor.spin_once(timeout_sec=0.01)
        assert brakes and all(msg.brake for msg in brakes)
        assert brakes[0].header.stamp.sec * 10**9 + brakes[0].header.stamp.nanosec == target
        assert motions and not motions[-1].brake
    finally:
        executor.shutdown()
        node.destroy_node()
        probe.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize("during_shutdown", [True, False])
def test_publish_shutdown_race_preserves_operational_errors(during_shutdown, monkeypatch):
    rclpy.init()
    node = Node("shutdown_probe")

    def interrupted_spin(_executor, **_kwargs):
        if during_shutdown:
            rclpy.shutdown()
        raise rclpy_implementation.RCLError("publish failed")

    # Model context invalidation by the signal thread, outside an executor
    # callback: synchronous shutdown inside a Humble callback deadlocks itself.
    monkeypatch.setattr(SingleThreadedExecutor, "spin_once", interrupted_spin)
    if during_shutdown:
        spin_node(node)
    else:
        with pytest.raises(rclpy_implementation.RCLError, match="publish failed"):
            spin_node(node)
    assert not rclpy.ok()


def test_moving_noise_phase_uses_prefixed_margin_and_latches_safe_hold(tmp_path):
    config = json.loads((Path(__file__).resolve().parents[1] / "config/exp1.json").read_text())
    config["runtime"].update(nominal_lead_in=True, hold_on_tier2=True)
    config["observation"]["start_after_s"] = 3.0
    config["common"]["robustness"]["drift_error"] = 20.0
    path = tmp_path / "noisy.json"
    path.write_text(json.dumps(config))
    rclpy.init(args=["--ros-args", "-p", f"config:={path}", "-p", "autostart:=false"])
    node = SafetyNode()
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        msg = FleetObservation()
        msg.header.frame_id = "world"
        msg.states = [-3.0, -0.345, 0.0, 0.15, 0.0, 3.0, 0.345, 3.141592653589793, 0.15, 0.0]
        msg.references = [0.2, 0.0, 0.2, 0.0]
        msg.modes, msg.priority = ["CRUISE", "CRUISE"], 0.5
        for active in (False, True, False):
            msg.noise_active = active
            msg.header.stamp = node.get_clock().now().to_msg()
            if active:
                msg.states[1] = -0.375
            node.receive(msg)
            record = node.metric_queue.pop()
            assert record["algebraic_feasible"]
            if record["cycle_index"] == 1:
                assert record["filter_phase"] == "clean_lead_in"
            else:
                assert record["filter_phase"] == "bounded_error"
                assert record["wall_h"] < 0 and record["tier"] == 2
                assert record["command_brake"] and record["safety_hold"]
        assert node.local.controller.robustness.drift_error == 20.0
        assert node.lead_in_local.controller.robustness.drift_error == 0.0
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize("drop_first_query", [False, True])
def test_batch_deactivation_uses_its_own_context_and_executor(monkeypatch, drop_first_query):
    import threading

    from rclpy.client import Client
    from rclpy.context import Context
    from rclpy.lifecycle import LifecycleNode
    from rclpy.signals import SignalHandlerOptions
    from rclpy.task import Future

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "scripts"))
    from run_stage3_validation import quiesce_fleet

    original_call = Client.call_async
    dropped = []

    def query_with_one_lost_response(client, request):
        if drop_first_query and not dropped and client.srv_name.endswith("/get_state"):
            dropped.append(client.srv_name)
            return Future()
        return original_call(client, request)

    monkeypatch.setattr(Client, "call_async", query_with_one_lost_response)

    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    executor = SingleThreadedExecutor(context=context)
    nodes = [LifecycleNode("safety_filter", namespace=f"amr_{i}", context=context) for i in range(2)]
    stopped = threading.Event()
    for node in nodes:
        executor.add_node(node)
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS

    def serve():
        while not stopped.is_set():
            executor.spin_once(timeout_sec=0.02)

    worker = threading.Thread(target=serve)
    worker.start()
    try:
        assert quiesce_fleet(2) == {"0": True, "1": True}
        assert quiesce_fleet(2) == {"0": True, "1": True}
        assert bool(dropped) == drop_first_query
        assert rclpy.ok(context=context)
    finally:
        stopped.set()
        worker.join(timeout=2)
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown(context=context, uninstall_handlers=False)
