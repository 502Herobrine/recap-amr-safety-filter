"""Actual scenario/recorder callers with transport stubs; no ROS or live plant."""

import importlib.util
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

import numpy as np
import pytest
from distributed_controller.main_metadata_join import MainMetadataJoin
from distributed_controller.main_metadata_records import (
    command_metadata_record,
    plant_metadata_record,
    report_metadata_record,
)
from distributed_controller.runtime import BoundedNoise

from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

PACKAGE = Path(__file__).resolve().parents[1]
E, PERIOD = 660_000_000, 20_000_000


def header(epoch=E):
    return NS(frame_id="world", stamp=NS(sec=epoch // 10**9, nanosec=epoch % 10**9))


class Plant(NS):
    # No actual caller in this test may inspect a direct plant pose or speed.
    @property
    def state(self):
        raise AssertionError("MAIN metadata caller read direct plugin geometry")

    pose_se3 = raw_world_twist = raw_relative_twist = state


def plant(robot=0, epoch=E):
    return Plant(
        header=header(epoch), robot_id=robot, fleet_count=2, execution_scope=0,
        actuator_metadata_schema_version=3, memory_valid=True, memory_phase=1,
        memory_last_force_epoch_ns=epoch - 1_000_000, next_force_epoch_ns=epoch, next_force_dt_ns=1_000_000,
        reference_pre_valid=True, reference_pre_phase=1, reference_pre_epoch_ns=epoch,
        servo_reference_pre=(0.0007, -0.0003), motor_memory_pre_nm=(0.9, 0.91),
        session_generation=3, session_barrier_steady_ns=10_000, source_steady_ns=20_000,
        plant_model_version=0, calibration_session_id="", calibration_profile_id="",
        independent_gain_supported=False, pointwise_supported=False, finite_supported=False,
    )


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        # DDS serializes the original publication, not a later mutated object.
        self.messages.append(deepcopy(message))


class Node:
    def __init__(self, _name):
        self.context, self.now_ns = object(), E
        self.subscriptions = []
        self.timers = []

    def create_publisher(self, *_args):
        return Publisher()

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions.append((msg_type, topic, callback, qos))
        return None

    def create_timer(self, period, callback, **kwargs):
        timer = NS(period=period, callback=callback, clock=kwargs.get("clock"))
        self.timers.append(timer)
        return timer

    def get_clock(self):
        return NS(now=lambda: NS(nanoseconds=self.now_ns))

    def get_logger(self):
        return NS(error=lambda *_: None)


class Observation(NS):
    def __init__(self):
        super().__init__(observation_scope=0, plants=[])


def install_module(monkeypatch, name, **members):
    module = ModuleType(name)
    for key, value in members.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def transport(monkeypatch):
    options = {}
    install_module(monkeypatch, "rclpy", ok=lambda **_: True)
    install_module(monkeypatch, "rclpy.node", Node=Node)
    install_module(monkeypatch, "rclpy.clock", Clock=NS, ClockType=NS(STEADY_TIME=1))
    install_module(monkeypatch, "rclpy.qos", DurabilityPolicy=NS(TRANSIENT_LOCAL=1, VOLATILE=2),
                   QoSProfile=lambda **kwargs: kwargs, qos_profile_sensor_data=object())
    install_module(monkeypatch, "amr_interfaces.msg", FleetObservation=Observation,
                   PlantSample=Plant, ExecutionReport=NS, NetCommand=NS)
    install_module(monkeypatch, "nav_msgs.msg", Odometry=NS)
    install_module(monkeypatch, "std_msgs.msg", Bool=NS, String=NS)
    install_module(monkeypatch, "std_srvs.srv", Empty=NS(Request=NS))
    install_module(monkeypatch, "distributed_controller.ros_support", init_ros=lambda: None,
                   spin_node=lambda _: None, odom_state=lambda message: message.state,
                   parameter=lambda _node, name, default, _text: options.get(name, default),
                   stamp_ns=lambda stamp: stamp.sec * 10**9 + stamp.nanosec)
    return options


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scenario(
    transport,
    tmp_path,
    monkeypatch,
    *,
    enabled=True,
    native=True,
    delay=0.005,
    method="full_local_static_core",
    synchronous=True,
    diagnostic=False,
    runtime_diagnostic=None,
    pose_delay=0.0,
):
    transport.update(
        main_actuator_metadata=enabled, native_control=native, diagnostic_execution=diagnostic
    )
    config = json.loads((PACKAGE / "config/exp1.json").read_text())
    config["observation"].update(
        noise_mode=BoundedNoise.INDEXED,
        source_clock_origin_ns=0,
        start_after_s=0.0,
        position_error_m=0.001,
        yaw_error_rad=0.002,
        bias_y_m=0.0,
        delay_s=delay,
        pose_delay_s=pose_delay,
    )
    config["runtime"]["execution_protocol"] = "synchronous" if synchronous else "asynchronous"
    if runtime_diagnostic is not None or diagnostic:
        config["runtime"]["diagnostic_execution"] = (
            diagnostic if runtime_diagnostic is None else runtime_diagnostic
        )

    config["method"] = {"name": method, **deepcopy(METHOD_FIXTURES[method])}
    path = tmp_path / "source.json"
    path.write_text(json.dumps(config))
    before = path.read_bytes()
    transport["config"] = str(path)
    module = load_module(
        "distributed_controller._main_metadata_scenario_test",
        PACKAGE / "distributed_controller/scenario_node.py",
    )
    node = module.ScenarioNode()
    node.ready = [True] * node.count
    calls = []
    apply = node.noise.apply

    def draw_once(*args, **kwargs):
        calls.append(kwargs["source_epoch_ns"])
        return apply(*args, **kwargs)

    monkeypatch.setattr(node.noise, "apply", draw_once)
    assert path.read_bytes() == before
    return node, calls, before


def feed_odom(node, epoch=E):
    states = (State(-3.0, -0.345, 0.0, 0.12, 0.01),
              State(3.0, 0.345, math.pi, 0.12, 0.01))
    for robot in (1, 0):
        node.receive(robot, NS(header=header(epoch), state=states[robot]))
    assert node.fault is None
    return states


def feed_plants(node, epoch=E):
    for robot in (1, 0):
        node.receive_plant(robot, plant(robot, epoch))
    assert node.fault is None


def test_diagnostic_source_start_waits_for_both_ready_callbacks(transport, tmp_path, monkeypatch):
    node, _, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True)
    node.ready = [False, False]
    source_ready = node.observation_ready_publisher
    assert source_ready.messages[-1].data is False
    node.receive_ready(1, NS(data=True))
    assert source_ready.messages[-1].data is False
    node.receive_ready(0, NS(data=True))
    assert source_ready.messages[-1].data is True
    node.receive_ready(1, NS(data=False))
    assert source_ready.messages[-1].data is False
    assert not node.pending


def test_lockstep_bootstrap_unpauses_once_after_all_ready(transport, tmp_path, monkeypatch):
    node, _, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True)
    requests = []
    future = NS(done=lambda: False, result=lambda: None)
    node.bootstrap_client = NS(service_is_ready=lambda: True,
        call_async=lambda request: requests.append(request) or future)
    node.ready = [True, False]
    node.flush()
    assert not requests
    node.ready = [True, True]
    node.flush()
    node.flush()
    assert len(requests) == 1
    future.done = lambda: True
    node.flush()
    node.flush()
    assert node.bootstrap_client is None
    assert len(requests) == 1
    assert json.loads(node.events.messages[-1].data)["event"] == "lockstep_bootstrap_unpaused"




@pytest.mark.parametrize("method", ("full_local_static_core", "poly_cbf_shared_reference_stop_terminal", "dmpc_core"))
@pytest.mark.parametrize("order", ("plants_first", "odom_first"))
def test_actual_caller_joins_both_orders_before_original_due(
    transport, tmp_path, monkeypatch, method, order
):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, method=method)
    if order == "plants_first":
        feed_plants(node)
        feed_odom(node)
    else:
        feed_odom(node)
        assert len(node.pending) == 1 and not node.pending[0][1].plants
        node.now_ns = E + 1_000_000
        feed_plants(node)
    due, original = node.pending[0]
    assert due == E + 5_000_000 and not node.publisher.messages
    assert calls == [E] and [p.robot_id for p in original.plants] == [0, 1]
    assert all(p.plant_model_version == 0 for p in original.plants)
    assert original.references == [0.0] * 4 and original.modes == ["CRUISE"] * 2
    assert original.guidance_s > 0.0
    node.now_ns = due
    node.flush()
    assert len(node.publisher.messages) == 1
    out = node.publisher.messages[0]
    assert out.header.stamp.nanosec == E and len(out.plants) == 2 and calls == [E]
    expected = BoundedNoise(0, 0.001, 0.002, 0.0, mode=BoundedNoise.INDEXED).apply(
        [State(-3.0, -0.345, 0.0, 0.12, 0.01), State(3.0, 0.345, math.pi, 0.12, 0.01)],
        source_epoch_ns=E,
        robot_ids=range(2),
    )
    np.testing.assert_array_equal(
        out.states, [float(v) for state in expected for v in state.as_array()]
    )


def test_zero_delay_ready_plants_attach_on_original_publication(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, delay=0.0)
    feed_plants(node)
    feed_odom(node)
    assert not node.pending and len(node.publisher.messages) == 1
    assert len(node.publisher.messages[0].plants) == 2 and calls == [E]


def test_zero_delay_late_plants_do_not_wait_republish_or_redraw(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, delay=0.0)
    feed_odom(node)
    assert len(node.publisher.messages) == 1 and node.publisher.messages[0].plants == []
    feed_plants(node)
    node.flush()
    assert len(node.publisher.messages) == 1 and calls == [E]
    assert node.fault is None and node.last_clock == E


def diagnostic_wait_events(node):
    return [json.loads(message.data) for message in node.events.messages
            if "diagnostic_metadata_wait" in json.loads(message.data)]


DIAGNOSTIC_METHODS = (
    "full_local_static_core", "poly_cbf_shared_reference_stop_terminal", "dmpc_core",
)


@pytest.mark.parametrize("method", DIAGNOSTIC_METHODS)
@pytest.mark.parametrize("order", ("plants_first", "odom_first", "one_plant_first"))
def test_diagnostic_zero_delay_exact_callback_join_preserves_original_observation(
    transport, tmp_path, monkeypatch, method, order
):
    wall = [2_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0, method=method)
    original = None
    if order == "plants_first":
        feed_plants(node)
        feed_odom(node)
    else:
        if order == "one_plant_first":
            node.receive_plant(0, plant(0))
        feed_odom(node)
        due, original = node.pending[0]
        states = deepcopy(original.states)
        assert due == E and not node.publisher.messages
        wall[0] += 7_000_000
        if order == "odom_first":
            node.receive_plant(0, plant(0))
            assert node.pending[0][1] is original and not node.publisher.messages
        node.receive_plant(1, plant(1))
        assert original.states == states and [p.robot_id for p in original.plants] == [0, 1]
    assert node.now_ns == E and not node.pending and len(node.publisher.messages) == 1
    out = node.publisher.messages[0]
    assert out.header.stamp.nanosec == E and out.references == [0.0] * 4 and calls == [E]
    assert [p.robot_id for p in out.plants] == [0, 1]
    assert [p.source_steady_ns for p in out.plants] == [20_000, 20_000]
    assert all(p.plant_model_version == 0 for p in out.plants)
    event = diagnostic_wait_events(node)[0]
    assert event["stamp_ns"] == event["metadata_publish_due_ns"] == E
    wait = event["diagnostic_metadata_wait"]
    assert wait["budget_ns"] == PERIOD and wait["cutoff"] is False and wait["plants_complete"] is True
    assert wait["elapsed_wall_ns"] == (0 if order == "plants_first" else 7_000_000)
    if original is not None:
        assert out.states == original.states


def test_diagnostic_missing_peer_records20ms_cutoff_and_retains_original_join(
    transport, tmp_path, monkeypatch
):
    wall = [3_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0)
    feed_odom(node)
    due, original = node.pending[0]
    before = deepcopy(original.states)
    node.receive_plant(0, plant(0))
    assert node.flush_timer.clock.clock_type == 1 and node.flush_timer.period == 0.002
    assert len(node.timers) == 1
    wall[0] += PERIOD - 1
    node.flush_timer.callback()
    assert not node.publisher.messages and node.pending[0] == (due, original)
    wall[0] += 1
    node.flush_timer.callback()
    assert node.now_ns == E and not node.publisher.messages and node.pending[0] == (due, original)
    assert original.states == before and calls == [E]
    wait = diagnostic_wait_events(node)[0]["diagnostic_metadata_wait"]
    assert wait["first_due_steady_ns"] == 3_000_000_000
    assert wait["elapsed_wall_ns"] == wait["budget_ns"] == PERIOD
    assert wait["cutoff"] is True and wait["cutoff_reason"] == "wait20ms"
    assert wait["cutoff_lateness_ns"] == 0 and wait["plants_complete"] is False
    wall[0] += 1_000_000
    node.flush()
    assert len(diagnostic_wait_events(node)) == 1
    node.receive_plant(1, plant(1))
    assert node.publisher.messages == [original] and not node.pending
    assert len(original.plants) == 2 and original.states == before
    recovered = diagnostic_wait_events(node)[-1]["diagnostic_metadata_wait"]
    assert recovered["cutoff"] and recovered["plants_complete"]
    assert recovered["first_due_steady_ns"] == wait["first_due_steady_ns"]


@pytest.mark.parametrize("elapsed_ns", (PERIOD, PERIOD + 1))
def test_diagnostic_second_plant_after_cutoff_preserves_source_and_deadline_failure(
    transport, tmp_path, monkeypatch, elapsed_ns
):
    wall = [4_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0)
    feed_odom(node)
    original = node.pending[0][1]
    node.receive_plant(0, plant(0))
    wall[0] += elapsed_ns
    node.receive_plant(1, plant(1))
    assert node.publisher.messages == [original]
    assert [p.robot_id for p in original.plants] == [0, 1] and calls == [E]
    wait = diagnostic_wait_events(node)[0]["diagnostic_metadata_wait"]
    assert wait["cutoff"] is True and wait["elapsed_wall_ns"] == elapsed_ns
    assert wait["cutoff_lateness_ns"] == elapsed_ns - PERIOD
    feed_plants(node)
    node.flush()
    assert len(node.publisher.messages) == 1 and node.fault is None


def test_diagnostic_wrong_epoch_never_releases_wait_and_next_source_can_recover(
    transport, tmp_path, monkeypatch
):
    wall = [5_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0)
    feed_odom(node)
    feed_plants(node, E + PERIOD)
    assert not node.publisher.messages and node.pending[0][1].plants == []
    wall[0] += PERIOD
    node.flush()
    assert not node.publisher.messages and node.pending[0][1].plants == []
    feed_plants(node, E)
    assert len(node.publisher.messages) == 1 and len(node.publisher.messages[0].plants) == 2
    node.now_ns = E + PERIOD
    feed_odom(node, E + PERIOD)
    assert len(node.publisher.messages) == 2 and len(node.publisher.messages[-1].plants) == 2
    assert calls == [E, E + PERIOD] and node.fault is None


def test_diagnostic_readiness_metadata_reset_does_not_renew_first_due_wait(
    transport, tmp_path, monkeypatch
):
    wall = [6_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0)
    feed_odom(node)
    original = node.pending[0][1]
    wall[0] += 10_000_000
    node.receive_ready(0, NS(data=False))
    node.flush()
    wall[0] += 10_000_000
    node.receive_ready(0, NS(data=True))
    node.flush()
    assert not node.publisher.messages and node.pending[0][1] is original and calls == [E]
    wait = diagnostic_wait_events(node)[0]["diagnostic_metadata_wait"]
    assert wait["first_due_steady_ns"] == 6_000_000_000
    assert wait["elapsed_wall_ns"] == PERIOD and wait["cutoff"] is True


def test_diagnostic_wait_counts_one_active_cpu_segment_without_charging_wall_wait(
    transport, tmp_path, monkeypatch
):
    wall = [7_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0)
    feed_odom(node)
    original = node.pending[0][1]
    before = original.guidance_s
    samples = []

    def perf_counter():
        value = 10.0 + len(samples) * 0.000002
        samples.append(value)
        return value

    monkeypatch.setattr(time, "perf_counter", perf_counter)
    wall[0] += 19_000_000
    node.flush()
    assert len(samples) == 2 and original.guidance_s == pytest.approx(before + 0.000002)
    assert not node.publisher.messages and not diagnostic_wait_events(node) and calls == [E]


def test_diagnostic_original_observation_age_cutoff_still_publishes_missing(
    transport, tmp_path, monkeypatch
):
    wall = [8_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: wall[0])
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0)
    feed_odom(node)
    node.now_ns += round(node.config["runtime"]["max_observation_age_s"] * 1e9) + 1
    node.flush()
    assert len(node.publisher.messages) == 1 and node.publisher.messages[0].plants == [] and calls == [E]
    wait = diagnostic_wait_events(node)[0]["diagnostic_metadata_wait"]
    assert wait["cutoff"] is True and wait["cutoff_reason"] == "original_source_age"
    assert wait["elapsed_wall_ns"] == 0 and node.fault is None


def test_runtime_diagnostic_flag_alone_keeps_default_immediate_due_and_ros_timer(
    transport, tmp_path, monkeypatch
):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, delay=0.0, runtime_diagnostic=True)
    feed_odom(node)
    assert len(node.publisher.messages) == 1 and node.publisher.messages[0].plants == [] and calls == [E]
    assert node.diagnostic_execution is False and node.flush_timer.clock is None and len(node.timers) == 1
    assert not diagnostic_wait_events(node)


@pytest.mark.parametrize("changes", ({"enabled": False}, {"synchronous": False}, {"runtime_diagnostic": False}))
def test_diagnostic_wait_requires_explicit_matching_native_main_entry(
    transport, tmp_path, monkeypatch, changes
):
    with pytest.raises(ValueError, match="Explicit diagnostic metadata publication"):
        scenario(transport, tmp_path, monkeypatch, diagnostic=True, delay=0.0, **changes)




def test_missing_packet_publishes_at_original_due_then_recovers(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch)
    feed_odom(node)
    node.receive_plant(0, plant())
    node.now_ns = E + 5_000_000
    node.flush()
    assert len(node.publisher.messages) == 1 and node.publisher.messages[0].plants == []
    node.now_ns = E + PERIOD
    feed_plants(node, E + PERIOD)
    feed_odom(node, E + PERIOD)
    node.now_ns += 5_000_000
    node.flush()
    assert len(node.publisher.messages) == 2 and len(node.publisher.messages[-1].plants) == 2
    assert calls == [E, E + PERIOD] and node.fault is None


def test_refused_later_epoch_preserves_already_joined_earlier_packet(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, delay=0.04)
    feed_plants(node)
    feed_odom(node)
    original = node.pending[0][1]
    node.now_ns = E + PERIOD
    feed_odom(node, E + PERIOD)
    node.receive_plant(0, plant(0, E + PERIOD))
    bad = plant(1, E + PERIOD)
    bad.plant_model_version = 1
    node.receive_plant(1, bad)
    assert len(original.plants) == 2 and node.pending[-1][1].plants == []
    assert calls == [E, E + PERIOD] and node.fault is None
    node.now_ns = E + 40_000_000
    node.flush()
    assert len(node.publisher.messages) == 1 and len(node.publisher.messages[0].plants) == 2


@pytest.mark.parametrize("periods", [1, 2])
def test_pose_sensor_reads_history_while_twist_and_metadata_keep_current_epoch(
    transport, tmp_path, monkeypatch, periods
):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, diagnostic=True,
                             delay=0.0, pose_delay=periods * .02)
    feed_plants(node)
    feed_odom(node)
    first = node.publisher.messages[0].states[:]
    for step in range(1, periods + 2):
        epoch = E + step * PERIOD
        node.now_ns = epoch
        feed_plants(node, epoch)
        for robot in (1, 0):
            state = State((-3. if robot == 0 else 3.) + .01 * step,
                          -.345 if robot == 0 else .345, .1 * step, .12 + .01 * step, .02 * step)
            node.receive(robot, NS(header=header(epoch), state=state))
        out = node.publisher.messages[-1]
        assert out.header.stamp.nanosec == epoch % 10**9
        assert out.states[3:5] == [.12 + .01 * step, .02 * step]
        if step <= periods:
            assert out.states[:3] == first[:3]
        assert len(out.plants) == 2
        sensor = next(json.loads(event.data)["pose_sensor"] for event in reversed(node.events.messages)
                      if "pose_sensor" in json.loads(event.data))
        assert sensor["age_ns"] == min(step, periods) * PERIOD
        assert sensor["twist_source_epoch_ns"] == epoch
    assert calls == [E + step * PERIOD for step in range(periods + 2)]


def test_async_source_walls_remain_distinct(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, synchronous=False)
    node.receive_plant(0, plant())
    other = plant(1)
    other.source_steady_ns += 1
    node.receive_plant(1, other)
    feed_odom(node)
    node.now_ns += 5_000_000
    node.flush()
    rows = node.publisher.messages[0].plants
    assert rows[0].source_steady_ns != rows[1].source_steady_ns and calls == [E]


def test_readiness_metadata_reset_preserves_original_pending_and_geometry(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch)
    feed_plants(node)
    feed_odom(node)
    due, original = node.pending[0]
    states = deepcopy(original.states)
    node.receive_ready(0, NS(data=False))
    assert node.pending[0] == (due, original) and original.states == states and original.plants == []
    assert node.fault is None and calls == [E]
    node.receive_ready(0, NS(data=True))
    node.now_ns = due
    node.flush()
    assert node.publisher.messages[0].states == states and node.publisher.messages[0].plants == []


def test_original_age_expiration_cannot_renew_metadata(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch)
    feed_odom(node)
    node.now_ns = E + round(node.config["runtime"]["max_observation_age_s"] * 1e9) + 1
    feed_plants(node)
    assert len(node.publisher.messages) == 1 and node.publisher.messages[0].plants == []
    assert node.publisher.messages[0].header.stamp.nanosec == E and calls == [E]
    assert not node.metadata_join._pending and node.fault is None


def test_default_disabled_uses_original_payload_and_no_plant_subscription(transport, tmp_path, monkeypatch):
    node, calls, _ = scenario(transport, tmp_path, monkeypatch, enabled=False)
    feed_odom(node)
    due, original = node.pending[0]
    assert original.plants == [] and original.guidance_s > 0
    assert not any(topic.endswith("/plant_sample") for _, topic, _, _ in node.subscriptions)
    node.now_ns = due
    node.flush()
    assert node.publisher.messages[0].states == original.states and calls == [E]


def test_python_reference_cannot_enable_metadata(transport, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="native physical task"):
        scenario(transport, tmp_path, monkeypatch, native=False)


def test_join_reports_the_refused_epoch_after_earlier_ready_packet():
    join = MainMetadataJoin(2, enabled=True)
    for epoch in (E, E + PERIOD):
        join.remember_observation(NS(header=header(epoch), plants=[]))
        for robot in range(2):
            join.remember_plant(robot, plant(robot, epoch))
    assert join.oldest_observation_epoch() == E
    assert join.pop_ready().header.stamp.nanosec == E
    assert join.oldest_observation_epoch() == E + PERIOD


def test_recorders_have_explicit_false_for_missing_metadata():
    source, apply = command_metadata_record(NS()), report_metadata_record(NS())
    for key in ("source_actuator_metadata_present", "source_reference_pre_valid"):
        assert source[key] is False and apply[key] is False
    for key in ("source_actuator_metadata_bound", "apply_reference_pre_valid", "apply_reference_reset_observed",
                "source_apply_memory_bound", "independent_gain_supported", "pointwise_supported", "finite_supported"):
        assert apply[key] is False
    assert source["plant_model_version"] == apply["plant_model_version"] == 0


def test_plant_recorder_reads_only_allowlist_and_copies_reference_values():
    value = plant_metadata_record(plant())
    assert value["servo_reference_pre"] == [0.0007, -0.0003]
    assert value["motor_memory_pre_nm"] == [0.9, 0.91]
    assert value["plant_model_version"] == 0 and value["reference_pre_epoch_ns"] == E
    assert not {"state", "pose_se3", "raw_world_twist", "raw_relative_twist"} & value.keys()


def test_report_recorder_keeps_pre_reset_and_original_qualification_distinct():
    message = NS(original_qualified=False, source_actuator_metadata_present=True,
                 source_actuator_metadata_bound=True, source_reference_pre_valid=True,
                 source_reference_pre_epoch_ns=E, source_servo_reference_pre=[0.0007, -0.0003],
                 apply_reference_pre_valid=True, apply_reference_pre_epoch_ns=E + 1_000_000,
                 apply_servo_reference_pre=[0.00175, -0.0003], apply_servo_reference_initial=[0.00008, 0.00001],
                 apply_reference_reset_observed=True, source_apply_memory_bound=False)
    value = report_metadata_record(message)
    assert value["apply_servo_reference_pre"] != value["apply_servo_reference_initial"]
    assert value["source_reference_pre_epoch_ns"] != value["apply_reference_pre_epoch_ns"]
    assert value["original_qualified"] is False and value["source_apply_memory_bound"] is False


def telemetry_caller(transport, monkeypatch):
    install_module(monkeypatch, "ament_index_python.packages", get_package_prefix=lambda _: "")
    install_module(monkeypatch, "geometry_msgs.msg", TransformStamped=NS)
    install_module(monkeypatch, "rclpy.clock", Clock=NS, ClockType=NS(STEADY_TIME=1))
    install_module(monkeypatch, "tf2_ros", TransformBroadcaster=NS)
    module = load_module("distributed_controller._main_metadata_telemetry_test",
                         PACKAGE / "distributed_controller/telemetry_node.py")
    node = module.TelemetryNode.__new__(module.TelemetryNode)
    Node.__init__(node, "telemetry")
    node.main_actuator_metadata = True
    rows = []
    node.write = lambda kind, robot, value: rows.append((kind, robot, value))
    return node, rows


def test_actual_telemetry_observation_caller_records_optional_plants(transport, monkeypatch):
    node, rows = telemetry_caller(transport, monkeypatch)
    observation = NS(header=header(), states=[0.0] * 10, references=[0.0] * 4, modes=["CRUISE"] * 2,
                     mission_complete=False, noise_active=True, guidance_s=0.0002, observation_scope=0,
                     plants=[plant(0), plant(1)])
    node.observation(observation)
    value = rows[-1][2]
    assert rows[-1][:2] == ("observation", -1) and value["source_actuator_metadata_present"] is True
    assert value["plants"][1]["robot_id"] == 1 and value["plants"][0]["servo_reference_pre"] == [0.0007, -0.0003]
    observation.plants = []
    node.observation(observation)
    assert rows[-1][2]["source_actuator_metadata_present"] is False and rows[-1][2]["plants"] == []


def synthetic_message(name):
    """Create transport defaults from the production interface declaration."""
    message = NS(header=header())
    source = (PACKAGE.parent / "amr_interfaces/msg" / (name + ".msg")).read_text()
    for line in source.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" in line:
            continue
        field_type, key = line.split()
        if field_type == "std_msgs/Header":
            continue
        base = field_type.split("[", 1)[0]
        value = False if base == "bool" else "" if base == "string" else 0.0 if base == "float64" else 0
        if "[" in field_type:
            count = field_type.split("[", 1)[1].rstrip("]")
            value = [value] * int(count) if count else []
        setattr(message, key, value)
    return message


def test_actual_telemetry_command_and_apply_callers_preserve_original_gates(transport, monkeypatch):
    node, rows = telemetry_caller(transport, monkeypatch)
    command = synthetic_message("NetCommand")
    command.raw_control, command.acceleration = [1.0500000000000003, -0.0], [1.05, -0.0]
    command.qualified, command.history_epoch = False, -1
    command.source_actuator_metadata_present, command.source_actuator_metadata_schema_version = True, 3
    command.source_reference_pre_valid, command.source_reference_pre_epoch_ns = True, E
    command.source_servo_reference_pre = [0.0007, -0.0003]
    node.command(0, "net_command", command)
    logged = rows[-1][2]
    assert rows[-1][:2] == ("command", 0) and logged["qualified"] is False and logged["history_epoch"] == -1
    assert logged["raw_control"] == command.raw_control and logged["net"] == command.acceleration
    assert logged["source_actuator_metadata_present"] is True and logged["source_servo_reference_pre"] == command.source_servo_reference_pre
    report = synthetic_message("ExecutionReport")
    report.valid, report.original_qualified, report.complete = True, False, False
    report.source_actuator_metadata_present, report.source_reference_pre_valid = True, True
    report.source_reference_pre_epoch_ns, report.source_servo_reference_pre = E, [0.0007, -0.0003]
    report.apply_reference_pre_valid, report.apply_reference_pre_epoch_ns = True, E + 1_000_000
    report.apply_servo_reference_pre, report.apply_servo_reference_initial = [0.00175, -0.0003], [0.00008, 0.00001]
    report.apply_reference_reset_observed = True
    node.execution_report(0, report)
    logged = rows[-1][2]
    assert rows[-1][:2] == ("execution_report", 0) and logged["valid"] is True
    assert logged["original_qualified"] is False and logged["source_apply_memory_bound"] is False
    assert logged["apply_reference_reset_observed"] is True
    assert logged["apply_servo_reference_pre"] != logged["apply_servo_reference_initial"]
    assert logged["plant_model_version"] == 0 and logged["pointwise_supported"] is False
