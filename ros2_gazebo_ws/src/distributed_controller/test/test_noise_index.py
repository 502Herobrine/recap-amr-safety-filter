"""Shared source-clock disturbances, without DDS or physical performance claims."""

import importlib.util
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from distributed_controller import calibration
from distributed_controller.runtime import BoundedNoise, build_filter, quantize_rest

from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle

PACKAGE = Path(__file__).resolve().parents[1]
BOUNDS = (0.03, math.radians(1.5), -0.02)


def indexed(seed=7):
    return BoundedNoise(seed, *BOUNDS, mode=BoundedNoise.INDEXED)


def arrays(states):
    return np.array([s.as_array() for s in states])


def test_legacy_default_replays_the_historical_draw_order():
    states = [
        State(0.125, -0.375, math.pi - 0.007, 0.12, -0.03),
        State(-0.375, 0.125, -math.pi + 0.007, -0.12, 0.03),
    ]
    golden = np.array(
        [
            [
                [0.11697163064017123, -0.39257150092921, 3.120138312963674, 0.12, -0.03],
                [-0.3684389512244333, 0.1164345302269209, -3.1385424297064137, -0.12, 0.03],
            ],
            [
                [0.1293048574555431, -0.3924906743091582, 3.1311512826999106, 0.12, -0.03],
                [-0.38127395370292566, 0.09566337604744635, -3.1222843867680665, -0.12, 0.03],
            ],
            [
                [0.12452367762807666, -0.36977672589250565, -3.1413825391957135, 0.12, -0.03],
                [-0.37222219473024615, 0.09842568941493894, -3.1224410674148126, -0.12, 0.03],
            ],
        ]
    )
    for model in (BoundedNoise(9, *BOUNDS), BoundedNoise(9, *BOUNDS, mode=BoundedNoise.LEGACY)):
        actual = np.array([arrays(model.apply(states)) for _ in range(3)])
        np.testing.assert_array_equal(actual, golden)


def test_indexed_v1_known_answer_preserves_the_declared_index_schema():
    observed = indexed().apply(
        [State(0, 0, 0)], source_epoch_ns=1_700_000_000_123_456_789, robot_ids=[3]
    )
    np.testing.assert_array_equal(
        arrays(observed),
        [[0.000837869443123764, -0.029988297297383847, 0.018435376382663817, 0, 0]],
    )


def test_same_epoch_survives_repeats_drops_method_order_and_one_ns_differences():
    epochs = [2**53 + 101, 2**53 + 102, 2**53 + 120_000_101, 2**53 + 220_000_101]
    states, ids = [State(0, 0, 0)] * 3, [0, 9, 2**32 + 9]
    dense, sparse = indexed(), indexed()
    expected = {
        epoch: arrays(dense.apply(states, source_epoch_ns=epoch, robot_ids=ids)) for epoch in epochs
    }
    # A slow method sees fewer epochs, repeats one, and changes its callback order.
    for epoch in (epochs[-1], epochs[1], epochs[-1], epochs[0]):
        np.testing.assert_array_equal(
            arrays(sparse.apply(states, source_epoch_ns=epoch, robot_ids=ids)), expected[epoch]
        )
    assert not np.array_equal(expected[epochs[0]], expected[epochs[1]])
    assert not np.array_equal(expected[epochs[0]][1], expected[epochs[0]][2])
    assert not np.array_equal(
        expected[epochs[0]],
        arrays(indexed(8).apply(states, source_epoch_ns=epochs[0], robot_ids=ids)),
    )


def test_robot_identity_survives_batch_reordering_and_single_robot_calls():
    states, ids, epoch = [State(0, 0, 0)] * 3, [4, 0, 11], 8_765_432_109_876_543_210
    model = indexed()
    expected = arrays(model.apply(states, source_epoch_ns=epoch, robot_ids=ids))
    np.testing.assert_array_equal(
        arrays(model.apply(states, source_epoch_ns=epoch, robot_ids=list(reversed(ids)))),
        expected[::-1],
    )
    for i, robot in enumerate(ids):
        np.testing.assert_array_equal(
            arrays(model.apply(states[:1], source_epoch_ns=epoch, robot_ids=[robot]))[0],
            expected[i],
        )


@pytest.mark.parametrize("mode", [BoundedNoise.LEGACY, BoundedNoise.INDEXED])
def test_noise_respects_norm_wrapped_yaw_and_velocity_bounds(mode):
    states = [
        State(0.1, 0.2, math.pi - 1e-4, -0.12, 0.03),
        State(-0.1, -0.2, -math.pi + 1e-4, 0.12, -0.03),
    ]
    original = arrays(states)
    model = BoundedNoise(11, *BOUNDS, mode=mode)
    for epoch in range(100):
        tags = {"source_epoch_ns": epoch, "robot_ids": [0, 1]} if mode == model.INDEXED else {}
        observed = model.apply(states, **tags)
        for state, measured in zip(states, observed, strict=True):
            assert np.linalg.norm(measured.q[:2] - state.q[:2]) <= BOUNDS[0] + 1e-15
            assert abs(wrap_angle(measured.theta - state.theta)) <= BOUNDS[1] + 1e-15
            np.testing.assert_array_equal(measured.nu, state.nu)
    np.testing.assert_array_equal(arrays(states), original)


def test_zero_bounds_preserve_pose_after_wrapping_and_bias_stays_in_the_position_ball():
    state = State(1, 2, 0.1, 0.2, -0.1)
    model = BoundedNoise(0, mode=BoundedNoise.INDEXED)
    expected = State(state.x, state.y, wrap_angle(state.theta), state.v, state.omega)
    assert model.apply([state], source_epoch_ns=0, robot_ids=[0]) == [expected]
    biased = BoundedNoise(0, 0.03, 0, 0.03, mode=BoundedNoise.INDEXED)
    for epoch in range(30):
        observed = biased.apply([state], source_epoch_ns=epoch, robot_ids=[0])[0]
        assert np.linalg.norm(observed.q[:2] - state.q[:2]) <= 0.03 + 1e-15
        assert observed.theta == wrap_angle(state.theta)


@pytest.mark.parametrize("invalid", [None, True, np.bool_(False), 1.0, -1, "1", np.nan])
def test_indexed_mode_rejects_ambiguous_source_epochs(invalid):
    with pytest.raises(ValueError, match="source_epoch_ns must be a nonnegative integer"):
        indexed().apply([State(0, 0, 0)], source_epoch_ns=invalid, robot_ids=[0])


@pytest.mark.parametrize("invalid", [True, np.bool_(True), 1.0, -1, "1", None])
def test_indexed_mode_rejects_ambiguous_robot_ids_and_seeds(invalid):
    with pytest.raises(ValueError, match="robot_id must be a nonnegative integer"):
        indexed().apply([State(0, 0, 0)], source_epoch_ns=1, robot_ids=[invalid])
    with pytest.raises(ValueError, match="seed must be a nonnegative integer"):
        indexed(invalid)


def test_numpy_integer_indices_match_python_integer_indices():
    state = State(0, 0, 0)
    np.testing.assert_array_equal(
        arrays(
            indexed(np.int64(7)).apply(
                [state], source_epoch_ns=np.uint64(2**63), robot_ids=[np.int64(4)]
            )
        ),
        arrays(indexed(7).apply([state], source_epoch_ns=2**63, robot_ids=[4])),
    )


def test_indexed_mode_requires_explicit_unambiguous_ids_and_legacy_rejects_tags():
    model, state = indexed(), State(0, 0, 0)
    with pytest.raises(ValueError, match="explicit robot_ids"):
        model.apply([state], source_epoch_ns=1)
    for ids in ([], [0, 1], [0, 0]):
        with pytest.raises(ValueError, match="one distinct ID per state"):
            model.apply(
                [state] if ids != [0, 0] else [state, state], source_epoch_ns=1, robot_ids=ids
            )
    with pytest.raises(ValueError, match="require noise mode"):
        BoundedNoise(7).apply([state], source_epoch_ns=1, robot_ids=[0])
    with pytest.raises(ValueError, match="Unknown observation noise mode"):
        BoundedNoise(mode="unrecorded_index_scheme")


@pytest.fixture
def scenario_module(monkeypatch):
    """Only transport objects are stubbed; use the real join and noise code."""

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    class Node:
        def __init__(self, _name):
            self.context, self.now_ns = object(), 0

        def create_publisher(self, *_args):
            return Publisher()

        def create_subscription(self, *_args):
            return None

        def create_timer(self, *_args):
            return None

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=self.now_ns))

        def get_logger(self):
            return SimpleNamespace(error=lambda *_: None)

    class Policy:
        completed, automaton = [False, False], None

        def step(self, states, _stamp):
            return [MotionMode.CRUISE] * len(states), np.zeros((len(states), 2)), False

    def module(name, **members):
        stub = ModuleType(name)
        for key, value in members.items():
            setattr(stub, key, value)
        monkeypatch.setitem(sys.modules, name, stub)

    module("rclpy", ok=lambda **_: True)
    module("rclpy.node", Node=Node)
    module(
        "rclpy.qos",
        DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1),
        QoSProfile=lambda **kwargs: kwargs,
        qos_profile_sensor_data=object(),
    )
    module("amr_interfaces.msg", FleetObservation=SimpleNamespace)
    module("nav_msgs.msg", Odometry=SimpleNamespace)
    module("std_msgs.msg", Bool=SimpleNamespace, String=SimpleNamespace)
    module(
        "distributed_controller.ros_support",
        init_ros=lambda: None,
        spin_node=lambda _: None,
        odom_state=lambda msg: msg.state,
        parameter=lambda _node, _name, default, _description: default,
        stamp_ns=lambda stamp: stamp.sec * 1_000_000_000 + stamp.nanosec,
    )
    spec = importlib.util.spec_from_file_location(
        "distributed_controller._scenario_noise_test",
        PACKAGE / "distributed_controller/scenario_node.py",
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    monkeypatch.setattr(result, "make_policy", lambda _: Policy())
    return result


def make_scenario(module, tmp_path, mode, *, origin=0, start=3.0):
    config = json.loads((PACKAGE / "config/exp1.json").read_text())
    config["observation"].update(
        noise_mode=mode,
        source_clock_origin_ns=origin,
        start_after_s=start,
        position_error_m=BOUNDS[0],
        yaw_error_rad=BOUNDS[1],
        bias_y_m=BOUNDS[2],
    )
    module.load_config = lambda _: deepcopy(config)
    node = module.ScenarioNode()
    node.ready = [True] * node.count
    return node


def feed(node, epoch, *, order=(0, 1)):
    node.now_ns = epoch
    states = [State(-3, -0.345, 0, 0.12, 0.01), State(3, 0.345, math.pi, 0.12, 0.01)]
    header = SimpleNamespace(stamp=SimpleNamespace(sec=epoch // 10**9, nanosec=epoch % 10**9))
    for robot in order:
        node.receive(robot, SimpleNamespace(header=header, state=states[robot]))
    assert node.fault is None
    return node.publisher.messages[-1]


def test_source_clock_onset_and_recorded_index_survive_missing_first_epochs(
    scenario_module, tmp_path
):
    origin = 2**53 + 123
    dense = make_scenario(scenario_module, tmp_path, BoundedNoise.INDEXED, origin=origin)
    sparse = make_scenario(scenario_module, tmp_path, BoundedNoise.INDEXED, origin=origin)
    clean = feed(dense, origin + 2_999_999_999)
    assert not clean.noise_active
    at_onset = feed(dense, origin + 3_000_000_000, order=(1, 0))
    assert at_onset.noise_active
    for epoch in (origin + 4_000_000_000, origin + 5_000_000_000):
        first, second = feed(dense, epoch), feed(sparse, epoch, order=(1, 0))
        assert first.noise_active and second.noise_active
        np.testing.assert_array_equal(first.states, second.states)
        event = json.loads(sparse.events.messages[-1].data)["noise_index"]
        assert event == {
            "mode": BoundedNoise.INDEXED,
            "seed": 0,
            "robot_ids": [0, 1],
            "source_epoch_ns": epoch,
            "source_clock_origin_ns": origin,
            "onset_ns": origin + 3_000_000_000,
            "active": True,
        }
        truth = [State(-3, -0.345, 0, 0.12, 0.01), State(3, 0.345, math.pi, 0.12, 0.01)]
        expected = quantize_rest(
            indexed(0).apply(truth, source_epoch_ns=epoch, robot_ids=[0, 1]), 0.001
        )
        np.testing.assert_array_equal(first.states, arrays(expected).ravel())


def test_legacy_onset_retains_first_received_epoch_semantics(scenario_module, tmp_path):
    node = make_scenario(scenario_module, tmp_path, BoundedNoise.LEGACY, origin=123)
    assert not feed(node, 4_000_000_000).noise_active
    assert not feed(node, 6_999_999_999).noise_active
    assert feed(node, 7_000_000_000).noise_active
    assert "noise_index" not in json.loads(node.events.messages[-1].data)


@pytest.mark.parametrize("mode", [BoundedNoise.INDEXED, BoundedNoise.LEGACY])
def test_unfinished_scenario_keeps_observations_through_observer_endpoint(
    scenario_module, tmp_path, mode
):
    from distributed_controller.stage3_diagnostic import HORIZON_NS, PhysicsRecords

    node = make_scenario(scenario_module, tmp_path, mode)
    first = 160_000_000  # r8 readiness offset from the indexed noise origin zero.
    feed(node, first)
    assert node.started_at == first
    observer = PhysicsRecords()
    endpoint = first + HORIZON_NS
    observer.latest = (endpoint, [])
    observer.task_start(first)
    assert observer.timeout
    assert node.config["scenario"]["max_time"] == HORIZON_NS * 1e-9 == 90
    feed(node, 90_000_000_000)
    at_endpoint = feed(node, endpoint)
    assert at_endpoint.header.stamp.sec == 90
    if mode == BoundedNoise.INDEXED:
        event = json.loads(node.events.messages[-1].data)["noise_index"]
        assert event["source_clock_origin_ns"] == 0
        assert event["onset_ns"] == 3_000_000_000
        assert event["source_epoch_ns"] == endpoint
    delivered = len(node.publisher.messages)
    stamp = endpoint + 20_000_000
    node.now_ns = stamp
    header = SimpleNamespace(stamp=SimpleNamespace(sec=stamp // 10**9, nanosec=stamp % 10**9))
    for robot in (0, 1):
        node.receive(robot, SimpleNamespace(header=header, state=State(0, 0, 0)))
    assert node.fault == "Experiment reached the configured simulation time limit"
    assert len(node.publisher.messages) == delivered


def test_blackout_and_noise_share_the_declared_task_origin_after_late_readiness(
    scenario_module, tmp_path
):
    origin = 2_000_000_000
    node = make_scenario(scenario_module, tmp_path, BoundedNoise.INDEXED, origin=origin)
    node.config["runtime"]["observation_blackout"] = {"after_s": 5., "duration_s": 1.}
    assert feed(node, origin + 4_000_000_000).noise_active
    delivered = len(node.publisher.messages)
    feed(node, origin + 5_500_000_000)
    assert node.blackout_active
    assert len(node.publisher.messages) == delivered
    feed(node, origin + 6_000_000_000)
    assert not node.blackout_active
    assert len(node.publisher.messages) == delivered + 1


@pytest.mark.parametrize("invalid", [-1, 0.0, True])
def test_source_clock_origin_requires_an_integer(scenario_module, tmp_path, invalid):
    with pytest.raises(ValueError, match="source_clock_origin_ns must be a nonnegative integer"):
        make_scenario(scenario_module, tmp_path, BoundedNoise.INDEXED, origin=invalid)


@pytest.fixture
def synthetic_identification(tmp_path):
    """Fabricated 1 ms traces for interface tests; no physical validation."""
    config = json.loads((PACKAGE / "config/exp1.json").read_text())
    config["observation"].update(noise_mode=BoundedNoise.INDEXED, source_clock_origin_ns=0, seed=41)
    (tmp_path / "manifest.json").write_text(json.dumps({"config": config}))
    epochs = np.arange(101, dtype=np.int64) * 1_000_000
    names = "stamp_ns,x,y,z,qx,qy,qz,qw,v,omega,a,alpha"
    truth = []
    for robot in range(2):
        data = np.zeros((len(epochs), 12))
        data[:, 0], data[:, 1], data[:, 2] = (
            epochs,
            -3 if robot == 0 else 3,
            -0.345 if robot == 0 else 0.345,
        )
        data[:, 7 if robot == 0 else 6] = 1
        np.savetxt(
            tmp_path / f"amr_{robot}_physics.csv", data, delimiter=",", header=names, comments=""
        )
        truth.append(State(data[0, 1], data[0, 2], 0 if robot == 0 else math.pi))
    recorded = arrays(truth)
    recorded[:, 1] += 0.017
    observations = [
        {"kind": "observation", "stamp_ns": epoch, "states": recorded.ravel().tolist()}
        for epoch in (0, 20_000_000, 40_000_000, 60_000_000)
    ]
    (tmp_path / "telemetry.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in observations)
    )
    return tmp_path


def test_calibration_stride_keeps_the_same_noise_at_shared_source_epochs(
    synthetic_identification, monkeypatch
):
    original, captured = BoundedNoise.apply, {}

    def capture(self, states, **kwargs):
        observed = original(self, states, **kwargs)
        captured[kwargs["source_epoch_ns"]] = arrays(observed)
        assert kwargs["robot_ids"] == range(2)
        return observed

    monkeypatch.setattr(BoundedNoise, "apply", capture)
    full = calibration.constraint_error_measurements(synthetic_identification, stride=1)
    full_epochs = dict(captured)
    captured.clear()
    strided = calibration.constraint_error_measurements(synthetic_identification, stride=2)
    assert set(captured) == {0, 40_000_000}
    for epoch, observed in captured.items():
        np.testing.assert_array_equal(observed, full_epochs[epoch])
    assert full["compared_rows"] == 2 * strided["compared_rows"]
    assert full["noise_mode"] == BoundedNoise.INDEXED
    assert full["noise_index_fields"] == ["seed", "robot_id", "source_epoch_ns"]


def test_recorded_replay_never_draws_fresh_noise(synthetic_identification, monkeypatch):
    def reject_draw(*_args, **_kwargs):
        raise AssertionError("Recorded observations must be replayed unchanged")

    monkeypatch.setattr(BoundedNoise, "apply", reject_draw)
    first = calibration.constraint_error_measurements(
        synthetic_identification, recorded=True, noise_seed=1
    )
    second = calibration.constraint_error_measurements(
        synthetic_identification, recorded=True, noise_seed=999, noise_mode=BoundedNoise.LEGACY
    )
    assert first == second
    assert first["noise_seed"] == 41
    assert first["noise_mode"] == BoundedNoise.INDEXED
    assert first["observation_source"] == "recorded"
    assert first["drift_error"] > 0


def test_calibration_wall_kernel_uses_current_signature_and_permanent_python_rows(
    synthetic_identification, monkeypatch
):
    from python_sim.core import _jit_geometry
    from python_sim.core.smooth_sat_cbf import Wall, corner_wall_constraints

    config = json.loads((synthetic_identification / "manifest.json").read_text())["config"]
    controller = build_filter(config)
    original, calls = _jit_geometry.fast_corner_wall_rows, []

    def check_rows(*args):
        assert len(args) == 10
        assert args[8] is False
        assert args[9].shape == (9,)
        assert args[9][0] == controller.wall_sampling.dt
        assert args[9][1] == controller.wall_sampling.dt_sub
        actual = original(*args)
        state = State(*args[0], *args[1])
        wall = Wall(args[4][0, :2], args[4][0, 2])
        expected = corner_wall_constraints(
            state,
            controller.drives[0],
            wall,
            controller.shapes[0],
            controller.geometry,
            controller.braking,
            0.0,
            controller.wall_sampling,
        )[0][:4]
        assert len(actual[0]) == 4
        np.testing.assert_allclose(actual[0], [row.normal for row in expected], atol=1e-13)
        np.testing.assert_allclose(actual[1], [row.offset for row in expected], atol=1e-12)
        calls.append(1)
        return actual

    monkeypatch.setattr(_jit_geometry, "fast_corner_wall_rows", check_rows)
    calibration.constraint_error_measurements(synthetic_identification)
    assert len(calls) == 4 * 2 * 2 * len(controller.walls)


def test_calibration_without_a_mode_keeps_legacy_sequence(synthetic_identification, monkeypatch):
    manifest = json.loads((synthetic_identification / "manifest.json").read_text())
    manifest["config"]["observation"].pop("noise_mode")
    (synthetic_identification / "manifest.json").write_text(json.dumps(manifest))
    original, modes = BoundedNoise.apply, []

    def capture(self, states, **kwargs):
        modes.append(self.mode)
        assert kwargs == {}
        return original(self, states)

    monkeypatch.setattr(BoundedNoise, "apply", capture)
    result = calibration.constraint_error_measurements(synthetic_identification)
    assert modes == [BoundedNoise.LEGACY] * 4
    assert result["noise_mode"] == BoundedNoise.LEGACY
    assert result["noise_index_fields"] is None
