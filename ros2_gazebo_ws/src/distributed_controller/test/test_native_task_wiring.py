"""Base fleet task and source-clock/noise wiring, with explicit candidate scope."""

import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest
from distributed_controller.fleet_policy import FleetTaskPolicy, TaskView
from distributed_controller.native_runtime import CONTROL_NS, PLANNING_NS, SourceEpochError
from distributed_controller.native_session import NativeTaskSession, load_native_task_config
from distributed_controller.runtime import BoundedNoise, declared_method_options
from native_task_fixture import ORIGIN, configuration, fake_dmpc_factory, save_case, source_states

from python_sim.benchmarks.fleet import fleet_nominal, make_controller, resolve_priorities
from python_sim.benchmarks.nominal import (
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    lane_directions,
    route_targets,
)
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State


def test_task_is_immutable_and_exports_only_the_seven_native_dmpc_fields():
    config = configuration("dmpc", routes=True)
    original = deepcopy(config)
    task = TaskView.from_config(config, source_clock_origin_ns=ORIGIN)
    exported = task.to_dmpc_task()
    assert set(exported) == {
        "starts",
        "goals",
        "routes",
        "route_classes",
        "lanes",
        "switch_m",
        "cruise_speed",
    }
    assert config == original
    config["scenario"]["goals"][0][0] = 99
    exported["routes"][0][0][0] = 88
    exported["lanes"]["wide_offset"] = 77
    assert task.to_dmpc_task()["goals"][0][0] == 1.5
    assert task.to_dmpc_task()["routes"][0][0][0] == -0.5
    with pytest.raises(FrozenInstanceError):
        task.cruise_speed = 9
    assert task.to_dict()["required_clearance_m"] == 0.020
    assert task.max_time_ns == 90_000_000_000
    save_case(
        "fixed_task_view",
        {"config": original, "task": task.to_dict(), "physics": False},
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_protocol", "legacy_exp1"),
        ("passing_lane_offset", 0.38),
        ("circulation", False),
        ("starts", [[9, 0], [1.5, 0.4]]),
        ("source_clock_origin_ns", ORIGIN + CONTROL_NS),
        ("cruise_speed", 0.61),
        ("max_time", 90.001),
        ("waypoint_switch_m", 0),
        ("terminal_recovery", {"enabled": True}),
        ("drive_overrides", [{}, {}]),
        ("route_classes", [["narrow"], ["wide"]]),
        ("peer_circulation", 1),
    ],
)
def test_task_rejects_ambiguous_or_changed_common_inputs(field, value):
    config = configuration()
    config["scenario"][field] = value
    with pytest.raises(ValueError):
        TaskView.from_config(config, source_clock_origin_ns=ORIGIN)


@pytest.mark.parametrize(
    "change",
    ["audit_15mm", "legacy_audit_20_5mm", "period", "lane_ramp", "lane_bool", "route_zero"],
)
def test_task_rejects_audit_clock_and_route_contract_defects(change):
    config = configuration(routes=True)
    if change == "audit_15mm":
        config["common"]["required_clearance_m"] = 0.015
    elif change == "legacy_audit_20_5mm":
        del config["common"]["required_clearance_m"]
    elif change == "period":
        config["common"]["stopping"]["dt"] = 0.01
    elif change == "lane_ramp":
        config["scenario"]["route_lanes"]["ramp_m"] = 0
    elif change == "lane_bool":
        config["scenario"]["route_lanes"]["wide_circulation"] = 1
    else:
        config["scenario"]["routes"][0][0] = [-1.5, -0.4]
    with pytest.raises(ValueError):
        TaskView.from_config(config, source_clock_origin_ns=ORIGIN)


@pytest.mark.parametrize("name", ["poly_cbf", "dmpc", "dmpc_core"])
def test_new_loader_reads_baselines_without_constructing_the_legacy_filter(
    tmp_path, monkeypatch, name
):
    from distributed_controller import runtime

    monkeypatch.setattr(
        runtime, "build_filter", lambda *args: pytest.fail("legacy filter constructed")
    )
    path = tmp_path / "common_task.json"
    config = configuration(name)
    path.write_text(json.dumps(config), encoding="utf-8")
    resolved, task = load_native_task_config(path, source_clock_origin_ns=ORIGIN)
    assert resolved["method"] == config["method"]
    assert task.cruise_speed == config["scenario"]["cruise_speed"]


def test_base_policy_matches_existing_fleet_preprocessing_across_route_and_brake_transitions():
    config = configuration("poly_cbf", routes=True)
    task = TaskView.from_config(config, source_clock_origin_ns=ORIGIN)
    policy = FleetTaskPolicy(config, task)
    controller = make_controller(
        config["common"],
        CorridorWorld(**config["scenario"]["world"]),
        2,
        declared_method_options(config["method"]),
    )
    nominal = NominalParameters(**config["common"]["nominal"])
    routes, goals, starts = task.routes, task.goals, task.starts
    indices, braking, records = [0, 0], [False, False], []
    frames = [
        source_states(config),
        (State(0.4, -0.4, 0, 0.15), State(-0.4, 0.4, np.pi, 0.15)),
        (State(1.5, -0.4, 0), State(-1.5, 0.4, np.pi)),
    ]
    for k, states in enumerate(frames):
        targets, indices = route_targets(states, goals, routes, indices, starts, task.switch_m)
        modes = []
        for i, state in enumerate(states):
            ready = indices[i] == len(routes[i]) and goal_brake_ready(
                state, goals[i], nominal, controller.stopping
            )
            braking[i] |= ready
            modes.append(
                MotionMode.YIELD_HOLD
                if braking[i] and goal_satisfied(state, goals[i], nominal)
                else MotionMode.YIELD_BRAKE
                if braking[i]
                else MotionMode.CRUISE
            )
        guidance = lane_directions(
            states,
            goals,
            routes,
            task.route_classes,
            indices,
            starts,
            task.lanes,
            nominal.lane_tracking_gain,
        )
        expected_raw, expected_refs = fleet_nominal(
            controller, states, targets, modes, nominal, task.cruise_speed, ((0, 1),), guidance
        )
        actual = policy.step(states, ORIGIN + k * CONTROL_NS)
        assert actual.route_indices == tuple(indices)
        assert actual.effective_modes == tuple(modes)
        assert actual.priorities == resolve_priorities(config["scenario"]["priorities"], 2)
        np.testing.assert_allclose(actual.raw_nominal_controls, expected_raw, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.references, expected_refs, rtol=0, atol=1e-12)
        records.append(actual.to_dict())
    assert policy.completed == (True, True) and policy.route_indices == (2, 2)
    assert len(records[-1]["task_events"]) == 4
    with pytest.raises(SourceEpochError, match="duplicate"):
        policy.step(frames[-1], ORIGIN + 2 * CONTROL_NS)
    assert policy.steps == 3
    save_case(
        "fleet_policy_reference",
        {
            "config": config,
            "records": records,
            "existing_public_policy_equivalent": True,
            "physics": False,
        },
    )


def test_raw_nominal_is_passed_atomically_without_reconstruction_from_references(monkeypatch):
    from distributed_controller import native_session

    config = configuration()
    captured = []
    raw = ((0.123, -0.456), (0.654, -0.321))
    refs = ((0.0, 0.0), (0.0, 0.0))
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    original = session.policy.step

    def override(states, epoch):
        from dataclasses import replace

        return replace(original(states, epoch), raw_nominal_controls=raw, references=refs)

    session.policy.step = override

    class Adapter:
        def solve(self, states, modes, nominal, references, priorities):
            from types import SimpleNamespace

            captured.append((nominal, references, priorities, tuple(states)))
            return SimpleNamespace(net_control=np.zeros(2))

    session.local_filters = (Adapter(), Adapter())
    step = session.observe(ORIGIN, source_states(config), ORIGIN)
    assert step.status == "native" and len(captured) == 2
    assert all(row[0] is raw and row[1] is refs for row in captured)
    assert native_session.__name__.endswith("native_session")


def test_real_full_and_poly_local_candidates_keep_exact_method_and_no_physical_claim():
    records = []
    for name in ("full_v3_core", "poly_cbf"):
        config = configuration(name)
        session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
        step = session.observe(ORIGIN, source_states(config), ORIGIN)
        assert step.status == "native" and len(step.local_steps) == 2
        assert step.candidate_net_controls is not None and not step.transport_brake_required
        assert [r.metrics["method"] for r in step.local_steps] == [name, name]
        assert all(r.metrics["implemented_upstream_auxiliaries"] == [] for r in step.local_steps)
        records.append(
            {
                "method": name,
                "policy": step.policy.to_dict(),
                "candidate_net_controls": step.candidate_net_controls,
                "raw_controls": [r.solution.control.tolist() for r in step.local_steps],
                "physics": False,
            }
        )
    save_case("actual_local_qp_candidates", {"records": records, "complete_task_executed": False})


def test_dmpc_session_calls_one_owner_once_per_source_epoch_and_preserves_raw_task(monkeypatch):
    constructed = fake_dmpc_factory(monkeypatch)
    config = configuration("dmpc")
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    steps = []
    for k in range(6):
        epoch = ORIGIN + k * CONTROL_NS
        step = session.observe(epoch, source_states(config), epoch + 1234)
        assert step.status == "native"
        steps.append(step)
        duplicate = session.observe(epoch, source_states(config), epoch + 9876)
        assert duplicate.status == "ignored_duplicate" and duplicate.candidate_net_controls is None
    assert len(constructed) == 1 and constructed[0].calls == 6 and session.policy.steps == 6
    for step, inputs in zip(steps, constructed[0].inputs, strict=True):
        np.testing.assert_array_equal(inputs["nominal"], step.policy.raw_nominal_controls)
        np.testing.assert_array_equal(inputs["references"], step.policy.references)
    assert [step.fleet_step.metrics["replanning"] for step in steps] == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    assert session.owner._task == session.task.to_dmpc_task()
    assert asdict(constructed[0].dmpc)["planning_step"] == 0.1
    assert session.config["method"] == config["method"]
    save_case(
        "synthetic_owner_session",
        {
            "source_fixture": "fake native filter; real owner and session; no OCP or physics",
            "native_calls": 6,
            "task": session.task.to_dict(),
            "native_parameters": asdict(constructed[0].dmpc),
        },
    )


@pytest.mark.parametrize("name", ["full_v3_core", "poly_cbf", "dmpc"])
def test_same_epoch_noise_and_onset_ignore_method_receive_order_and_lost_first_frame(
    monkeypatch, name
):
    fake_dmpc_factory(monkeypatch)
    config = configuration(name)
    config["observation"].update(
        {"position_error_m": 0.03, "yaw_error_rad": 0.02, "bias_y_m": -0.02}
    )
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN, seed=7)
    states = (State(-1.5, -0.4, 0, 0.0005, -0.0007), State(1.5, 0.4, np.pi, 0.15, 0))
    lost = session.observe(ORIGIN + CONTROL_NS, states, ORIGIN + CONTROL_NS)
    assert lost.status == "rejected_gap" and session.policy.steps == 0
    resume = ORIGIN + PLANNING_NS
    session.recover(resume)
    step = session.observe(resume, states, resume + 999)
    assert step.status == "native" and step.observation.noise_active
    expected = BoundedNoise(7, 0.03, 0.02, -0.02, mode=BoundedNoise.INDEXED).apply(
        states, source_epoch_ns=resume, robot_ids=(0, 1)
    )
    np.testing.assert_array_equal(
        [s.as_array() for s in step.observation.injected_states], [s.as_array() for s in expected]
    )
    assert (
        step.observation.observed_states[0].v == 0
        and step.observation.observed_states[0].omega == 0
    )
    record = step.observation.to_dict()
    assert record["noise_onset_ns"] == ORIGIN + 2 * CONTROL_NS
    assert record["rest_quantization_residual"][0][3:] == [-0.0005, 0.0007]
    assert record["source_index"] == 5 and record["observation_age_ns"] == 999
    assert session.observe(resume, states, resume + 888).status == "ignored_duplicate"
    assert session.policy.steps == 1
    save_case(
        f"indexed_session_noise_{name}", {"config": config, "record": record, "physics": False}
    )


def test_source_relative_blackout_timeout_and_receipt_age_cannot_reanchor(monkeypatch):
    fake_dmpc_factory(monkeypatch)
    config = configuration("dmpc")
    config["scenario"]["max_time"] = 0.2
    config["runtime"]["observation_blackout"] = {"after_s": 0.1, "duration_s": 0.04}
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    states = source_states(config)
    gap = session.observe(ORIGIN + CONTROL_NS, states, ORIGIN + CONTROL_NS)
    assert gap.status == "rejected_gap"
    with pytest.raises(ValueError, match="blackout"):
        session.recover(ORIGIN + PLANNING_NS)
    # Still the original max_time, even though no first observation was accepted.
    timeout = session.observe(ORIGIN + 10 * CONTROL_NS, states, ORIGIN + 10 * CONTROL_NS)
    assert timeout.status == "rejected_original_task_timeout" and session.policy.steps == 0
    with pytest.raises(ValueError, match="timed-out"):
        session.recover(ORIGIN + 15 * CONTROL_NS)
    fresh = NativeTaskSession(configuration(), source_clock_origin_ns=ORIGIN)
    expired = fresh.observe(ORIGIN, source_states(configuration()), ORIGIN + 100_000_001)
    assert expired.status == "rejected_observation_expired" and fresh.policy.steps == 0
    assert expired.transport_brake_required and expired.candidate_net_controls is None


@pytest.mark.parametrize(
    "epoch,reason",
    [(ORIGIN + 1, "off_grid"), (ORIGIN - 1, "before_origin"), (True, "invalid_epoch")],
)
def test_clock_faults_reject_before_policy_or_native(monkeypatch, epoch, reason):
    config = configuration()
    session = NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
    monkeypatch.setattr(
        session.policy, "step", lambda *args: pytest.fail("policy ran on a bad epoch")
    )
    step = session.observe(epoch, source_states(config), ORIGIN)
    assert step.status == "rejected_" + reason and step.candidate_net_controls is None
    assert not session.valid and step.transport_brake_required


@pytest.mark.parametrize(
    "name", ["full_sampled_continuation_pair_core", "poly_cbf_shared", "poly_cbf_shared_terminal"]
)
def test_unconsumed_b_and_shared_auxiliaries_still_reject_before_adapter_construction(
    monkeypatch, name
):
    from distributed_controller import native_session

    config = configuration(name)
    monkeypatch.setattr(
        native_session,
        "build_native_runtime",
        lambda *args, **kwargs: pytest.fail("unsupported native adapter constructed"),
    )
    with pytest.raises(ValueError):
        NativeTaskSession(config, source_clock_origin_ns=ORIGIN)
