"""Meaningful contract tests without requiring a running DDS graph."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.runtime import (
    BoundedNoise,
    LocalFilter,
    ScenarioPolicy,
    StampJoin,
    build_filter,
    load_config,
    make_policy,
    pair_priorities,
    quantize_rest,
    resolve_config,
)

from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize("name", ["exp1", "exp3"])
def test_local_qp_matches_existing_full_filter(name):
    config = load_config(CONFIG / f"{name}.json")
    policy = ScenarioPolicy(config)
    states = [State(*s) for s in config["scenario"]["initial_states"]]
    modes, refs, _ = policy.step(states, 1.0)
    priority = 0.75 if name == "exp3" else 0.5
    locals_ = [LocalFilter(config, i) for i in range(2)]
    from python_sim.benchmarks.nominal import nominal_net_acceleration

    c = locals_[0].controller
    nominal = [
        drive.raw_control(s.nu, nominal_net_acceleration(s, ref, policy.nominal))
        for s, drive, ref in zip(states, c.drives, refs, strict=True)
    ]
    expected = c.filter(states, modes, nominal, refs, {(0, 1): priority})
    for i, local in enumerate(locals_):
        calls = []
        original = local.controller.solver.solve

        def counted(*args, calls=calls, original=original, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        local.controller.solver.solve = counted
        net, metrics = local.solve(states, modes, refs, priority)
        assert len(calls) >= 1 and len(calls) % 2 == 1
        np.testing.assert_allclose(
            net, c.drives[i].net_acceleration(states[i], expected.solutions[i].control), atol=1e-11
        )
        assert metrics["tier"] == expected.solutions[i].tier


def test_noisy_negative_wall_observation_is_finite():
    config = load_config(CONFIG / "exp1.json")
    local = LocalFilter(config, 0)
    states = [State(-2, -0.39, 0), State(2, 0.345, np.pi)]
    net, metrics = local.solve(states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)), 0.5)
    assert metrics["wall_h"] < 0
    assert np.isfinite(net).all()
    assert max(abs(net)) <= 1.5 + 1e-10


def test_snapshot_join_does_not_mix_epochs_or_replay():
    join = StampJoin(capacity=2)
    a, b = State(0, 0, 0), State(1, 0, 0)
    assert join.add(0, 20, a) is None
    assert join.add(1, 40, b) is None
    assert join.add(1, 20, b) == [a, b]
    assert join.add(0, 20, a) is None
    assert join.add(0, 40, a) == [a, b]
    for stamp in range(41, 100):
        join.add(0, stamp, a)
    assert len(join.pending) == 2


def test_noise_bounds_and_shared_seed():
    models = [BoundedNoise(9, 0.03, np.deg2rad(1.5), -0.02) for _ in range(2)]
    states = [State(0, 0, 0), State(1, 1, 0)]
    for _ in range(100):
        first, second = [model.apply(states) for model in models]
        assert first == second
        for raw, observed in zip(states, first, strict=True):
            assert np.linalg.norm(raw.q[:2] - observed.q[:2]) <= 0.03 + 1e-15
            assert abs(observed.theta) <= np.deg2rad(1.5)
            assert raw.v == observed.v
    with pytest.raises(ValueError):
        BoundedNoise(position_bound=0.01, bias_y=0.02)


def test_rest_resolution_keeps_raw_truth_and_bounds_observation_error():
    original = State(0, 0, 0, -0.0008, 0.0007)
    observed = quantize_rest([original], 0.001)[0]
    assert observed.v == observed.omega == 0
    assert original.v == -0.0008
    assert max(abs(observed.nu - original.nu)) <= 0.001
    moving = State(0, 0, 0, 0.002, -0.003)
    assert quantize_rest([moving], 0.001)[0] == moving


def test_motor_zero_crossing_uses_existing_signed_stop_domain():
    config = load_config(CONFIG / "exp1.json")
    policy = ScenarioPolicy(config)
    states = [State(-2, -0.345, 0, -0.003), State(2, 0.345, np.pi)]
    modes, references, _ = policy.step(states, 1.0)
    assert modes[0] == MotionMode.YIELD_REV_STOP
    assert policy.modes[0] == MotionMode.CRUISE
    assert np.all(references[0] == 0)
    net, _ = LocalFilter(config, 0).solve(states, modes, references, 0.5)
    assert net[0] >= 0


FULL_METHODS = (
    "full_v3_core",
    "full_rollback_core",
    "full_rollback_local",
    "full_sampled_core",
    "full_sampled_local",
    "full_route_core",
    "full_sampled_route_core",
)


def named_configuration(method, *, rho=0.0, name="exp1"):

    config = load_config(CONFIG / f"{name}.json")
    config["method"] = {"name": method, **deepcopy(METHOD_FIXTURES[method])}
    config["common"]["clearance_budget"] = {
        "delta_req_m": 0.02,
        "delta_num_wall_m": 0.0005,
        "delta_num_pair_m": 0.0007,
        "rho_m": rho,
    }
    return config


def assert_rows_equal(actual, expected):
    assert [row.label for row in actual] == [row.label for row in expected]
    np.testing.assert_allclose([row.normal for row in actual], [row.normal for row in expected])
    np.testing.assert_allclose([row.offset for row in actual], [row.offset for row in expected])


@pytest.mark.parametrize("name", ["exp1", "exp3", "exp3_cascade"])
def test_unnamed_configs_retain_the_original_constructor_path(name):
    from python_sim.benchmarks.stage_one import make_filter
    from python_sim.benchmarks.world import CorridorWorld

    config = load_config(CONFIG / f"{name}.json")
    original = deepcopy(config)
    actual = build_filter(config)
    expected = make_filter(
        config["common"],
        CorridorWorld(**config["scenario"]["world"]),
        count=len(config["scenario"]["initial_states"]),
        static_capability_domain=True,
        corner_wall_cbf=True,
        keep_separation_branch=True,
    )
    assert config == original
    assert "method" not in config
    assert actual.prefer_sat is True
    assert actual.wall_sampling == expected.wall_sampling
    assert actual.geometry == expected.geometry
    states = [State(*row) for row in config["scenario"]["initial_states"]]
    modes = [MotionMode.CRUISE] * len(states)
    priority = pair_priorities(config)
    actual_rows = actual.constraints(states, modes, priority)
    expected_rows = expected.constraints(states, modes, priority)
    for rows_a, rows_b in zip(actual_rows.rows, expected_rows.rows, strict=True):
        assert_rows_equal(rows_a, rows_b)


@pytest.mark.parametrize("method", FULL_METHODS)
@pytest.mark.parametrize("phase", ["rest", "moving", "braking", "held"])
def test_named_local_filter_matches_the_actual_fleet_method(method, phase):
    from python_sim.benchmarks.fleet import make_controller, method_options
    from python_sim.benchmarks.nominal import nominal_net_acceleration
    from python_sim.benchmarks.world import CorridorWorld

    config = named_configuration(method)
    before = deepcopy(config)
    states = [State(-0.75, -0.345, 0), State(0.75, 0.345, np.pi)]
    modes = [MotionMode.CRUISE] * 2
    if phase == "moving":
        states = [State(s.x, s.y, s.theta, 0.15, 0.02) for s in states]
    elif phase == "braking":
        states = [State(s.x, s.y, s.theta, 0.1, -0.02) for s in states]
        modes = [MotionMode.YIELD_BRAKE] * 2
    elif phase == "held":
        modes = [MotionMode.YIELD_HOLD] * 2
    references = np.array([[0.25, 0.01], [0.22, -0.01]])
    if phase in ("braking", "held"):
        references[:] = 0
    expected = make_controller(
        config["common"],
        CorridorWorld(**config["scenario"]["world"]),
        2,
        method_options(config["method"]),
    )
    local = LocalFilter(config, 0)
    assert config == before
    assert local.controller.geometry == expected.geometry
    assert local.controller.wall_sampling == expected.wall_sampling
    assert local.controller.prefer_sat == expected.prefer_sat
    assert local.controller.sampled_separation == expected.sampled_separation
    assert local.controller.neighbor_radius == expected.neighbor_radius
    nominal = [
        drive.raw_control(state.nu, nominal_net_acceleration(state, reference, local.nominal))
        for drive, state, reference in zip(expected.drives, states, references, strict=True)
    ]
    full = expected.filter(states, modes, nominal, references, {(0, 1): 0.5})
    snapshot = local.controller.constraints(states, modes, {(0, 1): 0.5}, local_index=0,
                                            nominal_controls=nominal, references=references)
    assert snapshot.selected_branches == full.selected_branches
    assert_rows_equal(snapshot.rows[0], full.rows[0])
    net, metrics = local.solve(states, modes, references, 0.5)
    np.testing.assert_allclose(
        net, expected.drives[0].net_acceleration(states[0], full.solutions[0].control), atol=1e-10
    )
    assert metrics["tier"] == full.solutions[0].tier
    assert metrics["method"] == method
    assert metrics["method_options"] == method_options(config["method"])
    assert metrics["filter_options"]["sampled_separation"] == expected.sampled_separation
    assert metrics["filter_options"]["wall_sampling"]["reserve"] == 0.0005
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("rho", [0.0, 0.005, 0.03])
def test_deployable_budget_keeps_the_real_audit_line_and_never_returns_rho(tmp_path, rho):
    config = named_configuration("full_sampled_route_core", rho=rho)
    before = deepcopy(config)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    resolved = load_config(path)
    assert config == before
    assert resolved["common"]["geometry"]["wall_clearance"] == pytest.approx(0.0205 + rho)
    assert resolved["common"]["geometry"]["pair_clearance"] == pytest.approx(0.0207 + 2 * rho)
    assert resolved["common"]["required_clearance_m"] == 0.02
    assert resolve_config(resolved) == resolved
    local = LocalFilter(config, 0)
    _, metrics = local.solve(
        [State(-2, -0.345, 0), State(2, 0.345, np.pi)],
        [MotionMode.CRUISE] * 2,
        np.zeros((2, 2)),
        0.5,
    )
    budget = metrics["clearance_budget"]
    assert budget == resolved["resolved_clearance_budget"]
    assert budget["required_wall_m"] == budget["required_pair_m"] == 0.02
    assert budget["rho_m"] == rho
    assert budget["wall_sampling_reserve_m"] == local.controller.wall_sampling.reserve == 0.0005
    assert budget["pair_sampling_reserve_m"] == local.controller.pair_sampling_reserve == 0.0007
    assert (
        local.controller.geometry.wall_clearance
        - local.controller.wall_sampling.reserve
        - budget["required_wall_m"]
    ) == pytest.approx(rho)
    assert (
        local.controller.geometry.pair_clearance
        - local.controller.pair_sampling_reserve
        - budget["required_pair_m"]
    ) == pytest.approx(2 * rho)


def test_resolved_metadata_is_recomputed_after_a_configuration_change():
    config = resolve_config(named_configuration("full_sampled_core", rho=0.01))
    config["resolved_clearance_budget"]["rho_m"] = 10.0
    config["resolved_method_options"]["sampled_separation"] = False
    resolved = resolve_config(config)
    assert resolved["resolved_clearance_budget"]["rho_m"] == 0.01
    assert resolved["resolved_method_options"]["sampled_separation"] is True
    del config["method"]
    resolved = resolve_config(config)
    assert "resolved_method_options" not in resolved
    assert build_filter(resolved).sampled_separation is False
    assert make_policy(resolved) is not None


def test_sampled_three_robot_local_solver_keeps_other_pairs_in_its_common_support():
    config = named_configuration("full_sampled_core", name="exp3_cascade")
    config["scenario"]["world"]["width"] = 3.0
    states = [State(0, 0, 0, 0.3), State(1.4, 0, np.pi, 0.3), State(-1.3, 0, 0, 0.4)]
    modes, references = [MotionMode.CRUISE] * 3, np.zeros((3, 2))
    local = LocalFilter(config, 2)
    priority = pair_priorities(config)
    full = local.controller.constraints(states, modes, priority)
    restricted = local.controller.constraints(states, modes, priority, local_index=2)
    assert set(full.pairs) == set(restricted.pairs) == {(0, 1), (0, 2), (1, 2)}
    for actual, expected in zip(restricted.rows, full.rows, strict=True):
        assert_rows_equal(actual, expected)
    np.testing.assert_array_equal(restricted.common_feasible, full.common_feasible)
    calls = []
    original = local.controller.solver.solve

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    local.controller.solver.solve = counted
    net, metrics = local.solve(states, modes, references, 0.5)
    assert len(calls) > 1 and len(calls) % 2 == 1
    assert np.isfinite(net).all() and metrics["algebraic_feasible"]


@pytest.mark.parametrize(
    "declaration, message",
    [
        ({"name": "missing"}, "Unknown method preset"),
        ({"name": "full_sampled_core"}, "Unknown method preset"),
        ("full_sampled_core", "exact named fleet declaration"),
        ({}, "exact named fleet declaration"),
    ],
)
def test_unknown_or_incomplete_method_declarations_fail_closed(declaration, message):
    config = load_config(CONFIG / "exp1.json")
    config["method"] = declaration
    with pytest.raises(ValueError, match=message):
        build_filter(config)


@pytest.mark.parametrize(
    "method, message",
    [
        ("poly_cbf", "rectangle controller only"),
        ("full_revision_admission", "route admission"),
        ("full_v3_coordinated", "motion coordination"),
    ],
)
def test_other_safety_architectures_require_their_own_runtime_adapter(method, message):
    with pytest.raises(ValueError, match=message):
        build_filter(named_configuration(method))


def test_retired_guard_enable_request_is_rejected():
    config = named_configuration("full")
    config["method"]["successor_guard"] = True
    with pytest.raises(ValueError, match="successor_guard is retired"):
        build_filter(config)


@pytest.mark.parametrize("method", ["full_rollback_core", "full_sampled_core", "full_route_core"])
def test_legacy_task_policy_cannot_silently_ignore_named_reference_auxiliaries(method):
    config = named_configuration(method)
    assert build_filter(config) is not None
    with pytest.raises(ValueError, match="does not implement declared options"):
        make_policy(config)
    with pytest.raises(ValueError, match="does not implement declared options"):
        ScenarioPolicy(config)


@pytest.mark.parametrize(
    "method",
    ["full_terminal_core", "full_sampled_terminal_core", "full_sampled_route_terminal_core"],
)
def test_terminal_braking_aliases_require_a_compatible_physical_task_policy(method):
    config = named_configuration(method)
    assert resolve_config(config)["resolved_method_options"]["terminal_feasible_braking"]
    assert build_filter(config) is not None
    with pytest.raises(ValueError, match="terminal_feasible_braking"):
        make_policy(config)
    with pytest.raises(ValueError, match="terminal_feasible_braking"):
        ScenarioPolicy(config)
