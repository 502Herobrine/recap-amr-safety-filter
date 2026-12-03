"""Native control equivalence and source-clock faults, without ROS or Gazebo."""

import json
import math
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.native_runtime import (
    CONTROL_NS,
    PLANNING_NS,
    NativeDMPCOwner,
    NativeLocalFilter,
    SourceEpochError,
    StrictSourceGrid,
    build_native_runtime,
    resolve_native_config,
)
from distributed_controller.runtime import LocalFilter, declared_method_options, load_config

from python_sim.baselines.poly_cbf import PolyCBF
from python_sim.benchmarks.fleet import make_controller
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

CONFIG = Path(__file__).resolve().parents[1] / "config"
ORIGIN = 7_123_456_789


def configuration(name="dmpc"):
    config = load_config(CONFIG / "exp1.json")
    config["method"] = {"name": name, **deepcopy(METHOD_FIXTURES[name])}
    config["scenario"].update(
        {
            "world": {"x_min": -4, "x_max": 4, "width": 3},
            "initial_states": [[-1.5, -0.4, 0, 0.15, 0], [1.5, 0.4, math.pi, 0.15, 0]],
            "goals": [[1.5, -0.4, 0], [-1.5, 0.4, math.pi]],
            "cruise_speed": 0.3,
        }
    )
    return config


def fixed_task(config):
    scene = config["scenario"]
    return {
        "starts": [row[:2] for row in scene["initial_states"]],
        "goals": deepcopy(scene["goals"]),
        "routes": None,
        "route_classes": None,
        "lanes": None,
        "switch_m": 0.5,
        "cruise_speed": scene["cruise_speed"],
    }


def native_controller(config, task=None):
    controller = make_controller(
        config["common"],
        CorridorWorld(**config["scenario"]["world"]),
        2,
        declared_method_options(config["method"]),
    )
    if task is not None:
        controller.observe_task(deepcopy(task))
    return controller


def clean_json(value):
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def save_case(name, value):
    output = os.environ.get("NATIVE_ADAPTER_EVIDENCE_DIR")
    if output:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(
            json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def compare_rows(actual, expected):
    assert [(r.label, r.family) for r in actual] == [(r.label, r.family) for r in expected]
    np.testing.assert_allclose([r.normal for r in actual], [r.normal for r in expected], atol=1e-12)
    np.testing.assert_allclose([r.offset for r in actual], [r.offset for r in expected], atol=1e-12)


def compare_planner_step(step, expected, controller, states):
    from python_sim.baselines.planner_records import PlannerSolution

    assert step.status == "native" and step.result is not None
    actual = step.result
    np.testing.assert_allclose(actual.brake_inputs, expected.brake_inputs, rtol=0, atol=1e-11)
    np.testing.assert_allclose(actual.minimum_wall_h, expected.minimum_wall_h, rtol=0, atol=1e-11)
    assert all(not row for row in actual.rows)
    assert np.isnan(actual.minimum_wall_drift).all() and np.isnan(actual.minimum_wall_psi1).all()
    for i, (a, e) in enumerate(zip(actual.solutions, expected.solutions, strict=True)):
        assert isinstance(a, PlannerSolution)
        assert a.tier == e.tier
        assert a.maximum_slack == pytest.approx(e.maximum_slack, abs=1e-11)
        np.testing.assert_allclose(a.control, e.control, rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            actual.boxes[i].lower, expected.boxes[i].lower, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            actual.boxes[i].upper, expected.boxes[i].upper, rtol=0, atol=1e-12
        )
        net = controller.drives[i].net_acceleration(states[i], e.control)
        np.testing.assert_allclose(step.net_controls[i], net, rtol=0, atol=1e-11)
        assert actual.boxes[i].contains(a.control)
    assert actual.pairs.keys() == expected.pairs.keys()
    for pair in actual.pairs:
        assert actual.pairs[pair].h == pytest.approx(expected.pairs[pair].h, abs=1e-12)
        assert actual.allocations[pair].gamma_i == expected.allocations[pair].gamma_i


def planner_record(step, states):
    result = step.result
    return {
        "source_states": [s.as_array() for s in states],
        "status": step.status,
        "net_controls": step.net_controls,
        "raw_controls": None if result is None else [s.control for s in result.solutions],
        "tier": None if result is None else [s.tier for s in result.solutions],
        "maximum_slack": None if result is None else [s.maximum_slack for s in result.solutions],
        "actuator_boxes": None
        if result is None
        else [{"lower": b.lower, "upper": b.upper} for b in result.boxes],
        "metrics": step.metrics,
    }


@pytest.mark.parametrize("name", ["full_v3_core", "poly_cbf", "dmpc", "dmpc_core"])
def test_exact_factory_and_config_are_not_relabelled_or_mutated(name):
    config = configuration(name)
    before = deepcopy(config)
    options = declared_method_options(config["method"])
    assert options == METHOD_FIXTURES[name]
    options["capability_projection"] = "caller mutation"
    assert METHOD_FIXTURES[name]["capability_projection"] != "caller mutation"
    if name.startswith("dmpc"):
        adapter = build_native_runtime(
            config, task=fixed_task(config), source_clock_origin_ns=ORIGIN
        )
        assert isinstance(adapter, NativeDMPCOwner)
        assert adapter.controller.dmpc.horizon_steps == 20
        assert adapter.controller.dmpc.planning_step == 0.1
        assert adapter.controller.stopping.dt == 0.02
    else:
        adapter = build_native_runtime(config, robot_id=0)
        assert isinstance(adapter, NativeLocalFilter)
        assert (type(adapter.controller) is PolyCBF) == (name == "poly_cbf")
    assert adapter.config["method"] == before["method"]
    assert config == before


def test_pair_continuation_without_other_auxiliaries_still_needs_history_epoch_contract(
    monkeypatch,
):
    from python_sim.benchmarks import fleet

    # A test-only registered child isolates the history/epoch requirement from
    # the route/terminal features present in today's production declarations.
    name = "contract_probe_continuation_no_aux"
    options = deepcopy(METHOD_FIXTURES["full_sampled_continuation_pair_core"])
    for key in (
        "route_tangent_circulation",
        "terminal_capture",
        "terminal_recovery",
        "terminal_drift_share",
        "terminal_feasible_braking",
    ):
        if key in options:
            options[key] = False
    config = configuration("full_local_static_core")
    config["method"] = {"name": name, **options}
    before = deepcopy(config)
    assert declared_method_options(config["method"]) == options
    constructor_calls = []

    def unexpected_constructor(*args, **kwargs):
        constructor_calls.append((args, kwargs))
        raise AssertionError("Unimplemented history/epoch must reject before controller creation")

    monkeypatch.setattr(fleet, "make_controller", unexpected_constructor)
    evidence = {
        "test_only_registered_declaration": True,
        "production_parent": "full_sampled_continuation_pair_core",
        "config": config,
        "route_terminal_auxiliaries_enabled": False,
        "pair_braking_continuation_enabled": True,
        "expected_early_rejection": True,
    }
    save_case("unsupported_pair_continuation_without_auxiliaries", evidence)
    rejections = {}
    for entrypoint, call in (
        ("native_config", lambda: resolve_native_config(config)),
        ("native_builder", lambda: build_native_runtime(config, robot_id=0)),
        ("legacy_local_filter", lambda: LocalFilter(config, 0)),
    ):
        with pytest.raises(ValueError, match="pair_braking_continuation") as error:
            call()
        rejections[entrypoint] = str(error.value)
    assert not constructor_calls
    assert config == before
    evidence.update(
        {
            "early_rejections": rejections,
            "native_constructor_calls": len(constructor_calls),
            "caller_config_unchanged": True,
        }
    )
    save_case("unsupported_pair_continuation_without_auxiliaries", evidence)


@pytest.mark.parametrize(
    "name",
    ("full_local_static_core", "full_local_static_local"),
)
def test_pair_continuation_requires_unimplemented_history_epoch_and_execution_contract(
    name, monkeypatch
):
    from python_sim.benchmarks import fleet

    config = configuration(name)
    before = deepcopy(config)
    assert declared_method_options(config["method"])["pair_braking_continuation"] is True
    constructor_calls = []

    def unexpected_constructor(*args, **kwargs):
        constructor_calls.append((args, kwargs))
        raise AssertionError("Unimplemented history/epoch must reject before controller creation")

    monkeypatch.setattr(fleet, "make_controller", unexpected_constructor)
    evidence = {
        "config": config,
        "missing_contracts": [
            "immutable_pair_axis_history",
            "observation_epoch",
            "execution_contract",
        ],
        "expected_early_rejection": True,
    }
    save_case(f"unsupported_pair_continuation_{name}", evidence)
    rejections = {}
    for entrypoint, call in (
        ("native_config", lambda: resolve_native_config(config)),
        ("native_builder", lambda: build_native_runtime(config, robot_id=0)),
        ("legacy_local_filter", lambda: LocalFilter(config, 0)),
    ):
        with pytest.raises(ValueError, match="pair_braking_continuation") as error:
            call()
        rejections[entrypoint] = str(error.value)
    assert not constructor_calls
    assert config == before
    evidence.update(
        {
            "early_rejections": rejections,
            "native_constructor_calls": len(constructor_calls),
            "caller_config_unchanged": True,
        }
    )
    save_case(f"unsupported_pair_continuation_{name}", evidence)


@pytest.mark.parametrize(
    "name",
    [
        "full_revision_admission",
        "full_v3_coordinated",
        "full_sampled_route_core",
        "poly_cbf_shared",
        "poly_cbf_shared_terminal",
        "disk_hocbf",
        "nh_orca",
    ],
)
def test_unimplemented_exact_declarations_are_rejected(name):
    with pytest.raises(ValueError):
        build_native_runtime(configuration(name), robot_id=0)


def test_explicit_parameters_are_preserved_and_unsupported_adapters_are_rejected():
    config = configuration("full")
    native = build_native_runtime(config, robot_id=0)
    assert native.config["resolved_method_options"] == METHOD_FIXTURES["full"]
    config = configuration("poly_cbf")
    config["method"]["capability_projection"] = True
    native = build_native_runtime(config, robot_id=0)
    assert native.config["resolved_method_options"]["capability_projection"] is True
    config["method"]["name"] = "invented_native_baseline"
    assert declared_method_options(config["method"])["controller"] == "poly_cbf"
    with pytest.raises(ValueError, match="Unknown method preset"):
        declared_method_options({"name": "invented_native_baseline"})
    config["method"]["unsupported_option"] = True
    with pytest.raises(ValueError, match="Unknown method options"):
        build_native_runtime(config, robot_id=0)
    config = configuration()
    with pytest.raises(ValueError, match="one fleet owner"):
        build_native_runtime(
            config, robot_id=0, task=fixed_task(config), source_clock_origin_ns=ORIGIN
        )
    with pytest.raises(ValueError, match="one fleet owner"):
        NativeLocalFilter(config, 0)
    with pytest.raises(ValueError, match="rectangle controller only"):
        LocalFilter(configuration("poly_cbf"), 0)
    with pytest.raises(ValueError, match="exact named"):
        build_native_runtime(load_config(CONFIG / "exp1.json"), robot_id=0)


@pytest.mark.parametrize(
    "field, value",
    [
        ("gain_error", [0.01, 0]),
        ("drift_error", 0.01),
        ("temporal_lipschitz", 0.01),
    ],
)
def test_poly_keeps_its_native_uncertainty_rejection(field, value):
    config = configuration("poly_cbf")
    config["common"]["robustness"][field] = value
    before = deepcopy(config)
    with pytest.raises(ValueError, match="separate calibration"):
        build_native_runtime(config, robot_id=0)
    assert config == before


@pytest.mark.parametrize("case", ["cruise", "brake", "reverse_stop", "hold", "tier2"])
@pytest.mark.parametrize("name", ["poly_cbf", "full_v3_core"])
def test_native_local_controls_boxes_clf_and_every_residual_match(name, case):
    config = configuration(name)
    states = [State(-1.5, -0.4, 0.04, 0.15, 0.05), State(1.5, 0.4, math.pi, 0.15, 0)]
    modes = [MotionMode.CRUISE, MotionMode.PASS]
    refs = np.array([[0.3, -0.03], [0.3, 0.03]])
    if case == "brake":
        modes = [MotionMode.YIELD_BRAKE] * 2
        refs[:] = 0
    elif case == "reverse_stop":
        states[0] = State(-1.5, -0.4, 0, -0.06, 0.03)
        modes[0] = MotionMode.YIELD_REV_STOP
        refs[0] = 0
    elif case == "hold":
        states = [State(-1.5, -0.4, 0), State(1.5, 0.4, math.pi)]
        modes = [MotionMode.YIELD_HOLD] * 2
        refs[:] = 0
    elif case == "tier2":
        # An intentionally invalid near-wall source tests native slack semantics;
        # no plant step or performance experiment is performed from it.
        states[0] = State(-1.5, -1.31, 0, 0.3, 0)
    nominal = np.array([[0.38, -0.12], [0.28, 0.11]])
    priorities = {(0, 1): 0.5}
    reference = native_controller(config)
    expected = reference.filter(states, modes, nominal, refs, priorities)
    evidence = []
    for i in range(2):
        adapter = build_native_runtime(config, robot_id=i)
        solve_calls = []
        original = adapter.controller.solver.solve

        def counted(*args, original=original, solve_calls=solve_calls, **kwargs):
            solve_calls.append(1)
            return original(*args, **kwargs)

        adapter.controller.solver.solve = counted
        actual = adapter.solve(states, modes, nominal, refs, priorities)
        if name == "poly_cbf":
            assert len(solve_calls) == 1
        else:
            assert len(solve_calls) >= 1 and len(solve_calls) % 2 == 1
        solution, old = actual.solution, expected.solutions[i]
        assert actual.snapshot.selected_branches == expected.selected_branches
        assert (
            solution.tier == old.tier
            and solution.labels == old.labels
            and solution.status == old.status
        )
        compare_rows(actual.snapshot.rows[i], expected.rows[i])
        for attr in ("control", "safety_slack", "residuals", "clf_slack", "objective"):
            np.testing.assert_allclose(
                getattr(solution, attr), getattr(old, attr), rtol=0, atol=1e-10
            )
        np.testing.assert_allclose(
            actual.snapshot.boxes[i].lower, expected.boxes[i].lower, atol=1e-12
        )
        np.testing.assert_allclose(
            actual.snapshot.boxes[i].upper, expected.boxes[i].upper, atol=1e-12
        )
        np.testing.assert_allclose(
            actual.snapshot.brake_inputs[i], expected.brake_inputs[i], atol=1e-12
        )
        np.testing.assert_allclose(
            actual.net_control,
            reference.drives[i].net_acceleration(states[i], old.control),
            atol=1e-11,
        )
        if name == "poly_cbf":
            assert adapter.controller.capability_projection is False
            assert adapter.controller.constraint_parameters.k1 == 2
            assert actual.snapshot.parallel_counts[i] == 0
            assert all(row.family != "parallel" for row in actual.snapshot.rows[i])
        evidence.append(
            {
                "robot_id": i,
                "raw_control": solution.control,
                "net_control": actual.net_control,
                "tier": solution.tier,
                "slack": solution.safety_slack,
                "clf_slack": solution.clf_slack,
                "objective": solution.objective,
                "residuals": solution.residuals,
                "box": {
                    "lower": actual.snapshot.boxes[i].lower,
                    "upper": actual.snapshot.boxes[i].upper,
                },
                "rows": [
                    {"label": r.label, "family": r.family, "normal": r.normal, "offset": r.offset}
                    for r in actual.snapshot.rows[i]
                ],
                "metrics": actual.metrics,
            }
        )
    if case == "tier2":
        assert expected.solutions[0].tier == 2
    save_case(f"local_{name}_{case}", {"config": config, "equivalent": True, "results": evidence})


def solve_spy(controller, records):
    original = controller.solve

    def traced(index, state, neighbours, obstacles, warm):
        outcome = original(index, state, neighbours, obstacles, warm)
        records.append(
            {
                "index": index,
                "state": state.as_array(),
                "neighbours": [np.array(n, copy=True) for n in neighbours],
                "warm_states": warm.states.copy(),
                "warm_inputs": warm.inputs.copy(),
                "plan_states": outcome[0].states.copy(),
                "plan_inputs": outcome[0].inputs.copy(),
                "tier": outcome[1],
                "slack": outcome[2],
                "diagnostics": deepcopy(controller.diagnostics[index]),
            }
        )
        return outcome

    controller.solve = traced


def compare_spies(actual, expected):
    assert [r["index"] for r in actual] == [r["index"] for r in expected] == [0, 1, 0, 1]
    for a, e in zip(actual, expected, strict=True):
        for key in (
            "state",
            "neighbours",
            "warm_states",
            "warm_inputs",
            "plan_states",
            "plan_inputs",
        ):
            np.testing.assert_allclose(a[key], e[key], rtol=0, atol=1e-11)
        assert a["tier"] == e["tier"]
        for group in ("attempted", "applied"):
            assert a["diagnostics"][group].keys() == e["diagnostics"][group].keys()
            np.testing.assert_allclose(
                list(a["diagnostics"][group].values()),
                list(e["diagnostics"][group].values()),
                rtol=0,
                atol=1e-11,
            )


def test_two_real_ocp_rounds_and_eight_holds_keep_native_order_memory_and_units():
    from python_sim.baselines.dmpc import Plan, braking_plan

    config = configuration()
    task = fixed_task(config)
    adapter = build_native_runtime(config, task=task, source_clock_origin_ns=ORIGIN)
    reference = native_controller(config, task)
    a_spy, e_spy, traces = [], [], []
    solve_spy(adapter.controller, a_spy)
    solve_spy(reference, e_spy)
    first_plans = None
    for k in range(10):
        # Fixed numerical source fixture; this is not a physical trace or a task result.
        states = [
            State(-1.5 + 0.003 * k, -0.4, 0, 0.15, 0),
            State(1.5 - 0.003 * k, 0.4, math.pi, 0.15, 0),
        ]
        before = adapter.controller.plans
        expected = reference.filter(states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)))
        actual = adapter.step(
            ORIGIN + k * CONTROL_NS, states, [MotionMode.CRUISE] * 2, np.zeros((2, 2))
        )
        compare_planner_step(actual, expected, reference, states)
        assert adapter.controller.calls == k + 1
        assert actual.metrics["source_phase"] == k % 5
        assert actual.metrics["replanning"] == (k % 5 == 0)
        assert actual.metrics["plan_source_epoch_ns"] == ORIGIN + (k // 5) * PLANNING_NS
        if k % 5:
            assert adapter.controller.plans is before
            assert actual.metrics["complete_round_seconds"] is None
            assert actual.metrics["hold_seconds"] >= 0
            assert actual.metrics["ocp_seconds"] == [None, None]
        else:
            assert actual.metrics["native_round_seconds"] > 0
            assert (
                actual.metrics["complete_round_seconds"] >= actual.metrics["native_round_seconds"]
            )
            assert all(s > 0 for s in actual.metrics["ocp_seconds"])
        if k == 0:
            first_plans = [Plan(p.states.copy(), p.inputs.copy()) for p in reference.plans]
        traces.append(planner_record(actual, states))
    compare_spies(a_spy, e_spy)
    assert all(r["tier"] == 1 and r["diagnostics"]["accepted"] for r in a_spy)
    initial = [State(*s) for s in config["scenario"]["initial_states"]]
    old_peer = braking_plan(initial[1], 20, 0.1, np.array(reference.limits))
    np.testing.assert_allclose(a_spy[0]["neighbours"][0], old_peer.timeline(0.1), atol=1e-12)
    new_zero = Plan(a_spy[0]["plan_states"], a_spy[0]["plan_inputs"])
    np.testing.assert_allclose(a_spy[1]["neighbours"][0], new_zero.timeline(0.1), atol=1e-12)
    np.testing.assert_allclose(a_spy[2]["warm_inputs"], first_plans[0].shifted().inputs, atol=1e-12)
    np.testing.assert_allclose(
        a_spy[2]["neighbours"][0], first_plans[1].shifted().timeline(0.1), atol=1e-12
    )
    new_zero = Plan(a_spy[2]["plan_states"], a_spy[2]["plan_inputs"])
    np.testing.assert_allclose(a_spy[3]["neighbours"][0], new_zero.timeline(0.1), atol=1e-12)
    save_case(
        "dmpc_two_native_rounds",
        {
            "config": config,
            "task": task,
            "equivalent": True,
            "source_fixture": "fixed numerical observations; no physics",
            "source_trace": traces,
            "native_ocp_calls": a_spy,
        },
    )


def test_real_solver_candidate_rejection_preserves_native_shifted_plan_fallback(monkeypatch):
    import casadi as ca

    from python_sim.baselines import dmpc

    config = configuration()
    task = fixed_task(config)
    adapter = build_native_runtime(config, task=task, source_clock_origin_ns=ORIGIN)
    reference = native_controller(config, task)
    a_spy, e_spy, traces = [], [], []
    solve_spy(adapter.controller, a_spy)
    solve_spy(reference, e_spy)
    initial = [State(*s) for s in config["scenario"]["initial_states"]]
    first_plans = None
    original_build = dmpc.build_problem
    actual_solver_calls = []

    class PerturbReturnedCandidate:
        def __init__(self, solver):
            self.solver = solver

        def __call__(self, **kwargs):
            value = dict(self.solver(**kwargs))  # the real native OCP still runs
            w = np.array(value["x"]).ravel()
            w[5] += 0.1  # controlled position-dynamics defect in the returned candidate
            value["x"] = ca.DM(w)
            actual_solver_calls.append(1)
            return value

        def stats(self):
            return self.solver.stats()

    def perturb_build(*args, **kwargs):
        solver, *rest = original_build(*args, **kwargs)
        return (PerturbReturnedCandidate(solver), *rest)

    for k in range(10):
        if k == 0:
            states = initial
        else:
            origin_states = initial if k < 5 else [State(*p.states[1]) for p in first_plans]
            inputs = (
                [p.inputs[0] for p in first_plans] if k < 5 else [p.inputs[1] for p in first_plans]
            )
            tau = (k % 5) * 0.02
            states = [
                State(*dmpc.held_state(s.as_array(), u, tau))
                for s, u in zip(origin_states, inputs, strict=True)
            ]
        if k == 5:
            monkeypatch.setattr(dmpc, "build_problem", perturb_build)
        expected = reference.filter(states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)))
        actual = adapter.step(
            ORIGIN + k * CONTROL_NS, states, [MotionMode.CRUISE] * 2, np.zeros((2, 2))
        )
        compare_planner_step(actual, expected, reference, states)
        assert adapter.valid
        if k == 0:
            first_plans = [dmpc.Plan(p.states.copy(), p.inputs.copy()) for p in reference.plans]
        if k >= 5:
            assert [s.tier for s in actual.result.solutions] == [2, 2]
            assert all(not d["accepted"] for d in actual.metrics["diagnostics"])
            for diagnostics in actual.metrics["diagnostics"]:
                assert diagnostics["attempted"]["dynamics_position_m"] > 0.09
                assert all(
                    v <= actual.metrics["residual_tolerances"][key]
                    for key, v in diagnostics["applied"].items()
                )
        traces.append(planner_record(actual, states))
    assert len(actual_solver_calls) == 4  # both real OCPs, for reference and adapter
    compare_spies(a_spy, e_spy)
    for i in range(2):
        np.testing.assert_allclose(
            a_spy[2 + i]["warm_inputs"], first_plans[i].shifted().inputs, atol=1e-12
        )
        np.testing.assert_allclose(
            a_spy[2 + i]["plan_inputs"], first_plans[i].shifted().inputs, atol=1e-12
        )
    save_case(
        "dmpc_injected_candidate_rejection",
        {
            "config": config,
            "task": task,
            "equivalent": True,
            "source_fixture": "numerical native-plan replay; no physics",
            "injection": "real OCP output node-1 x incremented by 0.1 m",
            "source_trace": traces,
            "native_ocp_calls": a_spy,
        },
    )


def test_source_grid_duplicate_stale_gap_brake_and_original_boundary_recovery():
    config = configuration()
    task = fixed_task(config)
    adapter = build_native_runtime(config, task=task, source_clock_origin_ns=ORIGIN)
    states = [State(*s) for s in config["scenario"]["initial_states"]]
    args = (states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)))
    initial = adapter.step(ORIGIN, *args)
    assert initial.status == "native"
    plans, calls, owner = adapter.controller.plans, adapter.controller.calls, adapter.controller
    duplicate = adapter.step(ORIGIN, *args)
    stale = adapter.step(ORIGIN - CONTROL_NS, *args)
    assert duplicate.status == "ignored_duplicate" and stale.status == "ignored_out_of_order"
    assert duplicate.net_controls is None and stale.net_controls is None
    assert adapter.controller.plans is plans and adapter.controller.calls == calls
    gap = adapter.step(ORIGIN + 2 * CONTROL_NS, *args)
    assert gap.status == "braking_invalid_owner" and gap.result is None
    assert not adapter.valid and adapter.controller.plans is None
    assert adapter.controller.calls == calls
    expected_brake = np.array(
        [
            owner.applied_box(s, MotionMode.YIELD_BRAKE, d).clip(-s.nu / owner.stopping.dt)
            for s, d in zip(states, owner.drives, strict=True)
        ]
    )
    np.testing.assert_allclose(gap.net_controls, expected_brake, atol=1e-12)
    hold = adapter.step(ORIGIN + 3 * CONTROL_NS, *args)
    assert hold.status == "braking_invalid_owner" and adapter.controller.calls == calls
    with pytest.raises(ValueError, match="original 100 ms"):
        adapter.recover(ORIGIN + 4 * CONTROL_NS)
    assert adapter.controller is owner
    adapter.recover(ORIGIN + PLANNING_NS)
    assert adapter.controller is not owner and adapter.controller.calls == 0
    assert adapter.controller.plans is None and np.all(adapter.controller.progress == 0)
    reference = native_controller(config, task)
    expected = reference.filter(*args)
    resumed = adapter.step(ORIGIN + PLANNING_NS, *args)
    compare_planner_step(resumed, expected, reference, states)
    assert resumed.metrics["source_index"] == 5 and resumed.metrics["source_phase"] == 0
    assert resumed.metrics["recovery_epoch_ns"] == ORIGIN + PLANNING_NS
    assert resumed.metrics["owner_generation"] == 1 and adapter.controller.calls == 1
    assert adapter.step(ORIGIN + PLANNING_NS, *args).status == "ignored_duplicate"
    save_case(
        "dmpc_grid_fault_recovery",
        {
            "config": config,
            "task": task,
            "equivalent": True,
            "trace": [
                planner_record(s, states) for s in (initial, duplicate, stale, gap, hold, resumed)
            ],
        },
    )


@pytest.mark.parametrize(
    "epoch", [True, 1.5, np.nan, -1, ORIGIN - 1, ORIGIN + 1, ORIGIN + CONTROL_NS]
)
def test_bad_initial_epoch_never_increments_native_counter_or_uses_a_plan(epoch):
    config = configuration()
    adapter = build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    states = [State(*s) for s in config["scenario"]["initial_states"]]
    step = adapter.step(epoch, states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)))
    assert step.status == "braking_invalid_owner"
    assert not adapter.valid and adapter.controller.calls == 0 and adapter.controller.plans is None
    assert step.result is None and np.isfinite(step.net_controls).all()
    json.dumps(step.metrics, allow_nan=False)


def test_failure_after_first_real_robot_ocp_cannot_expose_a_partial_plan(monkeypatch):
    config = configuration()
    adapter = build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    states = [State(*s) for s in config["scenario"]["initial_states"]]
    original = adapter.controller.solve
    completed = []

    def fail_second(index, *args):
        if index == 1:
            raise RuntimeError("injected failure after the robot-0 OCP")
        result = original(index, *args)
        completed.append(result[0])
        return result

    monkeypatch.setattr(adapter.controller, "solve", fail_second)
    step = adapter.step(ORIGIN, states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)))
    assert len(completed) == 1 and adapter.controller.calls == 1
    assert step.status == "braking_invalid_owner" and step.result is None
    assert adapter.controller.plans is None and adapter.controller.applied is None
    assert adapter.controller.diagnostics == [None, None]
    assert "injected failure" in step.metrics["failure_reason"]
    later = adapter.step(ORIGIN + CONTROL_NS, states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)))
    assert later.status == "braking_invalid_owner" and adapter.controller.calls == 1
    save_case(
        "dmpc_injected_partial_round_failure",
        {
            "injection": "exception after a real robot-0 OCP, before robot 1",
            "partial_plan_not_exposed": True,
            "trace": [planner_record(step, states), planner_record(later, states)],
        },
    )


@pytest.mark.parametrize("invalid", ["nominal", "reference", "state", "reverse_cruise"])
def test_bad_inputs_invalidate_owner_without_calling_native_filter(invalid):
    config = configuration()
    adapter = build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    states = [State(*s) for s in config["scenario"]["initial_states"]]
    modes, nominal, refs = [MotionMode.CRUISE] * 2, np.zeros((2, 2)), np.zeros((2, 2))
    if invalid == "nominal":
        nominal[0, 0] = np.nan
    elif invalid == "reference":
        refs[1, 1] = np.inf
    elif invalid == "state":
        states = [states[0], None]
    else:
        modes[0] = MotionMode.YIELD_REV_CRUISE
    step = adapter.step(ORIGIN, states, modes, nominal, refs)
    assert not adapter.valid and adapter.controller.calls == 0 and step.result is None
    if invalid == "state":
        assert step.net_controls is None and step.status == "no_command_invalid_state"
    else:
        assert step.status == "braking_invalid_owner" and np.isfinite(step.net_controls).all()


@pytest.mark.parametrize("trigger", ["source_gap", "native_stopping_failure"])
@pytest.mark.parametrize(
    "case",
    [
        "angular_speed",
        "reverse_angular_speed",
        "forward_speed",
        "velocity_residual",
        "angular_residual",
    ],
)
def test_native_brake_domain_refusal_requires_transport_brake_and_never_throws(case, trigger):
    config = configuration()
    if case == "velocity_residual":
        config["common"]["drive"]["residual_v_bound"] = 0.01
    elif case == "angular_residual":
        config["common"]["drive"]["residual_omega_bound"] = 0.01
    adapter = build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    state = {
        "angular_speed": State(-1.5, -0.4, 0, 0.15, 0.7),
        "reverse_angular_speed": State(-1.5, -0.4, 0, -0.08, 0.6),
        "forward_speed": State(-1.5, -0.4, 0, 0.8, 0),
    }.get(case, State(-1.5, -0.4, 0, 0.15, 0))
    states = [state, State(1.5, 0.4, math.pi)]
    # Independent refusal by the unchanged original box defines the expected
    # behavior; no new velocity clip or uncertainty-free stopping box is used.
    with pytest.raises(ValueError):
        adapter.controller.applied_box(state, MotionMode.YIELD_BRAKE, adapter.controller.drives[0])
    epoch = ORIGIN + CONTROL_NS if trigger == "source_gap" else ORIGIN
    step = adapter.step(
        epoch, states, [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD], np.zeros((2, 2))
    )
    assert step.status == "no_command_native_brake_unavailable"
    assert (
        not adapter.valid
        and adapter.controller.plans is None
        and adapter.controller.applied is None
    )
    assert step.net_controls is None and step.result is None
    assert step.metrics["transport_brake_required"] is True
    assert step.metrics["native_brake_robot_id"] == 0
    assert "ValueError" in step.metrics["native_brake_error"]
    assert adapter.controller.calls == (0 if trigger == "source_gap" else 1)
    save_case(
        f"native_brake_refusal_{case}_{trigger}",
        {
            "config": config,
            "source_states": [s.as_array() for s in states],
            "native_box_refusal_preserved": True,
            "step": planner_record(step, states),
        },
    )


def test_native_deadline_accounting_includes_metadata_preparation(monkeypatch):
    from distributed_controller import native_runtime

    config = configuration()
    adapter = build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    states = [State(-1.5, -0.4, 0), State(1.5, 0.4, math.pi)]
    clock = [1.0]
    monkeypatch.setattr(native_runtime.time, "perf_counter", lambda: clock[0])
    original = adapter._metadata

    def delayed_metadata(epoch):
        metrics = original(epoch)
        clock[0] += 0.025  # controlled fake-clock telemetry preparation cost
        return metrics

    monkeypatch.setattr(adapter, "_metadata", delayed_metadata)
    args = (states, [MotionMode.YIELD_HOLD] * 2, np.zeros((2, 2)))
    round_step = adapter.step(ORIGIN, *args)
    hold_step = adapter.step(ORIGIN + CONTROL_NS, *args)
    assert round_step.status == hold_step.status == "native"
    assert round_step.metrics["complete_round_seconds"] == pytest.approx(0.025)
    assert round_step.metrics["round_within_budget"] is True
    assert round_step.metrics["synchronous_call_within_20ms"] is False
    assert hold_step.metrics["hold_seconds"] == pytest.approx(0.025)
    assert hold_step.metrics["hold_within_budget"] is False
    assert round_step.metrics["transport_and_execution_included"] is False
    save_case(
        "native_metadata_timing_boundary",
        {
            "clock_injection": "25 ms metadata preparation, no OCP or physical deadline claim",
            "trace": [planner_record(round_step, states), planner_record(hold_step, states)],
        },
    )


def test_reverse_stop_translation_keeps_the_entire_original_stopping_prediction():
    config = configuration()
    adapter = build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    reference = native_controller(config, fixed_task(config))
    states = [State(-1.5, -0.4, 0, -0.08, 0.12), State(1.5, 0.4, math.pi)]
    requested = [MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD]
    effective = [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
    expected = reference.filter(states, effective, np.zeros((2, 2)))
    actual = adapter.step(ORIGIN, states, requested, np.zeros((2, 2)))
    compare_planner_step(actual, expected, reference, states)
    assert actual.metrics["requested_modes"] != actual.metrics["effective_modes"]
    assert actual.net_controls[0, 0] >= 0
    for a, e in zip(adapter.controller.plans, reference.plans, strict=True):
        np.testing.assert_allclose(a.states, e.states, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.inputs, e.inputs, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.timeline(0.1), e.timeline(0.1), rtol=0, atol=1e-12)
    save_case(
        "dmpc_reverse_stop_translation",
        {
            "equivalent": True,
            "step": planner_record(actual, states),
            "plans": [{"states": p.states, "inputs": p.inputs} for p in adapter.controller.plans],
        },
    )


def test_fixed_common_task_is_copied_and_mismatched_tasks_or_clock_are_rejected():
    config = configuration()
    task = fixed_task(config)
    adapter = build_native_runtime(config, task=task, source_clock_origin_ns=ORIGIN)
    task["goals"][0][0] += 1
    assert adapter.controller.task["goals"] == config["scenario"]["goals"]
    with pytest.raises(ValueError, match="goals must match"):
        build_native_runtime(config, task=task, source_clock_origin_ns=ORIGIN)
    task = fixed_task(config)
    task["unimplemented_dynamic_target"] = True
    with pytest.raises(ValueError, match="declare exactly"):
        build_native_runtime(config, task=task, source_clock_origin_ns=ORIGIN)
    config["common"]["stopping"]["dt"] = 0.01
    with pytest.raises(ValueError, match="original 20/100"):
        build_native_runtime(config, task=fixed_task(config), source_clock_origin_ns=ORIGIN)
    pocket = configuration("poly_cbf")
    pocket["scenario"]["pocket_pose"] = [0, 1, 0]
    with pytest.raises(ValueError, match="pocket"):
        resolve_native_config(pocket)
    grid = StrictSourceGrid(ORIGIN)
    with pytest.raises(SourceEpochError, match="off_grid"):
        grid.check(ORIGIN + 1)
