"""Meaningful local geometry, original-domain and policy-retention regressions.

No test executes a complete task. The actual saved-state stop/hold chain has
its own separately recorded execution gate after source review.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from python_sim.benchmarks import fleet
from python_sim.benchmarks.rigid_world import RigidWorld
from python_sim.benchmarks.terminal_recovery import (
    RecoveryParameters,
    TerminalRecovery,
    _complete_original_hard_domain,
    _validate_reference_stop_execution,
    configure_recovery,
)
from python_sim.benchmarks.terminal_reference_stop import (
    _trigonometric_bounds,
    reference_stop_geometry,
    registered_static_world,
    sampled_stopping_budget_bounds,
)
from python_sim.benchmarks.warehouse import WarehouseWorld
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.execution_contract import SynchronousExecutionContract
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.core.types import AffineConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State
from tests.method_fixtures import METHOD_FIXTURES

CANDIDATE = Path(__file__).resolve().parents[1]
BASE = CANDIDATE.parent
PARENT = Path(os.environ.get("AMR_REVIEW_EVIDENCE_ROOT", CANDIDATE)) / "results/review_f1_resume_20261118/p1_finite_soft_target_frontier_seed1001_complete_v1"
TRIAL = PARENT / "trials/width_1.30/seed_1001/full_sampled_continuation_pair_static_finite_terminal_core"


@pytest.fixture(scope="module")
def prepared():
    configuration = json.loads((CANDIDATE / "tests/fixtures/terminal_reference_stop_configuration.json").read_text(encoding="utf-8"))
    return fleet.setup(configuration)


def _frozen_parent_module(filename, short_name):
    if not (PARENT / "source/python_sim/benchmarks" / filename).is_file():
        pytest.skip("Optional frozen historical parent source is absent")
    name = f"python_sim.benchmarks.{short_name}"
    specification = importlib.util.spec_from_file_location(name, PARENT / "source/python_sim/benchmarks" / filename)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def require_optional_original_trace_for_saved_state_test(request):
    if request.node.originalname == "test_every_original_second_reverse_saved_state_uses_complete_static_map" and not (TRIAL / "trace.npz").is_file():
        pytest.skip("Optional frozen original trajectory is absent")


def _fixed_root(value, bits=192):
    scale = 1 << bits
    floor = math.isqrt(value.numerator * scale * scale // value.denominator)
    return Fraction(floor, scale), Fraction(floor + 1, scale)


def _independent_original_budget(speed, rate, gain, period):
    s, a, g, h = map(Fraction, (abs(speed), rate, gain, period))
    if s <= (2*a/g)**2:
        root_low, root_high = _fixed_root(s)
        low, high = 4*s*root_low/(3*g), 4*s*root_high/(3*g)
    else:
        low = high = s*s/(2*a) + 8*a**3/(3*g**4)
    correction = h * min(s, a*h, g*g*h*h/4) / 2
    return low + correction, high + correction


@pytest.mark.parametrize("speed", [0.0, 1e-15, 0.0001, 0.005, 0.01, 0.02, 0.1, 0.39155948279568126, 0.5, 0.6, -0.1])
@pytest.mark.parametrize("rate,gain,period", [(0.5, 8.0, 0.02), (0.5, 9.0, 0.02), (0.1, 2.0, 0.05), (0.25, 5.0, 0.01)])
def test_outward_budget_encloses_independent_exact_original_budget(speed, rate, gain, period):
    low, high = sampled_stopping_budget_bounds(speed, rate, gain, period)
    exact_low, exact_high = _independent_original_budget(speed, rate, gain, period)
    if speed == 0:
        assert low == high == 0
    else:
        assert Fraction(low) <= exact_low <= exact_high <= Fraction(high)
        assert high - low < 1e-12 * max(1.0, high)


@pytest.mark.parametrize("angle", [0.0, 0.125, -0.125, 0.75, 1.0, -2.5, 2.5])
def test_cached_trigonometric_interval_contains_independent_alternating_series(angle):
    cosine, sine = _trigonometric_bounds(angle)
    x = Fraction(angle)
    for parity, exported in [(0, cosine), (1, sine)]:
        count = 80
        total = sum(Fraction((-1)**k, math.factorial(2*k+parity)) * x**(2*k+parity) for k in range(count))
        next_term = Fraction((-1)**count, math.factorial(2*count+parity)) * x**(2*count+parity)
        endpoints = sorted((total, total + next_term))
        assert Fraction(exported[0]) <= endpoints[0] <= endpoints[1] <= Fraction(exported[1])


def test_every_original_second_reverse_saved_state_uses_complete_static_map(prepared):
    configuration, controller, nominal, _ = prepared
    goal = configuration["scenario"]["goals"][0]
    qualified = []
    with np.load(TRIAL / "trace.npz", allow_pickle=False) as arrays:
        for epoch in range(1650, 2066):
            state = State(*arrays["states"][epoch, 0])
            result = reference_stop_geometry(
                state, goal, controller.shapes[0], controller.world, controller.stopping,
                nominal.goal_position_tolerance, controller.geometry.wall_clearance,
            )
            if result.qualified:
                qualified.append(epoch)
            if result.static_margin_lower is not None:
                assert len(result.static_entities) == len(controller.walls) + len(controller.obstacles)
            else:
                assert not result.qualified
    assert min(qualified) == 1857


def test_registered_complete_pocket_shoulders_are_checked_without_active_finite_faces(prepared):
    _, controller, nominal, _ = prepared
    world = CorridorWorld(-4, 4, 1.3, 1, 2, 1)
    state = State(1.5, 0.35, 0, 0, 0)
    assert world.parallel_faces(state) == []
    result = reference_stop_geometry(
        state, state.q, controller.shapes[0], world, controller.stopping,
        nominal.goal_position_tolerance, controller.geometry.wall_clearance,
    )
    assert len(result.static_entities) == len(world.walls) + len(world.obstacles)
    assert not result.qualified
    assert any(item[0] == "rectangle" and item[3] < 0 for item in result.static_entities)


def test_all_registered_warehouse_bays_are_checked(prepared):
    _, controller, nominal, _ = prepared
    world = WarehouseWorld(bay_length=1.3)
    state = State(0, 0, 0, 0, 0)
    result = reference_stop_geometry(
        state, state.q, controller.shapes[0], world, controller.stopping,
        nominal.goal_position_tolerance, controller.geometry.wall_clearance,
    )
    assert len(result.static_entities) == len(world.walls) + len(world.obstacles)
    assert {item[1] for item in result.static_entities} == {entity.label for entity in (*world.walls, *world.obstacles)}


def test_known_rigid_base_transforms_qualify_and_unknown_bases_fail_closed(prepared):
    _, controller, nominal, _ = prepared
    state = State(3.1561163381830095, -0.04639045293289961, -1.0348349969013102, 0, -0.39155948279568126)
    goal = np.array([3.2, 0, 0])
    rigid = RigidWorld(controller.world, math.pi/6, (2.0, -1.0))
    q = rigid.poses(state.q)
    transformed = State(*q, state.v, state.omega)
    result = reference_stop_geometry(
        transformed, rigid.poses(goal), controller.shapes[0], rigid, controller.stopping,
        nominal.goal_position_tolerance, controller.geometry.wall_clearance,
    )
    assert result.qualified
    assert len(result.static_entities) == len(rigid.walls) + len(rigid.obstacles)
    unknown = RigidWorld(SimpleNamespace(walls=[], obstacles=[]), 0, (0, 0))
    assert not registered_static_world(unknown)
    rejected = reference_stop_geometry(state, goal, controller.shapes[0], unknown, controller.stopping, 0.08, 0.0205)
    assert not rejected.qualified and rejected.reason == "unsupported_static_world"


def test_original_complete_domain_accepts_nonempty_subset_of_original_box():
    box = InputBox([0, 0], [1, 1])
    row = AffineConstraint([1, 0], -0.5, "ordinary-required-half-box", "wall")
    assert min(row.residual(vertex) for vertex in box.vertices()) < 0
    cycle = SimpleNamespace(admitted=True, certificate=SimpleNamespace(admissible=True))
    snapshot = SimpleNamespace(boxes=[box], rows=[[row]], static_cycle_certificates={"wall": cycle}, pair_cycle_certificates={})
    controller = SimpleNamespace(sampled_separation=True)
    assert _complete_original_hard_domain(controller, snapshot)
    snapshot.rows[0].append(AffineConstraint([-1, 0], 0.25, "opposed-original-row", "vehicle"))
    assert not _complete_original_hard_domain(controller, snapshot)


@pytest.mark.parametrize("failure", ["missing_contract", "delayed_contract", "linear_stop", "residual", "half_authority", "unknown_rigid", "uncertainty"])
def test_unsupported_stop_or_execution_contract_is_rejected(prepared, failure):
    configuration, original, _, _ = prepared
    # Setup creates new original-class objects; no controller call is mocked.
    controller = fleet.setup(configuration)[1]
    epoch = 1857
    contract = SynchronousExecutionContract((epoch, epoch), (epoch*.02, epoch*.02), (epoch*.02, epoch*.02), (.02, .02))
    if failure == "missing_contract":
        contract = None
    elif failure == "delayed_contract":
        contract = replace(contract, application_times=(epoch*.02 + .001, epoch*.02 + .001))
    elif failure == "linear_stop":
        controller.linear_stopping = (2.0, 2.0)
    elif failure == "residual":
        controller.drives[0] = DifferentialDrive(DriveParameters(residual_v_bound=.001))
    elif failure == "half_authority":
        controller.stopping = replace(controller.stopping, alpha_stop=.50000000001)
    elif failure == "unknown_rigid":
        controller.world = RigidWorld(SimpleNamespace(walls=[], obstacles=[]), 0, (0, 0))
    elif failure == "uncertainty":
        controller.robustness = replace(controller.robustness, drift_error=.001)
    with pytest.raises(ValueError):
        _validate_reference_stop_execution(controller, .02, epoch*.02, epoch, contract)
    assert original.stopping.alpha_stop == .5


def test_disabled_schema_and_all_original_method_declarations_are_preserved():
    legacy = _frozen_parent_module("fleet.py", "_reference_stop_parent_fleet")
    assert {key: METHOD_FIXTURES[key] for key in legacy.METHODS} == legacy.METHODS
    for scene in [
        {},
        {"terminal_recovery": {"enabled": False}},
        {"terminal_recovery": {"enabled": True, "feasible_braking": True}},
    ]:
        copied = json.loads(json.dumps(scene))
        parameters = configure_recovery(copied)
        assert not parameters.reference_stop_release
        if "terminal_recovery" in copied:
            assert "reference_stop_release" not in copied["terminal_recovery"]


def test_disabled_reference_phase_behavior_matches_frozen_parent(prepared):
    legacy = _frozen_parent_module("terminal_recovery.py", "_reference_stop_parent_recovery")
    _, controller, nominal, _ = prepared
    old = legacy.TerminalRecovery(legacy.RecoveryParameters(enabled=True, feasible_braking=True, finite_inward_stop_target=True), 2, .02)
    new = TerminalRecovery(RecoveryParameters(enabled=True, feasible_braking=True, finite_inward_stop_target=True), 2, .02)
    with np.load(TRIAL / "trace.npz", allow_pickle=False) as arrays:
        for epoch in [1650, 1819, 1856, 1857, 2000, 2064, 2065, 2069, 2094, 2095]:
            state = State(*arrays["states"][epoch, 0])
            phase = str(arrays["recovery_phase"][epoch - 1, 0])
            old.phase[0] = new.phase[0] = phase
            old.since[0] = new.since[0] = 1650*.02
            old.origin[0] = new.origin[0] = arrays["states"][1650, 0, :2]
            arguments = (0, state, [3.2, 0, 0], MotionMode.CRUISE, True, nominal, controller.stopping, epoch*.02)
            a, b = old.reference(*arguments), new.reference(*arguments)
            assert a[0] == b[0] and a[2] == b[2]
            assert (a[1] is None and b[1] is None) or np.array_equal(a[1], b[1])
            assert old.phase == new.phase


def test_a_later_original_stop_recovery_change_invalidates_the_release_budget(prepared, monkeypatch):
    configuration, controller, nominal, _ = prepared
    recovery = TerminalRecovery(RecoveryParameters(enabled=True, feasible_braking=True, reference_stop_release=True), 2, .02)
    recovery.phase = ["stop", "idle"]
    recovery.reference_stop_status = ["stopping", "none"]
    recovery.reference_stop_epoch[0] = 1857
    states = [State(3.156, -.046, -1.035, 0, -.3), State(-3.2, 0, math.pi, 0, 0)]

    def changed_mode(controller, states, modes, references, raw, priorities, **kwargs):
        modes[0] = MotionMode.YIELD_REV_CRUISE
        return modes, references, raw, {"recovery_stop_mode_changed": np.array([True, False])}

    monkeypatch.setattr(recovery, "_recover_stop_modes", changed_mode)
    epoch = 1858
    contract = SynchronousExecutionContract((epoch, epoch), (epoch*.02, epoch*.02), (epoch*.02, epoch*.02), (.02, .02))
    returned = recovery.apply(
        controller, states, configuration["scenario"]["goals"], [MotionMode.CRUISE, MotionMode.YIELD_HOLD],
        np.zeros((2, 2)), np.zeros((2, 2)), {(0, 1): .5}, [True, True], nominal, epoch*.02,
        guarded=False, observation_epoch=epoch, execution_contract=contract,
    )
    record = returned[-1]
    assert record["recovery_reference_stop_budget_invalidated"].tolist() == [True, False]
    assert not record["recovery_reference_stop_budget_retained"][0]
    assert record["recovery_reference_stop_budget_invalid_reason"][0] == "original_stop_recovery_changed_to_running"
    assert recovery.phase[0] == "stop"
