"""Ablation-2/5/6 core switches: each replaces exactly one formula and leaves Full intact."""

import math
from dataclasses import asdict

import numpy as np
import pytest

from python_sim.benchmarks.nominal import NominalParameters, goal_satisfied
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld
from python_sim.controller import DistributedSafetyFilter
from python_sim.core._batch_geometry import _braking_terms
from python_sim.core.lexicographic_hocbf_qp import (
    LexicographicQP,
    QPParameters,
    SingleStagePenaltyQP,
)
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    LinearBarrierParameters,
    alpha_brk,
    alpha_brk_prime,
)
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    StoppingParameters,
    YieldAutomaton,
    linear_stopping_gains,
    net_input_box,
    stopping_magnitudes,
)
from python_sim.core.types import AffineConstraint, CLFConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


def filter_with(common, world, **options):
    base = make_filter(common, world)
    settings = dict(
        geometry=base.geometry,
        braking=base.braking,
        parallel=base.parallel,
        stopping=base.stopping,
        qp=base.solver.parameters,
        robustness=base.robustness,
    )
    settings.update(options)
    return base, DistributedSafetyFilter(world, base.shapes, base.drives, **settings)


def corridor_states():
    return [State(-0.7, 0.3, 0.05, 0.3, 0.05), State(0.7, -0.3, math.pi, 0.25, -0.05)]


def test_linear_barrier_replaces_only_the_first_level_map():
    base = BrakingParameters()
    linear = LinearBarrierParameters(**asdict(base), k1=2.0)
    for h in (-0.2, 0.0, 0.05, 0.8):
        assert alpha_brk(h, linear) == 2.0 * h and alpha_brk_prime(h, linear) == 2.0
    values = np.array([-0.2, 0.0, 0.05, 0.8])
    alpha, prime = _braking_terms(values, linear)
    np.testing.assert_array_equal(alpha, 2.0 * values)
    np.testing.assert_array_equal(prime, np.full(4, 2.0))
    full_alpha, _ = _braking_terms(values, base)  # the frozen square-root map is untouched
    root = math.sqrt(2 * base.eta * base.a_eff)
    expected = root * (math.sqrt(0.8 + base.epsilon_h) - math.sqrt(base.epsilon_h))
    assert full_alpha[3] == pytest.approx(expected, rel=1e-12)
    assert alpha_brk(0.8, base) == full_alpha[3]
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="k1"):
            LinearBarrierParameters(k1=bad)


def test_linear_barrier_changes_drifts_but_not_geometry_gains_or_boxes():
    common = load_config()["common"]
    world = CorridorWorld(-4, 4, 1.6)
    full, ablated = filter_with(
        common, world, braking=LinearBarrierParameters(**common.get("braking", {}), k1=2.0)
    )
    modes = [MotionMode.CRUISE] * 2
    a, b = full.constraints(corridor_states(), modes), ablated.constraints(corridor_states(), modes)
    pa, pb = a.pairs[0, 1], b.pairs[0, 1]
    assert pa.h == pb.h and pa.drift != pb.drift
    np.testing.assert_array_equal(pa.gains, pb.gains)
    assert pb.psi1 == pytest.approx(pb.hdot + 2.0 * pb.h)
    for box_a, box_b in zip(a.boxes, b.boxes, strict=True):
        np.testing.assert_array_equal(box_a.lower, box_b.lower)
        np.testing.assert_array_equal(box_a.upper, box_b.upper)


def test_linear_stopping_map_decays_geometrically_without_exact_zero():
    p, drive = StoppingParameters(), DifferentialDrive(DriveParameters())
    net_v = drive.parameters.net_limits[0]
    assert stopping_magnitudes(0.1, net_v, 0.5, 4.0, 0.02, linear=True) == (0.2, 0.4)
    assert stopping_magnitudes(0.1, net_v, 0.5, 2.0, 0.02) == pytest.approx(
        (min(0.5, math.sqrt(0.1)), min(net_v, 2 * math.sqrt(0.1)))
    )
    for linear, gamma in ((False, p.gamma_v), (True, 4.0)):
        speed, steps = 0.1, 0
        while speed > 0 and steps < 5000:
            low, high = stopping_magnitudes(speed, net_v, p.a_stop, gamma, p.dt, linear=linear)
            assert 0 <= low <= high <= speed / p.dt
            speed -= low * p.dt  # slowest admissible deceleration
            steps += 1
        assert speed >= 0
        if linear:
            assert speed > 0 and steps == 5000  # only asymptotic decay
        else:
            assert speed == 0 and steps <= math.ceil(4 * math.sqrt(0.1) / (p.gamma_v * p.dt)) + 2


def test_linear_stopping_boxes_cover_hold_and_leave_cruise_untouched():
    p, drive = StoppingParameters(), DifferentialDrive(DriveParameters())
    gains = (4.0, 4.0)
    moving = State(0, 0, 0, 1e-3, -2e-3)
    with pytest.raises(ValueError, match="exact zero"):
        net_input_box(moving, MotionMode.YIELD_HOLD, drive, p)
    hold = net_input_box(moving, MotionMode.YIELD_HOLD, drive, p, linear_stopping=gains)
    assert hold.upper[0] < 0 and hold.lower[1] > 0  # residual speed keeps decaying
    brake = net_input_box(moving, MotionMode.YIELD_BRAKE, drive, p, linear_stopping=gains)
    np.testing.assert_array_equal(hold.lower, brake.lower)
    np.testing.assert_array_equal(hold.upper, brake.upper)
    rest = net_input_box(
        State(0, 0, 0, 0, 0), MotionMode.YIELD_HOLD, drive, p, linear_stopping=gains
    )
    np.testing.assert_array_equal(rest.lower, [0, 0])
    np.testing.assert_array_equal(rest.upper, [0, 0])
    reverse = State(0, 0, 0, -0.05, 0.1)
    box = net_input_box(reverse, MotionMode.YIELD_REV_STOP, drive, p, linear_stopping=gains)
    assert box.lower[0] == pytest.approx(min(p.a_stop, 0.5 * 4.0 * 0.05)) and box.upper[1] < 0
    cruise = State(0, 0, 0, 0.3, 0.1)
    for mode in (MotionMode.CRUISE, MotionMode.PASS):
        a = net_input_box(cruise, mode, drive, p)
        b = net_input_box(cruise, mode, drive, p, linear_stopping=gains)
        np.testing.assert_array_equal(a.lower, b.lower)
        np.testing.assert_array_equal(a.upper, b.upper)
    for bad in ((0.0, 4.0), (4.0,), (math.inf, 1.0)):
        with pytest.raises(ValueError):
            linear_stopping_gains(bad)


def test_stop_tolerances_default_to_exact_zero():
    automaton = YieldAutomaton([0, 0.8, 0])
    exact = YieldAutomaton([0, 0.8, 0], stop_tolerance=1e-3)
    for machine in (automaton, exact):
        machine.advance(State(0, 0, 0, 1e-4, 0), 0.0, yield_requested=True)
        assert machine.mode == MotionMode.YIELD_BRAKE
        machine.advance(State(0, 0, 0, 1e-4, 0), 0.02)
    assert automaton.mode == MotionMode.YIELD_BRAKE
    assert exact.mode == MotionMode.YIELD_REV_CRUISE
    with pytest.raises(ValueError, match="Stop tolerance"):
        YieldAutomaton([0, 0.8, 0], stop_tolerance=-1e-3)
    nominal, goal = NominalParameters(), [0.0, 0.0, 0.0]
    creeping = State(0, 0, 0, 5e-4, 0)
    assert not goal_satisfied(creeping, goal, nominal)
    assert goal_satisfied(creeping, goal, nominal, stop_tolerance=1e-3)
    assert goal_satisfied(State(0, 0, 0, 0, 0), goal, nominal)


def test_filter_wires_linear_stopping_only_into_stopping_modes():
    common = load_config()["common"]
    world = CorridorWorld(-4, 4, 1.6)
    full, ablated = filter_with(common, world, linear_stopping=(4.0, 4.0))
    states = [State(-1.5, 0, 0, 0.2, 0.05), State(1.5, 0, math.pi, 1e-3, 0)]
    modes = [MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
    with pytest.raises(ValueError, match="exact zero"):
        full.constraints(states, modes)
    snapshot = ablated.constraints(states, modes)
    expected = net_input_box(
        states[0], modes[0], full.drives[0], full.stopping, linear_stopping=(4.0, 4.0)
    )
    np.testing.assert_allclose(
        snapshot.boxes[0].lower,
        full.drives[0].actuator_box_for_net(states[0], expected).lower,
    )
    cruise = [MotionMode.CRUISE] * 2
    moving = [State(-1.5, 0, 0, 0.2, 0.05), State(1.5, 0, math.pi, 0.2, 0.0)]
    a, b = full.constraints(moving, cruise), ablated.constraints(moving, cruise)
    for rows_a, rows_b in zip(a.rows, b.rows, strict=True):
        assert [r.offset for r in rows_a] == [r.offset for r in rows_b]


def test_single_stage_penalty_reproduces_counterexample_c5():
    rho = 1e6
    box = InputBox([-1, -1], [1, 1])
    row = [AffineConstraint([1.0, 0.0], 0.0, "u_v>=0")]
    hard = LexicographicQP().solve([-1.0, 0.0], box, row)
    soft = SingleStagePenaltyQP(QPParameters(), rho).solve([-1.0, 0.0], box, row)
    assert hard.tier == 1 and hard.control[0] == 0
    assert soft.tier == 2 and soft.status == "penalty"
    assert soft.control[0] == pytest.approx(-1 / (1 + rho), rel=1e-12)
    assert soft.maximum_slack == pytest.approx(1 / (1 + rho), rel=1e-12)
    assert soft.objective == pytest.approx(0.5 * rho / (1 + rho), rel=1e-12)
    # A tiny control gain turns the same finite penalty into a large violation.
    weak = [AffineConstraint([1e-3, 0.0], 0.0, "weak")]
    assert SingleStagePenaltyQP(QPParameters(), rho).solve(
        [-1.0, 0.0], box, weak
    ).maximum_slack == pytest.approx(1e-3 * 0.5, rel=1e-9)
    with pytest.raises(ValueError, match="penalty"):
        SingleStagePenaltyQP(QPParameters(), 0.0)


def test_single_stage_penalty_matches_tier1_when_no_row_binds():
    box = InputBox([-1.2, -2], [0.8, 2])
    clf = CLFConstraint([0.4, -0.7], 0.3)
    rows = [AffineConstraint([0.2, 0.1], 5.0, "slack_row")]
    for nominal in ([0.5, -1.0], [-0.9, 1.7], [0.0, 0.0]):
        hard = LexicographicQP().solve(nominal, box, rows, clf=clf)
        soft = SingleStagePenaltyQP().solve(nominal, box, rows, clf=clf)
        assert hard.tier == soft.tier == 1
        np.testing.assert_allclose(soft.control, hard.control, atol=1e-12)
        assert soft.clf_slack == pytest.approx(hard.clf_slack, abs=1e-12)
    zero = InputBox([0, 0], [0, 0])
    result = SingleStagePenaltyQP().solve([1.0, 1.0], zero, rows, clf=clf)
    np.testing.assert_array_equal(result.control, [0, 0])
    common = load_config()["common"]
    _, ablated = filter_with(common, CorridorWorld(-4, 4, 1.6), single_stage_penalty=1e6)
    assert isinstance(ablated.solver, SingleStagePenaltyQP) and ablated.solver.penalty == 1e6
