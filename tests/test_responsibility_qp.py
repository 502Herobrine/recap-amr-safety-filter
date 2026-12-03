import itertools

import numpy as np
import pytest
from scipy.optimize import minimize

from python_sim.core.decoupled_responsibility import (
    RobustnessBounds,
    allocate_responsibility,
    circulation_direction,
    control_support,
    responsibility_interval,
)
from python_sim.core.lexicographic_hocbf_qp import LexicographicQP, QPParameters
from python_sim.core.smooth_sat_cbf import (
    Rectangle,
    Wall,
    parallel_wall_constraints,
    wall_geometry,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.core.types import AffineConstraint, CLFConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def test_full_sign_responsibility_iff_and_projected_supports():
    for ci, cj, psi in itertools.product(
        [-0.5, 0, 0.5, 1.2], [-0.5, 0, 0.5, 1.2], [-1.5, -0.5, 0, 0.5, 1.5]
    ):
        interval = responsibility_interval(ci, cj, psi)
        feasible = ci + cj + psi >= 0 if psi != 0 else min(ci, cj) >= 0
        assert interval.feasible == feasible
        if feasible:
            gamma = interval.project(0.9)
            assert ci + gamma * psi >= -1e-12
            assert cj + (1 - gamma) * psi >= -1e-12


def test_robust_fixed_gain_margin_and_parallel_support_fallback():
    box = InputBox([-1, -2], [2, 3])
    bounds = RobustnessBounds(gain_error=(0.1, 0.2), drift_error=0.4, temporal_lipschitz=3)
    assert bounds.margin(box, 0.02, fixed_k2=2) == pytest.approx(1.03)
    with pytest.raises(ValueError, match="different fixed k2"):
        bounds.margin(box, 0.02, fixed_k2=3)
    restricted = [AffineConstraint([-1, 0], 0, "a<=0")]
    assert control_support([1, 0], box, restricted) == (0, False)
    conflict = restricted + [AffineConstraint([1, 0], -1, "a>=1")]
    assert control_support([1, 0], box, conflict) == (2, True)
    allocation = allocate_responsibility(
        [1, 0], [1, 0], -2, box, box, bounds_i=bounds, bounds_j=bounds
    )
    assert not allocation.interval.feasible  # 0.97 + 0.97 < required 2


def test_local_distributed_constraints_sum_to_robust_joint_condition():
    box = InputBox([-1, -1], [1, 1])
    allocation = allocate_responsibility(
        [1, 0.2],
        [-0.1, 1],
        -1.4,
        box,
        box,
        priority=0.9,
        bounds_i=RobustnessBounds(drift_error=0.2),
        bounds_j=RobustnessBounds(drift_error=0.2),
    )
    assert allocation.interval.feasible
    solver = LexicographicQP()
    first = solver.solve([-1, -1], box, [allocation.row_i])
    second = solver.solve([-1, -1], box, [allocation.row_j])
    assert first.tier == second.tier == 1
    joint = np.array([1, 0.2]) @ first.control + np.array([-0.1, 1]) @ second.control - 1.4
    assert joint >= allocation.margin_i + allocation.margin_j - 1e-10


def test_tier_one_does_not_trade_feasible_hard_safety_for_nominal_or_clf():
    row = AffineConstraint([1, 0], 0, "C5")
    result = LexicographicQP().solve(
        [-1, 0], InputBox([-1, -1], [1, 1]), [row], clf=CLFConstraint([1, 0], 1)
    )
    assert result.tier == 1
    assert result.control[0] >= -1e-12
    assert result.maximum_slack == 0


def test_r6_conflict_relaxes_parallel_constraint_but_never_the_stop_box():
    drive = DifferentialDrive()
    shape = Rectangle()
    state = State(0, 0, 0, 1.0, -0.001)
    from python_sim.core.sqrt_stopping_automaton import StoppingParameters

    params = StoppingParameters(v_max=1)
    box_net = net_input_box(state, MotionMode.YIELD_BRAKE, drive, params)
    box = drive.actuator_box_for_net(state, box_net)
    # rbar(theta=0) + delta + h
    wall = Wall([0, 1], 0.001 + 0.02 + 0.5 * 0.001 + 0.3 * np.sqrt(1 + 0.001**2))
    geometry = wall_geometry(state.q, wall)
    rows = parallel_wall_constraints(state, drive, wall, geometry, shape, force_active=True)
    brake = drive.raw_control(state.nu, box_net.lower)
    result = LexicographicQP().solve(brake, box, rows, brake=brake)
    assert result.tier == 2
    assert box.contains(result.control)
    acceleration = drive.net_acceleration(state, result.control)
    assert acceleration[0] == pytest.approx(-1.5, abs=1e-8)
    assert acceleration[1] == pytest.approx(np.sqrt(0.001), abs=1e-8)
    # The archived executable oracle gives 0.00786085; the frozen prose's
    # 0.009725 example uses inconsistent numerical values, not a different law.
    assert result.safety_slack[0] == pytest.approx(0.007860851665551234, abs=1e-10)
    assert np.all(result.residuals + result.safety_slack >= -1e-12)


@pytest.mark.parametrize(
    "box", [InputBox([-1, -1], [1, 1]), InputBox([0, -1], [0, 1]), InputBox([0, 0], [0, 0])]
)
def test_fallback_is_defined_on_area_segment_and_singleton_boxes(box):
    rows = [
        AffineConstraint([1, 0], -2, "impossible+"),
        AffineConstraint([-1, 0], -2, "impossible-"),
        AffineConstraint([0, -1], -0.2, "parallel", "parallel"),
    ]
    result = LexicographicQP().solve([0.5, 0.8], box, rows)
    assert result.tier == 2 and box.contains(result.control)
    assert np.all(result.residuals + result.safety_slack >= -1e-12)
    assert np.all(np.isfinite(result.control))


def test_piecewise_qp_optima_against_independent_scipy_solver():
    rng = np.random.default_rng(39)
    parameters = QPParameters(
        safety_weight=2, parallel_weight=2, slack_quadratic=3, brake_regularization=0.1
    )
    qp = LexicographicQP(parameters)
    box = InputBox([-1, -0.7], [0.8, 1.2])
    for _ in range(35):
        a, b = rng.normal(size=(6, 2)), rng.normal(size=6)
        rows = [
            AffineConstraint(normal, offset, str(k))
            for k, (normal, offset) in enumerate(zip(a, b, strict=True))
        ]
        nominal, brake = rng.normal(size=2), box.clip(rng.normal(size=2))
        clf = CLFConstraint(rng.normal(size=2), float(rng.normal()))
        result = qp.solve(nominal, box, rows, clf=clf, brake=brake)
        if result.tier == 1:

            def cost(u, nominal=nominal, clf=clf):
                error = u - nominal
                return (
                    0.5 * error @ qp.metric @ error
                    + parameters.clf_penalty / 2 * max(0, clf.normal @ u + clf.offset) ** 2
                )

            opt = minimize(
                cost,
                result.control,
                method="SLSQP",
                bounds=list(zip(box.lower, box.upper, strict=True)),
                constraints={"type": "ineq", "fun": lambda u, a=a, b=b: a @ u + b},
                options={"ftol": 1e-12, "maxiter": 500},
            )
        else:

            def cost(u, a=a, b=b, brake=brake):
                slack = np.maximum(0, -(a @ u + b))
                error = u - brake
                return 2 * slack.sum() + 1.5 * slack @ slack + 0.05 * error @ qp.metric @ error

            opt = minimize(
                cost,
                box.clip(nominal),
                method="SLSQP",
                bounds=list(zip(box.lower, box.upper, strict=True)),
                options={"ftol": 1e-12, "maxiter": 500},
            )
        assert cost(result.control) <= opt.fun + 2e-7
        assert result.objective == pytest.approx(cost(result.control), abs=2e-10)


def test_circulation_is_nonzero_at_rest_and_disabled_in_single_lane():
    first = circulation_direction([-1, 0], [1, 0], 0.1)
    second = circulation_direction([1, 0], [-1, 0], 0.1)
    assert np.linalg.norm(first) > 0
    np.testing.assert_allclose(first, -second)
    np.testing.assert_array_equal(circulation_direction([-1, 0], [1, 0], 0.1, passable=False), 0)
