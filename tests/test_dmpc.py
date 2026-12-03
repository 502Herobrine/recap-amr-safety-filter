"""Independent checks of the Shape-Aware DMPC baseline: certificates, model, plans, OCP."""

import math
from dataclasses import replace
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from python_sim.baselines.dmpc import (
    DMPC,
    FAR,
    PROGRESS_LEAD,
    DMPCParameters,
    Plan,
    braking_plan,
    build_problem,
    held_state,
    lane_path,
    sat_gaps,
    smooth_maximum,
    support_radius,
)
from python_sim.benchmarks.nominal import route_lane_direction, route_targets
from python_sim.benchmarks.world import StaticRectangle
from python_sim.core.smooth_sat_cbf import (
    GeometryParameters,
    Rectangle,
    Wall,
    pair_geometry,
    wall_geometry,
)
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State

GEOMETRY = GeometryParameters(epsilon_d=0.001, epsilon_s=0.02, kappa=100.0)
ROBOT = Rectangle(0.5, 0.3)
HALF = (ROBOT.half_length, ROBOT.half_width)
LIMITS = (1.5, 1.0)
VELOCITY = (-0.1, 0.6, 0.6)
LANES = {"narrow_offset": 0.38, "wide_offset": 0.75, "ramp_m": 2.0, "wide_circulation": True}


def certificate(half_j, clearance):
    """CasADi Smooth SAT certificate of a robot pose against a body of half sizes ``half_j``."""
    qi, qj = ca.SX.sym("qi", 3), ca.SX.sym("qj", 3)
    value = smooth_maximum(sat_gaps(qi, qj, HALF, half_j, GEOMETRY, clearance, ca), GEOMETRY.kappa)
    return ca.Function("h", [qi, qj], [value])


def test_casadi_certificates_equal_the_reference_geometry():
    rng = np.random.default_rng(3)
    pair = certificate(HALF, GEOMETRY.pair_clearance)
    box = StaticRectangle((0.4, -0.2, 0.7), Rectangle(1.3, 0.4), "box")
    half_box = (box.shape.half_length, box.shape.half_width)
    static = certificate(half_box, GEOMETRY.wall_clearance)
    obstacle_geometry = replace(GEOMETRY, pair_clearance=GEOMETRY.wall_clearance)
    wall = Wall([0.6, -0.8], 2.0)
    q, normal, offset = ca.SX.sym("q", 3), ca.SX.sym("n", 2), ca.SX.sym("c")
    angle = q[2] - ca.atan2(normal[1], normal[0])
    plane = ca.Function(
        "w",
        [q, normal, offset],
        [
            offset
            - normal[0] * q[0]
            - normal[1] * q[1]
            - support_radius(angle, *HALF, GEOMETRY.epsilon_s, ca)
            - GEOMETRY.wall_clearance
        ],
    )
    for _ in range(300):
        qi = np.r_[rng.uniform(-3, 3, 2), rng.uniform(-7, 7)]
        qj = np.r_[rng.uniform(-3, 3, 2), rng.uniform(-7, 7)]
        expected = pair_geometry(qi, qj, ROBOT, ROBOT, GEOMETRY).value
        assert float(pair(qi, qj)) == pytest.approx(expected, abs=1e-12)
        gaps = sat_gaps(qi, qj, HALF, HALF, GEOMETRY, GEOMETRY.pair_clearance)
        top = max(gaps)
        weights = sum(math.exp(GEOMETRY.kappa * (g - top)) for g in gaps)
        assert top + math.log(weights / 4) / GEOMETRY.kappa == pytest.approx(expected, abs=1e-12)
        expected = pair_geometry(qi, box.pose, ROBOT, box.shape, obstacle_geometry).value
        assert float(static(qi, box.pose)) == pytest.approx(expected, abs=1e-12)
        expected = wall_geometry(qi, wall, ROBOT, GEOMETRY).value
        assert float(plane(qi, wall.normal, wall.offset)) == pytest.approx(expected, abs=1e-12)


def test_held_state_is_the_plant_integration():
    rng = np.random.default_rng(5)
    drive = DifferentialDrive()
    x, u = ca.SX.sym("x", 5), ca.SX.sym("u", 2)
    symbolic = ca.Function("f", [x, u], [ca.vertcat(*held_state(x, u, 0.1, ca))])
    for _ in range(200):
        state = State(*rng.uniform(-3, 3, 3), rng.uniform(-0.1, 0.6), rng.uniform(-0.6, 0.6))
        acceleration = rng.uniform(-1, 1, 2) * LIMITS
        tau = rng.choice([0.02, 0.05, 0.1])
        plant = drive.held_trajectory(state, acceleration, np.array([tau]))[0]
        model = np.array(held_state(state.as_array(), acceleration, tau))
        np.testing.assert_allclose(model, plant, rtol=0, atol=1e-12)
        if tau == 0.1:
            value = np.array(symbolic(state.as_array(), acceleration)).ravel()
            np.testing.assert_allclose(value, plant, rtol=0, atol=1e-12)


def test_braking_plan_shift_and_timeline():
    state = State(1.0, -2.0, 0.3, 0.55, -0.4)
    plan = braking_plan(state, 20, 0.1, np.asarray(LIMITS))
    assert plan.states.shape == (21, 5) and plan.inputs.shape == (20, 2)
    assert np.all(np.abs(plan.inputs) <= np.asarray(LIMITS) + 1e-15)
    np.testing.assert_array_equal(plan.states[0], state.as_array())
    assert np.all(plan.states[-1, 3:] == 0)
    for k in range(20):
        np.testing.assert_allclose(
            plan.states[k + 1], held_state(plan.states[k], plan.inputs[k], 0.1), atol=1e-15
        )
    timeline = plan.timeline(0.1)
    assert timeline.shape == (40, 3)
    np.testing.assert_array_equal(timeline[1::2], plan.states[1:, :3])
    for k in range(20):
        middle = held_state(plan.states[k], plan.inputs[k], 0.05)[:3]
        np.testing.assert_allclose(timeline[2 * k], middle, atol=1e-15)
    shifted = plan.shifted()
    np.testing.assert_array_equal(shifted.states[:-1], plan.states[1:])
    np.testing.assert_array_equal(shifted.states[-1], plan.states[-1])
    np.testing.assert_array_equal(shifted.inputs[:-1], plan.inputs[1:])
    assert np.all(shifted.inputs[-1] == 0)
    np.testing.assert_array_equal(Plan(plan.states, plan.inputs).vector()[:5], plan.states[0])


def solve_head_on(parameters, neighbour_pose):
    """One OCP: robot at the origin heading +x, reference straight ahead at 0.5 m/s."""
    steps = parameters.horizon_steps
    solver, evaluate, lbg, ubg, (lbx, ubx) = build_problem(
        parameters, HALF, GEOMETRY, LIMITS, VELOCITY, 2, 2, 1
    )
    times = parameters.planning_step * np.arange(1, steps + 1)
    reference = np.column_stack((0.5 * times, 0 * times, 0 * times, 0.5 + 0 * times))
    others = np.zeros((3, 2 * 2 * steps))
    others[:, : 2 * steps] = np.tile(neighbour_pose, (2 * steps, 1)).T
    others[:, 2 * steps :] = np.tile([FAR, 3 * FAR, 0.0], (2 * steps, 1)).T
    boxes = np.array([[-FAR, -2 * FAR, 0, 0.1, 0.1], [-FAR, -3 * FAR, 0, 0.1, 0.1]]).T
    planes = np.array([[0.0, 1.0, 1.2]]).T  # wall y <= 1.2
    values = np.concatenate([a.ravel(order="F") for a in (reference.T, others, boxes, planes)])
    state = np.array([0.0, 0.0, 0.0, 0.3, 0.0])
    lbx, ubx = lbx.copy(), ubx.copy()
    lbx[:5] = ubx[:5] = state
    warm = braking_plan(State(*state), steps, parameters.planning_step, np.asarray(LIMITS))
    result = solver(x0=warm.vector(), p=values, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    w = np.array(result["x"]).ravel()
    g = np.array(evaluate(w, values)).ravel()
    return solver.stats()["return_status"], w, g, lbg, lbx, ubx


@pytest.mark.parametrize("lateral", [0.0, 0.8])
def test_ocp_plans_respect_the_certificates_model_and_terminal_rest(lateral):
    parameters = DMPCParameters(horizon_steps=15)
    neighbour = np.array([1.5, lateral, math.pi])
    status, w, g, lbg, lbx, ubx = solve_head_on(parameters, neighbour)
    assert status == "Solve_Succeeded"
    assert np.all(g >= lbg - 1e-7) and np.all(w >= lbx - 1e-9) and np.all(w <= ubx + 1e-9)
    steps = parameters.horizon_steps
    states = w[: 5 * (steps + 1)].reshape(steps + 1, 5)
    inputs = w[5 * (steps + 1) :].reshape(steps, 2)
    assert np.all(states[-1, 3:] == pytest.approx(0, abs=1e-9))
    plan = Plan(states, inputs)
    for k in range(steps):
        np.testing.assert_allclose(states[k + 1], held_state(states[k], inputs[k], 0.1), atol=1e-8)
    wall = Wall([0.0, 1.0], 1.2)
    for pose in plan.timeline(parameters.planning_step):
        h = pair_geometry(pose, neighbour, ROBOT, ROBOT, GEOMETRY).value
        assert h >= parameters.pair_margin - 1e-7
        assert wall_geometry(pose, wall, ROBOT, GEOMETRY).value >= parameters.static_margin - 1e-7
    # Blocked head-on it stops short; with the way open it keeps the reference pace
    # (0.70 m within 1.5 s from 0.3 m/s to the terminal rest).
    if lateral == 0:
        assert states[-1, 0] < 1.5 - 1.0 - GEOMETRY.pair_clearance
    else:
        assert states[-1, 0] > 0.6


def test_dmpc_parameters_are_validated():
    with pytest.raises(ValueError):
        DMPCParameters(horizon_steps=0)
    with pytest.raises(ValueError):
        DMPCParameters(horizon_steps=2.0)
    with pytest.raises(ValueError):
        DMPCParameters(planning_step=0.0)
    with pytest.raises(ValueError):
        DMPCParameters(pair_margin=-0.1)
    with pytest.raises(ValueError):
        DMPCParameters(tolerance=math.nan)


def passed_route(path, start, route, goal, switch):
    """Route index reached by a body centre moving along the path (shared rule)."""
    index = 0
    for point in path.points:
        probe = SimpleNamespace(q=np.array([point[0], point[1], 0.0]))
        _, (index,) = route_targets([probe], [goal], [route], [index], [start], switch)
    return index


@pytest.mark.parametrize(
    "route, goal, classes, corner",
    [
        ([[0.0, 4.0]], [4.0, 4.0, 0.0], ["wide", "wide"], None),  # right turn: chord
        ([[0.0, 4.0]], [-4.0, 4.0, math.pi], ["wide", "narrow"], (0.75, 4.38)),  # left: mitre
        ([[0.0, 4.0]], [4.0, 4.0, 0.0], ["narrow", "narrow"], None),
        ([[0.0, 4.0], [0.0, 9.0]], [3.0, 9.0, 0.0], ["wide", "narrow", "narrow"], None),
    ],
)
def test_lane_paths_follow_the_shared_lanes_and_pass_every_waypoint(route, goal, classes, corner):
    start, switch = np.zeros(2), 0.5
    path = lane_path(start, route, goal, classes, LANES, switch)
    np.testing.assert_allclose(path.points[0], start, atol=1e-12)
    np.testing.assert_allclose(path.points[-1], goal[:2], atol=1e-12)
    steps = np.linalg.norm(np.diff(path.points, axis=0), axis=1)
    assert np.all(steps > 0) and np.all(steps <= 0.75)
    np.testing.assert_allclose(path.arc, np.r_[0, np.cumsum(steps)])
    assert passed_route(path, start, route, goal, switch) == len(route)
    if corner is not None:
        assert np.min(np.linalg.norm(path.points - corner, axis=1)) < 1e-9
    # Away from corners and ramps the path is the shared lane: the shared lane ray
    # from a path point (lookahead along the segment) stays on the path.
    corners = [start, *map(np.asarray, route), np.asarray(goal[:2])]
    for k in range(len(corners) - 1):
        begin, end = np.asarray(corners[k], float), np.asarray(corners[k + 1], float)
        length = np.linalg.norm(end - begin)
        along = (end - begin) / length
        offset = LANES["narrow_offset"] if classes[k] == "narrow" else LANES["wide_offset"]
        right = np.array([along[1], -along[0]])
        for t in np.linspace(0, length, 41):
            if min(t, length - t) < 2.0 + 0.8 and (k == 0 or k == len(corners) - 2):
                continue  # ramps
            if min(t, length - t) < 0.8:
                continue  # corners
            lane = begin + t * along + offset * right
            assert np.min(np.linalg.norm(path.points - lane, axis=1)) < 0.03
            ray = route_lane_direction(
                lane, begin, end, offset, 1.0 / 3.0, 2.0, ramp_in=k == 0, ramp_out=False
            )
            np.testing.assert_allclose(ray, along, atol=1e-9)


def test_lane_path_without_lanes_is_the_route_and_projection_is_local():
    start, route, goal = [1.0, 1.0], [[1.0, 5.0], [6.0, 5.0]], [6.0, 2.0, -1.57]
    path = lane_path(start, route, goal, None, None, 0.5)
    assert path.arc[-1] == pytest.approx(4 + 5 + 3)
    for s in np.linspace(0, path.arc[-1], 37):
        point, tangent = path.at(s)
        assert np.linalg.norm(tangent) == pytest.approx(1)
        assert path.project(point, s - 0.5, s + 0.5) == pytest.approx(s, abs=1e-9)
        lateral = point + 0.3 * np.array([-tangent[1], tangent[0]])
        assert abs(path.project(lateral, s - 0.5, s + 0.5) - s) <= 0.3 + 1e-9
    # Only the window is searched: the far side of the route is never selected.
    assert path.project([6.0, 2.2], 0.0, 4.0) <= 4.0
    assert path.at(-1.0)[0] == pytest.approx(start) and path.at(99)[0] == pytest.approx(goal[:2])


def test_virtual_target_lead_is_bounded_and_decays_on_track():
    path = lane_path([0.0, 0.0], [], [30.0, 0.0, 0.0], None, None, 0.5)
    probe = SimpleNamespace(
        paths=[path],
        progress=np.zeros(1),
        task={"cruise_speed": 0.35},
        dmpc=DMPCParameters(),
    )
    standing = State(0.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(400):  # a stopped robot: the target runs ahead, at most the bound
        DMPC.update_progress(probe, 0, standing)
        assert 0 <= probe.progress[0] <= PROGRESS_LEAD + 1e-12
    assert probe.progress[0] == pytest.approx(PROGRESS_LEAD, abs=0.05)
    x = 0.0
    for _ in range(200):  # on track at the cruise speed, the lead decays
        x += 0.035
        DMPC.update_progress(probe, 0, State(x, 0.0, 0.0, 0.35, 0.0))
    assert 0 <= probe.progress[0] - x < 0.04  # one planning step at the cruise speed
    DMPC.update_progress(probe, 0, State(x + 0.4, 0.1, 0.0, 0.35, 0.0))  # ahead of it
    assert probe.progress[0] == pytest.approx(x + 0.4)
    for _ in range(400):
        DMPC.update_progress(probe, 0, State(29.99, 0.0, 0.0, 0.0, 0.0))
    assert probe.progress[0] <= path.arc[-1]
