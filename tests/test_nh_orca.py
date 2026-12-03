"""Independent checks of the NH-ORCA baseline: RVO2 programs, half-planes, P_AHV, tracking."""

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import linprog

from python_sim.baselines.nh_orca import (
    TURN,
    ORCAParameters,
    agent_line,
    allowed_velocity_polygon,
    box_contact,
    linear_program2,
    linear_program3,
    static_line,
    strictly_convex,
    tracking_reference,
    tracking_speed_factor,
    unit_tracking_error,
)
from python_sim.benchmarks.world import StaticRectangle, rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle, Wall

PARAMETERS = ORCAParameters()
OMEGA_MAX = 0.6


def random_line(rng, spread=0.5):
    angle = rng.uniform(-math.pi, math.pi)
    return (tuple(rng.uniform(-spread, spread, 2)), (math.cos(angle), math.sin(angle)))


def violation(line, u):
    """RVO2 convention: the valid side is left of the direction; > 0 means violated."""
    (px, py), (dx, dy) = line
    return dx * (py - u[1]) - dy * (px - u[0])


def brute_force_projection(lines, radius, optimum):
    """Closest feasible point by enumerating every vertex/edge candidate exactly."""
    candidates = [np.asarray(optimum, float)]
    for p, d in lines:
        p, d = np.asarray(p), np.asarray(d)
        candidates.append(p + d * (d @ (np.asarray(optimum) - p)))
        b, c = p @ d, p @ p - radius**2  # line-circle intersections
        if b * b - c >= 0:
            candidates += [p + d * (-b + s * math.sqrt(b * b - c)) for s in (-1, 1)]
    for (p, d), (q, e) in itertools.combinations(lines, 2):
        p, d, q, e = map(np.asarray, (p, d, q, e))
        det = d[0] * e[1] - d[1] * e[0]
        if abs(det) > 1e-12:
            t = ((q - p)[0] * e[1] - (q - p)[1] * e[0]) / det
            candidates.append(p + t * d)
    norm = np.linalg.norm(optimum)
    candidates.append(np.asarray(optimum) * (radius / norm if norm > 0 else 0))
    feasible = [
        u
        for u in candidates
        if np.linalg.norm(u) <= radius + 1e-9 and all(violation(line, u) <= 1e-9 for line in lines)
    ]
    if not feasible:
        return None
    return min(feasible, key=lambda u: np.linalg.norm(u - optimum))


def test_linear_program2_matches_the_brute_force_projection():
    rng = np.random.default_rng(11)
    solved = infeasible = 0
    for _ in range(400):
        lines = [random_line(rng) for _ in range(rng.integers(1, 6))]
        optimum = tuple(rng.uniform(-1, 1, 2))
        failed, result = linear_program2(lines, 0.6, optimum, False)
        expected = brute_force_projection(lines, 0.6, optimum)
        if failed == len(lines):
            assert expected is not None
            np.testing.assert_allclose(result, expected, atol=1e-7)
            solved += 1
        else:
            assert brute_force_projection(lines[: failed + 1], 0.6, optimum) is None
            infeasible += 1
    assert solved > 100 and infeasible > 20


def test_linear_program3_minimises_the_largest_soft_penetration():
    rng = np.random.default_rng(29)
    radius, sides = 0.6, 2048
    angles = 2 * math.pi * np.arange(sides) / sides
    disk = [
        ((radius * math.cos(a), radius * math.sin(a)), (-math.sin(a), math.cos(a))) for a in angles
    ]
    checked = 0
    for _ in range(300):
        hard = [random_line(rng, 0.2) for _ in range(rng.integers(0, 3))]
        soft = [random_line(rng, 0.7) for _ in range(rng.integers(2, 6))]
        lines = hard + soft
        failed, result = linear_program2(lines, radius, tuple(rng.uniform(-1, 1, 2)), False)
        if failed == len(lines) or failed < len(hard):
            continue
        result = linear_program3(lines, len(hard), failed, radius, result)
        assert np.hypot(*result) <= radius + 1e-9
        assert all(violation(line, result) <= 1e-9 for line in hard)
        achieved = max(violation(line, result) for line in soft)
        # minimise t: soft violations <= t, hard <= 0, inside the tangent polygon of the disk
        rows, bounds = [], []
        for group, slack in ((soft, 1.0), (hard + disk, 0.0)):
            for p, d in group:  # violation = d0 (p1 - u1) - d1 (p0 - u0) = d1 u0 - d0 u1 + c
                rows.append([d[1], -d[0], -slack])
                bounds.append(-(d[0] * p[1] - d[1] * p[0]))
        best = linprog([0, 0, 1], A_ub=rows, b_ub=bounds, bounds=[(None, None)] * 3, method="highs")
        assert best.success
        # The tangent polygon relaxes the disk: nothing beats it, LP3 is within 1e-5.
        assert best.fun - 1e-9 <= achieved <= best.fun + 1e-5
        checked += 1
    assert checked > 50


@pytest.mark.parametrize("share", [0.5, 1.0])
def test_orca_lines_keep_straight_paths_apart_within_the_horizon(share):
    rng = np.random.default_rng(7 if share == 0.5 else 8)
    radius, tau, tested = 1.3, 5.0, 0
    times = np.linspace(0, tau, 2001)
    for _ in range(300):
        pa, pb = rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)
        if np.linalg.norm(pa - pb) <= radius + 0.05:
            continue
        va, vb = rng.uniform(-0.5, 0.5, 2), rng.uniform(-0.5, 0.5, 2)
        line_a = agent_line(pa, va, pb, vb, radius, tau, 0.02, share)
        line_b = agent_line(pb, vb, pa, va, radius, tau, 0.02, 1 - share)
        for _ in range(5):
            ua, ub = rng.uniform(-0.8, 0.8, 2), rng.uniform(-0.8, 0.8, 2)
            if share == 1.0:
                ub = vb  # the stopped neighbour keeps its velocity
            if violation(line_a, ua) > 0 or violation(line_b, ub) > 0:
                continue
            gap = np.linalg.norm((pa - pb)[None] + times[:, None] * (ua - ub)[None], axis=1)
            assert np.min(gap) >= radius - 1e-6
            tested += 1
    assert tested > 100


def point_box_distance(points, box):
    """Exact distance of points to a box (zero inside), vectorised."""
    x, y, theta = box.pose
    c, s = math.cos(theta), math.sin(theta)
    d = np.atleast_2d(points) - (x, y)
    local = np.column_stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]))
    half = (box.shape.half_length, box.shape.half_width)
    return np.linalg.norm(np.maximum(np.abs(local) - half, 0), axis=1)


def test_static_half_planes_are_conservative_for_walls_and_boxes():
    rng = np.random.default_rng(5)
    box = StaticRectangle((0.5, -0.4, 0.3), Rectangle(1.3, 0.4), "box")
    wall = Wall([0.6, -0.8], 2.0)
    point = Rectangle(1e-9, 1e-9)
    radius, tau, tested = 0.65, 2.0, 0
    times = np.linspace(0, tau, 401)[:, None]
    for _ in range(600):
        p = rng.uniform(-3, 3, 2)
        normal, distance = box_contact(p, box)
        centre = rectangle_distance([*p, 0.0], box.pose, point, box.shape)
        assert point_box_distance(p, box)[0] == pytest.approx(max(centre, 0), abs=1e-7)
        if centre > 1e-6:
            assert distance == pytest.approx(centre, abs=1e-7)
            closest = p + distance * np.asarray(normal)
            assert point_box_distance(closest, box)[0] <= 1e-9
        else:
            assert distance <= 0
        wall_distance = wall.offset - wall.normal @ p
        for (n, gap), clearance in (
            ((normal, distance), lambda x: point_box_distance(x, box)),
            ((tuple(wall.normal), wall_distance), lambda x: wall.offset - x @ wall.normal),
        ):
            if gap < radius:
                continue
            line = static_line(n, gap, radius, tau)
            for _ in range(5):
                u = rng.uniform(-1, 1, 2)
                if violation(line, u) > 0:
                    continue
                assert np.min(clearance(p[None] + times * u[None])) >= radius - 1e-9
                tested += 1
    assert tested > 600


def test_tracking_law_and_error_match_an_independent_unicycle_simulation():
    assert tracking_speed_factor(0.0) == 1.0
    assert tracking_speed_factor(1e-7) == pytest.approx(1.0)
    for phi in (0.1, -0.4, 0.9, -1.6, 2.5):
        v, omega = tracking_reference(phi, 1.0, PARAMETERS, OMEGA_MAX)
        alignment = max(PARAMETERS.alignment_time, abs(phi) / OMEGA_MAX)
        assert abs(omega) <= OMEGA_MAX + 1e-12 and omega * alignment == pytest.approx(phi)
        dt, x, y, theta, worst = 1e-4, 0.0, 0.0, 0.0, 0.0
        for k in range(round(alignment / dt)):
            x, y = (
                x + dt * v * math.cos(theta + 0.5 * dt * omega),
                y + dt * v * math.sin(theta + 0.5 * dt * omega),
            )
            theta += dt * omega
            t = (k + 1) * dt
            worst = max(worst, math.hypot(x - t * math.cos(phi), y - t * math.sin(phi)))
        assert theta == pytest.approx(phi, abs=1e-3)
        assert unit_tracking_error(phi, PARAMETERS, OMEGA_MAX) == pytest.approx(worst, abs=2e-4)


def test_allowed_velocity_polygon_is_convex_and_inside_the_tracking_region():
    polygon = allowed_velocity_polygon(PARAMETERS, OMEGA_MAX)
    count = len(polygon)
    assert 8 <= count <= PARAMETERS.rays
    for k in range(count):
        a, b, c = polygon[k - 1], polygon[k], polygon[(k + 1) % count]
        first, second = b - a, c - b
        cross = first[0] * second[1] - first[1] * second[0]
        assert cross > TURN * np.linalg.norm(first) * np.linalg.norm(second)
    assert np.all(np.linalg.norm(polygon, axis=1) <= PARAMETERS.max_speed + 1e-12)
    # Every boundary point, sampled finer than the LP checks, keeps the error bound.
    for k in range(count):
        for s in np.linspace(0, 1, 41):
            point = (1 - s) * polygon[k] + s * polygon[(k + 1) % count]
            phi, speed = math.atan2(point[1], point[0]), float(np.linalg.norm(point))
            error = speed * unit_tracking_error(phi, PARAMETERS, OMEGA_MAX, samples=1001)
            assert error <= PARAMETERS.tracking_error * (1 + 2e-3)
    # Straight ahead is unrestricted; reversing is essentially excluded.
    assert np.max(polygon[:, 0]) == pytest.approx(PARAMETERS.max_speed)
    assert np.min(polygon[:, 0]) > -0.02
    removed = strictly_convex([(0, 0), (1, 0), (2, 0), (2, 1), (0, 1)])
    assert [tuple(p) for p in removed] == [(0, 0), (2, 0), (2, 1), (0, 1)]


def test_orca_parameters_are_validated():
    with pytest.raises(ValueError):
        ORCAParameters(tracking_error=0.0)
    with pytest.raises(ValueError):
        ORCAParameters(rays=10)
    with pytest.raises(ValueError):
        ORCAParameters(time_horizon=math.inf)
