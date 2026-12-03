"""Non-holonomic ORCA (NH-ORCA) after Alonso-Mora et al., on the second-order drive.

Each robot is a disk of radius ``r + epsilon`` (circumscribed radius plus the
declared tracking-error bound ``epsilon``; the pair clearance is split evenly and
the wall clearance added in full). Every control period each robot

1. builds the ORCA half-planes of all other robots (reciprocal, half the
   avoidance each, time horizon ``tau``; RVO2's collision case uses one control
   period), and one supporting half-plane per nearby wall or rack box: with
   ``d`` the centre distance and ``n`` the unit direction to the closest point,
   ``n @ u <= (d - R) / tau_obs``. That half-plane contains no velocity whose
   straight path meets the inflated obstacle within ``tau_obs`` (a supporting
   hyperplane of the convex set), so it is a conservative linearisation of the
   static ORCA line;
2. selects the holonomic velocity closest to its preferred one inside the
   half-planes, the max-speed disk and the allowed-holonomic-velocity polygon
   P_AHV (RVO2's incremental linear programs, ported line by line: LP2, and LP3
   minimising the largest penetration of the agent lines when LP2 fails;
   walls, boxes and P_AHV stay hard as RVO2's obstacle lines do; a robot that
   is braking or holding in the shared stopping automaton does not avoid, so
   its neighbours take the whole avoidance (RVO2's static-agent convention);
   should the walls and boxes conflict with P_AHV, which RVO2 excludes, only
   P_AHV stays hard and LP3 also minimises the static penetration);
3. maps it to ``(v, omega)`` with the NH-ORCA tracking law: relative angle
   ``phi``, alignment time ``T = max(T0, |phi|/omega_max)``, ``omega = phi/T``
   and ``v = V phi sin(phi) / (2 (1 - cos phi))`` (the speed that puts the arc
   end closest to the holonomic point at ``T``), and tracks that reference in
   one period inside the shared cruise box (the fastest admissible tracking).

P_AHV is the set of holonomic velocities whose kinematic tracking error stays
below ``epsilon``; the error is linear in the speed, so the admissible speed in
direction ``phi`` is ``min(max_speed, epsilon / E1(phi))`` with ``E1`` the
error per unit speed. The polygon is the largest (sum of reciprocal radii) one
with vertices on fixed rays that is convex and inside that region: in the
reciprocal radii both convexity and containment of every edge are linear, so it
is one small linear program, solved once per parameter set. Vertices whose
edges turn by less than ``TURN`` are then dropped (each removal replaces two
edges by their chord, so the polygon only shrinks), because RVO2's line
programs treat nearly parallel lines as parallel.

The preferred velocity follows the same route-lane rays at the shared nominal
speed profile. Full's pair circulation is not added: ORCA's reciprocal
half-planes are this method's avoidance. Goal braking and holding use the shared
stopping automaton. The kinematic bound does not cover the second-order lag
(acceleration limits); that gap belongs to the published method, and the
independent rectangle oracle records its effect.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

from python_sim.baselines.planner_records import PlannerSolution, planner_result
from python_sim.benchmarks.nominal import APPROACH_GAIN, TERMINAL_DISTANCE
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.dynamics.diff_drive_2nd_order import wrap_angle

RVO_EPSILON = 1e-5
TURN = 1e-3  # smallest sine of the turn between consecutive P_AHV edges
STOPPED = (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD)


@dataclass(frozen=True)
class ORCAParameters:
    tracking_error: float = 0.05
    alignment_time: float = 0.5
    time_horizon: float = 5.0
    obstacle_time_horizon: float = 2.0
    max_speed: float = 0.6
    rays: int = 48

    def __post_init__(self):
        values = [v for k, v in vars(self).items() if k != "rays"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values):
            raise ValueError("ORCA parameters must be finite and positive")
        if type(self.rays) is not int or self.rays < 8 or self.rays % 4:
            raise ValueError("P_AHV needs a multiple of four rays, at least eight")


def tracking_speed_factor(phi: float) -> float:
    """v / V of the NH-ORCA law: phi sin(phi) / (2 (1 - cos phi)), 1 at phi = 0."""
    if abs(phi) < 1e-6:
        return 1.0 - phi * phi / 12
    return phi * math.sin(phi) / (2 * (1 - math.cos(phi)))


def tracking_reference(phi, speed, parameters: ORCAParameters, omega_max):
    """(v, omega) tracking a holonomic velocity of ``speed`` at relative angle ``phi``."""
    alignment = max(parameters.alignment_time, abs(phi) / omega_max)
    return speed * tracking_speed_factor(phi), phi / alignment


def unit_tracking_error(phi, parameters: ORCAParameters, omega_max, samples=4001):
    """Largest distance to the holonomic path per unit speed; constant after alignment."""
    alignment = max(parameters.alignment_time, abs(phi) / omega_max)
    v, omega = tracking_reference(phi, 1.0, parameters, omega_max)
    t = np.linspace(0.0, alignment, samples)
    if abs(omega) < 1e-12:
        robot = np.column_stack((v * t, np.zeros_like(t)))
    else:
        robot = (v / omega) * np.column_stack((np.sin(omega * t), 1 - np.cos(omega * t)))
    holonomic = t[:, None] * np.array([math.cos(phi), math.sin(phi)])
    return float(np.max(np.linalg.norm(robot - holonomic, axis=1)))


@lru_cache(maxsize=8)
def allowed_velocity_polygon(parameters: ORCAParameters, omega_max: float, checks: int = 24):
    """CCW P_AHV vertices in the robot frame (x forward); see the module notes."""
    count = parameters.rays
    angles = -math.pi + 2 * math.pi * np.arange(count) / count
    step = 2 * math.pi / count

    def admissible(phi):
        error = unit_tracking_error(phi, parameters, omega_max)
        speed = parameters.max_speed if error == 0 else parameters.tracking_error / error
        return min(parameters.max_speed, speed)

    lower = np.array([1 / admissible(phi) for phi in angles])
    rows, bounds = [], []
    for k in range(count):
        before, after = (k - 1) % count, (k + 1) % count
        row = np.zeros(count)  # convexity: 2 cos(step) s_k <= s_(k-1) + s_(k+1)
        row[k] += 2 * math.cos(step)
        row[before] -= 1
        row[after] -= 1
        rows.append(row)
        bounds.append(0.0)
        for s in (np.arange(1, checks) / checks) * step:  # the edge k -> k+1 stays inside
            row = np.zeros(count)
            row[k] -= math.sin(step - s) / math.sin(step)
            row[after] -= math.sin(s) / math.sin(step)
            rows.append(row)
            bounds.append(-1 / admissible(angles[k] + s))
    result = linprog(
        np.ones(count),
        A_ub=np.array(rows),
        b_ub=np.array(bounds),
        bounds=[(value, None) for value in lower],
        method="highs",
    )
    if not result.success:
        raise ValueError("No convex allowed-velocity polygon was found")
    radii = 1 / result.x
    return strictly_convex(np.column_stack((radii * np.cos(angles), radii * np.sin(angles))))


def strictly_convex(vertices, turn=TURN):
    """Drop CCW vertices until every edge pair turns left by sine above ``turn``."""
    points = [tuple(map(float, v)) for v in vertices]
    removed = True
    while removed and len(points) > 3:
        removed = False
        for k in range(len(points)):
            a, b, c = points[k - 1], points[k], points[(k + 1) % len(points)]
            first, second = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
            if _det(first, second) <= turn * math.hypot(*first) * math.hypot(*second):
                del points[k]
                removed = True
                break
    return np.array(points)


def _det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def linear_program1(lines, line_no, radius, optimum, direction_opt):
    """RVO2 linearProgram1: best point on line ``line_no`` within all earlier lines."""
    point, direction = lines[line_no]
    dot = _dot(point, direction)
    discriminant = dot * dot + radius * radius - _dot(point, point)
    if discriminant < 0:
        return None
    root = math.sqrt(discriminant)
    t_left, t_right = -dot - root, -dot + root
    for other_point, other_direction in lines[:line_no]:
        denominator = _det(direction, other_direction)
        numerator = _det(other_direction, (point[0] - other_point[0], point[1] - other_point[1]))
        if abs(denominator) <= RVO_EPSILON:
            if numerator < 0:
                return None
            continue
        t = numerator / denominator
        if denominator >= 0:
            t_right = min(t_right, t)
        else:
            t_left = max(t_left, t)
        if t_left > t_right:
            return None
    if direction_opt:
        t = t_right if _dot(optimum, direction) > 0 else t_left
    else:
        t = _dot(direction, (optimum[0] - point[0], optimum[1] - point[1]))
        t = min(max(t, t_left), t_right)
    return (point[0] + t * direction[0], point[1] + t * direction[1])


def linear_program2(lines, radius, optimum, direction_opt):
    """RVO2 linearProgram2; returns (index of the first failing line or len, result)."""
    if direction_opt:
        result = (optimum[0] * radius, optimum[1] * radius)
    elif _dot(optimum, optimum) > radius * radius:
        norm = math.hypot(*optimum)
        result = (optimum[0] / norm * radius, optimum[1] / norm * radius)
    else:
        result = tuple(optimum)
    for index, (point, direction) in enumerate(lines):
        if _det(direction, (point[0] - result[0], point[1] - result[1])) > 0:
            candidate = linear_program1(lines, index, radius, optimum, direction_opt)
            if candidate is None:
                return index, result
            result = candidate
    return len(lines), result


def linear_program3(lines, hard, begin, radius, result):
    """RVO2 linearProgram3: minimise the largest penetration of the soft lines."""
    distance = 0.0
    for i in range(begin, len(lines)):
        point_i, direction_i = lines[i]
        if _det(direction_i, (point_i[0] - result[0], point_i[1] - result[1])) > distance:
            projected = list(lines[:hard])
            for j in range(hard, i):
                point_j, direction_j = lines[j]
                determinant = _det(direction_i, direction_j)
                if abs(determinant) <= RVO_EPSILON:
                    if _dot(direction_i, direction_j) > 0:
                        continue
                    new_point = (0.5 * (point_i[0] + point_j[0]), 0.5 * (point_i[1] + point_j[1]))
                else:
                    gap = (point_i[0] - point_j[0], point_i[1] - point_j[1])
                    scale = _det(direction_j, gap) / determinant
                    new_point = (
                        point_i[0] + scale * direction_i[0],
                        point_i[1] + scale * direction_i[1],
                    )
                delta = (direction_j[0] - direction_i[0], direction_j[1] - direction_i[1])
                norm = math.hypot(*delta)
                projected.append((new_point, (delta[0] / norm, delta[1] / norm)))
            previous = result
            failed, result = linear_program2(
                projected, radius, (-direction_i[1], direction_i[0]), True
            )
            if failed < len(projected):  # floating-point corner: keep the current point
                result = previous
            distance = _det(direction_i, (point_i[0] - result[0], point_i[1] - result[1]))
    return result


def agent_line(position, velocity, other_position, other_velocity, radius, tau, dt, share=0.5):
    """RVO2 ORCA line of one neighbour; this robot takes ``share`` of u (RVO2: 1/2)."""
    rel_p = (other_position[0] - position[0], other_position[1] - position[1])
    rel_v = (velocity[0] - other_velocity[0], velocity[1] - other_velocity[1])
    dist_sq = _dot(rel_p, rel_p)
    radius_sq = radius * radius
    if dist_sq > radius_sq:
        w = (rel_v[0] - rel_p[0] / tau, rel_v[1] - rel_p[1] / tau)
        w_sq = _dot(w, w)
        dot1 = _dot(w, rel_p)
        if dot1 < 0 and dot1 * dot1 > radius_sq * w_sq:
            w_len = math.sqrt(w_sq)
            unit = (w[0] / w_len, w[1] / w_len)
            direction = (unit[1], -unit[0])
            u = ((radius / tau - w_len) * unit[0], (radius / tau - w_len) * unit[1])
        else:
            leg = math.sqrt(dist_sq - radius_sq)
            if _det(rel_p, w) > 0:
                direction = (
                    (rel_p[0] * leg - rel_p[1] * radius) / dist_sq,
                    (rel_p[0] * radius + rel_p[1] * leg) / dist_sq,
                )
            else:
                direction = (
                    -(rel_p[0] * leg + rel_p[1] * radius) / dist_sq,
                    -(-rel_p[0] * radius + rel_p[1] * leg) / dist_sq,
                )
            dot2 = _dot(rel_v, direction)
            u = (dot2 * direction[0] - rel_v[0], dot2 * direction[1] - rel_v[1])
    else:
        w = (rel_v[0] - rel_p[0] / dt, rel_v[1] - rel_p[1] / dt)
        w_len = math.hypot(*w)
        unit = (w[0] / w_len, w[1] / w_len) if w_len > 0 else (1.0, 0.0)
        direction = (unit[1], -unit[0])
        u = ((radius / dt - w_len) * unit[0], (radius / dt - w_len) * unit[1])
    return ((velocity[0] + share * u[0], velocity[1] + share * u[1]), direction)


def static_line(normal, distance, radius, tau):
    """Velocities with normal @ u <= (distance - radius) / tau (valid side on the left)."""
    bound = (distance - radius) / tau
    return ((bound * normal[0], bound * normal[1]), (-normal[1], normal[0]))


def box_contact(position, obstacle):
    """(unit direction to the closest box point, centre distance); inside: outward exit."""
    x, y, theta = obstacle.pose
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = position[0] - x, position[1] - y
    local = (c * dx + s * dy, -s * dx + c * dy)
    half = (obstacle.shape.half_length, obstacle.shape.half_width)
    excess = tuple(local[k] - min(max(local[k], -half[k]), half[k]) for k in range(2))
    distance = math.hypot(*excess)
    if distance > 0:
        direction = (-excess[0] / distance, -excess[1] / distance)
    else:  # centre inside the box: the nearest face, entered from outside
        depth = [half[0] - abs(local[0]), half[1] - abs(local[1])]
        axis = int(depth[1] < depth[0])
        direction = [0.0, 0.0]
        direction[axis] = -1.0 if local[axis] >= 0 else 1.0
        distance = -depth[axis]
    return (c * direction[0] - s * direction[1], s * direction[0] + c * direction[1]), distance


class NHORCA(DistributedSafetyFilter):
    """Distributed NH-ORCA on the shared plant; ``filter`` returns planner records."""

    def __init__(self, *args, orca=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.orca = ORCAParameters() if orca is None else orca
        if not isinstance(self.orca, ORCAParameters):
            raise ValueError("orca must be ORCAParameters")
        if self.orca.max_speed > self.stopping.v_max:
            raise ValueError("ORCA max speed exceeds the legal cruise speed")
        self.polygon = allowed_velocity_polygon(self.orca, self.stopping.omega_max)
        self.task = None

    def constraints(self, states, modes, priorities=None):
        raise NotImplementedError("NH-ORCA has no affine safety rows; it is never guarded")

    def observe_task(self, task):
        self.task = task

    def radii(self, index):
        base = self.shapes[index].radius + self.orca.tracking_error
        return base + self.geometry.pair_clearance / 2, base + self.geometry.wall_clearance

    def preferred_velocity(self, index, state):
        """Holonomic preference: route-lane (or target) ray at the nominal speed profile."""
        task = self.task
        target = np.asarray(task["targets"][index][:2], dtype=float)
        delta = target - state.q[:2]
        distance = float(np.linalg.norm(delta))
        terminal_distance = getattr(task.get("nominal"), "goal_position_tolerance", TERMINAL_DISTANCE)
        if distance <= terminal_distance:
            return (0.0, 0.0)
        guidance = task["guidance"]
        ray = delta / distance if guidance is None else np.asarray(guidance[0][index], dtype=float)
        speed = min(task["cruise_speed"], APPROACH_GAIN * distance)
        return (float(speed * ray[0]), float(speed * ray[1]))

    def static_lines(self, position, radius):
        """Supporting half-planes of walls and boxes that can bind within max speed."""
        lines, margin = [], math.inf
        tau = self.orca.obstacle_time_horizon
        contacts = [
            ((w.normal[0], w.normal[1]), w.offset - w.normal @ position) for w in self.walls
        ]
        contacts += [box_contact(position, box) for box in self.obstacles]
        for normal, distance in contacts:
            margin = min(margin, distance - radius)
            if (distance - radius) / tau < self.orca.max_speed:
                lines.append(static_line(normal, distance, radius, tau))
        return lines, margin

    def filter(self, states, modes, nominal_controls, references=None, priorities=None):
        if self.task is None:
            raise ValueError("NH-ORCA needs the task (observe_task) before filtering")
        count = len(states)
        dt = self.stopping.dt
        positions = [(float(s.x), float(s.y)) for s in states]
        velocities = [(s.v * math.cos(s.theta), s.v * math.sin(s.theta)) for s in states]
        solutions, seconds, boxes, static_h = [], [], [], []
        for i, (state, mode, drive) in enumerate(zip(states, modes, self.drives, strict=True)):
            start = time.perf_counter()
            box = net_input_box(state, mode, drive, self.stopping)
            boxes.append(box)
            pair_radius, static_radius = self.radii(i)
            hard, margin = self.static_lines(np.array(positions[i]), static_radius)
            static_h.append(margin)
            if mode in STOPPED:  # the shared stopping automaton brakes to rest and holds
                net = box.clip(-state.nu / dt)
                solutions.append(PlannerSolution(drive.raw_control(state.nu, net), 1, 0.0))
                seconds.append(time.perf_counter() - start)
                continue
            c, s = math.cos(state.theta), math.sin(state.theta)
            polygon = [(c * x - s * y, s * x + c * y) for x, y in self.polygon]
            allowed = []
            for k, vertex in enumerate(polygon):
                following = polygon[(k + 1) % len(polygon)]
                edge = (following[0] - vertex[0], following[1] - vertex[1])
                norm = math.hypot(*edge)
                allowed.append((vertex, (edge[0] / norm, edge[1] / norm)))
            lines = allowed + hard
            for j in range(count):
                if j != i:
                    radius = pair_radius + self.radii(j)[0]
                    lines.append(
                        agent_line(
                            positions[i],
                            velocities[i],
                            positions[j],
                            velocities[j],
                            radius,
                            self.orca.time_horizon,
                            dt,
                            1.0 if modes[j] in STOPPED else 0.5,
                        )
                    )
            preferred = self.preferred_velocity(i, state)
            failed, chosen = linear_program2(lines, self.orca.max_speed, preferred, False)
            tier = 1
            if failed < len(lines):
                fixed = len(allowed) + len(hard)
                fixed = fixed if failed >= fixed else len(allowed)
                chosen = linear_program3(lines, fixed, failed, self.orca.max_speed, chosen)
                tier = 2
            slack = max([0.0] + [_det(d, (p[0] - chosen[0], p[1] - chosen[1])) for p, d in lines])
            speed = math.hypot(*chosen)
            if speed > 0:
                phi = wrap_angle(math.atan2(chosen[1], chosen[0]) - state.theta)
                reference = tracking_reference(phi, speed, self.orca, self.stopping.omega_max)
            else:  # at rest on the goal: the shared nominal aligns the heading in place
                omega = 0.0 if references is None else float(references[i][1])
                reference = (0.0, omega)
            net = box.clip((np.asarray(reference) - state.nu) / dt)
            solutions.append(PlannerSolution(drive.raw_control(state.nu, net), tier, slack))
            seconds.append(time.perf_counter() - start)
        pair_h = {}
        for i in range(count):
            for j in range(i + 1, count):
                gap = math.dist(positions[i], positions[j])
                pair_h[i, j] = gap - self.radii(i)[0] - self.radii(j)[0]
        return planner_result(
            states,
            self.drives,
            self.stopping,
            boxes,
            solutions,
            seconds,
            pair_h,
            static_h,
            priorities,
        )
