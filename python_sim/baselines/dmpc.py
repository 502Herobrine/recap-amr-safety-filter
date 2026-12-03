"""Shape-aware distributed nonlinear MPC (Shape-Aware DMPC) on the second-order drive.

Every robot plans its own trajectory; at each replanning instant the robots
plan one after another in index order (sequential, Gauss-Seidel DMPC). Robot
``i`` keeps clear of the new plans of robots ``j < i`` and of the previous
plans of robots ``j > i`` shifted by one planning step; each later robot then
keeps clear of ``i``'s new plan, so the applied plans are pairwise consistent.

Each robot's optimal control problem (CasADi multiple shooting, IPOPT):

* model: the second-order differential drive with the net acceleration held
  over each planning interval ``planning_step`` (speed, rate and heading exact,
  position by the plant's 10-node Gauss-Legendre quadrature);
* inputs within the guaranteed net limits; ``v`` in ``[v_min, min(v_max, cruise)]``
  (reversing allowed; the shared cruise speed caps every method's nominal) and
  ``|omega| <= omega_max`` at every node; terminal rest
  (``v = omega = 0``), which keeps the shifted previous plan feasible;
* geometry: the Smooth SAT certificate of the two rectangles (Proposition 1,
  the same function as Full's) against every robot within ``neighbor_range``,
  the same certificate against every rack box whose centre distance is within
  ``obstacle_range``, and the smooth wall certificate; each must exceed its
  declared clearance plus an inter-sample margin at every planning node and
  every interval midpoint;
* cost: tracking of a reference on the robot's lane path (position, heading,
  speed, terminal position) plus input effort. The lane path is the shared
  right-hand route lane (the offsets and ramps of ``route_lane_direction``)
  with mitred corners; the reference rows advance from a virtual target on it
  at the shared speed profile ``min(cruise, 1.5 * remaining)`` and end at the
  goal pose at rest. The target keeps within a bounded lead of the robot's
  projection on the path (``update_progress``).

The robots replan every ``planning_step`` (an integer number of control
periods) and hold the first planned net acceleration in between, so the plant
follows the plan up to quadrature round-off. IPOPT starts from the shifted
previous plan (primal warm start); when it does not return a point that meets
every constraint within ``feasibility_tolerance``, the shifted previous plan is
applied (tier 2), and without one the robot brakes. In sequential order the
shifted previous plans stay pairwise feasible (earlier robots planned against
them; ranges exceed what two robots close in one horizon), so the fallback
keeps every constraint up to round-off. Goal braking and holding use the
shared stopping automaton, whose predictions the other robots use. The
applied box is the bidirectional velocity box of one control period inside
the net limits.

Records: the tier and slack of the plan being applied (held between replans;
slack is the plan's largest constraint violation in its own units), the OCP
wall time on replanning steps only (NaN otherwise), and the Smooth SAT pair
and static certificates of the current poses as pair/static values.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from functools import lru_cache
from types import SimpleNamespace

import casadi as ca
import numpy as np

from python_sim import acceleration
from python_sim.baselines.planner_records import PlannerSolution, planner_result
from python_sim.benchmarks.nominal import APPROACH_GAIN, TERMINAL_DISTANCE, smoothstep
from python_sim.controller import DistributedSafetyFilter
from python_sim.core._batch_geometry import obstacle_geometries
from python_sim.core._batch_geometry import pair_geometry as batch_pair_geometry
from python_sim.core.smooth_sat_cbf import wall_geometry
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import State

GAUSS_NODES, GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(10)
STOPPED = (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD)
NEIGHBOR_SLOTS = (0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48)
OBSTACLE_SLOTS = (0, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64)
FAR = 1.0e4  # unused slots sit this far away, where their constraints are inactive
PATH_SPACING = 0.05  # lane path samples (m)
PROGRESS_BACK, PROGRESS_AHEAD = 0.25, 1.0  # projection window around the progress (m)
PROGRESS_LEAD, LEAD_TIME = 0.5, 2.0  # virtual-target lead bound (m) and decay (s)
PASS_MARGIN = 0.25  # lane paths run this far past each waypoint passing line (m)


@dataclass(frozen=True)
class DMPCParameters:
    planning_step: float = 0.1
    horizon_steps: int = 20
    neighbor_range: float = 4.0
    obstacle_range: float = 2.5
    pair_margin: float = 0.05
    static_margin: float = 0.03
    position_weight: float = 10.0
    heading_weight: float = 1.0
    speed_weight: float = 1.0
    terminal_weight: float = 50.0
    acceleration_weight: float = 0.1
    angular_acceleration_weight: float = 0.1
    tolerance: float = 1e-6
    acceptable_tolerance: float = 1e-4
    feasibility_tolerance: float = 1e-6
    max_iterations: int = 200
    position_tolerance_m: float = 1e-6
    heading_tolerance_rad: float = 1e-6
    speed_tolerance_mps: float = 1e-6
    rate_tolerance_radps: float = 1e-6
    acceleration_tolerance_mps2: float = 1e-6
    angular_acceleration_tolerance_radps2: float = 1e-6
    geometry_tolerance_m: float = 1e-6

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in ("horizon_steps", "max_iterations"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{item.name} must be a positive integer")
            elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{item.name} must be finite and nonnegative")
        positive = ("planning_step", "neighbor_range", "obstacle_range", "position_weight")
        positive += ("tolerance", "acceptable_tolerance", "feasibility_tolerance")
        positive += ("position_tolerance_m", "heading_tolerance_rad", "speed_tolerance_mps",
                     "rate_tolerance_radps", "acceleration_tolerance_mps2",
                     "angular_acceleration_tolerance_radps2", "geometry_tolerance_m")
        if any(getattr(self, name) <= 0 for name in positive):
            raise ValueError("Steps, ranges, tolerances and the position weight must be positive")


def support_radius(angle, length, width, epsilon, m=np):
    """Smooth support radius of a rectangle along an axis at ``angle`` (numpy or CasADi)."""
    return length * m.sqrt(m.cos(angle) ** 2 + epsilon**2) + width * m.sqrt(
        m.sin(angle) ** 2 + epsilon**2
    )


def sat_gaps(qi, qj, half_i, half_j, geometry, clearance, m=np):
    """The four Smooth SAT axis gaps of Proposition 1 (numpy or CasADi operands)."""
    dx, dy = qj[0] - qi[0], qj[1] - qi[1]
    gaps = []
    for owner in (qi, qj):
        for phase in (0.0, math.pi / 2):
            phi = owner[2] + phase
            z = m.cos(phi) * dx + m.sin(phi) * dy
            gap = m.sqrt(z**2 + geometry.epsilon_d**2) - geometry.epsilon_d - clearance
            for body, half in ((qi, half_i), (qj, half_j)):
                gap = gap - support_radius(body[2] - phi, half[0], half[1], geometry.epsilon_s, m)
            gaps.append(gap)
    return gaps


def smooth_maximum(gaps, kappa):
    """CasADi log-sum-exp lower bound of the maximum minus ln(4)/kappa, shifted for range."""
    stacked = ca.vertcat(*gaps)
    top = ca.mmax(stacked)
    return top + ca.log(ca.sum1(ca.exp(kappa * (stacked - top))) / len(gaps)) / kappa


def held_state(x, u, tau, m=np):
    """State after holding net acceleration ``u`` for ``tau`` (the plant's integration)."""
    if m is np and acceleration.ENABLED:
        from python_sim.dynamics._jit_drive import plan_held_state

        return plan_held_state(
            np.asarray(x, float), np.asarray(u, float), tau, GAUSS_NODES, GAUSS_WEIGHTS
        ).tolist()
    px, py, theta, v, omega = (x[k] for k in range(5))
    a, alpha = u[0], u[1]
    sx = sy = 0.0
    for node, weight in zip(GAUSS_NODES, GAUSS_WEIGHTS, strict=True):
        s = 0.5 * tau * (node + 1)
        heading = theta + omega * s + 0.5 * alpha * s**2
        speed = v + a * s
        sx = sx + weight * speed * m.cos(heading)
        sy = sy + weight * speed * m.sin(heading)
    return [
        px + 0.5 * tau * sx,
        py + 0.5 * tau * sy,
        theta + omega * tau + 0.5 * alpha * tau**2,
        v + a * tau,
        omega + alpha * tau,
    ]


@dataclass(frozen=True)
class Plan:
    """Nodes (N+1, 5) at multiples of the planning step and held inputs (N, 2)."""

    states: np.ndarray
    inputs: np.ndarray

    def timeline(self, step):
        """Poses (2N, 3) at every interval midpoint and node after the first, in time order."""
        if acceleration.ENABLED:
            from python_sim.dynamics._jit_drive import plan_timeline

            return plan_timeline(self.states, self.inputs, step, GAUSS_NODES, GAUSS_WEIGHTS)
        poses = []
        for x, u, following in zip(self.states[:-1], self.inputs, self.states[1:], strict=True):
            poses.append(held_state(x, u, step / 2)[:3])
            poses.append(following[:3])
        return np.array(poses, dtype=float)

    def shifted(self):
        """The same plan one interval later, holding the terminal rest state."""
        return Plan(
            np.vstack((self.states[1:], self.states[-1:])),
            np.vstack((self.inputs[1:], np.zeros((1, 2)))),
        )

    def vector(self):
        return np.concatenate((self.states.ravel(), self.inputs.ravel()))


@dataclass(frozen=True)
class LanePath:
    """Polyline (M, 2) with cumulative arc length (M,), no repeated points."""

    points: np.ndarray
    arc: np.ndarray

    def at(self, s):
        """Position and unit tangent at arc length ``s`` (clamped to the path)."""
        s = min(max(float(s), 0.0), float(self.arc[-1]))
        k = min(int(np.searchsorted(self.arc, s, side="right")) - 1, len(self.arc) - 2)
        tangent = (self.points[k + 1] - self.points[k]) / (self.arc[k + 1] - self.arc[k])
        return self.points[k] + (s - self.arc[k]) * tangent, tangent

    def project(self, position, low, high):
        """Arc length of the closest path point whose arc length lies in [low, high]."""
        low, high = max(low, 0.0), min(high, float(self.arc[-1]))
        start, end = self.arc[:-1], self.arc[1:]
        keep = np.flatnonzero((end >= low) & (start <= high))
        a, b = self.points[keep], self.points[keep + 1]
        length = end[keep] - start[keep]
        position = np.asarray(position, dtype=float)
        t = np.einsum("ij,ij->i", position - a, b - a) / length**2
        s = np.clip(
            start[keep] + t * length, np.maximum(start[keep], low), np.minimum(end[keep], high)
        )
        closest = a + ((s - start[keep]) / length)[:, None] * (b - a)
        best = int(np.argmin(np.linalg.norm(closest - position, axis=1)))
        return float(s[best])


def lane_path(start, route, goal, classes, lanes, switch, spacing=PATH_SPACING):
    """The shared right-hand route lane of one robot as a polyline with mitred corners.

    Segments run start -> waypoints -> goal; each lane is ``route_lane_direction``'s
    (offset to the right by the segment class, ramped in on the first segment and
    out on the last). Consecutive lanes are cut or extended to their intersection;
    parallel joints are connected directly. Every lane runs at least
    ``PASS_MARGIN`` past its waypoint's passing line (the shared rule of
    ``route_targets``: ``switch`` before the waypoint) before a chord joins the
    next lane, so a robot on the path passes every waypoint and its route ends
    for the shared goal braking. Without lanes the path is the route.
    """
    corners = [np.asarray(c, dtype=float)[:2] for c in (start, *route, goal)]
    lines = []
    for k in range(len(corners) - 1):
        begin, segment = corners[k], corners[k + 1] - corners[k]
        length = float(np.linalg.norm(segment))
        if not length > 0:
            raise ValueError("Route segments need positive length")
        along = segment / length
        offset = 0.0
        if lanes is not None:
            offset = lanes["narrow_offset"] if classes[k] == "narrow" else lanes["wide_offset"]
        lines.append((begin, along, np.array([-along[1], along[0]]), length, offset))
    last = len(lines) - 1

    def point(k, t):
        begin, along, left, length, offset = lines[k]
        lateral = offset
        if lanes is not None and k == 0:
            lateral *= smoothstep(t / lanes["ramp_m"])
        if lanes is not None and k == last:
            lateral *= smoothstep((length - t) / lanes["ramp_m"])
        return begin + t * along - lateral * left

    bounds = [[0.0, line[3]] for line in lines]
    for k in range(last):
        first, second, length = lines[k][1], lines[k + 1][1], lines[k][3]
        cross = first[0] * second[1] - first[1] * second[0]
        end, begin = length, 0.0
        if abs(cross) >= 1e-9:
            d = point(k + 1, 0.0) - point(k, length)
            end = length + (d[0] * second[1] - d[1] * second[0]) / cross
            begin = (d[0] * first[1] - d[1] * first[0]) / cross
        needed = length - switch + PASS_MARGIN
        if end < needed:  # cross the passing line, then a chord to the next lane
            end, begin = needed, begin + needed - end
        if end > bounds[k][0] and begin < bounds[k + 1][1]:
            bounds[k][1], bounds[k + 1][0] = end, begin
    samples = []
    for k, (low, high) in enumerate(bounds):
        count = max(1, math.ceil((high - low) / spacing))
        samples += [point(k, t) for t in np.linspace(low, high, count + 1)]
    points = [samples[0]]
    for q in samples[1:]:
        if np.linalg.norm(q - points[-1]) > 1e-9:
            points.append(q)
    points = np.array(points)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return LanePath(points, arc)


def braking_plan(state, steps, step, limits):
    """Fastest stop at the net limits, then rest: the plan of a robot without one."""
    x, rows, inputs = state.as_array(), [state.as_array()], []
    for _ in range(steps):
        u = np.clip(-x[3:] / step, -limits, limits)
        x = np.array(held_state(x, u, step), dtype=float)
        rows.append(x)
        inputs.append(u)
    return Plan(np.array(rows), np.array(inputs))


def _slots(count, sizes):
    return next(size for size in sizes if size >= count)


RESIDUAL_CATEGORIES = (
    "dynamics_position_m", "dynamics_heading_rad", "dynamics_speed_mps",
    "dynamics_rate_radps", "geometry_m", "position_bound_m", "heading_bound_rad",
    "speed_bound_mps", "rate_bound_radps", "acceleration_bound_mps2",
    "angular_acceleration_bound_radps2",
)


def categorized_violation(w, g, lbg, ubg, lbx, ubx, steps):
    """Residuals in physical units; shooting row order is X,Y,theta,v,omega."""
    if not np.isfinite(w).all() or not np.isfinite(g).all():
        raise ValueError("Nonfinite OCP point")
    row = np.maximum.reduce((np.zeros_like(g), lbg - g, g - ubg))
    bound = np.maximum.reduce((np.zeros_like(w), lbx - w, w - ubx))
    model = row[:5 * steps].reshape(-1, 5)
    state = bound[:5 * (steps + 1)].reshape(-1, 5)
    control = bound[5 * (steps + 1):].reshape(-1, 2)
    def peak(a):
        return float(np.max(a, initial=0.0))
    return dict(zip(RESIDUAL_CATEGORIES, (
        peak(model[:, :2]), peak(model[:, 2]), peak(model[:, 3]), peak(model[:, 4]),
        peak(row[5 * steps:]), peak(state[:, :2]), peak(state[:, 2]),
        peak(state[:, 3]), peak(state[:, 4]), peak(control[:, 0]), peak(control[:, 1]),
    ), strict=True))


def residual_tolerances(parameters):
    p = parameters
    return dict(zip(RESIDUAL_CATEGORIES, (
        p.position_tolerance_m, p.heading_tolerance_rad, p.speed_tolerance_mps,
        p.rate_tolerance_radps, p.geometry_tolerance_m, p.position_tolerance_m,
        p.heading_tolerance_rad, p.speed_tolerance_mps, p.rate_tolerance_radps,
        p.acceleration_tolerance_mps2, p.angular_acceleration_tolerance_radps2,
    ), strict=True))


@lru_cache(maxsize=64)
def build_problem(parameters, halves, geometry, limits, velocity, neighbors, obstacles, walls):
    """IPOPT solver and constraint function of one slot layout (cached per process).

    Variables: nodes X (5, N+1) then inputs U (2, N), column-major. Parameters:
    reference (4, N), neighbour poses (3, neighbors * 2N), obstacles (5, k) as
    pose and half sizes, walls (3, w) as unit normal and offset.
    """
    steps, step = parameters.horizon_steps, parameters.planning_step
    nodes = ca.SX.sym("X", 5, steps + 1)
    inputs = ca.SX.sym("U", 2, steps)
    reference = ca.SX.sym("ref", 4, steps)
    others = ca.SX.sym("nb", 3, neighbors * 2 * steps)
    boxes = ca.SX.sym("obs", 5, obstacles)
    planes = ca.SX.sym("wall", 3, walls)
    constraints, lower = [], []
    poses, cost = [], 0
    for k in range(steps):
        x, u = nodes[:, k], inputs[:, k]
        constraints.append(nodes[:, k + 1] - ca.vertcat(*held_state(x, u, step, ca)))
        lower += [0.0] * 5
        poses.append(ca.vertcat(*held_state(x, u, step / 2, ca)[:3]))
        poses.append(nodes[:3, k + 1])
        following, target = nodes[:, k + 1], reference[:, k]
        cost += parameters.position_weight * (
            (following[0] - target[0]) ** 2 + (following[1] - target[1]) ** 2
        )
        cost += parameters.heading_weight * (1 - ca.cos(following[2] - target[2]))
        cost += parameters.speed_weight * (following[3] - target[3]) ** 2
        cost += parameters.acceleration_weight * u[0] ** 2
        cost += parameters.angular_acceleration_weight * u[1] ** 2
    last = nodes[:, steps]
    cost += parameters.terminal_weight * (
        (last[0] - reference[0, -1]) ** 2 + (last[1] - reference[1, -1]) ** 2
    )
    upper = [0.0] * len(lower)
    half = halves
    for slot in range(neighbors):
        for t, pose in enumerate(poses):
            other = others[:, slot * 2 * steps + t]
            gaps = sat_gaps(pose, other, half, half, geometry, geometry.pair_clearance, ca)
            constraints.append(smooth_maximum(gaps, geometry.kappa))
            lower.append(parameters.pair_margin)
            upper.append(math.inf)
    for slot in range(obstacles):
        box = boxes[:, slot]
        for pose in poses:
            gaps = sat_gaps(pose, box[:3], half, box[3:5], geometry, geometry.wall_clearance, ca)
            constraints.append(smooth_maximum(gaps, geometry.kappa))
            lower.append(parameters.static_margin)
            upper.append(math.inf)
    for slot in range(walls):
        normal, offset = planes[:2, slot], planes[2, slot]
        for pose in poses:
            angle = pose[2] - ca.atan2(normal[1], normal[0])
            radius = support_radius(angle, half[0], half[1], geometry.epsilon_s, ca)
            constraints.append(
                offset
                - normal[0] * pose[0]
                - normal[1] * pose[1]
                - radius
                - geometry.wall_clearance
            )
            lower.append(parameters.static_margin)
            upper.append(math.inf)
    variables = ca.vertcat(ca.vec(nodes), ca.vec(inputs))
    values = ca.vertcat(ca.vec(reference), ca.vec(others), ca.vec(boxes), ca.vec(planes))
    g = ca.vertcat(*constraints)
    options = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": parameters.tolerance,
        "ipopt.acceptable_tol": parameters.acceptable_tolerance,
        "ipopt.max_iter": parameters.max_iterations,
        # Converged points must pass the feasibility check of every solve.
        "ipopt.constr_viol_tol": 0.1 * parameters.feasibility_tolerance,
        "ipopt.linear_solver": "mumps",
    }
    derivative_cache = None
    problem = {"x": variables, "p": values, "f": cost, "g": g}
    if acceleration.ENABLED:
        from ._mpc_derivatives import DerivativeCache

        derivative_cache = DerivativeCache(
            variables,
            values,
            cost,
            g,
            parameters,
            halves,
            geometry,
            neighbors,
            obstacles,
            walls,
            GAUSS_NODES,
            GAUSS_WEIGHTS,
        )
        # Value/Jacobian/Hessian requests at one exact iterate share local jets.
        # The objective and the independent post-solve feasibility check retain
        # their symbolic definitions. Parameter sensitivities are unused by DMPC.
        x_mx, p_mx = ca.MX.sym("x", variables.sparsity()), ca.MX.sym("p", values.sparsity())
        objective = ca.Function("dmpc_objective", [variables, values], [cost])
        problem = {
            "x": x_mx,
            "p": p_mx,
            "f": objective(x_mx, p_mx),
            "g": derivative_cache.values(x_mx, p_mx),
        }
        options.update(
            jac_g=derivative_cache.jacobian,
            hess_lag=derivative_cache.hessian,
            no_nlp_grad=True,
            calc_lam_p=False,
        )
    solver = ca.nlpsol("dmpc", "ipopt", problem, options)
    # CasADi retains C++ callback handles; their Python implementations must live
    # as long as the cached solver, including across sequential robots/trials.
    solver._numba_derivatives = derivative_cache
    evaluate = ca.Function("dmpc_g", [variables, values], [g])
    # Variable bounds except the current state, which each solve fixes.
    low = np.full((5, steps + 1), -np.inf)
    high = np.full((5, steps + 1), np.inf)
    low[3, 1:], high[3, 1:] = velocity[0], velocity[1]
    low[4, 1:], high[4, 1:] = -velocity[2], velocity[2]
    low[3:, -1] = high[3:, -1] = 0.0
    input_low = np.tile(-np.asarray(limits)[:, None], (1, steps))
    bounds = (
        np.concatenate((low.ravel(order="F"), input_low.ravel(order="F"))),
        np.concatenate((high.ravel(order="F"), (-input_low).ravel(order="F"))),
    )
    return solver, evaluate, np.array(lower), np.array(upper), bounds


class DMPC(DistributedSafetyFilter):
    """Sequential shape-aware DMPC on the shared plant; ``filter`` returns planner records."""

    def __init__(self, *args, dmpc=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.dmpc = DMPCParameters() if dmpc is None else dmpc
        if not isinstance(self.dmpc, DMPCParameters):
            raise ValueError("dmpc must be DMPCParameters")
        ratio = self.dmpc.planning_step / self.stopping.dt
        if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
            raise ValueError("The planning step must be an integer number of control periods")
        if len({(s.half_length, s.half_width) for s in self.shapes}) != 1:
            raise ValueError("DMPC assumes one robot footprint")
        self.replan_steps = round(ratio)
        self.halves = (self.shapes[0].half_length, self.shapes[0].half_width)
        self.limits = tuple(float(v) for v in self.drives[0].parameters.net_limits)
        if any(tuple(d.parameters.net_limits) != self.limits for d in self.drives):
            raise ValueError("DMPC assumes one drive limit")
        stop = self.stopping
        self.velocity = (stop.v_min, stop.v_max, stop.omega_max)
        self.task, self.plans, self.calls, self.applied = None, None, 0, None
        self.paths = [None] * len(self.drives)
        self.progress = np.zeros(len(self.drives))
        self.memory_unchanged = True
        self.diagnostics = [None] * len(self.drives)
        self.replanning = False
        self.replanning_seconds = math.nan

    def constraints(self, states, modes, priorities=None):
        raise NotImplementedError("DMPC has no affine safety rows; it is never guarded")

    def observe_task(self, task):
        self.task = task

    def applied_box(self, state, mode, drive):
        """Shared stopping boxes when braking/holding, else one bidirectional period box."""
        if mode in STOPPED:
            if mode == MotionMode.YIELD_BRAKE and state.v < 0:
                mode = MotionMode.YIELD_REV_STOP
            return net_input_box(state, mode, drive, self.stopping)
        dt, (v_min, v_max, omega_max) = self.stopping.dt, self.velocity
        limit = np.asarray(self.limits)
        lower = np.maximum(-limit, (np.array([v_min, -omega_max]) - state.nu) / dt)
        upper = np.minimum(limit, (np.array([v_max, omega_max]) - state.nu) / dt)
        return InputBox(np.minimum(lower, upper), upper)

    def reference(self, index, state):
        """Reference rows (N, 4) ahead of the robot's progress on its lane path."""
        p, task = self.dmpc, self.task
        path, goal = self.paths[index], np.asarray(task["goals"][index], dtype=float)
        progress, total, rows = self.progress[index], path.arc[-1], []
        terminal_distance = getattr(task.get("nominal"), "goal_position_tolerance", TERMINAL_DISTANCE)
        for _ in range(p.horizon_steps):
            remaining = total - progress
            if remaining <= terminal_distance:
                rows.append([goal[0], goal[1], goal[2], 0.0])
                continue
            speed = min(task["cruise_speed"], APPROACH_GAIN * remaining)
            progress = min(total, progress + speed * p.planning_step)
            point, tangent = path.at(progress)
            rows.append([point[0], point[1], math.atan2(tangent[1], tangent[0]), speed])
        return np.array(rows, dtype=float)

    def update_progress(self, index, state):
        """Advance the reference origin (a virtual target) on the robot's lane path.

        It moves at the reference speed minus ``lead / LEAD_TIME`` and stays between
        the robot's projection and ``PROGRESS_LEAD`` ahead of it: on track the lead
        decays, and a robot that has turned away from the path (a cut corner) is
        never held by reference rows behind it.
        """
        if self.paths[index] is None:
            task = self.task
            routes, classes = task["routes"], task["route_classes"]
            self.paths[index] = lane_path(
                task["starts"][index],
                [] if routes is None else routes[index],
                task["goals"][index],
                None if classes is None else classes[index],
                task["lanes"],
                task["switch_m"],
            )
        path, previous = self.paths[index], self.progress[index]
        projection = path.project(
            state.q[:2], previous - PROGRESS_LEAD - PROGRESS_BACK, previous + PROGRESS_AHEAD
        )
        total = float(path.arc[-1])
        speed = min(self.task["cruise_speed"], APPROACH_GAIN * (total - previous))
        lead = max(previous - projection, 0.0)
        advance = previous + (speed - lead / LEAD_TIME) * self.dmpc.planning_step
        self.progress[index] = min(max(advance, projection), projection + PROGRESS_LEAD, total)

    def stopping_plan(self, state, mode, drive):
        """Prediction of a braking or holding robot under the shared stopping automaton."""
        p, dt = self.dmpc, self.stopping.dt
        if mode == MotionMode.YIELD_HOLD:
            return Plan(
                np.tile(state.as_array(), (p.horizon_steps + 1, 1)), np.zeros((p.horizon_steps, 2))
            )
        rows, inputs, current = [state.as_array()], [], state
        for _ in range(p.horizon_steps):
            start = current
            for _ in range(self.replan_steps):
                box = self.applied_box(current, MotionMode.YIELD_BRAKE, drive)
                net = box.clip(-current.nu / dt)
                current = State(*drive.held_trajectory(current, net, np.array([dt]))[0])
            rows.append(current.as_array())
            # The held-input record of this interval reproduces its end state exactly
            # enough for the neighbours' midpoints: the mean acceleration.
            inputs.append((current.nu - start.nu) / p.planning_step)
        return Plan(np.array(rows), np.array(inputs))

    def solve(self, index, state, neighbours, obstacles, warm):
        """One OCP; returns (plan, tier, slack, seconds)."""
        p = self.dmpc
        start = time.perf_counter()
        layout = (
            _slots(len(neighbours), NEIGHBOR_SLOTS),
            _slots(len(obstacles), OBSTACLE_SLOTS),
            len(self.walls),
        )
        solver, evaluate, lbg, ubg, (lbx, ubx) = build_problem(
            p, self.halves, self.geometry, self.limits, self.velocity, *layout
        )
        steps = p.horizon_steps
        others = np.zeros((3, layout[0] * 2 * steps))
        for slot in range(layout[0]):
            poses = (
                neighbours[slot]
                if slot < len(neighbours)
                else np.tile([FAR, FAR * (2 + slot), 0.0], (2 * steps, 1))
            )
            others[:, slot * 2 * steps : (slot + 1) * 2 * steps] = poses.T
        boxes = np.zeros((5, layout[1]))
        for slot in range(layout[1]):
            if slot < len(obstacles):
                o = obstacles[slot]
                boxes[:, slot] = [*o.pose, o.shape.half_length, o.shape.half_width]
            else:
                boxes[:, slot] = [-FAR, -FAR * (2 + slot), 0.0, 0.1, 0.1]
        planes = np.array([[*w.normal, w.offset] for w in self.walls]).T.reshape(3, layout[2])
        reference = self.reference(index, state)
        values = np.concatenate(
            (
                reference.T.ravel(order="F"),
                others.ravel(order="F"),
                boxes.ravel(order="F"),
                planes.ravel(order="F"),
            )
        )
        lbx, ubx = lbx.copy(), ubx.copy()
        lbx[:5] = ubx[:5] = state.as_array()
        # Forward speed within the shared cruise speed (the nominal cap of every method).
        speeds = slice(8, 5 * steps, 5)
        ubx[speeds] = np.minimum(ubx[speeds], self.task["cruise_speed"])
        result = solver(x0=warm.vector(), p=values, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        candidate = np.array(result["x"], dtype=float).ravel()

        def violation(w):
            g = np.array(evaluate(w, values), dtype=float).ravel()
            return categorized_violation(w, g, lbg, ubg, lbx, ubx, steps)

        # Any returned point that meets every constraint is safe to apply (tier 1);
        # otherwise the warm start (shifted previous plan, or the braking plan) is.
        attempted = violation(candidate)
        tolerances = residual_tolerances(p)
        accepted = all(attempted[k] <= tolerances[k] for k in attempted)
        slack = max(attempted.values())
        self.diagnostics[index] = {
            "status": solver.stats()["return_status"], "accepted": accepted,
            "attempted": attempted, "applied": attempted,
        }
        if accepted:
            return self._plan(candidate), 1, slack, time.perf_counter() - start
        fallback = Plan(np.vstack((state.as_array(), warm.states[1:])), warm.inputs)
        applied = violation(fallback.vector())
        self.diagnostics[index]["applied"] = applied
        return fallback, 2, max(applied.values()), time.perf_counter() - start

    def _plan(self, w):
        steps = self.dmpc.horizon_steps
        states = w[: 5 * (steps + 1)].reshape(steps + 1, 5)
        return Plan(states, w[5 * (steps + 1) :].reshape(steps, 2))

    def _aligned(self, plan, state):
        """Shift the plan's headings by whole turns onto the measured heading."""
        turns = round((state.theta - plan.states[0, 2]) / (2 * math.pi))
        if not turns:
            return plan
        states = plan.states.copy()
        states[:, 2] += 2 * math.pi * turns
        return Plan(states, plan.inputs)

    def replan(self, states, modes):
        p, count = self.dmpc, len(states)
        previous = self.plans
        current = [None] * count
        timelines = [None] * count
        solutions = [None] * count
        seconds = np.full(count, np.nan)
        for i in range(count):  # predictions of robots that do not plan this round
            if modes[i] in STOPPED:
                current[i] = self.stopping_plan(states[i], modes[i], self.drives[i])
            elif previous is None or previous[i] is None:
                current[i] = braking_plan(
                    states[i], p.horizon_steps, p.planning_step, np.asarray(self.limits)
                )
            else:
                current[i] = self._aligned(previous[i].shifted(), states[i])
            timelines[i] = current[i].timeline(p.planning_step)
        positions = np.array([s.q[:2] for s in states])
        progress = self.progress.copy()
        for i in range(count):
            if modes[i] in STOPPED:
                continue
            self.update_progress(i, states[i])
            distance = np.linalg.norm(positions - positions[i], axis=1)
            order = [j for j in np.argsort(distance, kind="stable") if j != i]
            neighbours = [timelines[j] for j in order if distance[j] <= p.neighbor_range]
            obstacles = [
                o
                for o in self.obstacles
                if math.dist(o.pose[:2], positions[i]) <= p.obstacle_range + o.shape.radius
            ]
            plan, tier, slack, elapsed = self.solve(i, states[i], neighbours, obstacles, current[i])
            current[i], timelines[i] = plan, plan.timeline(p.planning_step)
            solutions[i] = (tier, slack)
            seconds[i] = elapsed
        self.memory_unchanged = (
            previous is not None
            and np.array_equal(progress, self.progress)
            and all(
                (a is None) == (b is None)
                and (
                    a is None
                    or (np.array_equal(a.states, b.states) and np.array_equal(a.inputs, b.inputs))
                )
                for a, b in zip(previous, current, strict=True)
            )
        )
        self.plans = current
        return solutions, seconds

    def filter(self, states, modes, nominal_controls, references=None, priorities=None):
        if self.task is None:
            raise ValueError("DMPC needs the task (observe_task) before filtering")
        count, dt = len(states), self.stopping.dt
        phase = self.calls % self.replan_steps
        self.replanning = phase == 0
        self.calls += 1
        self.memory_unchanged = True
        if self.applied is None:
            self.applied = [(1, 0.0)] * count
        if phase == 0:
            round_start = time.perf_counter()
            planned, seconds = self.replan(states, modes)
            self.replanning_seconds = time.perf_counter() - round_start
            self.applied = [
                old if new is None else new for old, new in zip(self.applied, planned, strict=True)
            ]
        else:
            seconds = np.full(count, np.nan)
            self.replanning_seconds = math.nan
        boxes, solutions = [], []
        for i, (state, mode, drive) in enumerate(zip(states, modes, self.drives, strict=True)):
            box = self.applied_box(state, mode, drive)
            boxes.append(box)
            if mode in STOPPED:
                net = box.clip(-state.nu / dt)
                tier, slack = 1, 0.0
            else:
                net = box.clip(self.plans[i].inputs[0])
                tier, slack = self.applied[i]
            solutions.append(PlannerSolution(drive.raw_control(state.nu, net), tier, slack))
        if acceleration.ENABLED:
            from ._planner_geometry import geometry_values

            pair_h, static_h = geometry_values(self, states)
        else:
            poses = [s.q for s in states]
            pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
            pair_h = {}
            if pairs:
                first, second = (
                    np.array([poses[k] for k in side]) for side in zip(*pairs, strict=True)
                )
                shape = SimpleNamespace(half_length=self.halves[0], half_width=self.halves[1])
                values = batch_pair_geometry(first, second, shape, shape, self.geometry)[0]
                pair_h = {pair: float(v) for pair, v in zip(pairs, values, strict=True)}
            static = obstacle_geometries(
                [q[None] for q in poses], self.shapes, self.obstacles, self.obstacle_geometry
            )
            static_h = [
                min(
                    [float(v[0][0]) for v in static[i]]
                    + [
                        wall_geometry(poses[i], w, self.shapes[i], self.geometry).value
                        for w in self.walls
                    ]
                )
                for i in range(count)
            ]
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
