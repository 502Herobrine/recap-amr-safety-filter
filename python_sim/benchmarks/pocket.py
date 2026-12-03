"""Exp 3 single-lane pocket runner: one passer, a declared yield group, N robots.

One trial is ``{"common", "scenario", "method"}`` with ``scenario["runner"] ==
"pocket"``. The two-robot instance reproduces the frozen Stage 1 Exp 3 loop
(``run_experiment("exp3", require_initial_backup=True)``) bit for bit.

With more yielders the group shares one pocket through separately certified
slots (a resource condition checked before any run):

* a yield request goes to the whole group once the passer is within the
  conflict distance of the group's front robot;
* each yielder starts its reverse retreat only when, at rest, its swept route
  is certified clear of the walls and of every other body, so the rear robot
  enters first and the front robot waits stopped;
* each yielder leaves only after the passer has cleared its slot, every yielder
  with a slot further along the exit direction has finished leaving, and its
  exit route is certified clear of every other body.

Robots without a role track their own goal; a parked robot holds its pose. A
retreat that never becomes clear is reported as ``retreat_blocked`` with no
liveness claim. Method factors are single declared replacements (see
``METHODS``); everything else, including failures, follows the fleet runner.
"""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field

import numpy as np

from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    PocketBudget,
    StoppingParameters,
    YieldAutomaton,
)
from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle

from . import fleet
from .fleet import (
    allocation_values,
    assess_initial_backup,
    filter_cycle,
    minimum_residuals,
    pair_indices,
    physical_interval,
    resolve_priorities,
    stop_tolerance,
)
from .methods import LINEAR_BARRIER, LINEAR_STOPPING, SOFT_PENALTY
from .nominal import (
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    nominal_net_acceleration,
    nominal_reference,
)
from .paths import ReversePocketPath, certify_pocket_pose
from .stage_one import ExperimentResult, _json_default
from .terminal_recovery import TerminalRecovery, configure_recovery
from .world import CorridorWorld, rectangle_distance

# Pocket methods retain actual algorithm factors; old names are only in
# explicitly selected historical method records.
_V3_POCKET = {
    "static_capability_domain": True,
    "corner_wall_cbf": True,
    "keep_separation_branch": True,
}
METHODS = {
    "full": {},
    "ablation2": dict(LINEAR_BARRIER),
    "ablation5": deepcopy(LINEAR_STOPPING),
    "ablation6": dict(SOFT_PENALTY),
    "full_v3_core": _V3_POCKET,
    "full_recovery": {"terminal_recovery": True},
    "full_v3_recovery_core": {**_V3_POCKET, "terminal_recovery": True},
}
PASSTHROUGH = ("goal_braking_events", "yield_events", "route_certificates")
STOPPING_MODES = (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP, MotionMode.YIELD_HOLD)
TOLERANCE_PROBE = 1e-3  # common numeric threshold for comparing stop times across methods
# Tracking tube of the certified reverse route (ReversePocketPath.certify defaults).
POSITION_TUBE, HEADING_TUBE = 0.015, math.radians(2)


@dataclass
class Yielder:
    robot: int
    pocket: np.ndarray
    clear_distance: float
    automaton: YieldAutomaton
    path: ReversePocketPath | None = None
    certificate: dict | None = None
    complete: bool = False
    exit_path: bool = False
    certificates: list = field(default_factory=list)


@dataclass
class PocketCommand:
    modes: list[MotionMode]
    raw: np.ndarray
    references: np.ndarray
    waiting: bool
    route_status: np.ndarray
    exit_status: np.ndarray
    route_margin: np.ndarray


def terminal_eligibility(passer, waiting, roles, count):
    """Release terminal guidance after all yielding and exit routes complete."""
    return [
        (index == passer and not waiting and all(y.complete for y in roles.values()))
        or (index in roles and roles[index].complete and not roles[index].exit_path)
        for index in range(count)
    ]


class PocketGuidance:
    """Own the benchmark's automata, path certificates and goal-braking state.

    The caller supplies the fixed scene/model and one complete fleet state at
    each time. advance returns no command after completion or a pocket fault.
    Production uses ReversePocketPath; numerical references can supply an
    explicit path factory with external route certificates.
    """

    def __init__(
        self, controller, scene, nominal, budget, tolerance, *, path_factory=ReversePocketPath
    ):
        self.controller, self.scene, self.nominal = controller, scene, nominal
        self.count = len(controller.drives)
        self.goals = np.asarray(scene["goals"], dtype=float)
        self.stop, self.shape, self.world = (
            controller.stopping,
            controller.shapes[0],
            controller.world,
        )
        self.clearance = controller.geometry.wall_clearance
        self.tolerance, self.passer = tolerance, scene["passer"]
        self.path_factory = path_factory
        self.yielders = [
            Yielder(
                spec["robot"],
                np.asarray(spec["pocket_pose"], dtype=float),
                float(spec["clear_distance"]),
                YieldAutomaton(spec["pocket_pose"], self.stop, budget, stop_tolerance=tolerance),
            )
            for spec in scene["yielders"]
        ]
        self.role = {y.robot: y for y in self.yielders}
        self.goal_braking, self.completed = [False] * self.count, [False] * self.count
        self.modes = [MotionMode.CRUISE] * self.count
        self.goal_events = []
        self.failure = None

    def advance(self, states, t):
        if len(states) != self.count:
            raise ValueError("Pocket guidance needs one state per configured robot")
        if all(self.completed):
            return None
        count_y = len(self.yielders)
        route_status = np.full(count_y, -1)
        exit_status = np.full(count_y, -1)
        route_margin = np.full(count_y, np.nan)
        passer_x = states[self.passer].x
        group = [states[y.robot].x for y in self.yielders if not y.complete]
        front = max(group) if group else math.inf
        for index, y in enumerate(self.yielders):
            state, prior = (states[y.robot], y.automaton.mode)
            others = [(states[j], self.shape) for j in range(self.count) if j != y.robot]
            route_clear, exit_certificate = (True, None)
            if prior == MotionMode.YIELD_BRAKE and _stopped(state, self.tolerance):
                y.path = self.path_factory(tuple(state.q[:2]), tuple(y.pocket[:2]))
                y.certificate = y.path.certify(
                    self.world, self.shape, self.clearance, blockers=others
                )
                route_clear = bool(y.certificate["clear"])
                route_status[index] = int(route_clear)
                route_margin[index] = y.certificate["clearance_lower_bound_m"]
            peer_cleared = passer_x <= y.pocket[0] - y.clear_distance and all(
                (
                    z.complete and (not z.exit_path)
                    for z in self.yielders
                    if z.pocket[0] > y.pocket[0]
                )
            )
            if peer_cleared and prior == MotionMode.YIELD_HOLD:
                exit_certificate = y.path.certify(
                    self.world, self.shape, self.clearance, blockers=others
                )
                peer_cleared = bool(exit_certificate["clear"])
                exit_status[index] = int(peer_cleared)
                route_margin[index] = exit_certificate["clearance_lower_bound_m"]
            conflict = (
                not y.complete
                and passer_x > front
                and (passer_x - front < self.scene["conflict_distance"])
            )
            self.modes[y.robot] = y.automaton.advance(
                state,
                t,
                yield_requested=conflict,
                route_clear=route_clear,
                peer_cleared=peer_cleared,
            )
            if self.modes[y.robot] != prior and prior == MotionMode.YIELD_BRAKE:
                y.certificates.append({"time_s": t, "kind": "retreat", **y.certificate})
            if prior == MotionMode.YIELD_HOLD and self.modes[y.robot] == MotionMode.CRUISE:
                y.complete, y.exit_path = (True, True)
                y.certificates.append({"time_s": t, "kind": "exit", **exit_certificate})
            if y.automaton.fault:
                self.failure = y.automaton.fault
        if self.failure is not None:
            return None
        self.modes[self.passer] = (
            MotionMode.CRUISE if all((y.complete for y in self.yielders)) else MotionMode.PASS
        )
        for index, state in enumerate(states):
            if self.goal_braking[index] and goal_satisfied(
                state, self.goals[index], self.nominal, stop_tolerance=self.tolerance
            ):
                self.completed[index] = True
                self.modes[index] = MotionMode.YIELD_HOLD
            elif self.goal_braking[index]:
                self.modes[index] = MotionMode.YIELD_BRAKE
            elif self.modes[index] in (MotionMode.CRUISE, MotionMode.PASS) and goal_brake_ready(
                state, self.goals[index], self.nominal, self.stop
            ):
                self.goal_braking[index] = True
                self.modes[index] = MotionMode.YIELD_BRAKE
                self.goal_events.append({"robot": index, "time_s": t})
        if all(self.completed):
            return None
        waiting = any(
            (not y.complete and y.automaton.mode != MotionMode.YIELD_HOLD for y in self.yielders)
        )
        references, raw = ([], [])
        for index, (state, drive) in enumerate(zip(states, self.controller.drives, strict=True)):
            y = self.role.get(index)
            reverse = self.modes[index] == MotionMode.YIELD_REV_CRUISE
            path = y.path if y is not None and (reverse or y.exit_path) else None
            if y is not None and y.exit_path and (y.path.progress(state) <= 0.015):
                y.exit_path, path = (False, None)
            speed = (
                abs(self.stop.v_min)
                if reverse
                else self.scene["path_speed"]
                if path is not None
                else self.scene["cruise_speed"]
            )
            reference = nominal_reference(
                state,
                self.goals[index],
                speed,
                self.nominal,
                self.stop,
                path=path,
                reverse=reverse,
                waiting=index == self.passer and waiting,
            )
            if self.modes[index] in STOPPING_MODES:
                reference = np.zeros(2)
            references.append(reference)
            raw.append(
                drive.raw_control(
                    state.nu, nominal_net_acceleration(state, reference, self.nominal)
                )
            )
        raw, references = (np.asarray(raw), np.asarray(references))
        return PocketCommand(
            self.modes, raw, references, waiting, route_status, exit_status, route_margin
        )


def setup(configuration):
    """Validate and expand one trial; returns (config, controller, nominal, options)."""
    config = deepcopy(configuration)
    common, scene, method = config["common"], config["scenario"], config["method"]
    if scene.get("runner") != "pocket":
        raise ValueError("The pocket runner needs scenario.runner == 'pocket'")
    options = fleet.method_options(method, METHODS)
    configure_recovery(scene, enabled=options.get("terminal_recovery"))
    initial, goals = np.asarray(scene["initial_states"]), np.asarray(scene["goals"])
    count = len(initial)
    if (
        count < 2
        or initial.shape != (count, 5)
        or goals.shape != (count, 3)
        or not np.isfinite(initial).all()
        or not np.isfinite(goals).all()
    ):
        raise ValueError("A pocket trial needs at least two finite states and one goal pose each")
    world_spec = dict(scene["world"])
    if world_spec.pop("type") != "corridor":
        raise ValueError("The pocket runner needs a corridor world")
    world = CorridorWorld(**world_spec)
    if world.pocket_top is None:
        raise ValueError("The pocket runner needs a finite passing pocket")
    controller = fleet.make_controller(common, world, count, options)
    shape, stop = controller.shapes[0], controller.stopping
    nominal = NominalParameters(**common.get("nominal", {}))
    budget = PocketBudget(**common.get("pocket_budget", {}))
    budget.validate(stop)
    substeps = common.get("safety_substeps", 10)
    if type(substeps) is not int or substeps < 1:
        raise ValueError("safety_substeps must be a positive integer")
    passing_width = (
        4 * shape.half_width
        + controller.geometry.pair_clearance
        + 2 * controller.geometry.wall_clearance
    )
    if world.width >= passing_width:
        raise ValueError("Exp 3 must satisfy the single-lane width inequality")
    passer, yielders = scene["passer"], scene["yielders"]
    robots = [y["robot"] for y in yielders]
    if (
        type(passer) is not int
        or not 0 <= passer < count
        or not yielders
        or len(set(robots)) != len(robots)
        or passer in robots
        or any(type(r) is not int or not 0 <= r < count for r in robots)
    ):
        raise ValueError("Declare one passer and distinct yielding robots")
    if not goals[passer, 0] < initial[passer, 0]:
        raise ValueError("The passer must travel toward decreasing x")
    tube = budget.position_tolerance + shape.radius * budget.heading_tolerance
    for spec in yielders:
        pose = np.asarray(spec["pocket_pose"], dtype=float)
        if pose.shape != (3,) or not math.isfinite(spec["clear_distance"]):
            raise ValueError("Each yielder needs a pocket pose and a finite clear distance")
        if not pose[0] < initial[spec["robot"], 0]:
            raise ValueError("A pocket slot must lie behind its yielder (reverse retreat)")
        certificate = certify_pocket_pose(
            world,
            pose,
            shape,
            budget,
            controller.geometry.wall_clearance,
            scene["pass_envelope_top"],
        )
        if not certificate["certified"]:
            raise ValueError(f"Pocket slot of robot {spec['robot']} is not certified")
    slots = np.array([y["pocket_pose"] for y in yielders], dtype=float)
    for a in range(len(slots)):
        for b in range(a + 1, len(slots)):
            gap = float(rectangle_distance(slots[a], slots[b], shape, shape))
            if gap - 2 * tube < controller.geometry.pair_clearance:
                raise ValueError("Pocket slots overlap within their certified pose balls")
    for key in ("cruise_speed", "path_speed"):
        if not 0 < scene[key] <= stop.v_max:
            raise ValueError(f"{key} must be positive and legal")
    for key in (
        "max_time",
        "conflict_distance",
        "stagnation_window_s",
        "stagnation_position_span_m",
        "stagnation_goal_progress_m",
    ):
        if not math.isfinite(scene[key]) or scene[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    intervals = scene["max_time"] / stop.dt
    if abs(intervals - round(intervals)) > 1e-8:
        raise ValueError("Horizon must be an integer number of control intervals")
    resolve_priorities(scene["priorities"], count)
    for key, value in (
        ("shape", shape),
        ("drive", controller.drives[0].parameters),
        ("geometry", controller.geometry),
        ("parallel", controller.parallel),
        ("stopping", stop),
        ("qp", controller.solver.parameters),
        ("robustness", controller.robustness),
        ("nominal", nominal),
        ("pocket_budget", budget),
    ):
        common[key] = asdict(value)
    common["braking"] = fleet.base_braking(controller.braking)
    common["safety_substeps"] = substeps
    return config, controller, nominal, options


def _stopped(state, tolerance):
    return abs(state.v) <= tolerance and abs(state.omega) <= tolerance


def run_trial(configuration, *, progress=None):
    config, controller, nominal, options = setup(configuration)
    common, scene = config["common"], config["scenario"]
    count = len(scene["initial_states"])
    pairs = pair_indices(count)
    states = [State(*row) for row in scene["initial_states"]]
    goals = np.asarray(scene["goals"], dtype=float)
    stop, world = controller.stopping, controller.world
    recovery_parameters = configure_recovery(scene)
    recovery = (
        TerminalRecovery(recovery_parameters, count, stop.dt)
        if recovery_parameters.enabled
        else None
    )
    budget = PocketBudget(**common["pocket_budget"])
    tolerance = stop_tolerance(config["method"])
    priorities = resolve_priorities(scene["priorities"], count)
    guidance = PocketGuidance(controller, scene, nominal, budget, tolerance)
    yielders = guidance.yielders
    history, records = [[s.as_array() for s in states]], []
    started = before_arm = time.perf_counter()
    admission, failure = assess_initial_backup(
        controller, states, priorities, common["safety_substeps"]
    )
    initialization = time.perf_counter() - before_arm
    count_y = len(yielders)
    for k in range(round(scene["max_time"] / stop.dt)) if failure is None else ():
        t = k * stop.dt
        begin_step = time.perf_counter()
        command = guidance.advance(states, t)
        failure = guidance.failure
        if command is None:
            break
        modes, raw, references = command.modes, command.raw, command.references
        route_status, exit_status, route_margin = (
            command.route_status,
            command.exit_status,
            command.route_margin,
        )
        waiting = command.waiting
        step_priorities, recovery_record = priorities, {}
        if recovery is not None:
            # Release to terminal guidance only after the entire pocket cycle,
            # including the certified exit path and the waiting passer, is over.
            eligible = terminal_eligibility(guidance.passer, waiting, guidance.role, count)
            modes, references, raw, step_priorities, recovery_record = recovery.apply(
                controller,
                states,
                goals,
                modes,
                references,
                raw,
                priorities,
                eligible,
                nominal,
                t,
                guarded=False,
            )
            guidance.modes = modes
        begin_controller = time.perf_counter()
        decision = filter_cycle(
            controller, states, list(modes), raw, references, step_priorities, k
        )
        controller_seconds = time.perf_counter() - begin_controller
        candidate, snapshot, controls = decision.filtered, decision.constraints, decision.controls
        steps = [
            drive.step(state, u, stop.dt, common["safety_substeps"])
            for drive, state, u in zip(controller.drives, states, controls, strict=True)
        ]
        physical = physical_interval(steps, world, controller.shapes, pairs)
        tracking, bounds = np.zeros((count_y, 2)), np.zeros((count_y, 2))
        for index, y in enumerate(yielders):
            if y.path is not None and decision.modes[y.robot] == MotionMode.YIELD_REV_CRUISE:
                tracking[index], bounds[index] = y.path.tracking_error_bounds(
                    steps[y.robot].states, stop.dt / common["safety_substeps"]
                )
        applied = allocation_values(snapshot, pairs, step_priorities)
        record = {
            **physical,
            **recovery_record,
            "controls": controls,
            "net_accelerations": [s.net_acceleration for s in steps],
            "nominal_controls": raw,
            "references": references,
            "modes": [MotionMode(m).value for m in decision.modes],
            "requested_modes": [m.value for m in modes],
            "control_source": decision.source,
            "gamma": applied["gamma"],
            "pair_h": applied["pair_h"],
            "wall_h": snapshot.minimum_wall_h,
            "applied_minimum_residual": minimum_residuals(snapshot, controls),
            "qp_seconds": candidate.solve_seconds,
            "controller_seconds": controller_seconds,
            "route_status": route_status,
            "exit_status": exit_status,
            "route_margin": route_margin,
            "tracking_errors": tracking,
            "tracking_error_bounds": bounds,
        }
        values = allocation_values(candidate, pairs, step_priorities)
        candidate_controls = np.array([s.control for s in candidate.solutions])
        record.update(
            candidate_controls=candidate_controls,
            candidate_tiers=[s.tier for s in candidate.solutions],
            candidate_max_slack=[s.maximum_slack for s in candidate.solutions],
            candidate_minimum_residual=minimum_residuals(candidate, candidate_controls),
            candidate_gamma=values["gamma"],
            candidate_responsibility_bounds=values["responsibility_bounds"],
            candidate_responsibility_feasible=values["responsibility_feasible"],
            candidate_priority_outside_interval=values["priority_outside_interval"],
            candidate_capacities=values["capacities"],
            candidate_pair_drift=values["pair_drift"],
        )
        states = [step.state for step in steps]
        history.append([s.as_array() for s in states])
        record["step_seconds"] = time.perf_counter() - begin_step
        records.append(record)
        if min(np.min(physical["pair_clearance"]), np.min(physical["wall_clearance"])) < 0:
            failure = "physical_collision"
            break
        required_pair, required_wall = fleet.required_clearances(common)
        if (
            min(
                np.min(physical["pair_clearance_lower_bound"]) - required_pair,
                np.min(physical["wall_clearance_lower_bound"]) - required_wall,
            )
            < -1e-12
        ):
            failure = "clearance_not_certified"
            break
        if progress is not None and k % 500 == 0:
            progress(t, states, decision.source)
    arrays = {key: np.asarray([r[key] for r in records]) for key in records[0]} if records else {}
    arrays.update(
        states=np.asarray(history),
        times=np.arange(len(history)) * stop.dt,
        pair_indices=np.asarray(pairs, dtype=int).reshape(-1, 2),
        priorities=np.array([priorities[pair] for pair in pairs]),
    )
    arrays["goal_remaining_m"] = np.linalg.norm(
        arrays["states"][:, :, :2] - goals[None, :, :2], axis=-1
    )
    if admission is not None:
        arrays.update({"initial_backup_" + k: v for k, v in admission.arrays.items()})
    summary = summarize(
        arrays,
        config,
        None if admission is None else admission.summary(),
        failure,
        time.perf_counter() - started,
        initialization,
    )
    summary["goal_braking_events"] = guidance.goal_events
    summary["yield_events"] = [[asdict(event) for event in y.automaton.events] for y in yielders]
    summary["route_certificates"] = [y.certificates for y in yielders]
    return ExperimentResult(summary, arrays, config)


def _first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def yielder_metrics(arrays, config, index, spec):
    """Lemma 3 evidence for one yielder, recomputed from the recorded trace only."""
    a, common = arrays, config["common"]
    stop = common["stopping"]
    budget = PocketBudget(**common["pocket_budget"])
    robot, pose = spec["robot"], np.asarray(spec["pocket_pose"], dtype=float)
    n = len(a["times"]) - 1
    requested = a["requested_modes"][:, robot] if n else np.array([], dtype=str)
    states = a["states"][:, robot]
    speeds = np.abs(states[:, 3:5])
    result = {"robot": robot, "pocket_pose": pose.tolist()}
    reverse = _first(requested == MotionMode.YIELD_REV_CRUISE.value)
    stop_step = _first(requested == MotionMode.YIELD_REV_STOP.value)
    hold = _first(requested == MotionMode.YIELD_HOLD.value)
    if hold is not None and (stop_step is None or hold <= stop_step):
        hold = None  # a goal hold without a pocket stop is not a yield cycle
    release = None
    if hold is not None:
        after = _first(requested[hold:] != MotionMode.YIELD_HOLD.value)
        release = None if after is None else hold + after
    dt = stop["dt"]
    result.update(
        retreat_start_s=None if reverse is None else reverse * dt,
        rev_stop_start_s=None if stop_step is None else stop_step * dt,
        hold_start_s=None if hold is None else hold * dt,
        release_s=None if release is None else release * dt,
        cycle_complete=release is not None,
        route_blocked_samples=int(np.sum(a["route_status"][:, index] == 0)) if n else 0,
        exit_blocked_samples=int(np.sum(a["exit_status"][:, index] == 0)) if n else 0,
        last_route_status=int(a["route_status"][-1, index]) if n else None,
        final_requested_mode=str(requested[-1]) if n else None,
        maximum_tracking_error_bound=np.max(a["tracking_error_bounds"][:, index], axis=0).tolist()
        if n
        else [0.0, 0.0],
    )
    if stop_step is not None:
        trigger = states[stop_step]
        segment = speeds[stop_step + 1 :]
        exact = _first(np.all(segment == 0, axis=1))
        near = _first(np.all(segment <= TOLERANCE_PROBE, axis=1))
        settled = exact if exact is not None else near
        end = None if settled is None else stop_step + 1 + settled
        result.update(
            trigger_speed=[float(trigger[3]), float(trigger[4])],
            trigger_pose_error=[
                float(np.linalg.norm(trigger[:2] - pose[:2])),
                abs(wrap_angle(trigger[2] - pose[2])),
            ],
            steps_to_exact_zero=None if exact is None else exact + 1,
            steps_to_speed_below_1e3=None if near is None else near + 1,
            stopping_displacement_m=None
            if end is None
            else float(np.linalg.norm(states[end, :2] - trigger[:2])),
            stopping_heading_change_rad=None
            if end is None
            else abs(wrap_angle(states[end, 2] - trigger[2])),
        )
    if hold is not None and stop_step is not None and hold > stop_step:
        last = n if release is None else release
        held = states[hold : last + 1]
        entry = states[hold]
        errors = [
            float(np.linalg.norm(entry[:2] - pose[:2])),
            abs(wrap_angle(entry[2] - pose[2])),
        ]
        result.update(
            hold_entry_pose_error=errors,
            hold_entry_within_certified_ball=bool(
                errors[0] <= budget.position_tolerance and errors[1] <= budget.heading_tolerance
            ),
            hold_entry_exact_zero=bool(entry[3] == 0 and entry[4] == 0),
            hold_maximum_speed=np.max(np.abs(held[:, 3:5]), axis=0).tolist(),
            hold_maximum_pose_drift=[
                float(np.max(np.linalg.norm(held[:, :2] - entry[:2], axis=1))),
                float(
                    np.max(
                        np.abs(
                            np.arctan2(np.sin(held[:, 2] - entry[2]), np.cos(held[:, 2] - entry[2]))
                        )
                    )
                ),
            ],
        )
    return result


def summarize(arrays, config, initial_admission, failure, runtime, initialization):
    """Fleet metrics plus the yield-cycle and Lemma 3 stop evidence for each yielder."""
    result = fleet.summarize(arrays, config, initial_admission, failure, runtime, initialization)
    a, scene = arrays, config["scenario"]
    yields = [yielder_metrics(a, config, i, spec) for i, spec in enumerate(scene["yielders"])]
    cycles = all(y["cycle_complete"] for y in yields)
    tube = all(
        y["maximum_tracking_error_bound"][0] <= POSITION_TUBE
        and y["maximum_tracking_error_bound"][1] <= HEADING_TUBE
        for y in yields
    )
    blocked = any(
        y["final_requested_mode"] == MotionMode.YIELD_BRAKE.value and y["last_route_status"] == 0
        for y in yields
    )
    success = bool(result["success"] and cycles and tube)
    termination = result["termination"]
    if termination == "goals_reached" and not success:
        termination = "yield_contract_violated"
    elif failure is None and not success and blocked:
        termination = "retreat_blocked"
    final = a["states"][-1]
    result.update(
        success=success,
        termination=termination,
        yield_cycles_complete=cycles,
        certified_tracking_tube_observed=tube,
        yielders=yields,
        final_exact_zero=[bool(s[3] == 0 and s[4] == 0) for s in final],
        maximum_final_speed=float(np.max(np.abs(final[:, 3:5]))),
        liveness_claim_applicable=not blocked,
        sampled_pocket_budget=dict(
            zip(
                ["position_total_m", "heading_total_rad"],
                PocketBudget(**config["common"]["pocket_budget"]).totals(
                    StoppingParameters(**config["common"]["stopping"])
                ),
                strict=True,
            )
        ),
    )
    return json.loads(json.dumps(result, default=_json_default))


def replay_trial(result):
    """Re-execute a saved trial and require identical non-timing arrays and summary."""
    replayed = run_trial(result.configuration)
    saved, fresh = result.arrays, replayed.arrays
    if set(saved) != set(fresh):
        raise ValueError("Replayed trace has different arrays")
    for key in saved:
        if key in fleet.TIMING_ARRAYS:
            continue
        a, b = np.asarray(saved[key]), np.asarray(fresh[key])
        if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
            raise ValueError(f"Replay changed the layout of {key}")
        same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
        if not same:
            raise ValueError(f"Replay differs in {key}")
    saved, fresh = (
        fleet.comparable_summary(result.summary),
        fleet.comparable_summary(replayed.summary),
    )
    for key in fresh:
        if saved.get(key) != fresh[key]:
            raise ValueError(f"Replay summary differs in {key}")
    return replayed


def study_metrics(records, methods):
    """Per-method Lemma 3 aggregates over every yielder of every trial."""
    result = {}
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        cycles = [y for r in rows for y in r["yielders"]]
        stopped = [y for y in cycles if "steps_to_speed_below_1e3" in y]
        held = [y for y in cycles if "hold_entry_pose_error" in y]
        exact = [y["steps_to_exact_zero"] for y in stopped if y["steps_to_exact_zero"] is not None]
        near = [
            y["steps_to_speed_below_1e3"]
            for y in stopped
            if y["steps_to_speed_below_1e3"] is not None
        ]
        result[method] = {
            "yield_cycles": len(cycles),
            "cycles_complete": sum(y["cycle_complete"] for y in cycles),
            "rev_stop_entries": len(stopped),
            "exact_zero_stops": len(exact),
            "maximum_steps_to_exact_zero": max(exact, default=None),
            "steps_to_speed_below_1e3": {
                "count": len(near),
                "median": float(np.median(near)) if near else None,
                "max": max(near, default=None),
            },
            "hold_entries": len(held),
            "hold_entries_within_certified_ball": sum(
                y["hold_entry_within_certified_ball"] for y in held
            ),
            "maximum_hold_entry_pose_error": [
                max((y["hold_entry_pose_error"][0] for y in held), default=None),
                max((y["hold_entry_pose_error"][1] for y in held), default=None),
            ],
            "hold_entries_at_exact_zero": sum(y["hold_entry_exact_zero"] for y in held),
            "maximum_hold_speed": [
                max((y["hold_maximum_speed"][0] for y in held), default=None),
                max((y["hold_maximum_speed"][1] for y in held), default=None),
            ],
            "maximum_hold_pose_drift": [
                max((y["hold_maximum_pose_drift"][0] for y in held), default=None),
                max((y["hold_maximum_pose_drift"][1] for y in held), default=None),
            ],
            "retreat_blocked_trials": sum(r["termination"] == "retreat_blocked" for r in rows),
            "pocket_pose_faults": sum(
                r["failure"] == "stopped_outside_certified_pocket_pose" for r in rows
            ),
        }
    return result
