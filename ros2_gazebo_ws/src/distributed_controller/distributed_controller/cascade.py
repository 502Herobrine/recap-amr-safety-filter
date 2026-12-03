"""Three-robot pocket coordination using the frozen per-yielder automaton."""

from dataclasses import dataclass

import numpy as np

from python_sim.benchmarks.nominal import (
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    nominal_reference,
)
from python_sim.benchmarks.paths import ReversePocketPath, certify_pocket_pose
from python_sim.benchmarks.world import rectangle_distance
from python_sim.core.sqrt_stopping_automaton import MotionMode, PocketBudget, YieldAutomaton

from .runtime import build_filter


@dataclass
class YieldRole:
    robot: int
    pocket: np.ndarray
    clear_distance: float
    automaton: YieldAutomaton
    path: ReversePocketPath | None = None
    complete: bool = False
    exiting: bool = False


class CascadeGuidance:
    """Stateful ROS cascade protocol with explicitly supplied model resources."""

    def __init__(
        self, scene, controller, nominal, budget, tolerance, *, path_factory=ReversePocketPath
    ):
        self.scene, self.filter, self.nominal = scene, controller, nominal
        self.path_factory = path_factory
        self.goals = np.asarray(scene["goals"])
        self.count, self.passer = len(self.goals), scene["passer"]
        self.stop_tolerance = tolerance
        self.completed, self.braking = [False] * self.count, [False] * self.count
        self.modes = [MotionMode.CRUISE] * self.count
        self.events = []
        self.roles = [
            YieldRole(
                spec["robot"],
                np.array(spec["pocket_pose"]),
                spec["clear_distance"],
                YieldAutomaton(
                    spec["pocket_pose"], controller.stopping, budget, stop_tolerance=tolerance
                ),
            )
            for spec in scene["yielders"]
        ]
        if len(self.roles) != 2 or {self.passer, *(r.robot for r in self.roles)} != set(range(3)):
            raise ValueError("Cascade needs one passer and two distinct yielders")
        self.by_robot = {r.robot: r for r in self.roles}
        self.automaton = self.roles[0].automaton

    def pop_events(self):
        result, self.events = self.events, []
        return result

    def step(self, states, stamp):
        f, scene, stop = self.filter, self.scene, self.filter.stopping
        front = max((states[r.robot].x for r in self.roles if not r.complete), default=np.inf)
        for role in self.roles:
            state, previous = states[role.robot], role.automaton.mode
            blockers = [(s, f.shapes[i]) for i, s in enumerate(states) if i != role.robot]
            route_clear, certificate = False, None
            if previous == MotionMode.YIELD_BRAKE and np.max(abs(state.nu)) <= self.stop_tolerance:
                role.path = self.path_factory(tuple(state.q[:2]), tuple(role.pocket[:2]))
                certificate = role.path.certify(
                    f.world, f.shapes[role.robot], f.geometry.wall_clearance, blockers=blockers
                )
                route_clear = certificate["clear"]
            peer_cleared = states[self.passer].x <= role.pocket[0] - role.clear_distance and all(
                r.complete and not r.exiting for r in self.roles if r.pocket[0] > role.pocket[0]
            )
            if previous == MotionMode.YIELD_HOLD and peer_cleared:
                certificate = role.path.certify(
                    f.world, f.shapes[role.robot], f.geometry.wall_clearance, blockers=blockers
                )
                peer_cleared = certificate["clear"]
            self.modes[role.robot] = role.automaton.advance(
                state,
                stamp,
                yield_requested=not role.complete
                and 0 < states[self.passer].x - front < scene["conflict_distance"],
                route_clear=route_clear,
                peer_cleared=peer_cleared,
            )
            if previous != self.modes[role.robot]:
                if certificate is not None:
                    certificate = {
                        k: v.item() if isinstance(v, np.generic) else v
                        for k, v in certificate.items()
                    }
                self.events.append(
                    {
                        "robot": role.robot,
                        "previous": previous.value,
                        "mode": self.modes[role.robot].value,
                        "route": certificate,
                    }
                )
            if previous == MotionMode.YIELD_HOLD and self.modes[role.robot] == MotionMode.CRUISE:
                role.complete, role.exiting = True, True
            if role.automaton.fault:
                raise RuntimeError(f"Robot {role.robot}: {role.automaton.fault}")
        self.modes[self.passer] = (
            MotionMode.CRUISE if all(r.complete for r in self.roles) else MotionMode.PASS
        )
        for i, state in enumerate(states):
            if self.completed[i] or (
                self.braking[i]
                and goal_satisfied(
                    state,
                    self.goals[i],
                    self.nominal,
                    stop_tolerance=self.stop_tolerance,
                )
            ):
                self.completed[i], self.modes[i] = True, MotionMode.YIELD_HOLD
            elif self.braking[i]:
                self.modes[i] = MotionMode.YIELD_BRAKE
            elif self.modes[i] in (MotionMode.CRUISE, MotionMode.PASS) and goal_brake_ready(
                state,
                self.goals[i],
                self.nominal,
                stop,
            ):
                self.braking[i], self.modes[i] = True, MotionMode.YIELD_BRAKE
        waiting = any(
            not r.complete and r.automaton.mode != MotionMode.YIELD_HOLD for r in self.roles
        )
        references = []
        for i, state in enumerate(states):
            role = self.by_robot.get(i)
            reverse = self.modes[i] == MotionMode.YIELD_REV_CRUISE
            path = role.path if role is not None and (reverse or role.exiting) else None
            if role is not None and role.exiting and role.path.progress(state) <= 0.015:
                role.exiting, path = False, None
                self.events.append({"robot": i, "mode": "EXIT_ROUTE_CLEAR"})
            speed = (
                0.8 * abs(stop.v_min)
                if reverse
                else (scene["path_speed"] if path is not None else scene["cruise_speed"])
            )
            reference = nominal_reference(
                state,
                self.goals[i],
                speed,
                self.nominal,
                stop,
                path=path,
                reverse=reverse,
                waiting=i == self.passer and waiting,
            )
            if self.modes[i] in (
                MotionMode.YIELD_BRAKE,
                MotionMode.YIELD_REV_STOP,
                MotionMode.YIELD_HOLD,
            ):
                reference = np.zeros(2)
            references.append(reference)
        effective = self.modes.copy()
        for i, state in enumerate(states):
            reverse = self.modes[i] in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP)
            if (self.modes[i] == MotionMode.YIELD_HOLD and np.any(state.nu != 0)) or (
                state.v > 0 if reverse else state.v < 0
            ):
                effective[i] = MotionMode.YIELD_REV_STOP if state.v < 0 else MotionMode.YIELD_BRAKE
                references[i] = np.zeros(2)
        return effective, np.array(references), all(self.completed)


class CascadePolicy(CascadeGuidance):
    """Build the physical controller and validate every cascade pocket slot."""

    def __init__(self, config, *, path_factory=ReversePocketPath):
        self.config = config
        controller = build_filter(config)
        nominal = NominalParameters(**config["common"].get("nominal", {}))
        budget = PocketBudget(**config["common"].get("pocket_budget", {}))
        super().__init__(
            config["scenario"],
            controller,
            nominal,
            budget,
            config["runtime"]["stop_tolerance"],
            path_factory=path_factory,
        )
        f = self.filter
        for role in self.roles:
            certificate = certify_pocket_pose(
                f.world,
                role.pocket,
                f.shapes[role.robot],
                budget,
                f.geometry.wall_clearance,
                self.scene["pass_envelope_top"],
            )
            if not certificate["certified"]:
                raise ValueError(f"Uncertified cascade slot for robot {role.robot}")
        a, b = self.roles
        tube = budget.position_tolerance + f.shapes[0].radius * budget.heading_tolerance
        if (
            rectangle_distance(a.pocket, b.pocket, f.shapes[a.robot], f.shapes[b.robot])
            <= 2 * tube + f.geometry.pair_clearance
        ):
            raise ValueError("Cascade stopping tubes overlap")
