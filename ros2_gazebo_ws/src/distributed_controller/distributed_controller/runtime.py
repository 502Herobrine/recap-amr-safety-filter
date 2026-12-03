"""Transport-independent stage-three adapters. No changes to the frozen equations."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from python_sim.benchmarks.nominal import (
    NominalParameters,
    corridor_lane_reference,
    goal_brake_ready,
    goal_satisfied,
    nominal_net_acceleration,
    nominal_reference,
)
from python_sim.benchmarks.paths import ReversePocketPath, certify_pocket_pose
from python_sim.benchmarks.stage_one import make_filter
from python_sim.benchmarks.world import CorridorWorld
from python_sim.controller import tracking_clf
from python_sim.core.clearance_budget import apply_clearance_budget, resolve_clearance_budget
from python_sim.core.decoupled_responsibility import circulation_direction
from python_sim.core.smooth_sat_cbf import pair_geometry
from python_sim.core.sqrt_stopping_automaton import MotionMode, PocketBudget, YieldAutomaton
from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle


def resolve_config(config):
    """Keep the audit line in the deployable config, independently of inflation."""
    if not isinstance(config, Mapping):
        raise ValueError("The stage-three configuration must be a parameter object")
    config = deepcopy(dict(config))
    config["common"] = apply_clearance_budget(config["common"])
    count = len(config["scenario"]["initial_states"])
    if count not in (2, 3):
        raise ValueError("Stage three supports two or three robots")
    if count == 3 and not config["scenario"].get("yielders"):
        raise ValueError("The three-robot scenario must declare its yielding roles")
    config["resolved_clearance_budget"] = asdict(resolve_clearance_budget(config["common"]))
    config.pop("resolved_method_options", None)
    if "method" in config:
        config["resolved_method_options"] = _declared_filter_options(config["method"])
    return config


def load_config(path):
    return resolve_config(json.loads(Path(path).read_text()))


def declared_method_options(method):
    """Resolve an exact fleet declaration without selecting a transport adapter."""
    if not isinstance(method, Mapping) or not isinstance(method.get("name"), str):
        raise ValueError("method must contain an exact named fleet declaration")
    from python_sim.benchmarks.fleet import method_options

    return deepcopy(method_options(dict(method)))


def _declared_filter_options(method):
    """Validate the shared declaration; this adapter supplies the local QP only.

    Guidance and recovery options are retained for the upstream task policy.
    Route admission or a different controller needs its own adapter.
    Import lazily so historical local-filter deployments keep their dependencies.
    """
    options = declared_method_options(method)
    if options.get("pair_braking_continuation", False):
        raise ValueError(
            "LocalFilter does not implement pair_braking_continuation "
            "history, observation epoch and execution contract"
        )
    if options.get("controller", "rectangle") != "rectangle":
        raise ValueError("LocalFilter supports the rectangle controller only")
    if "admission" in options or options.get("motion_coordination", False):
        raise ValueError("LocalFilter does not implement route admission or motion coordination")
    return deepcopy(options)


def build_filter(config):
    config = resolve_config(config)
    world = CorridorWorld(**config["scenario"]["world"])
    count = len(config["scenario"]["initial_states"])
    if "method" in config:
        from python_sim.benchmarks.fleet import make_controller

        return make_controller(config["common"], world, count, config["resolved_method_options"])
    # No named method was present in the original physical configs. Retain the
    # old make_filter defaults instead of relabelling them as a fleet method.
    return make_filter(
        config["common"],
        world,
        count=count,
        static_capability_domain=True,
        corner_wall_cbf=True,
        keep_separation_branch=True,
    )


class LocalFilter:
    """Select peer-coupled rows with common targets, then solve the local QP."""

    def __init__(self, config, robot_id):
        config = resolve_config(config)
        self.count = len(config["scenario"]["initial_states"])
        if not 0 <= robot_id < self.count:
            raise ValueError("robot_id outside the configured fleet")
        self.config = config
        self.index = robot_id
        self.controller = build_filter(config)
        self.nominal = NominalParameters(**config["common"].get("nominal", {}))
        self.clearance = resolve_clearance_budget(config["common"])
        self.filter_options = {
            key: getattr(self.controller, key)
            for key in (
                "enforce_parallel",
                "capability_projection",
                "static_capability_domain",
                "corner_wall_cbf",
                "keep_separation_branch",
                "whole_body_branches",
                "prefer_sat",
                "sampled_separation",
                "neighbor_radius",
                "pair_sampling_reserve",
            )
        }
        self.filter_options["wall_sampling"] = asdict(self.controller.wall_sampling)

    def solve(self, states, modes, references, priority):
        start = time.perf_counter()
        c, i = self.controller, self.index
        if not math.isfinite(priority):
            raise ValueError("priority must be finite")
        if np.shape(references) != (self.count, 2) or not np.isfinite(references).all():
            raise ValueError("references must contain one finite velocity pair per robot")
        nominal = [drive.raw_control(state.nu, nominal_net_acceleration(state, reference, self.nominal))
                   for state, drive, reference in zip(states, c.drives, references, strict=True)]
        snapshot = c.constraints(
            states, modes, pair_priorities(self.config, priority), local_index=i,
            nominal_controls=nominal, references=references,
        )
        constraints_s = time.perf_counter() - start
        state, drive = states[i], c.drives[i]
        begin_qp = time.perf_counter()
        solution = c.solver.solve(
            nominal[i],
            snapshot.boxes[i],
            snapshot.rows[i],
            clf=tracking_clf(state, drive, references[i]),
            brake=snapshot.brake_inputs[i],
        )
        qp_s = time.perf_counter() - begin_qp
        net = drive.net_acceleration(state, solution.control)
        metrics = {
            "robot_id": i,
            "method": self.config.get("method", {}).get("name"),
            "method_options": deepcopy(self.config.get("resolved_method_options")),
            "filter_options": deepcopy(self.filter_options),
            "clearance_budget": asdict(self.clearance),
            "tier": solution.tier,
            "slack": solution.maximum_slack,
            "qp_s": qp_s,
            "constraints_s": constraints_s,
            "filter_s": time.perf_counter() - start,
            "wall_h": float(snapshot.minimum_wall_h[i]),
            "wall_cycle_budget_m": float(snapshot.wall_cycle_lower_bound[i]),
            "wall_start_budget_mps": float(snapshot.wall_start_budget[i]),
            "wall_state_budget_admitted": bool(
                snapshot.wall_cycle_lower_bound[i] + c.wall_sampling.reserve >= 0
                and snapshot.wall_start_budget[i] >= 0
            ),
            "pair_h": min(float(p.h) for pair, p in snapshot.pairs.items() if i in pair),
            "mode": modes[i].value,
            "net": net.tolist(),
            "algebraic_feasible": bool(
                snapshot.boxes[i].contains(solution.control, 1e-8)
                and np.all(solution.safety_slack >= 0)
                and np.all(solution.residuals + solution.safety_slack >= -1e-8)
                and np.isfinite(solution.control).all()
            ),
            "input_box_lower": snapshot.boxes[i].lower.tolist(),
            "input_box_upper": snapshot.boxes[i].upper.tolist(),
            "minimum_relaxed_residual": float(
                np.min(solution.residuals + solution.safety_slack, initial=0)
            ),
        }
        return net, metrics


class StampJoin:
    """Join ground-truth samples by exact source stamp, with bounded memory."""

    def __init__(self, capacity=10, count=2):
        if count not in (2, 3) or capacity < 1:
            raise ValueError("Invalid fleet size or snapshot capacity")
        self.count = count
        self.capacity, self.pending, self.last = capacity, {}, -1

    def add(self, robot, stamp, state):
        if not 0 <= robot < self.count or stamp <= self.last:
            return None
        self.pending.setdefault(stamp, {})[robot] = state
        while len(self.pending) > self.capacity:
            del self.pending[min(self.pending)]
        if len(self.pending.get(stamp, {})) != self.count:
            return None
        result = [self.pending[stamp][i] for i in range(self.count)]
        self.last = stamp
        self.pending = {k: v for k, v in self.pending.items() if k > stamp}
        return result


def pair_priorities(config, priority=0.5):
    count = len(config["scenario"]["initial_states"])
    ranks = config["scenario"].get("priority_ranks")
    if ranks is None:
        return {(0, 1): priority}
    if sorted(ranks) != list(range(count)):
        raise ValueError("priority_ranks must be a permutation of the fleet indices")
    return {
        (i, j): 0.25 if ranks[i] < ranks[j] else 0.75
        for i in range(count)
        for j in range(i + 1, count)
    }


def make_policy(config):
    config = _legacy_policy_config(config)
    if config["scenario"].get("yielders"):
        from .cascade import CascadePolicy

        return CascadePolicy(config)
    return ScenarioPolicy(config)


def _legacy_policy_config(config):
    """Reject named guidance features the existing physical policy does not consume."""
    config = resolve_config(config)
    options = config.get("resolved_method_options", {})
    unsupported = [
        key
        for key in (
            "route_tangent_circulation",
            "terminal_capture",
            "terminal_recovery",
            "terminal_drift_share",
            "terminal_feasible_braking",
        )
        if options.get(key, False)
    ]
    if options.get("circulation", True) is not True:
        unsupported.append("circulation")
    if options.get("route_lanes", True) is not True:
        unsupported.append("route_lanes")
    if "linear_stopping" in options:
        unsupported.append("linear_stopping")
    if unsupported:
        raise ValueError(
            "The legacy physical task policy does not implement declared options: "
            + ", ".join(unsupported)
            + "; LocalFilter requires references from a compatible upstream policy"
        )
    return config


class BoundedNoise:
    """Bounded pose errors, with legacy draws or explicit source-epoch indexing.

    ``source_epoch_v1`` derives one PCG64 generator from the SHA-256 ASCII
    encoding of ``(seed, robot_id, source_epoch_ns)``. Algorithm identity,
    callback count, batch order and dropped epochs do not enter this key.
    The default retains the historical sequential NumPy generator exactly.
    """

    LEGACY = "legacy_sequence"
    INDEXED = "source_epoch_v1"

    def __init__(self, seed=0, position_bound=0.0, yaw_bound=0.0, bias_y=0.0, *, mode=LEGACY):
        if (
            not np.isfinite([position_bound, yaw_bound, bias_y]).all()
            or min(position_bound, yaw_bound) < 0
            or abs(bias_y) > position_bound
        ):
            raise ValueError("Invalid observation noise bounds/bias")
        if mode not in (self.LEGACY, self.INDEXED):
            raise ValueError("Unknown observation noise mode")
        if mode == self.INDEXED:
            seed = self._index(seed, "seed")
        self.mode, self.seed = mode, seed
        self.rng = np.random.default_rng(seed) if mode == self.LEGACY else None
        self.position, self.yaw, self.bias = position_bound, yaw_bound, bias_y

    @staticmethod
    def _index(value, name):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 0
        ):
            raise ValueError(f"{name} must be a nonnegative integer")
        return int(value)

    def _generator(self, robot_id, source_epoch_ns):
        import hashlib

        key = f"amr-bounded-noise/source_epoch_v1/{self.seed}/{robot_id}/{source_epoch_ns}"
        entropy = int.from_bytes(hashlib.sha256(key.encode("ascii")).digest(), "little")
        return np.random.Generator(np.random.PCG64(entropy))

    def apply(self, states, *, source_epoch_ns=None, robot_ids=None):
        if self.mode == self.INDEXED:
            source_epoch_ns = self._index(source_epoch_ns, "source_epoch_ns")
            if robot_ids is None:
                raise ValueError("source_epoch_v1 requires explicit robot_ids")
            states = list(states)
            robot_ids = [self._index(i, "robot_id") for i in robot_ids]
            if len(robot_ids) != len(states) or len(set(robot_ids)) != len(robot_ids):
                raise ValueError("robot_ids must contain one distinct ID per state")
        elif source_epoch_ns is not None or robot_ids is not None:
            raise ValueError("Source-epoch indices require noise mode source_epoch_v1")
        result = []
        for index, s in enumerate(states):
            rng = (
                self._generator(robot_ids[index], source_epoch_ns)
                if self.mode == self.INDEXED
                else self.rng
            )
            xy = rng.normal(0, self.position / 3, 2) + [0, self.bias]
            length = np.linalg.norm(xy)
            if length > self.position:
                xy *= self.position / length
            yaw = np.clip(rng.normal(0, self.yaw / 3), -self.yaw, self.yaw)
            result.append(State(s.x + xy[0], s.y + xy[1], wrap_angle(s.theta + yaw), s.v, s.omega))
        return result


def quantize_rest(states, tolerance):
    """Encoder rest quantization; raw truth remains in the independent log.

    The exact HOLD domain in the numerical controller needs a zero-valued
    observation. This introduces a declared bounded velocity observation error.
    """
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 0.001:
        raise ValueError("Rest quantization must be between 0 and 1e-3")
    return [
        State(
            s.x,
            s.y,
            s.theta,
            0.0 if abs(s.v) <= tolerance else s.v,
            0.0 if abs(s.omega) <= tolerance else s.omega,
        )
        for s in states
    ]


class ScenarioPolicy:
    """Existing Exp 1/3 nominal references and pocket automaton on measured states.

    Physics uses a declared 1e-3 encoder rest resolution. Ground truth is retained
    separately; the numerical controller still receives its exact mode domains.
    """

    def __init__(self, config):
        config = _legacy_policy_config(config)
        self.config, self.scene = config, config["scenario"]
        self.filter = build_filter(config)
        self.nominal = NominalParameters(**config["common"].get("nominal", {}))
        self.goals = np.asarray(self.scene["goals"])
        self.modes = [MotionMode.CRUISE] * 2
        self.completed, self.braking, self.aligned = [False] * 2, [False] * 2, [False] * 2
        self.stop_tolerance = config["runtime"]["stop_tolerance"]
        self.automaton, self.path = None, None
        self.yield_complete = self.exit_path = False
        states = [State(*row) for row in self.scene["initial_states"]]
        self.sides = [
            float(
                np.sign(
                    circulation_direction(
                        states[k].q[:2],
                        states[1 - k].q[:2],
                        1.0,
                        gain=self.nominal.circulation_gain,
                        beta=self.nominal.circulation_beta,
                    )[1]
                )
            )
            for k in range(2)
        ]
        if self.scene["name"] == "exp3":
            budget = PocketBudget(**config["common"].get("pocket_budget", {}))
            cert = certify_pocket_pose(
                self.filter.world,
                self.scene["pocket_pose"],
                self.filter.shapes[0],
                budget,
                self.filter.geometry.wall_clearance,
                self.scene["pass_envelope_top"],
            )
            if not cert["certified"]:
                raise ValueError("Pocket pose is not certified")
            self.automaton = YieldAutomaton(
                self.scene["pocket_pose"],
                self.filter.stopping,
                budget,
                stop_tolerance=self.stop_tolerance,
            )

    def step(self, states, stamp):
        f, scene, stop = self.filter, self.scene, self.filter.stopping
        if self.automaton is not None:
            previous = self.automaton.mode
            route_clear = False
            if previous == MotionMode.YIELD_BRAKE and max(abs(states[0].nu)) <= self.stop_tolerance:
                self.path = ReversePocketPath(
                    tuple(states[0].q[:2]), tuple(scene["pocket_pose"][:2])
                )
                route_clear = self.path.certify(
                    f.world,
                    f.shapes[0],
                    f.geometry.wall_clearance,
                    blockers=[(states[1], f.shapes[1])],
                )["clear"]
            self.modes[0] = self.automaton.advance(
                states[0],
                stamp,
                yield_requested=not self.yield_complete and 0 < states[1].x - states[0].x < 4,
                route_clear=route_clear,
                peer_cleared=states[1].x <= scene["pocket_pose"][0] - scene["clear_distance"],
            )
            if previous == MotionMode.YIELD_HOLD and self.modes[0] == MotionMode.CRUISE:
                self.yield_complete = self.exit_path = True
            self.modes[1] = MotionMode.CRUISE if self.yield_complete else MotionMode.PASS
            if self.automaton.fault:
                raise RuntimeError(self.automaton.fault)
        for i, state in enumerate(states):
            if self.completed[i] or (
                self.braking[i]
                and goal_satisfied(
                    state, self.goals[i], self.nominal, stop_tolerance=self.stop_tolerance
                )
            ):
                self.completed[i], self.modes[i] = True, MotionMode.YIELD_HOLD
            elif self.braking[i]:
                self.modes[i] = MotionMode.YIELD_BRAKE
            elif self.modes[i] in (MotionMode.CRUISE, MotionMode.PASS) and goal_brake_ready(
                state, self.goals[i], self.nominal, stop
            ):
                self.braking[i], self.modes[i] = True, MotionMode.YIELD_BRAKE
        pair_h = pair_geometry(states[0].q, states[1].q, *f.shapes, f.geometry).value
        references = []
        for i, state in enumerate(states):
            reverse = self.modes[i] == MotionMode.YIELD_REV_CRUISE
            path = self.path if i == 0 and (reverse or self.exit_path) else None
            if i == 0 and self.exit_path and self.path.progress(state) <= 0.015:
                self.exit_path, path = False, None
            lane, align = None, False
            if scene.get("circulation", False):
                self.aligned[i] |= (
                    abs(wrap_angle(state.theta - self.goals[i, 2])) < 0.04
                    and abs(state.omega) < 0.06
                )
                align = not self.aligned[i]
                lane = corridor_lane_reference(
                    state, states[1 - i], self.goals[i], self.sides[i], scene["passing_lane_offset"]
                )
            reference = nominal_reference(
                state,
                self.goals[i],
                0.8 * abs(stop.v_min)
                if reverse
                else (0.15 if path is not None else scene["cruise_speed"]),
                self.nominal,
                stop,
                neighbors=[(states[1 - i], pair_h)],
                circulate=scene.get("circulation", False),
                path=path,
                reverse=reverse,
                waiting=(
                    i == 1
                    and self.automaton is not None
                    and not self.yield_complete
                    and self.automaton.mode != MotionMode.YIELD_HOLD
                ),
                lane_target=lane,
                align_initial_heading=align,
            )
            if self.modes[i] in (
                MotionMode.YIELD_BRAKE,
                MotionMode.YIELD_REV_STOP,
                MotionMode.YIELD_HOLD,
            ):
                reference = np.zeros(2)
            references.append(reference)
        # The physical plant can cross zero while the motor torque decays.
        # Select the existing signed stopping domain using the observed sign.
        # Mission state is retained so cruise resumes after that transient.
        effective_modes = self.modes.copy()
        for i, state in enumerate(states):
            reverse = self.modes[i] in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP)
            residual_hold = self.modes[i] == MotionMode.YIELD_HOLD and np.any(state.nu != 0)
            wrong_sign = state.v > 0 if reverse else state.v < 0
            if residual_hold or wrong_sign:
                effective_modes[i] = (
                    MotionMode.YIELD_REV_STOP if state.v < 0 else MotionMode.YIELD_BRAKE
                )
                references[i] = np.zeros(2)
        return effective_modes, np.array(references), all(self.completed)
