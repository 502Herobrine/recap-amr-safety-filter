"""Deterministic Exp 1/Exp 3 runs, dense physical checks and complete solver traces."""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from python_sim.backup import BackupSupervisor
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.clearance_budget import apply_clearance_budget, resolve_clearance_budget
from python_sim.core.decoupled_responsibility import RobustnessBounds, circulation_direction
from python_sim.core.lexicographic_hocbf_qp import QPParameters
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryParameters,
    ParallelParameters,
    Rectangle,
    WallSamplingParameters,
    pair_geometry,
)
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    PocketBudget,
    StoppingParameters,
    YieldAutomaton,
)
from python_sim.dynamics.diff_drive_2nd_order import (
    DifferentialDrive,
    DriveParameters,
    State,
    wrap_angle,
)

from .nominal import (
    NominalParameters,
    corridor_lane_reference,
    goal_brake_ready,
    goal_satisfied,
    nominal_net_acceleration,
    nominal_reference,
)
from .paths import ReversePocketPath, certify_pocket_pose
from .records import _json_default as _json_default
from .records import write_json
from .world import CorridorWorld, IntersectionWorld, exact_sat_gap, rectangle_distance

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "stage1.json"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class ExperimentResult:
    summary: dict
    arrays: dict[str, np.ndarray]
    configuration: dict

    def save(self, directory: Path | str):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in [("summary", self.summary), ("config", self.configuration)]:
            write_json(directory / f"{name}.json", value)
        np.savez_compressed(directory / "trace.npz", **self.arrays)

    @classmethod
    def load(cls, directory: Path | str) -> ExperimentResult:
        directory = Path(directory)
        with np.load(directory / "trace.npz", allow_pickle=False) as trace:
            arrays = {key: trace[key] for key in trace.files}
        return cls(
            json.loads((directory / "summary.json").read_text(encoding="utf-8")),
            arrays,
            json.loads((directory / "config.json").read_text(encoding="utf-8")),
        )


def make_filter(
    common: dict,
    world: CorridorWorld | IntersectionWorld,
    count: int = 2,
    *,
    filter_type=DistributedSafetyFilter,
    **filter_options,
):
    common = apply_clearance_budget(common)
    clearance = resolve_clearance_budget(common)
    shape = Rectangle(**common.get("shape", {}))
    drives = [DifferentialDrive(DriveParameters(**common.get("drive", {}))) for _ in range(count)]
    filter_options.setdefault(
        "wall_sampling",
        WallSamplingParameters(
            dt=common.get("stopping", {}).get("dt", 0.02),
            substeps=common.get("safety_substeps", 10),
            reserve=clearance.wall_sampling_reserve_m,
        ),
    )
    if filter_options.get("sampled_separation", False):
        filter_options.setdefault("pair_sampling_reserve", clearance.pair_sampling_reserve_m)
    safety_filter = filter_type(
        world,
        [shape] * count,
        drives,
        geometry=GeometryParameters(**common.get("geometry", {})),
        braking=BrakingParameters(**common.get("braking", {})),
        parallel=ParallelParameters(**common.get("parallel", {})),
        stopping=StoppingParameters(**common.get("stopping", {})),
        qp=QPParameters(**common.get("qp", {})),
        robustness=RobustnessBounds(**common.get("robustness", {})),
        configuration_version=common.get("configuration_version", 0),
        **filter_options,
    )
    return safety_filter


def run_experiment(
    name: str,
    configuration: dict | None = None,
    *,
    max_time: float | None = None,
    backup_at: float | None = None,
    require_initial_backup: bool | None = None,
    progress=None,
    filter_factory=make_filter,
) -> ExperimentResult:
    configuration = load_config() if configuration is None else deepcopy(configuration)
    configuration["common"] = apply_clearance_budget(configuration["common"])
    common, scenario = configuration["common"], configuration["experiments"][name]
    if max_time is not None:
        scenario["max_time"] = max_time
    if backup_at is not None:
        scenario["backup_request_at"] = backup_at
    if scenario.get("successor_guard", False) or scenario.get("guard_scaling", False):
        raise ValueError(
            "Historical successor-guard configurations require their original Git version"
        )
    require_initial_backup = (
        scenario.get("require_initial_backup", False)
        if require_initial_backup is None
        else require_initial_backup
    )
    if not isinstance(require_initial_backup, bool):
        raise ValueError("require_initial_backup must be boolean")
    scenario["require_initial_backup"] = require_initial_backup
    world = CorridorWorld(**scenario["world"])
    states = [State(*row) for row in scenario["initial_states"]]
    goals = np.asarray(scenario["goals"], dtype=float)
    if len(states) != 2 or goals.shape != (2, 3) or name not in ("exp1", "exp3"):
        raise ValueError("Stage one provides exactly two AMRs in Exp 1 or Exp 3")
    safety_filter = filter_factory(common, world)
    drives, shape = safety_filter.drives, safety_filter.shapes[0]
    stop = safety_filter.stopping
    nominal = NominalParameters(**common.get("nominal", {}))
    budget = PocketBudget(**common.get("pocket_budget", {}))
    # Store resolved defaults as well as overrides so every saved run is replayable.
    for key, value in [
        ("shape", shape),
        ("drive", drives[0].parameters),
        ("geometry", safety_filter.geometry),
        ("braking", safety_filter.braking),
        ("parallel", safety_filter.parallel),
        ("stopping", stop),
        ("qp", safety_filter.solver.parameters),
        ("robustness", safety_filter.robustness),
        ("nominal", nominal),
        ("pocket_budget", budget),
    ]:
        common[key] = asdict(value)
    substeps = common.get("safety_substeps", 10)
    common["safety_substeps"] = substeps
    horizon = scenario["max_time"]
    if not math.isfinite(horizon) or horizon <= 0 or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("Experiment horizon and safety substeps must be positive")
    if not 0 < scenario["cruise_speed"] <= stop.v_max:
        raise ValueError("Cruise reference must lie in the forward speed domain")
    backup_at = scenario.get("backup_request_at")
    if backup_at is not None and (not math.isfinite(backup_at) or not 0 <= backup_at < horizon):
        raise ValueError("Backup request time must be finite and inside the experiment horizon")
    supervisor = BackupSupervisor(safety_filter, substeps=substeps)
    backup_initialization_seconds = None
    initial_backup_admission = None
    if require_initial_backup:
        before_arm = time.perf_counter()
        initial_backup_admission = supervisor.arm(
            states, priorities={(0, 1): 0.75 if name == "exp3" else 0.5}
        ).summary()
        backup_initialization_seconds = time.perf_counter() - before_arm
    backup_requested = backup_completed = False
    backup_events = []
    automaton, path, path_certificate, pocket_certificate = None, None, None, None
    pocket_hold_state = None
    yield_complete = False
    exit_path = False
    if name == "exp3":
        automaton = YieldAutomaton(scenario["pocket_pose"], stop, budget)
        pocket_certificate = certify_pocket_pose(
            world,
            scenario["pocket_pose"],
            shape,
            budget,
            safety_filter.geometry.wall_clearance,
            scenario["pass_envelope_top"],
        )
        if not pocket_certificate["certified"]:
            raise ValueError(
                "The configured pocket pose neighborhood is not geometrically certified"
            )
        passing_width = (
            4 * shape.half_width
            + safety_filter.geometry.pair_clearance
            + 2 * safety_filter.geometry.wall_clearance
        )
        if world.width >= passing_width:
            raise ValueError("Exp 3 must satisfy the single-lane width inequality")
    elif scenario.get("circulation", False):
        passing_width = (
            4 * shape.half_width
            + safety_filter.geometry.pair_clearance
            + 2 * safety_filter.geometry.wall_clearance
        )
        if world.width < passing_width:
            raise ValueError("Position circulation requires a passable corridor")
    goal_braking, completed = [False, False], [False, False]
    modes = [MotionMode.CRUISE, MotionMode.CRUISE]
    aligned = [False, False]
    # The side is selected by position circulation, including when both robots
    # are at rest. Keep it for this encounter so it cannot flip mid-passage.
    initial_h = pair_geometry(states[0].q, states[1].q, shape, shape, safety_filter.geometry).value
    sides = [
        float(
            np.sign(
                circulation_direction(
                    states[k].q[:2],
                    states[1 - k].q[:2],
                    initial_h,
                    gain=nominal.circulation_gain,
                    beta=nominal.circulation_beta,
                )[1]
            )
        )
        for k in range(2)
    ]
    goal_events = []
    state_history = [np.array([s.as_array() for s in states])]
    logs = {
        key: []
        for key in [
            "controls",
            "net_accelerations",
            "modes",
            "tiers",
            "max_slack",
            "input_box_lower",
            "input_box_upper",
            "dense_actuator_inputs",
            "nominal_controls",
            "references",
            "clf_slack",
            "qp_clf_slack",
            "qp_controls",
            "pair_h",
            "pair_psi1",
            "wall_h",
            "wall_psi1",
            "wall_drift",
            "pair_clearance",
            "pair_sat_gap",
            "wall_clearance",
            "pair_clearance_lower_bound",
            "wall_clearance_lower_bound",
            "gammas",
            "responsibility_feasible",
            "parallel_counts",
            "responsibility_bounds",
            "control_capacities",
            "robust_margins",
            "qp_seconds",
            "step_seconds",
            "tracking_errors",
            "tracking_error_bounds",
            "control_source",
            "controller_seconds",
        ]
    }
    row_logs = {
        key: []
        for key in [
            "constraint_step",
            "constraint_robot",
            "constraint_label",
            "constraint_normal",
            "constraint_offset",
            "constraint_residual",
            "constraint_slack",
        ]
    }
    max_actuator_ratio = 0.0
    failure = None
    start_runtime = time.perf_counter()
    for step_index in range(math.ceil(horizon / stop.dt)):
        t = step_index * stop.dt
        start_step = time.perf_counter()
        if all(completed) and not supervisor.active:
            break
        if automaton is not None and not supervisor.active:
            prior_mode = automaton.mode
            route_clear = True
            if prior_mode == MotionMode.YIELD_BRAKE and states[0].v == 0 and states[0].omega == 0:
                path = ReversePocketPath(tuple(states[0].q[:2]), tuple(scenario["pocket_pose"][:2]))
                path_certificate = path.certify(
                    world,
                    shape,
                    safety_filter.geometry.wall_clearance,
                    blockers=[(states[1], shape)],
                )
                route_clear = bool(path_certificate["clear"])
            peer_cleared = states[1].x <= scenario["pocket_pose"][0] - scenario["clear_distance"]
            conflict = (
                not yield_complete and states[1].x > states[0].x and states[1].x - states[0].x < 4.0
            )
            modes[0] = automaton.advance(
                states[0],
                t,
                yield_requested=conflict,
                route_clear=route_clear,
                peer_cleared=peer_cleared,
            )
            if modes[0] == MotionMode.YIELD_HOLD and prior_mode != MotionMode.YIELD_HOLD:
                pocket_hold_state = states[0].as_array()
            if prior_mode == MotionMode.YIELD_HOLD and modes[0] == MotionMode.CRUISE:
                yield_complete, exit_path = True, True
            modes[1] = MotionMode.CRUISE if yield_complete else MotionMode.PASS
            if automaton.fault:
                failure = automaton.fault
                break
        for index, state in enumerate(states):
            if supervisor.active:
                break
            if goal_satisfied(state, goals[index], nominal) and goal_braking[index]:
                completed[index] = True
                modes[index] = MotionMode.YIELD_HOLD
            elif goal_braking[index]:
                modes[index] = MotionMode.YIELD_BRAKE
            elif modes[index] in (MotionMode.CRUISE, MotionMode.PASS) and goal_brake_ready(
                state, goals[index], nominal, stop
            ):
                goal_braking[index] = True
                modes[index] = MotionMode.YIELD_BRAKE
                goal_events.append({"robot": index, "time": t, "reason": "goal_terminal_braking"})
        if all(completed) and not supervisor.active:
            break
        pair_h = pair_geometry(states[0].q, states[1].q, shape, shape, safety_filter.geometry).value
        references, nominal_controls, tracking_errors = [], [], [0.0, 0.0]
        for index, (state, drive) in enumerate(zip(states, drives, strict=True)):
            reverse = modes[index] == MotionMode.YIELD_REV_CRUISE
            selected_path = path if index == 0 and (reverse or exit_path) else None
            if exit_path and index == 0 and path.progress(state) <= 0.015:
                exit_path, selected_path = False, None
            waiting = (
                index == 1
                and automaton is not None
                and not yield_complete
                and automaton.mode != MotionMode.YIELD_HOLD
            )
            speed = (
                abs(stop.v_min)
                if reverse
                else (0.15 if selected_path is not None else scenario["cruise_speed"])
            )
            lane_target, initial_alignment = None, False
            if name == "exp1" and scenario.get("circulation", False):
                aligned[index] = aligned[index] or (
                    abs(wrap_angle(state.theta - goals[index, 2])) < 0.04
                    and abs(state.omega) < 0.06
                )
                initial_alignment = not aligned[index]
                lane_target = corridor_lane_reference(
                    state,
                    states[1 - index],
                    goals[index],
                    sides[index],
                    scenario.get("passing_lane_offset", 0.38),
                )
            reference = nominal_reference(
                state,
                goals[index],
                speed,
                nominal,
                stop,
                neighbors=[(states[1 - index], pair_h)],
                circulate=scenario.get("circulation", False),
                path=selected_path,
                reverse=reverse,
                waiting=waiting,
                lane_target=lane_target,
                align_initial_heading=initial_alignment,
            )
            if modes[index] in (
                MotionMode.YIELD_BRAKE,
                MotionMode.YIELD_REV_STOP,
                MotionMode.YIELD_HOLD,
            ):
                reference = np.zeros(2)
            references.append(reference)
            nominal_controls.append(
                drive.raw_control(state.nu, nominal_net_acceleration(state, reference, nominal))
            )
        request_backup = not backup_requested and backup_at is not None and t >= backup_at - 1e-12
        backup_requested = backup_requested or request_backup
        controller_start = time.perf_counter()
        decision = supervisor.step(
            states,
            modes,
            nominal_controls,
            references,
            priorities={(0, 1): 0.75 if automaton is not None else 0.5},
            request_backup=request_backup,
        )
        controller_seconds = time.perf_counter() - controller_start
        if decision.event is not None:
            backup_events.append({"time_s": t, **decision.event})
        filtered, modes = decision.constraints, list(decision.modes)
        solutions = None if decision.filtered is None else decision.filtered.solutions
        residuals = decision.residuals
        qp_clf_slack = np.full(2, np.nan) if solutions is None else [r.clf_slack for r in solutions]
        # Both controls are now fixed. Only now advance the two plant states.
        steps = [
            drive.step(state, control, stop.dt, substeps)
            for drive, state, control in zip(drives, states, decision.controls, strict=True)
        ]
        dense = np.array([step.states for step in steps])
        tracking_bounds = np.zeros(2)
        if path is not None and modes[0] == MotionMode.YIELD_REV_CRUISE:
            tracking_errors, tracking_bounds = path.tracking_error_bounds(
                dense[0], stop.dt / substeps
            )
        pair_dist = rectangle_distance(dense[0, :, :3], dense[1, :, :3], shape, shape)
        pair_sat = exact_sat_gap(dense[0, :, :3], dense[1, :, :3], shape, shape)
        wall_dist = np.array(
            [world.wall_clearances(trajectory[:, :3], shape) for trajectory in dense]
        )
        # Hausdorff speed of each complete body bounds motion between the dense
        # checks. Subtract half an interval to cover the nearest sampled instant.
        motion_rates = np.max(abs(dense[:, :, 3]) + shape.radius * abs(dense[:, :, 4]), axis=1)
        remainder = motion_rates * stop.dt / (2 * substeps)
        pair_lower = float(np.min(pair_dist) - remainder.sum())
        wall_lower = np.min(wall_dist, axis=1) - remainder
        for index, (drive, step) in enumerate(zip(drives, steps, strict=True)):
            # Respect asymmetric acceleration limits in the utilization metric.
            limits = np.where(
                step.actuator_inputs >= 0,
                drive.parameters.actuator_box.upper,
                -drive.parameters.actuator_box.lower,
            )
            max_actuator_ratio = max(
                max_actuator_ratio, float(np.max(abs(step.actuator_inputs) / limits))
            )
            for row, residual, slack in zip(
                filtered.rows[index],
                residuals[index],
                np.zeros(len(filtered.rows[index]))
                if solutions is None
                else solutions[index].safety_slack,
                strict=True,
            ):
                for key, value in [
                    ("constraint_step", step_index),
                    ("constraint_robot", index),
                    ("constraint_label", row.label),
                    ("constraint_normal", row.normal),
                    ("constraint_offset", row.offset),
                    ("constraint_residual", residual),
                    ("constraint_slack", slack),
                ]:
                    row_logs[key].append(value)
        allocation = filtered.allocations[0, 1]
        record = {
            "controls": decision.controls,
            "net_accelerations": [s.net_acceleration for s in steps],
            "input_box_lower": [box.lower for box in filtered.boxes],
            "input_box_upper": [box.upper for box in filtered.boxes],
            "dense_actuator_inputs": [s.actuator_inputs for s in steps],
            "nominal_controls": nominal_controls,
            "references": references,
            "clf_slack": qp_clf_slack,
            "qp_clf_slack": qp_clf_slack,
            "qp_controls": np.full((2, 2), np.nan)
            if solutions is None
            else [r.control for r in solutions],
            "modes": [m.value for m in modes],
            "tiers": [0, 0] if solutions is None else [r.tier for r in solutions],
            "max_slack": [0.0, 0.0] if solutions is None else [r.maximum_slack for r in solutions],
            "pair_h": filtered.pairs[0, 1].h,
            "pair_psi1": filtered.pairs[0, 1].psi1,
            "wall_h": filtered.minimum_wall_h,
            "wall_psi1": filtered.minimum_wall_psi1,
            "wall_drift": filtered.minimum_wall_drift,
            "pair_clearance": float(np.min(pair_dist)),
            "pair_sat_gap": float(np.min(pair_sat)),
            "wall_clearance": np.min(wall_dist, axis=1),
            "pair_clearance_lower_bound": pair_lower,
            "wall_clearance_lower_bound": wall_lower,
            "gammas": allocation.gamma_i,
            "responsibility_feasible": allocation.interval.feasible,
            "responsibility_bounds": [allocation.interval.lower, allocation.interval.upper],
            "control_capacities": [allocation.capacity_i, allocation.capacity_j],
            "robust_margins": [allocation.margin_i, allocation.margin_j],
            "parallel_counts": filtered.parallel_counts,
            "qp_seconds": np.zeros(2)
            if decision.filtered is None
            else decision.filtered.solve_seconds,
            "step_seconds": time.perf_counter() - start_step,
            "tracking_errors": tracking_errors,
            "tracking_error_bounds": tracking_bounds,
            "control_source": decision.source,
            "controller_seconds": controller_seconds,
        }
        for key, value in record.items():
            logs[key].append(value)
        states = [step.state for step in steps]
        state_history.append(np.array([state.as_array() for state in states]))
        if min(float(np.min(pair_dist)), float(np.min(wall_dist))) < 0:
            failure = "physical_collision"
            break
        if decision.source == "backup_hold":
            backup_completed = True
            break
        if progress is not None and step_index % 500 == 0:
            progress(name, t, states, modes)
    arrays = {key: np.asarray(value) for key, value in {**logs, **row_logs}.items()}
    arrays["states"] = np.array(state_history)
    arrays["times"] = np.arange(len(state_history)) * stop.dt
    if not logs["controls"]:
        raise ValueError("Experiment produced no control steps")
    goals_reached = [
        goal_satisfied(state, goal, nominal) for state, goal in zip(states, goals, strict=True)
    ]
    min_pair = float(np.min(arrays["pair_clearance"]))
    min_wall = float(np.min(arrays["wall_clearance"]))
    pair_bound = float(np.min(arrays["pair_clearance_lower_bound"]))
    wall_bound = float(np.min(arrays["wall_clearance_lower_bound"]))
    clearance = resolve_clearance_budget(common)
    geometric_clearance_verified = (
        pair_bound >= clearance.required_pair_m and wall_bound >= clearance.required_wall_m
    )
    events = [asdict(event) for event in automaton.events] if automaton is not None else []
    max_tracking = np.max(arrays["tracking_errors"], axis=0)
    max_tracking_bound = np.max(arrays["tracking_error_bounds"], axis=0)
    tube_observed = (
        None
        if path_certificate is None
        else bool(
            max_tracking_bound[0] <= path_certificate["position_tube_m"]
            and max_tracking_bound[1] <= path_certificate["heading_tube_rad"]
        )
    )
    cycle_complete = automaton is None or yield_complete
    success = (
        all(goals_reached)
        and geometric_clearance_verified
        and cycle_complete
        and tube_observed is not False
        and failure is None
    )
    solver_ms = arrays["qp_seconds"][arrays["tiers"] > 0] * 1000
    summary = {
        "schema_version": 2,
        "experiment": name,
        "success": bool(success),
        "failure": failure,
        "termination": "backup_stopped"
        if backup_completed
        else ("goals_reached" if all(goals_reached) else (failure or "time_limit")),
        "backup_requested": backup_requested,
        "backup_completed": backup_completed,
        "backup_events": backup_events,
        "require_initial_backup": require_initial_backup,
        "initial_backup_admission": initial_backup_admission,
        "backup_initialization_seconds": backup_initialization_seconds,
        "backup_control_steps": int(np.sum(arrays["control_source"] != "qp")),
        "simulated_time_s": float(arrays["times"][-1]),
        "control_steps": len(logs["controls"]),
        "runtime_s": time.perf_counter() - start_runtime,
        "dt_s": stop.dt,
        "safety_check_interval_s": stop.dt / substeps,
        "goals_reached": goals_reached,
        "final_states": arrays["states"][-1],
        "minimum_pair_distance_m": min_pair,
        "minimum_wall_distance_m": min_wall,
        "minimum_pair_sat_gap_m": float(np.min(arrays["pair_sat_gap"])),
        "pair_clearance_lower_bound_m": pair_bound,
        "wall_clearance_lower_bound_m": wall_bound,
        "continuous_geometric_clearance_verified": bool(geometric_clearance_verified),
        "required_pair_clearance_m": clearance.required_pair_m,
        "required_wall_clearance_m": clearance.required_wall_m,
        "clearance_budget": asdict(clearance) if clearance.explicit else None,
        "minimum_pair_h": float(np.min(arrays["pair_h"])),
        "minimum_wall_h": float(np.min(arrays["wall_h"])),
        "minimum_pair_psi1": float(np.min(arrays["pair_psi1"])),
        "minimum_wall_psi1": float(np.min(arrays["wall_psi1"])),
        "tier2_solves": int(np.sum(arrays["tiers"] == 2)),
        "maximum_safety_slack": float(np.max(arrays["max_slack"])),
        "empty_responsibility_intervals": int(np.sum(~arrays["responsibility_feasible"])),
        "parallel_constraint_steps": int(np.sum(arrays["parallel_counts"] > 0)),
        "maximum_actuator_utilization": max_actuator_ratio,
        "qp_ms": dict(
            zip(
                ["p50", "p95", "p99", "max"],
                np.percentile(solver_ms, [50, 95, 99, 100]) if solver_ms.size else [None] * 4,
                strict=True,
            )
        ),
        "simulation_step_ms": dict(
            zip(
                ["p50", "p95", "p99", "max"],
                np.percentile(arrays["step_seconds"] * 1000, [50, 95, 99, 100]),
                strict=True,
            )
        ),
        "controller_ms": dict(
            zip(
                ["p50", "p95", "p99", "max"],
                np.percentile(arrays["controller_seconds"] * 1000, [50, 95, 99, 100]),
                strict=True,
            )
        ),
        "controller_over_10ms": int(np.sum(arrays["controller_seconds"] > 0.01)),
        "yield_events": events,
        "goal_events": goal_events,
        "yield_cycle_complete": bool(cycle_complete),
        "pocket_hold_state": pocket_hold_state,
        "path_certificate": path_certificate,
        "pocket_certificate": pocket_certificate,
        "reverse_tracking_max_position_error_m": float(max_tracking[0]),
        "reverse_tracking_max_heading_error_rad": float(max_tracking[1]),
        "reverse_tracking_position_error_upper_bound_m": float(max_tracking_bound[0]),
        "reverse_tracking_heading_error_upper_bound_rad": float(max_tracking_bound[1]),
        "certified_tracking_tube_observed": tube_observed,
        "sampled_pocket_budget": dict(
            zip(["position_total_m", "heading_total_rad"], budget.totals(stop), strict=True)
        ),
        "robustness_scope": "nominal observations; supplied error/rate bounds are not certified by this experiment",
        "claim_scope": "deterministic two-robot evidence, not a proof of Propositions 3/4 or Theorem 1",
    }
    return ExperimentResult(summary, arrays, configuration)
