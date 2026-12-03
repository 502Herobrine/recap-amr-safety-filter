"""Full four-AMR intersection run with six-pair telemetry and saved replay inputs.

The fleet starts on one synchronous clock. Goal tracking plus the existing
position-only circulation produces the nominal input; there is no lane offset,
launch order, reservation scheduler or precomputed collision-free path.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from python_sim.core.smooth_sat_cbf import pair_geometry
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from python_sim.backup import BackupSupervisor, GuardUnavailable

from . import fleet
from .records import write_json
from .nominal import (
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    nominal_net_acceleration,
    nominal_reference,
)
from .stage_one import ROOT, ExperimentResult, load_config, make_filter
from .world import IntersectionWorld, exact_sat_gap, rectangle_distance

DEFAULT_CONFIG = ROOT / "configs" / "exp2.json"
PAIRS = tuple(itertools.combinations(range(4), 2))


def setup(configuration=None):
    config = load_config(DEFAULT_CONFIG) if configuration is None else deepcopy(configuration)
    common, scene = config["common"], config["experiment"]
    initial, goals = np.asarray(scene["initial_states"]), np.asarray(scene["goals"])
    if (
        scene["name"] != "exp2"
        or initial.shape != (4, 5)
        or goals.shape != (4, 3)
        or not np.isfinite(initial).all()
        or not np.isfinite(goals).all()
    ):
        raise ValueError("Exp 2 needs four finite states and four opposite-arm goal poses")
    if {"successor_guard", "guard_scaling"} & scene.keys():
        raise ValueError(
            "Historical successor-guard configurations require their original Git version"
        )
    if scene["require_initial_backup"] is not True or scene["circulation"] is not True:
        raise ValueError(
            "This Full batch requires circulation and initial stopping-backup admission"
        )
    world = IntersectionWorld(**scene["world"])
    controller = make_filter(common, world, 4)
    nominal = NominalParameters(**common.get("nominal", {}))
    stop = controller.stopping
    substeps = common.get("safety_substeps", 10)
    if type(substeps) is not int or substeps < 1:
        raise ValueError("safety_substeps must be a positive integer")
    if not 0 < scene["cruise_speed"] <= stop.v_max or nominal.circulation_gain <= 0:
        raise ValueError("Full requires positive circulation and a legal cruise speed")
    for key in (
        "max_time",
        "stagnation_window_s",
        "stagnation_position_span_m",
        "stagnation_goal_progress_m",
    ):
        if not math.isfinite(scene[key]) or scene[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    intervals = scene["max_time"] / stop.dt
    if abs(intervals - round(intervals)) > 1e-8:
        raise ValueError("Experiment horizon must be an integer number of control intervals")
    if not math.isfinite(scene["priority"]) or not 0 <= scene["priority"] <= 1:
        raise ValueError("The shared pair priority must be in [0, 1]")
    shape = controller.shapes[0]
    passing_width = (
        4 * shape.half_width
        + controller.geometry.pair_clearance
        + 2 * controller.geometry.wall_clearance
    )
    if world.width < passing_width:
        raise ValueError("Exp 2 circulation requires passable arms")
    for key, value in (
        ("shape", shape),
        ("drive", controller.drives[0].parameters),
        ("geometry", controller.geometry),
        ("braking", controller.braking),
        ("parallel", controller.parallel),
        ("stopping", stop),
        ("qp", controller.solver.parameters),
        ("robustness", controller.robustness),
        ("nominal", nominal),
    ):
        common[key] = asdict(value)
    common["safety_substeps"] = substeps
    return config, controller, nominal


def fleet_nominal(controller, states, goals, modes, parameters, cruise_speed):
    """Sum the same pair circulation over all three peers, with no ID-based bias."""
    gaps = {
        (i, j): pair_geometry(
            states[i].q,
            states[j].q,
            controller.shapes[i],
            controller.shapes[j],
            controller.geometry,
        ).value
        for i, j in PAIRS
    }
    references, controls = [], []
    for i, (state, drive) in enumerate(zip(states, controller.drives, strict=True)):
        reference = nominal_reference(
            state,
            goals[i],
            cruise_speed,
            parameters,
            controller.stopping,
            neighbors=[
                (other, gaps[tuple(sorted((i, j)))]) for j, other in enumerate(states) if i != j
            ],
            circulate=True,
        )
        if modes[i] in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD):
            reference = np.zeros(2)
        references.append(reference)
        controls.append(
            drive.raw_control(state.nu, nominal_net_acceleration(state, reference, parameters))
        )
    return np.asarray(controls), np.asarray(references)


def snapshot_values(snapshot):
    allocations = [snapshot.allocations[pair] for pair in PAIRS]
    return {
        "pair_h": [snapshot.pairs[pair].h for pair in PAIRS],
        "pair_psi1": [snapshot.pairs[pair].psi1 for pair in PAIRS],
        "pair_drift": [snapshot.pairs[pair].drift for pair in PAIRS],
        "gammas": [a.gamma_i for a in allocations],
        "responsibility_bounds": [[a.interval.lower, a.interval.upper] for a in allocations],
        "responsibility_feasible": [a.interval.feasible for a in allocations],
        "control_capacities": [[a.capacity_i, a.capacity_j] for a in allocations],
        "robust_margins": [[a.margin_i, a.margin_j] for a in allocations],
        "parallel_box_fallback": [
            [a.parallel_box_fallback_i, a.parallel_box_fallback_j] for a in allocations
        ],
        "wall_h": snapshot.minimum_wall_h,
        "wall_psi1": snapshot.minimum_wall_psi1,
        "parallel_counts": snapshot.parallel_counts,
        "input_box_lower": [b.lower for b in snapshot.boxes],
        "input_box_upper": [b.upper for b in snapshot.boxes],
    }


def record_rows(rows, step, snapshot, controls):
    for robot, local in enumerate(snapshot.rows):
        for index, row in enumerate(local):
            values = {
                "step": step,
                "robot": robot,
                "label": row.label,
                "family": row.family,
                "normal": row.normal,
                "offset": row.offset,
                "residual": row.residual(controls[robot]),
                "slack": snapshot.solutions[robot].safety_slack[index],
            }
            for key, value in values.items():
                rows.setdefault("constraint_" + key, []).append(value)


def physical_interval(steps, world, shapes):
    dense = np.asarray([step.states for step in steps])
    remainders = np.array(
        [
            np.max(abs(step.states[:, 3]) + shape.radius * abs(step.states[:, 4]))
            * np.max(np.diff(step.times))
            / 2
            for step, shape in zip(steps, shapes, strict=True)
        ]
    )
    pairs = np.array(
        [
            np.min(rectangle_distance(dense[i, :, :3], dense[j, :, :3], shapes[i], shapes[j]))
            for i, j in PAIRS
        ]
    )
    walls = np.array(
        [
            np.min(world.wall_clearances(body[:, :3], shape))
            for body, shape in zip(dense, shapes, strict=True)
        ]
    )
    return {
        "pair_clearance": pairs,
        "pair_sat_gap": [
            np.min(exact_sat_gap(dense[i, :, :3], dense[j, :, :3], shapes[i], shapes[j]))
            for i, j in PAIRS
        ],
        "wall_clearance": walls,
        "pair_clearance_lower_bound": pairs - [remainders[i] + remainders[j] for i, j in PAIRS],
        "wall_clearance_lower_bound": walls - remainders,
    }


def summarize(arrays, config, initial_admission, failure, runtime, initialization):
    a, common, scene = arrays, config["common"], config["experiment"]
    n = len(a["times"]) - 1
    nominal = NominalParameters(**common["nominal"])
    reached = [
        bool(goal_satisfied(State(*s), g, nominal))
        for s, g in zip(a["states"][-1], scene["goals"], strict=True)
    ]
    pair_bound = float(np.min(a["pair_clearance_lower_bound"])) if n else None
    wall_bound = float(np.min(a["wall_clearance_lower_bound"])) if n else None
    geometric = bool(
        n
        and pair_bound >= common["geometry"]["pair_clearance"]
        and wall_bound >= common["geometry"]["wall_clearance"]
    )
    success = geometric and all(reached) and failure is None
    start = int(np.searchsorted(a["times"], max(0, a["times"][-1] - scene["stagnation_window_s"])))
    span = float(np.max(np.linalg.norm(np.ptp(a["states"][start:, :, :2], axis=0), axis=-1)))
    progress = float(np.sum(a["goal_remaining_m"][start] - a["goal_remaining_m"][-1]))
    stagnant = bool(
        not all(reached)
        and failure is None
        and a["times"][-1] >= scene["max_time"]
        and a["times"][-1] >= scene["stagnation_window_s"]
        and span <= scene["stagnation_position_span_m"]
        and abs(progress) <= scene["stagnation_goal_progress_m"]
    )
    termination = failure or (
        "goals_reached" if success else "stagnation" if stagnant else "time_limit"
    )
    result = {
        "schema_version": 2,
        "experiment": "exp2",
        "method": "full",
        "robot_count": 4,
        "pair_indices": [list(pair) for pair in PAIRS],
        "success": success,
        "failure": failure,
        "termination": termination,
        "goals_reached": reached,
        "final_states": a["states"][-1].tolist(),
        "final_goal_remaining_m": a["goal_remaining_m"][-1].tolist(),
        "simulated_time_s": float(a["times"][-1]),
        "control_steps": n,
        "horizon_s": scene["max_time"],
        "dt_s": common["stopping"]["dt"],
        "safety_check_interval_s": common["stopping"]["dt"] / common["safety_substeps"],
        "require_initial_backup": True,
        "initial_backup_admission": initial_admission,
        "initial_backup_seconds": initialization,
        "runtime_s": runtime,
        "tier2_solves": int(np.count_nonzero(a["tiers"] == 2)) if n else 0,
        "maximum_safety_slack": float(np.max(a["max_slack"])) if n else 0.0,
        "empty_responsibility_intervals": int(np.count_nonzero(~a["responsibility_feasible"]))
        if n
        else 0,
        "continuous_geometric_clearance_verified": geometric,
        "pair_clearance_lower_bound_m": pair_bound,
        "wall_clearance_lower_bound_m": wall_bound,
        "pair_clearance_lower_bounds_m": a["pair_clearance_lower_bound"].min(axis=0).tolist()
        if n
        else None,
        "minimum_pair_distance_m": float(np.min(a["pair_clearance"])) if n else None,
        "minimum_wall_distance_m": float(np.min(a["wall_clearance"])) if n else None,
        "minimum_applied_constraint_residual": float(np.min(a["constraint_residual"]))
        if n
        else None,
        "stagnation_observed": stagnant,
        "last_window_position_span_m": span,
        "last_window_goal_progress_m": progress,
        "claim_scope": "one deterministic four-robot task; exact synchronous compensated model, zero dispatch delay; not a proof of multi-robot liveness or noisy safety",
    }
    for key in ("qp_seconds", "controller_seconds", "step_seconds"):
        values = a[key][np.isfinite(a[key])] * 1000 if n else np.array([])
        result[key.replace("_seconds", "_ms")] = dict(
            zip(
                ("p50", "p95", "p99", "max"),
                np.percentile(values, [50, 95, 99, 100]).tolist() if values.size else [None] * 4,
                strict=True,
            )
        )
    result["controller_over_10ms"] = int(np.sum(a["controller_seconds"] > 0.01)) if n else 0
    return result


def run_intersection(configuration=None, *, progress=None):
    config, controller, nominal = setup(configuration)
    common, scene = config["common"], config["experiment"]
    states = [State(*row) for row in scene["initial_states"]]
    goals, stop = np.asarray(scene["goals"]), controller.stopping
    priorities = dict.fromkeys(PAIRS, scene["priority"])
    backup = BackupSupervisor(controller, substeps=common["safety_substeps"])
    history, records, rows, goal_events = [[s.as_array() for s in states]], [], {}, []
    failure, admission = None, None
    started = before_arm = time.perf_counter()
    try:
        admission = backup.arm(states, priorities=priorities)
    except GuardUnavailable as error:
        if error.reason != "initial_backup_rejected" or error.admission is None:
            raise
        failure, admission = "initial_inadmissible", error.admission
    initialization = time.perf_counter() - before_arm
    braking = [False] * 4
    for k in range(round(scene["max_time"] / stop.dt)) if failure is None else ():
        begin_step = time.perf_counter()
        if all(goal_satisfied(s, g, nominal) for s, g in zip(states, goals, strict=True)):
            break
        modes = []
        for i, state in enumerate(states):
            if not braking[i] and goal_brake_ready(state, goals[i], nominal, stop):
                braking[i] = True
                goal_events.append({"robot": i, "time_s": k * stop.dt})
            modes.append(
                MotionMode.YIELD_HOLD
                if braking[i] and goal_satisfied(state, goals[i], nominal)
                else MotionMode.YIELD_BRAKE
                if braking[i]
                else MotionMode.CRUISE
            )
        raw, references = fleet_nominal(
            controller, states, goals, modes, nominal, scene["cruise_speed"]
        )
        begin_controller = time.perf_counter()
        decision = fleet.filter_cycle(controller, states, modes, raw, references, priorities, k)
        controller_seconds = time.perf_counter() - begin_controller
        snapshot = decision.constraints
        controls = decision.controls
        steps = [
            drive.step(state, u, stop.dt, common["safety_substeps"])
            for drive, state, u in zip(controller.drives, states, controls, strict=True)
        ]
        physical = physical_interval(steps, controller.world, controller.shapes)
        record = {
            **snapshot_values(snapshot),
            **physical,
            "controls": controls,
            "net_accelerations": [s.net_acceleration for s in steps],
            "dense_actuator_inputs": [s.actuator_inputs for s in steps],
            "nominal_controls": raw,
            "references": references,
            "modes": [m.value for m in decision.modes],
            "control_source": decision.source,
            "tiers": [solution.tier for solution in snapshot.solutions],
            "max_slack": [solution.maximum_slack for solution in snapshot.solutions],
            "qp_seconds": snapshot.solve_seconds,
            "controller_seconds": controller_seconds,
        }
        record_rows(rows, k, snapshot, controls)
        states = [step.state for step in steps]
        history.append([s.as_array() for s in states])
        record["step_seconds"] = time.perf_counter() - begin_step
        records.append(record)
        if min(np.min(physical["pair_clearance"]), np.min(physical["wall_clearance"])) < 0:
            failure = "physical_collision"
            break
        if (
            min(
                np.min(physical["pair_clearance_lower_bound"]) - controller.geometry.pair_clearance,
                np.min(physical["wall_clearance_lower_bound"]) - controller.geometry.wall_clearance,
            )
            < -1e-12
        ):
            failure = "clearance_not_certified"
            break
        if progress is not None and k % 250 == 0:
            progress(k * stop.dt, states, decision.source)
    arrays = {key: np.asarray([r[key] for r in records]) for key in records[0]} if records else {}
    arrays.update({key: np.asarray(value) for key, value in rows.items()})
    arrays.update(
        states=np.asarray(history),
        times=np.arange(len(history)) * stop.dt,
        pair_indices=np.asarray(PAIRS),
    )
    arrays["goal_remaining_m"] = np.linalg.norm(
        arrays["states"][:, :, :2] - goals[None, :, :2], axis=-1
    )
    arrays.update({"initial_backup_" + key: value for key, value in admission.arrays.items()})
    summary = summarize(
        arrays,
        config,
        admission.summary(),
        failure,
        time.perf_counter() - started,
        initialization,
    )
    summary["goal_braking_events"] = goal_events
    return ExperimentResult(summary, arrays, config)


def run_benchmark(output, *, configuration=None, progress=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Exp 2 output must be new or empty; preserve every previous attempt")
    config, _, _ = setup(configuration)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "status": "running",
        "configuration": config,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "initial_backup_contract": {
            "fractions": [[1.0, 1.0], [0.0, 0.0]],
            "stopping_horizon_s": 10.0,
        },
    }
    write_json(output / "manifest.json", manifest)
    try:
        result = run_intersection(config, progress=progress)
        result.save(output / "full")
        manifest.update(
            status="complete",
            success=result.summary["success"],
        )
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    return result


def audit_benchmark(output):
    from ._exp2_audit import audit_trial

    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Cannot audit an incomplete Exp 2 run")
    result = ExperimentResult.load(output / "full")
    if manifest["configuration"] != result.configuration:
        raise ValueError("Saved trial differs from its frozen instance")
    audit_trial(result)
    print(
        f"PASS: four robots, six pairs, {result.summary['control_steps']} replayed intervals",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "exp2")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    def progress(t, states, source):
        print(
            f"t={t:.2f}s; source={source}; speed={[round(float(s.v), 3) for s in states]}",
            flush=True,
        )

    result = (
        audit_benchmark(args.output)
        if args.audit_only
        else run_benchmark(args.output, configuration=load_config(args.config), progress=progress)
    )
    print(
        json.dumps(
            {
                key: result.summary[key]
                for key in (
                    "success",
                    "termination",
                    "simulated_time_s",
                    "goals_reached",
                    "pair_clearance_lower_bound_m",
                    "wall_clearance_lower_bound_m",
                    "tier2_solves",
                    "maximum_safety_slack",
                )
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if args.plot:
        from .plot_exp2 import plot_experiment

        plot_experiment(args.output)
    return 0 if args.audit_only or result.summary["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
