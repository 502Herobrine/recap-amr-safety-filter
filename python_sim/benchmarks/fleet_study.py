"""Paired fleet studies: shared seeded instances x methods, parallel runs and statistics. Optional checks are explicit.

python -m python_sim.benchmarks.fleet_study --protocol configs/<study>.json --output results/<new>
python -m python_sim.benchmarks.fleet_study --output results/<study> --audit-only

Every instance is generated once from its seed, before any method runs, and is
never filtered on outcomes. Each (instance, method) trial is deterministic, so
worker scheduling cannot change results; timing samples under parallel load
are retained but not used as real-time evidence. Formal inference uses only the
seeded instances; the unperturbed standard instance is reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim import acceleration
from python_sim.stats_and_plots import paired_inference

from . import fleet, pocket
from .execution import (
    DEFAULT_MAX_ROBOTS,
    DEFAULT_WALL_SECONDS,
    DEFAULT_WORKERS,
    WallBudget,
    completed,
    runtime_evidence,
    study_pool,
    validate_scope,
    worker_count,
)
from .fleet import TIMING_FIELDS, pair_indices, physical_interval, step_minima
from .methods import declared_methods
from .records import write_json
from .stage_one import ROOT, ExperimentResult, _json_default

RUNNERS = {"fleet": fleet, "pocket": pocket}


def runner(configuration):
    """Runner module of one case or trial configuration (fleet unless declared)."""
    name = configuration["scenario"].get("runner", "fleet")
    if name not in RUNNERS:
        raise ValueError(f"Unknown runner: {name}")
    return RUNNERS[name]


STUDY_SCHEMA = 1
MECHANISM_FIELDS = (
    "candidate_tier2_solves",
    "candidate_empty_responsibility_intervals",
    "candidate_priority_outside_interval",
    "candidate_projection_changed_weight",
)


def validate_protocol(protocol):
    for key in ("seed_count", "first_seed"):
        if type(protocol[key]) is not int or protocol[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    low = np.asarray(protocol["initial_offset_low"], dtype=float)
    high = np.asarray(protocol["initial_offset_high"], dtype=float)
    if low.shape != (5,) or high.shape != (5,) or not np.all(low <= high):
        raise ValueError("Initial offsets need five ordered [x,y,theta,v,omega] bounds")
    if protocol.get("offset_frame", "world") not in ("world", "body"):
        raise ValueError("offset_frame must be 'world' or 'body'")
    methods = protocol["methods"]
    known = declared_methods(protocol, default=runner(protocol["base"]).METHODS)
    # One method is allowed for a group whose pairs live in sibling studies (Exp 4).
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(known):
        raise ValueError("A study needs distinct known methods")
    if protocol["reference"] not in methods:
        raise ValueError("The reference method must be one of the study methods")
    if type(protocol.get("include_standard", True)) is not bool:
        raise ValueError("include_standard must be boolean")
    fixed = protocol.get("unperturbed_robots", [])
    count = len(protocol["base"]["scenario"]["initial_states"])
    if (
        not isinstance(fixed, list)
        or any(type(i) is not int or not 0 <= i < count for i in fixed)
        or len(set(fixed)) != len(fixed)
    ):
        raise ValueError("unperturbed_robots must list distinct robot indices")


# Exact quarter-turn rotations keep the four-arm layout bitwise identical to Exp 2.
_QUARTER_TURNS = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, math.pi / 2),
    (-1.0, 0.0, math.pi),
    (0.0, -1.0, -math.pi / 2),
)


def intersection_lanes(start, goal, lanes):
    """West, south, east, north arms; each lane offset drives straight across."""
    states, goals = [], []
    for c, s, heading in _QUARTER_TURNS:
        for lane in lanes:
            for x, y, target in ((-start, lane, states), (goal, lane, goals)):
                position = [c * x - s * y + 0.0, s * x + c * y + 0.0]
                target.append([*position, heading] + ([0.0, 0.0] if target is states else []))
    return states, goals


def expand_protocol(compact):
    """Resolve a versioned compact study file into a fully explicit protocol."""
    if "base" in compact:
        protocol = deepcopy(compact)
        if "method_record" in protocol:
            protocol["method_declarations"] = declared_methods(protocol)
        return protocol
    protocol = deepcopy(compact)
    if "method_record" in protocol:
        protocol["method_declarations"] = declared_methods(protocol)
    common = json.loads((ROOT / protocol.pop("common_from")).read_text(encoding="utf-8"))["common"]
    scenario = protocol.pop("scenario")
    layout = scenario.pop("layout")
    if layout["type"] == "explicit":
        states, goals = deepcopy(layout["initial_states"]), deepcopy(layout["goals"])
    elif layout["type"] == "intersection_lanes":
        states, goals = intersection_lanes(layout["start"], layout["goal"], layout["lanes"])
    elif layout["type"] == "warehouse_tasks":
        from .warehouse import task_instance

        sampler = {k: deepcopy(layout[k]) for k in ("family", "count", "length_band")}
        states, goals, routes, classes = task_instance(
            scenario["world"], sampler, layout["standard_seed"]
        )
        scenario.update(task_sampler=sampler, routes=routes, route_classes=classes)
    else:
        raise ValueError(f"Unknown layout: {layout['type']}")
    for pose in layout.get("parked", ()):  # stationary peers holding their own goal pose
        states.append([*pose, 0.0, 0.0])
        goals.append(list(pose))
    scenario.update(initial_states=states, goals=goals)
    protocol["base"] = {"common": common, "scenario": scenario}
    protocol["compact"] = deepcopy(compact)
    return protocol


def shared_instances(protocol):
    """Standard instance plus independently seeded initial offsets, never resampled."""
    validate_protocol(protocol)
    base = protocol["base"]
    cases = []
    if protocol.get("include_standard", True):
        cases.append(("standard", None, deepcopy(base)))
    low, high = protocol["initial_offset_low"], protocol["initial_offset_high"]
    body = protocol.get("offset_frame", "world") == "body"
    for seed in range(protocol["first_seed"], protocol["first_seed"] + protocol["seed_count"]):
        config = deepcopy(base)
        sampler = config["scenario"].get("task_sampler")
        if sampler is not None:  # Exp 4: the seed draws the task set itself
            from .warehouse import task_instance

            initial, goals, routes, classes = task_instance(
                config["scenario"]["world"], sampler, seed
            )
            config["scenario"].update(
                initial_states=initial, goals=goals, routes=routes, route_classes=classes
            )
        states = np.asarray(config["scenario"]["initial_states"], dtype=float)
        offsets = np.random.default_rng(seed).uniform(low, high, states.shape)
        # Declared static peers (e.g. a parked robot) keep their exact pose and rest;
        # the draws of every other robot are unchanged.
        offsets[protocol.get("unperturbed_robots", [])] = 0.0
        if body:  # longitudinal/lateral offsets in each robot's nominal heading frame
            c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
            offsets[:, :2] = np.column_stack(
                (c * offsets[:, 0] - s * offsets[:, 1], s * offsets[:, 0] + c * offsets[:, 1])
            )
        states += offsets
        config["scenario"]["initial_states"] = states.tolist()
        cases.append((f"seed_{seed:04d}", seed, config))
    return cases


def trial_configuration(case_config, method, method_declarations=None):
    config = deepcopy(case_config)
    declarations = (
        runner(case_config).METHODS if method_declarations is None else method_declarations
    )
    config["method"] = {"name": method, **deepcopy(declarations[method])}
    return config

def _run_task(output, case_id, seed, config):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    result = runner(config).run_trial(config)
    result.summary.update(case_id=case_id, seed=seed)
    result.save(Path(output) / case_id / config["method"]["name"])
    return result.summary


def mechanism_summary(records, methods):
    result = {}
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        result[method] = {
            "trials": len(rows),
            **{field: int(sum(r[field] for r in rows)) for field in MECHANISM_FIELDS},
            "trials_with_priority_outside_interval": int(
                sum(r["candidate_priority_outside_interval"] > 0 for r in rows)
            ),
            "trials_with_tier2": int(sum(r["candidate_tier2_solves"] > 0 for r in rows)),
            "minimum_pair_clearance_lower_bound_m": min(
                (r["pair_clearance_lower_bound_m"] for r in rows if r["control_steps"]),
                default=None,
            ),
            "minimum_wall_clearance_lower_bound_m": min(
                (r["wall_clearance_lower_bound_m"] for r in rows if r["control_steps"]),
                default=None,
            ),
            "physical_collisions": int(sum(r["failure"] == "physical_collision" for r in rows)),
            "uncertified_clearance": int(
                sum(r["failure"] == "clearance_not_certified" for r in rows)
            ),
            "initial_rejections": int(sum(r["failure"] == "initial_inadmissible" for r in rows)),
            "terminations": {
                t: int(sum(r["termination"] == t for r in rows))
                for t in sorted({r["termination"] for r in rows})
            },
        }
    return result


def study_summary(records, protocol):
    methods = tuple(protocol["methods"])
    seeded = [r for r in records if r["seed"] is not None]
    module = runner(protocol["base"])
    extra = {}
    if hasattr(module, "study_metrics"):  # runner-specific mechanism aggregates
        extra = {
            "runner_metrics": module.study_metrics(records, methods),
            "seeded_runner_metrics": module.study_metrics(seeded, methods),
        }
    return {
        "standard": {r["method"]: r for r in records if r["seed"] is None},
        "inference": paired_inference(
            seeded,
            methods,
            reference=protocol["reference"],
            bootstrap_samples=protocol.get("bootstrap_samples", 20000),
            seed=protocol.get("bootstrap_seed", 20261109),
        )
        if seeded and len(methods) > 1
        else None,
        "mechanism": mechanism_summary(records, methods),
        "seeded_mechanism": mechanism_summary(seeded, methods),
        **extra,
    }


def _ordered(records, cases, methods):
    keys = [(case[0], method) for case in cases for method in methods]
    order = {key: index for index, key in enumerate(keys)}
    return sorted(records, key=lambda r: order[r["case_id"], r["method"]])


def run_study(
    output, protocol, *, workers=None, progress=print, budget=None, max_robots=DEFAULT_MAX_ROBOTS
):
    budget = WallBudget() if budget is None else budget
    validate_scope(max_robots)
    workers = worker_count(workers)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Study output must be new or empty; previous attempts are retained")
    protocol = expand_protocol(protocol)
    if len(protocol["base"]["scenario"]["initial_states"]) > max_robots:
        raise ValueError(f"Current experimental scope is N <= {max_robots}")
    cases = shared_instances(protocol)
    methods = tuple(protocol["methods"])
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": STUDY_SCHEMA,
        "status": "running",
        "protocol": protocol,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        ),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "workers": workers,
            "native_threads_per_worker": 1,
            "acceleration": acceleration.environment(),
        },
        "cases": [
            {"case_id": case_id, "seed": seed}
            for case_id, seed, config in cases
        ],
        "wall_budget_seconds": budget.seconds,
    }
    write_json(output / "manifest.json", manifest)
    records = []
    try:
        with study_pool(workers) as pool:
            futures = {
                pool.submit(
                    _run_task,
                    str(output),
                    case_id,
                    seed,
                    trial_configuration(config, method, protocol.get("method_declarations")),
                ): (case_id, method)
                for case_id, seed, config in cases
                for method in methods
            }
            for future in completed(futures, budget, progress):
                summary = future.result()
                records.append(summary)
                if progress is not None:
                    progress(
                        f"[{len(records)}/{len(futures)}] {summary['case_id']}/{summary['method']}:"
                        f" {summary['termination']}, reached {summary['robots_reached']}/"
                        f"{summary['robot_count']}, t={summary['simulated_time_s']:.2f}s,"
                    )
        records = _ordered(records, cases, methods)
        write_json(output / "records.json", records)
        write_json(output / "summary.json", study_summary(records, protocol))
        budget.remaining()
        manifest["status"] = "complete"
    except BaseException as error:
        write_json(output / "partial_records.json", _ordered(records, cases, methods))
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["run_wall_seconds"] = budget.elapsed
        write_json(output / "manifest.json", manifest)
    return records


def check_physical(result):
    """Plant replay from saved controls plus an explicit-vertex oracle recomputation."""
    config, controller, _, _ = runner(result.configuration).setup(result.configuration)
    a, stop = result.arrays, controller.stopping
    n = result.summary["control_steps"]
    count = len(config["scenario"]["initial_states"])
    pairs = pair_indices(count)
    compact = config["scenario"].get("trace", "full") == "compact"
    if acceleration.ENABLED and n:
        from python_sim._compiled_constraints import supported

        from .world import packed_clearance_map

        if supported(controller) and packed_clearance_map(controller.world) is not None:
            return _check_physical_compiled(result, controller, pairs, compact)
    from python_sim.dynamics.diff_drive_2nd_order import State

    states = [State(*row) for row in a["states"][0]]
    for k in range(n):
        steps = [
            drive.step(state, u, stop.dt, config["common"]["safety_substeps"])
            for drive, state, u in zip(controller.drives, states, a["controls"][k], strict=True)
        ]
        states = [step.state for step in steps]
        if not np.array_equal([s.as_array() for s in states], a["states"][k + 1]):
            raise ValueError(f"Plant replay differs at step {k}")
        for drive, step in zip(controller.drives, steps, strict=True):
            box = drive.parameters.actuator_box
            if np.any(step.actuator_inputs < box.lower - 1e-10) or np.any(
                step.actuator_inputs > box.upper + 1e-10
            ):
                raise ValueError(f"Actuator input outside the physical box at step {k}")
        physical = physical_interval(steps, controller.world, controller.shapes, pairs)
        if compact:  # the compact trace keeps the per-step minima of these rows
            physical = step_minima(physical)
        for key, value in physical.items():
            if not np.array_equal(value, a[key][k]):
                raise ValueError(f"Oracle recomputation differs in {key} at step {k}")
    return n


def _check_physical_compiled(result, controller, pairs, compact):
    from python_sim.dynamics.diff_drive_2nd_order import _GAUSS_NODES, _GAUSS_WEIGHTS

    from ._jit_physical import replay_physical
    from .world import packed_clearance_map, packed_shapes

    a, n, count = result.arrays, result.summary["control_steps"], len(controller.drives)
    states, controls = a["states"], a["controls"]
    if states.shape != (n + 1, count, 5) or controls.shape != (n, count, 2):
        raise ValueError("Plant replay needs complete state and control arrays")
    if not np.isfinite(states[0]).all() or not np.isfinite(controls).all():
        raise ValueError("Plant replay needs finite initial states and controls")
    parameters = [drive.parameters for drive in controller.drives]
    times = np.linspace(
        0, controller.stopping.dt, result.configuration["common"]["safety_substeps"] + 1
    )
    halves, radii = packed_shapes(tuple(controller.shapes))
    pair, wall, remainders = replay_physical(
        states,
        controls,
        times,
        _GAUSS_NODES,
        _GAUSS_WEIGHTS,
        *(
            np.array([getattr(p, field) for p in parameters])
            for field in ("gains", "damping_bounds", "damping_slopes", "net_limits")
        ),
        np.array([p.actuator_box.lower for p in parameters]),
        np.array([p.actuator_box.upper for p in parameters]),
        halves,
        radii,
        packed_clearance_map(controller.world),
    )
    pair = pair.T
    first, second = np.asarray(pairs).T
    physical = {
        "pair_clearance": pair,
        "wall_clearance": wall,
        "pair_clearance_lower_bound": pair - (remainders[:, first] + remainders[:, second]),
        "wall_clearance_lower_bound": wall - remainders,
    }
    for key, value in physical.items():
        if compact:
            value = np.min(value, axis=1, keepdims=True)
        if not np.array_equal(value, a[key]):
            raise ValueError(f"Oracle recomputation differs in {key}")
    return n


def _audit_task(directory, replay):
    result = ExperimentResult.load(directory)
    saved = result.summary
    steps = check_physical(result)
    module = runner(result.configuration)
    fresh = module.summarize(
        result.arrays,
        result.configuration,
        saved["initial_backup_admission"],
        saved["failure"],
        saved["runtime_s"],
        saved["initial_backup_seconds"],
    )
    for key in getattr(module, "PASSTHROUGH", ("goal_braking_events",)):
        fresh[key] = saved[key]  # loop events; verified by the full replay
    for key, value in fresh.items():
        if key in TIMING_FIELDS:
            continue
        if json.loads(json.dumps(value, default=_json_default)) != saved[key]:
            raise ValueError(f"{directory}: summary differs from its trace in {key}")
    if replay:
        module.replay_trial(result)
    return str(directory), steps, replay


def audit_study(output, *, replay="none", workers=None, progress=print, budget=None):
    budget = WallBudget() if budget is None else budget
    workers = worker_count(workers)
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Cannot audit an incomplete study")
    recorded_backend = manifest["environment"].get("acceleration", {"backend": "python"})["backend"]
    if recorded_backend != acceleration.environment()["backend"]:
        raise ValueError(
            f"Replay requires the recorded {recorded_backend} backend; select AMR_NUMBA=0 or 1 accordingly"
        )
    protocol = manifest["protocol"]
    cases = shared_instances(protocol)
    methods = tuple(protocol["methods"])
    planned = [
        {"case_id": case_id, "seed": seed}
        for case_id, seed, config in cases
    ]
    if planned != manifest["cases"]:
        raise ValueError("Planned shared instances changed")
    records = json.loads((output / "records.json").read_text(encoding="utf-8"))
    if len(records) != len(cases) * len(methods):
        raise ValueError("A planned trial is missing")
    tasks = []
    for index, (case_id, seed, config) in enumerate(cases):
        budget.remaining()
        for method in methods:
            directory = output / case_id / method
            result = ExperimentResult.load(directory)
            planned = trial_configuration(config, method, protocol.get("method_declarations"))
            expected = json.loads(
                json.dumps(runner(config).setup(planned)[0], default=_json_default)
            )
            if result.configuration != expected:
                raise ValueError(f"{case_id}/{method}: configuration differs from the plan")
            s = result.summary
            if (s["case_id"], s["seed"], s["method"]) != (
                case_id,
                seed,
                method,
            ):
                raise ValueError(f"{case_id}/{method}: identity mismatch")
            if s not in records:
                raise ValueError(f"{case_id}/{method}: summary missing from records")
            do_replay = replay == "all" or (isinstance(replay, int) and index < replay)
            tasks.append((str(directory), do_replay))
    with study_pool(workers) as pool:
        futures = [pool.submit(_audit_task, directory, flag) for directory, flag in tasks]
        for count, future in enumerate(completed(futures, budget, progress), start=1):
            directory, steps, replayed = future.result()
            if progress is not None:
                progress(
                    f"[audit {count}/{len(tasks)}] {directory}: {steps} steps, replay={replayed}"
                )
    expected = study_summary(_ordered(records, cases, methods), protocol)
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if saved != json.loads(json.dumps(expected, default=_json_default)):
        raise ValueError("Saved study summary differs from the trial records")
    budget.remaining()
    report = {
        "status": "pass",
        "trials": len(tasks),
        "replayed": sum(flag for _, flag in tasks),
        "plant_and_oracle_rechecked": len(tasks),
    }
    (output / "audit").mkdir(exist_ok=True)
    write_json(output / "audit" / "audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--wall-minutes", type=float, default=DEFAULT_WALL_SECONDS / 60)
    parser.add_argument("--max-robots", type=int, default=DEFAULT_MAX_ROBOTS)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--replay", default="none", help="With --audit-only: 'all', 'none' or a case count")
    args = parser.parse_args()
    if not args.audit_only and args.replay != "none":
        parser.error("--replay requires --audit-only")
    budget = WallBudget(args.wall_minutes * 60)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    replay = args.replay
    if replay not in ("all", "none"):
        try:
            replay = int(replay)
        except ValueError:
            parser.error("--replay must be all, none or a nonnegative case count")
        if replay < 0:
            parser.error("--replay case count must be nonnegative")
    with runtime_evidence(args.output, budget, audit_only=args.audit_only):
        if args.audit_only:
            report = audit_study(args.output, replay=replay, workers=args.workers, budget=budget)
            print(json.dumps(report, indent=2), flush=True)
        else:
            if args.protocol is None:
                parser.error("--protocol is required for a new study")
            protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
            run_study(
                args.output, protocol, workers=args.workers, budget=budget,
                max_robots=args.max_robots,
            )
    summary = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
    inference = summary["inference"]
    if inference:
        for method, values in inference["methods"].items():
            print(
                f"{method}: {values['successes']}/{values['trials']} "
                f"CP95={np.round(values['clopper_pearson'], 3).tolist()}",
                flush=True,
            )
        for method, values in inference["comparisons"].items():
            print(
                f"{inference['reference']} vs {method}: table={values['table']}, "
                f"McNemar p={values['mcnemar']['p_value']:.4g}, "
                f"Newcombe=[{values['newcombe']['lower']:.3f}, {values['newcombe']['upper']:.3f}]",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
