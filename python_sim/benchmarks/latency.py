"""Measure real wall-clock calls on saved inputs, retaining every deadline miss.

python -m python_sim.benchmarks.latency --samples 500 --output results/latency/optimized

Controller construction, disk I/O and optional profiling are outside timing.
Every admission/request recomputes the full prediction; no decision is reused.
GC, thread settings and process priority are left unchanged. These observations
are not a worst-case execution-time proof or an operating-system deadline.
"""

from __future__ import annotations

import argparse
import cProfile
import gc
import json
import os
import platform
import pstats
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from python_sim.backup import BackupAdmissionChecker, BackupSupervisor
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State

from .stage_one import ROOT, ExperimentResult, _json_default, make_filter
from .world import CorridorWorld

CASE_NAMES = (
    "exp1_initial",
    "exp1_closest_pair",
    "exp1_minimum_wall_clearance",
    "exp3_initial",
    "r6_parallel_conflict",
)


def statistics(samples, budget_ms):
    samples = np.asarray(samples, dtype=float).ravel()
    return {
        "samples": len(samples),
        **dict(
            zip(
                ("p50", "p95", "p99", "max"), np.percentile(samples, (50, 95, 99, 100)), strict=True
            )
        ),
        "over_budget": int(np.sum(samples > budget_ms)),
    }


def environment():
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return {
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "gc_enabled": gc.isenabled(),
        "git_head": git.stdout.strip() if git.returncode == 0 else None,
        "clock_resolution_s": time.get_clock_info("perf_counter").resolution,
        "process_priority_or_threads_changed": False,
    }


def load_case(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    controller = make_filter(
        config["common"], CorridorWorld(**config["world"]), len(config["initial_states"])
    )
    return (
        config,
        controller,
        [State(*row) for row in config["initial_states"]],
        [MotionMode(mode) for mode in config["modes"]],
        np.asarray(config["nominal_controls"]),
        config["references"],
        {(i, j): p for i, j, p in config["pair_priorities"]},
    )


def timed(call):
    start = time.perf_counter_ns()
    result = call()
    return (time.perf_counter_ns() - start) / 1e6, result


def request_backup(controller, states, modes, nominal, references, priorities, substeps):
    # A fresh supervisor makes repeated requests perform real admission.
    return BackupSupervisor(controller, substeps=substeps).step(
        states, modes, nominal, references, priorities, request_backup=True
    )


def compare_prediction(admission, directory):
    old = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["admission"]
    if admission.accepted != old["accepted"]:
        raise AssertionError(f"Changed admission decision: {directory.name}")
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        for key, value in admission.arrays.items():
            expected = trace[f"candidate_{key}"]
            if key in ("states", "controls", "modes"):
                np.testing.assert_array_equal(value, expected)
            else:
                np.testing.assert_allclose(value, expected, atol=3e-11, rtol=1e-11)
    return {
        "decision_matches": True,
        "states_controls_modes_bitwise_equal": True,
        "all_checks_match_atol": 3e-11,
        "prediction_steps_including_hold": len(admission.arrays["controls"]),
        "accepted": admission.accepted,
        "backend": admission.metrics.get("assessment_backend", "scalar"),
    }


def benchmark_cases(cases, samples, warmup, budget_ms, output, profile=False):
    arrays, records = {}, {}
    for name in CASE_NAMES:
        directory = cases / name
        config, controller, states, modes, nominal, references, priorities = load_case(directory)
        substeps = config["common"].get("safety_substeps", 10)
        checker = BackupAdmissionChecker(controller, substeps=substeps)

        operations = {
            "controller": partial(
                controller.filter, states, modes, nominal, references, priorities
            ),
            "admission": partial(checker.assess, states, priorities=priorities),
            "request": partial(
                request_backup, controller, states, modes, nominal, references, priorities, substeps
            ),
        }
        record = {"first_call_ms": {}, "warm": {}}
        for operation, call in operations.items():
            first, result = timed(call)
            record["first_call_ms"][operation] = first
            if operation == "admission":
                record["correctness"] = compare_prediction(result, directory)
            for _ in range(warmup):
                call()
            timings, qp_timings = np.empty(samples), []
            for index in range(samples):
                timings[index], result = timed(call)
                if operation == "controller":
                    qp_timings.extend(result.solve_seconds * 1000)
            arrays[f"{name}__{operation}"] = timings
            record["warm"][operation] = statistics(timings, budget_ms)
            if qp_timings:
                arrays[f"{name}__qp"] = np.asarray(qp_timings)
                record["warm"]["qp"] = statistics(qp_timings, budget_ms)
            print(
                f"{name} {operation}: p99={record['warm'][operation]['p99']:.3f} ms, max={timings.max():.3f} ms, misses={record['warm'][operation]['over_budget']}/{samples}",
                flush=True,
            )
        record["input_configuration"] = config
        if profile:
            profiler = cProfile.Profile()
            profiler.runcall(checker.assess, states, priorities=priorities)
            with (output / f"{name}_profile.txt").open("w", encoding="utf-8") as stream:
                pstats.Stats(profiler, stream=stream).sort_stats("cumtime").print_stats(35)
        records[name] = record
    return records, arrays


def replay_controllers(directory, budget_ms):
    """Vary every input using the complete nominal closed-loop logs."""
    records, arrays = {}, {}
    for name in ("exp1", "exp3"):
        log = ExperimentResult.load(directory / name)
        controller = make_filter(
            log.configuration["common"],
            CorridorWorld(**log.configuration["experiments"][name]["world"]),
        )
        times, qp_times, maximum_control_error = [], [], 0.0
        for k, nominal in enumerate(log.arrays["nominal_controls"]):
            states = [State(*row) for row in log.arrays["states"][k]]
            modes = [MotionMode(mode) for mode in log.arrays["modes"][k]]
            start = time.perf_counter_ns()
            result = controller.filter(
                states,
                modes,
                nominal,
                log.arrays["references"][k],
                {(0, 1): 0.75 if name == "exp3" else 0.5},
            )
            times.append((time.perf_counter_ns() - start) / 1e6)
            qp_times.extend(result.solve_seconds * 1000)
            difference = np.max(
                abs(np.array([s.control for s in result.solutions]) - log.arrays["controls"][k])
            )
            maximum_control_error = max(maximum_control_error, float(difference))
        arrays[f"replay_{name}__controller"] = np.array(times)
        arrays[f"replay_{name}__qp"] = np.array(qp_times)
        records[name] = {
            "controller": statistics(times, budget_ms),
            "qp": statistics(qp_times, budget_ms),
            "maximum_control_error_from_saved_log": maximum_control_error,
        }
        print(
            f"{name} replay: {len(times)} varying states, max={max(times):.3f} ms, control error={maximum_control_error:g}",
            flush=True,
        )
    return records, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("results/backup_admission"))
    parser.add_argument("--output", type=Path, default=Path("results/latency/optimized"))
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--budget-ms", type=float, default=10.0)
    parser.add_argument("--replay", type=Path, help="Also time every state in Exp1/Exp3 saved logs")
    parser.add_argument("--profile", action="store_true", help="Profile separately after timing")
    args = parser.parse_args()
    if (
        args.samples < 1
        or args.warmup < 0
        or not np.isfinite(args.budget_ms)
        or args.budget_ms <= 0
    ):
        parser.error("Require positive samples/budget and nonnegative warmup")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = environment()
    records, arrays = benchmark_cases(
        args.cases, args.samples, args.warmup, args.budget_ms, args.output, args.profile
    )
    replay = None
    if args.replay is not None:
        replay, replay_arrays = replay_controllers(args.replay, args.budget_ms)
        arrays.update(replay_arrays)
    evidence = {
        "schema_version": 1,
        "environment": metadata,
        "budget_ms": args.budget_ms,
        "warmup_calls_per_operation": args.warmup,
        "samples_per_case_operation": args.samples,
        "timing_scope": {
            "qp": "one robot QP, as timed inside controller.filter",
            "controller": "all robot constraints, responsibility allocation and all local QPs",
            "admission": "complete stopping prediction, every constraint and swept-body check, terminal hold, diagnostics",
            "request": "new BackupSupervisor plus admission and returned actual control (normal QP on rejection)",
            "excluded": "imports, controller construction, nominal planning, plant integration, disk I/O; no result caching or sample censoring",
        },
        "cases": records,
        "closed_loop_replay": replay,
    }
    np.savez_compressed(args.output / "samples.npz", **arrays)
    (args.output / "summary.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
