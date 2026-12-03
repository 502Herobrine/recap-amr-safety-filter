"""Paired Exp 1 pilots: Full / Disk-HOCBF or Full / Ablation-1.

python -m python_sim.benchmarks.exp1_comparison --output results/exp1_baseline --plot
Both methods run the established stage-one loop and planner, with the same
initial joint stopping-backup admission requirement. Initial jitter is generated
once per seed, without rejecting/resampling difficult instances. Stagnation is
classified at the common horizon, never used as an early stopping shortcut.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim.baselines.disk_hocbf import DiskHOCBF, LinearHOCBFParameters
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.stats_and_plots import paired_pilot_summary
from python_sim.backup import GuardUnavailable

from ._comparison_audit import audit_trial
from .records import write_json
from .stage_one import ROOT, ExperimentResult, load_config, make_filter, run_experiment
from .world import CorridorWorld, rectangle_distance

METHODS = ("full", "disk_hocbf")
ABLATION_METHODS = ("full", "ablation1")
SUPPORTED_METHODS = ("full", "disk_hocbf", "ablation1")
DEFAULT_PROTOCOL = ROOT / "configs" / "exp1_comparison.json"
ABLATION_PROTOCOL = ROOT / "configs" / "exp1_ablation1.json"


def validate_protocol(protocol):
    for key in ("seed_count", "first_seed"):
        if type(protocol[key]) is not int or protocol[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    jitter = np.asarray(protocol["initial_jitter"], dtype=float)
    if jitter.shape != (5,) or not np.isfinite(jitter).all() or np.any(jitter < 0):
        raise ValueError("initial_jitter needs five finite nonnegative bounds")
    for key in ("stagnation_window_s", "stagnation_position_span_m", "stagnation_goal_progress_m"):
        if not math.isfinite(protocol[key]) or protocol[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if "linear_hocbf" in protocol:
        LinearHOCBFParameters(**protocol["linear_hocbf"])
    if not isinstance(protocol.get("parallel_diagnostics", False), bool):
        raise ValueError("parallel_diagnostics must be boolean")


def shared_instances(configuration, protocol):
    """Return the fixed case then independently seeded jitter; never filter on outcomes."""
    validate_protocol(protocol)
    cases = [("standard", None, deepcopy(configuration))]
    for seed in range(protocol["first_seed"], protocol["first_seed"] + protocol["seed_count"]):
        config = deepcopy(configuration)
        states = np.asarray(config["experiments"]["exp1"]["initial_states"], dtype=float)
        states += (
            np.random.default_rng(seed).uniform(-1, 1, states.shape) * protocol["initial_jitter"]
        )
        config["experiments"]["exp1"]["initial_states"] = states.tolist()
        cases.append((f"seed_{seed:04d}", seed, config))
    return cases


def method_filter(common, world, method, protocol):
    if method == "full":
        return make_filter(common, world)
    if method == "ablation1":
        return make_filter(common, world, enforce_parallel=False)
    if method == "disk_hocbf":
        return make_filter(
            common,
            world,
            filter_type=DiskHOCBF,
            linear=LinearHOCBFParameters(**protocol["linear_hocbf"]),
        )
    raise ValueError(f"Unknown comparison method: {method}")


def _initial_rejection(configuration, error):
    """Keep an inadmissible input as a failed observation, with the rejected backup trace."""
    scenario, common = configuration["experiments"]["exp1"], configuration["common"]
    states = np.asarray(scenario["initial_states"], dtype=float)
    world, shape = CorridorWorld(**scenario["world"]), Rectangle(**common["shape"])
    pair = float(rectangle_distance(states[0, :3], states[1, :3], shape, shape))
    wall = float(np.min(world.wall_clearances(states[:, :3], shape)))
    summary = {
        "experiment": "exp1",
        "success": False,
        "failure": error.reason,
        "termination": "initial_inadmissible",
        "simulated_time_s": 0.0,
        "control_steps": 0,
        "goals_reached": [False, False],
        "schema_version": 2,
        "require_initial_backup": True,
        "initial_backup_admission": error.admission.summary(),
        "backup_events": [],
        "backup_control_steps": 0,
        "tier2_solves": 0,
        "maximum_safety_slack": 0.0,
        "minimum_pair_distance_m": pair,
        "minimum_wall_distance_m": wall,
        "continuous_geometric_clearance_verified": False,
        "pair_clearance_lower_bound_m": None,
        "wall_clearance_lower_bound_m": None,
        "admission": error.admission.summary(),
    }
    arrays = {"states": states[None], "times": np.array([0.0])}
    arrays.update(
        {f"rejected_backup_{key}": value for key, value in error.admission.arrays.items()}
    )
    return ExperimentResult(summary, arrays, configuration)


def run_case(configuration, protocol, method, *, case_id="standard", seed=None, progress=None):
    validate_protocol(protocol)
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown comparison method: {method}")
    configuration = deepcopy(configuration)
    scenario = configuration["experiments"]["exp1"]
    scenario["require_initial_backup"] = True
    configuration["comparison_method"] = {
        "name": method,
        "linear_hocbf": protocol["linear_hocbf"] if method == "disk_hocbf" else None,
        "enforce_parallel": method == "full",
    }
    try:
        result = run_experiment(
            "exp1",
            configuration,
            require_initial_backup=True,
            progress=progress,
            filter_factory=lambda common, world: method_filter(common, world, method, protocol),
        )
    except GuardUnavailable as error:
        if error.reason != "initial_backup_rejected" or error.admission is None:
            raise  # Programming/execution faults must not become completed trial data.
        result = _initial_rejection(configuration, error)
    s, a = result.summary, result.arrays
    goals = np.asarray(scenario["goals"])
    a["goal_remaining_m"] = np.linalg.norm(a["states"][:, :, :2] - goals[None, :, :2], axis=-1)
    window_start = int(
        np.searchsorted(a["times"], max(0, a["times"][-1] - protocol["stagnation_window_s"]))
    )
    span = float(np.max(np.linalg.norm(np.ptp(a["states"][window_start:, :, :2], axis=0), axis=-1)))
    progress_m = float(np.sum(a["goal_remaining_m"][window_start] - a["goal_remaining_m"][-1]))
    stalled = bool(
        s["termination"] == "time_limit"
        and a["times"][-1] >= protocol["stagnation_window_s"]
        and span <= protocol["stagnation_position_span_m"]
        and abs(progress_m) <= protocol["stagnation_goal_progress_m"]
    )
    s.update(
        case_id=case_id,
        seed=seed,
        method=method,
        horizon_s=scenario["max_time"],
        termination="stagnation" if stalled else s["termination"],
        stagnation_observed=stalled,
        last_window_position_span_m=span,
        last_window_goal_progress_m=progress_m,
        final_goal_remaining_m=a["goal_remaining_m"][-1].tolist(),
        claim_scope="paired initial-condition pilot; exact model, nominal observations; not a liveness or noisy-safety proof",
    )
    if protocol.get("parallel_diagnostics", False):
        from ._parallel_diagnostics import attach_diagnostics

        if method not in ABLATION_METHODS:
            raise ValueError("Parallel ablation diagnostics require Full or Ablation-1")
        attach_diagnostics(result, result.arrays.get("qp_controls"))
    return result


def run_comparison(output, *, configuration=None, protocol=None, progress=None, methods=METHODS):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Comparison output must be new or empty; previous failures are retained")
    methods = tuple(methods)
    if methods not in (METHODS, ABLATION_METHODS):
        raise ValueError("Choose Full / Disk-HOCBF or Full / Ablation-1")
    configuration = load_config() if configuration is None else deepcopy(configuration)
    protocol = (
        json.loads(
            (ABLATION_PROTOCOL if methods == ABLATION_METHODS else DEFAULT_PROTOCOL).read_text(
                encoding="utf-8"
            )
        )
        if protocol is None
        else deepcopy(protocol)
    )
    cases = shared_instances(configuration, protocol)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 2,
        "status": "running",
        "methods": list(methods),
        "protocol": protocol,
        "configuration": configuration,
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
            "physical_substeps": configuration["common"]["safety_substeps"],
        },
        "cases": [
            {
                "case_id": name,
                "seed": seed,
                "configuration": c,
                "method_order": list(methods if i % 2 == 0 else methods[::-1]),
            }
            for i, (name, seed, c) in enumerate(cases)
        ],
    }
    write_json(output / "manifest.json", manifest)
    records = []
    for case in manifest["cases"]:
        for method in case["method_order"]:
            result = run_case(
                case["configuration"],
                protocol,
                method,
                case_id=case["case_id"],
                seed=case["seed"],
                progress=progress,
            )
            result.save(output / case["case_id"] / method)
            records.append(result.summary)
            print(
                f"{case['case_id']}/{method}: {result.summary['termination']}, "
                f"success={result.summary['success']}, t={result.summary['simulated_time_s']:.2f}s",
                flush=True,
            )
            write_json(output / "records.json", records)
    summary = {
        "standard": {r["method"]: r for r in records if r["seed"] is None},
        "pilot": paired_pilot_summary(records, methods),
    }
    write_json(output / "summary.json", summary)
    manifest.update(status="complete")
    write_json(output / "manifest.json", manifest)
    return summary


def audit_comparison(output):
    """Check paired inputs, raw traces and recomputed summaries on request."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Comparison has incomplete trials")
    methods = tuple(manifest.get("methods", METHODS))
    if methods not in (METHODS, ABLATION_METHODS):
        raise ValueError("Unknown paired methods")
    regenerated = shared_instances(manifest["configuration"], manifest["protocol"])
    if len(regenerated) != len(manifest["cases"]):
        raise ValueError("A planned shared instance is missing")

    def check_subset(expected, actual):
        for key, value in expected.items():
            if isinstance(value, dict):
                check_subset(value, actual[key])
            elif value != actual[key]:
                raise ValueError(f"Shared experiment parameter changed: {key}")

    records = []
    for index, (case, (case_id, seed, configuration)) in enumerate(
        zip(manifest["cases"], regenerated, strict=True)
    ):
        order = list(methods if index % 2 == 0 else methods[::-1])
        if (case["case_id"], case["seed"], case["configuration"], case["method_order"]) != (
            case_id,
            seed,
            configuration,
            order,
        ):
            raise ValueError("Planned seed, instance or method order changed")
        for method in case["method_order"]:
            result = ExperimentResult.load(output / case["case_id"] / method)
            s, a = result.summary, result.arrays
            if (s.get("case_id"), s.get("seed"), s.get("method")) != (case_id, seed, method):
                raise ValueError("Method result does not match its shared instance")
            expected_config = deepcopy(configuration)
            expected_config["experiments"]["exp1"]["require_initial_backup"] = True
            check_subset(expected_config, result.configuration)
            expected_linear = (
                manifest["protocol"]["linear_hocbf"] if method == "disk_hocbf" else None
            )
            if result.configuration["comparison_method"]["linear_hocbf"] != expected_linear:
                raise ValueError("Baseline HOCBF gains changed")
            options = result.configuration["comparison_method"]
            if options.get("enforce_parallel", method == "full") != (method == "full"):
                raise ValueError("Parallel constraint switch differs from the named method")
            np.testing.assert_array_equal(
                a["states"][0], case["configuration"]["experiments"]["exp1"]["initial_states"]
            )
            if not s["require_initial_backup"] or len(a["states"]) != s["control_steps"] + 1:
                raise ValueError("Initial-admission/trace contract mismatch")
            if s["control_steps"] and not np.all(a["states"][-1, :, 3:] == 0) and s["success"]:
                raise ValueError("A moving endpoint cannot count as success")
            audit_trial(result)
            if manifest["protocol"].get("parallel_diagnostics", False):
                from ._parallel_diagnostics import audit_diagnostics

                audit_diagnostics(result, result.arrays.get("qp_controls"))
            records.append(s)
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if records != json.loads((output / "records.json").read_text(encoding="utf-8")):
        raise ValueError("Run records differ from saved trial summaries")
    expected = {
        "standard": {r["method"]: r for r in records if r["seed"] is None},
        "pilot": paired_pilot_summary(records, methods),
    }
    if saved != expected:
        raise ValueError("Saved paired summary differs from individual trial records")
    print(
        f"PASS: {len(records)} method runs, {saved['pilot']['sample_size']} seed pairs; {output}",
        flush=True,
    )
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "exp1_baseline")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--comparison", choices=("disk", "ablation1"), default="disk")
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        audit_comparison(args.output)
    else:
        methods = ABLATION_METHODS if args.comparison == "ablation1" else METHODS
        protocol_path = args.protocol or (
            ABLATION_PROTOCOL if methods == ABLATION_METHODS else DEFAULT_PROTOCOL
        )
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        for key in ("seed_count", "first_seed"):
            if getattr(args, key) is not None:
                protocol[key] = getattr(args, key)
        run_comparison(
            args.output,
            configuration=load_config(args.config) if args.config else None,
            protocol=protocol,
            methods=methods,
        )
    if args.plot:
        if args.comparison == "ablation1":
            from .plot_ablation1 import plot_comparison
        else:
            from .plot_exp1_comparison import plot_comparison

        plot_comparison(args.output)
    return 0  # A baseline failure is data; incomplete/invalid execution is an error.


if __name__ == "__main__":
    raise SystemExit(main())
