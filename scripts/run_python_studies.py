#!/usr/bin/env python3
"""Run the Python numerical studies (Studies A–E) from the RECAP manuscript.

Supports:
  --quick     Fast smoke run (standard instances + 2 seeds for Study A/B + Study E equivariance)
  --study     Run one or more specific studies: A, B, C, D, E, or all (default: all)
  --seeds     Number of perturbation seeds per cell (default: 25, matching the manuscript)
  --workers   Worker process count (default: 4)
  --output    Output directory (default: results/python_studies)
"""
from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

from python_sim import acceleration
from python_sim.benchmarks.execution import study_pool
from python_sim.benchmarks.fleet import comparable_summary, run_trial
from python_sim.benchmarks.fleet_study import (
    check_physical, expand_protocol, shared_instances, trial_configuration,
)
from python_sim.benchmarks.mainline_recovery import common_config, scenario
from python_sim.benchmarks.methods import declared_methods
from python_sim.benchmarks.paper_a import hard_completion, summarize_width
from python_sim.benchmarks.records import write_json
from python_sim.benchmarks.rigid_world import transform_configuration
from python_sim.benchmarks.stage_one import ROOT, ExperimentResult, load_config
from python_sim.stats_and_plots import holm_adjust

REFERENCE = "full_local_static_core"
ABLATIONS = (
    "local_static_without_nonrotating_core",
    "local_static_without_four_vertex_core",
    "local_static_without_static_support_core",
    "local_static_without_projection_core",
)
METHODS = (
    REFERENCE, *ABLATIONS,
    "poly_cbf", "poly_cbf_shared_reference_stop_terminal",
    "dmpc_core", "disk_hocbf", "disk_hocbf_shared_reference_stop_terminal", "nh_orca",
)
WIDTH_METHODS = tuple(m for m in METHODS if m != "disk_hocbf_shared_reference_stop_terminal")
WIDTHS = (1.30, 1.38, 1.48, 1.60, 1.80, 2.00, 2.40)


def make_protocol(base, methods, low, high, seed_count: int):
    result = {
        "base": base,
        "methods": list(methods),
        "reference": REFERENCE,
        "first_seed": 2001,
        "seed_count": seed_count,
        "include_standard": True,
        "initial_offset_low": low,
        "initial_offset_high": high,
        "offset_frame": "body",
        "bootstrap_samples": 20000,
        "bootstrap_seed": 20261126,
    }
    result["method_declarations"] = declared_methods(result)
    return result


def corridor_protocol(width: float, heading: float = 12.0, priority: float = 0.5,
                      speed: float = 0.35, methods=METHODS, seed_count: int = 25):
    base = load_config(ROOT / "configs/mainline_recovery_v3_section8.json")
    scene = scenario(base, width, heading)
    scene.update(name=f"width_{width:.2f}_h{heading:g}_p{priority:g}", trace="compact")
    scene.pop("profile_control_chain", None)
    scene["initial_states"][0][3] = speed
    scene["priorities"]["value"] = priority
    return make_protocol(
        {"common": common_config(base), "scenario": scene},
        methods,
        [-0.04, -0.015, -math.radians(2), -0.01, -0.02],
        [0.04, 0.015, math.radians(2), 0.01, 0.02],
        seed_count,
    )


def intersection_protocol(methods=None, seed_count: int = 25):
    compact = load_config(ROOT / "configs/exp2_fleet_4car.json")
    compact.pop("method_record", None)
    if methods is None:
        methods = (
            REFERENCE, "full_local_static_local", *ABLATIONS,
            "poly_cbf", "poly_cbf_shared_reference_stop_terminal",
            "dmpc_core", "disk_hocbf", "nh_orca",
        )
    compact["methods"] = list(methods)
    compact["reference"] = REFERENCE
    expanded = expand_protocol(compact)
    base = expanded["base"]
    base["common"]["required_clearance_m"] = 0.02
    base["common"]["geometry"].update(pair_clearance=0.0205, wall_clearance=0.0205)
    base["scenario"]["trace"] = "compact"
    return make_protocol(base, methods, compact["initial_offset_low"], compact["initial_offset_high"], seed_count)


def run_one(output: str, case_id: str, seed, cfg: dict) -> dict:
    directory = Path(output) / case_id / cfg["method"]["name"]
    if (directory / "trace.npz").exists():
        trial = ExperimentResult.load(directory)
    else:
        trial = run_trial(cfg)
        trial.summary = comparable_summary(trial.summary)
        trial.summary.update(case_id=case_id, seed=seed)
        trial.summary["hard_safety_certified_completion"] = hard_completion(trial.summary)
        trial.save(directory)
    trial.summary["audited_steps"] = check_physical(trial)
    write_json(directory / "summary.json", trial.summary)
    return trial.summary


def summarize(records: list[dict], plan: dict) -> dict:
    result = summarize_width(records, plan)
    result["protocol"] = plan
    result["seeded_metrics"] = {}
    for method in plan["methods"]:
        rows = [r for r in records if r["method"] == method and r["seed"] is not None]
        result["seeded_metrics"][method] = {
            "trials": len(rows),
            "task_successes": sum(r["success"] for r in rows),
            "hard_successes": sum(r["hard_safety_certified_completion"] for r in rows),
            "tier2_solves": sum(r["candidate_tier2_solves"] for r in rows),
            "maximum_safety_slack": max((r["candidate_maximum_safety_slack"] for r in rows), default=0.0),
            "priority_outside_interval": sum(r["candidate_priority_outside_interval"] for r in rows),
            "physical_collisions": sum(r["failure"] == "physical_collision" for r in rows),
            "pair_clearance_lower_bound_m": min((r["pair_clearance_lower_bound_m"] for r in rows if r["control_steps"]), default=None),
            "wall_clearance_lower_bound_m": min((r["wall_clearance_lower_bound_m"] for r in rows if r["control_steps"]), default=None),
        }
    return result


def evaluate(output: Path, plan: dict, workers: int, *, transformed: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", plan)
    cases = shared_instances(plan)
    records = []
    with study_pool(workers) as pool:
        for method in plan["methods"]:
            futures = []
            for case_id, seed, cfg in cases:
                directory = output / case_id / method
                if (directory / "summary.json").exists():
                    saved = load_config(directory / "summary.json")
                    if "audited_steps" in saved:
                        records.append(saved)
                        continue
                cfg = trial_configuration(cfg, method, plan["method_declarations"])
                if transformed:
                    cfg = transform_configuration(cfg, math.pi / 6, (1.7, -0.9))
                futures.append(pool.submit(run_one, str(output), case_id, seed, cfg))
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    record = future.result()
                    records.append(record)
                    print(
                        f"{output.name}/{record['case_id']}/{method}: {record['termination']}, "
                        f"t={record['simulated_time_s']:.2f}s, Tier-2={record['candidate_tier2_solves']}",
                        flush=True,
                    )
    result = summarize(records, plan) if len(plan["methods"]) > 1 else {"records": records}
    write_json(output / "summary.json", result)
    return result


def equivariance(original: list[dict], transformed: list[dict]) -> dict:
    orig_map = {r["case_id"]: r for r in original if r["method"] == REFERENCE}
    discrete = ("success", "hard_safety_certified_completion", "candidate_tier2_solves")
    continuous = ("simulated_time_s", "pair_clearance_lower_bound_m", "wall_clearance_lower_bound_m")
    diffs = []
    for row in transformed:
        base = orig_map[row["case_id"]]
        diffs.append({
            "case_id": row["case_id"],
            **{k: row[k] == base[k] for k in discrete},
            **{k: abs(row[k] - base[k]) for k in continuous},
        })
    maxima = {k: max(d[k] for d in diffs) for k in continuous}
    return {
        "cases": len(diffs),
        "angle_rad": math.pi / 6,
        "translation_m": [1.7, -0.9],
        "all_discrete_equal": all(d[k] for d in diffs for k in discrete),
        "maximum_absolute_differences": maxima,
        "pass": all(d[k] for d in diffs for k in discrete) and max(maxima.values()) <= 1e-9,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (RECAP + Poly-CBF, 2 seeds, Studies A & E)")
    parser.add_argument("--studies", nargs="+", default=["all"], choices=["all", "A", "B", "C", "D", "E"])
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/python_studies")
    args = parser.parse_args()

    selected = {"A", "B", "C", "D", "E"} if "all" in args.studies else set(args.studies)
    seed_count = 2 if args.quick else args.seeds
    methods = (REFERENCE, "local_static_without_nonrotating_core", "poly_cbf") if args.quick else METHODS
    if args.quick and args.studies == ["all"]:
        selected = {"A", "E"}

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    summary = {
        "environment": acceleration.environment(),
        "workers": args.workers,
        "seed_count": seed_count,
        "quick_mode": args.quick,
        "studies": {},
    }

    if "A" in selected or "E" in selected:
        plan_a = corridor_protocol(1.38, methods=methods, seed_count=seed_count)
        summary["studies"]["A"] = evaluate(args.output / "A", plan_a, args.workers)
    if "B" in selected:
        plan_b = corridor_protocol(1.48, heading=15.0, priority=0.0, speed=0.50, methods=methods, seed_count=seed_count)
        summary["studies"]["B"] = evaluate(args.output / "B", plan_b, args.workers)
    if "C" in selected:
        groups = {}
        w_methods = tuple(m for m in methods if m != "disk_hocbf_shared_reference_stop_terminal")
        for width in WIDTHS:
            plan_c = corridor_protocol(width, methods=w_methods, seed_count=seed_count)
            groups[f"width_{width:.2f}"] = evaluate(args.output / f"C_width_{width:.2f}", plan_c, args.workers)
        corrected = {}
        for endpoint in ("task", "hard"):
            tests = {
                f"{name}/{method}": comp["mcnemar"]["p_value"]
                for name, group in groups.items()
                for method, comp in group[endpoint]["comparisons"].items()
            }
            corrected[endpoint] = dict(zip(tests, holm_adjust(list(tests.values())), strict=True))
        summary["studies"]["C"] = {"groups": groups, "holm_across_widths_and_methods": corrected}
    if "D" in selected:
        summary["studies"]["D"] = evaluate(args.output / "D", intersection_protocol(seed_count=seed_count), args.workers)
    if "E" in selected:
        plan_e = corridor_protocol(1.38, methods=(REFERENCE,), seed_count=seed_count)
        transformed = evaluate(args.output / "E_transformed", plan_e, args.workers, transformed=True)
        summary["studies"]["E"] = equivariance(summary["studies"]["A"]["records"], transformed["records"])
        print("Study E SE(2) equivariance:", summary["studies"]["E"])

    summary["wall_time_s"] = round(time.monotonic() - started, 2)
    write_json(args.output / "summary.json", summary)
    print(f"Finished Python studies in {summary['wall_time_s']} s -> {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
