"""Exp 4 warehouse benchmark: paired fleet studies per task family, scale and method group.

python -m python_sim.benchmarks.exp4 run --group framework --output results/exp4
python -m python_sim.benchmarks.exp4 analyze --output results/exp4

One configuration (``configs/exp4.json``) declares the map, the task families
with their seed ranges, the fleet sizes and the method groups. Every (family,
size, group) is an ordinary fleet study in ``<output>/<family>_n<NN>_<group>``:
each seed draws its task set before any method runs, nothing is resampled or
filtered, and each study saves its configured trials and paired statistics. Full plant
checks and trial replay are separate fleet_study --audit-only operations. Groups run
as separate studies so that later baselines reuse the same instances; the
analysis pairs trials across groups by case, seed and instance hash.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from python_sim.stats_and_plots import clopper_pearson, paired_inference

from .execution import (
    DEFAULT_MAX_ROBOTS,
    DEFAULT_WALL_SECONDS,
    WallBudget,
    runtime_evidence,
    validate_scope,
)
from .fleet_study import mechanism_summary, run_study
from .methods import declared_methods
from .records import write_json
from .stage_one import ROOT

ANALYSIS_SCHEMA = 1
REFERENCES = ("full", "full_unguarded")


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    families, scales, groups = config["families"], config["scales"], config["groups"]
    if not families or set(families) - {"random", "adversarial"}:
        raise ValueError("Exp 4 families are 'random' and/or 'adversarial'")
    for seeds in families.values():
        if set(seeds) != {"first_seed", "seed_count"} or not all(
            type(seeds[k]) is int and seeds[k] >= 0 for k in seeds
        ):
            raise ValueError("Each family declares a nonnegative first_seed and seed_count")
    if not scales or any(type(n) is not int or n < 2 for n in scales):
        raise ValueError("Fleet sizes must be integers of at least two")
    if len(set(scales)) != len(scales):
        raise ValueError("Fleet sizes must be distinct")
    if not groups or any(not methods for methods in groups.values()):
        raise ValueError("Each method group lists at least one method")
    every = [m for methods in groups.values() for m in methods]
    if len(set(every)) != len(every):
        raise ValueError("A method belongs to exactly one group")
    return config


def study_name(family, scale, group):
    return f"{family}_n{scale:02d}_{group}"


def study_protocol(config, family, scale, group):
    """Compact fleet-study protocol of one cell; identical instances across groups."""
    seeds, methods = config["families"][family], config["groups"][group]
    scenario = deepcopy(config["scenario"])
    scenario["name"] = f"exp4_{family}_n{scale:02d}"
    scenario["layout"] = {
        "type": "warehouse_tasks",
        "family": family,
        "count": scale,
        "length_band": deepcopy(config["length_band"]),
        "standard_seed": seeds["first_seed"],
    }
    return {
        "description": f"Exp 4 {family} tasks, N={scale}, group {group}",
        "common_from": config["common_from"],
        "scenario": scenario,
        "seed_count": seeds["seed_count"],
        "first_seed": seeds["first_seed"],
        "initial_offset_low": [0.0] * 5,
        "initial_offset_high": [0.0] * 5,
        "methods": list(methods),
        "method_declarations": declared_methods(config, names=methods),
        "reference": methods[0],
        "include_standard": False,
        "bootstrap_samples": config["bootstrap_samples"],
        "bootstrap_seed": config["bootstrap_seed"],
    }


def cells(config, families=None, scales=None):
    """(family, size) pairs, smallest fleets first so results arrive in order."""
    families = list(config["families"]) if families is None else families
    scales = sorted(config["scales"]) if scales is None else scales
    unknown = (set(families) - set(config["families"])) | (set(scales) - set(config["scales"]))
    if unknown:
        raise ValueError(f"Undeclared family or size: {sorted(map(str, unknown))}")
    return [(family, scale) for scale in scales for family in families]


def study_state(directory):
    """'missing', 'incomplete', 'complete' (run, not audited) or 'audited'."""
    manifest = Path(directory) / "manifest.json"
    if not Path(directory).exists() or not any(Path(directory).iterdir()):
        return "missing"
    if not manifest.is_file():
        return "incomplete"
    status = json.loads(manifest.read_text(encoding="utf-8"))["status"]
    if status != "complete":
        return "incomplete"
    audit = Path(directory) / "audit" / "audit.json"
    if audit.is_file() and json.loads(audit.read_text(encoding="utf-8"))["status"] == "pass":
        runtime = Path(directory) / "runtime.json"
        if runtime.is_file():
            timing = json.loads(runtime.read_text(encoding="utf-8"))
            if timing["status"] != "complete" or not timing["within_limit"]:
                return "incomplete"
        return "audited"
    return "complete"


def run(
    config_path,
    output,
    group,
    *,
    families=None,
    scales=None,
    workers=None,
    progress=print,
    wall_seconds=DEFAULT_WALL_SECONDS,
    max_robots=DEFAULT_MAX_ROBOTS,
):
    """Run missing groups and reuse completed groups without automatic replay.

    Interrupted directories remain as recorded; reruns require a new output.
    """
    config = load_config(config_path)
    validate_scope(max_robots)
    WallBudget(wall_seconds)  # Validate the limit even when completed groups are reused.
    if group not in config["groups"]:
        raise ValueError(f"Unknown method group: {group}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for family, scale in cells(config, families, scales):
        if scale > max_robots:
            raise ValueError(f"Current experimental scope is N <= {max_robots}")
        directory = output / study_name(family, scale, group)
        state = study_state(directory)
        if state == "incomplete":
            raise ValueError(f"{directory} holds an interrupted attempt; move it aside first")
        if state in ("complete", "audited"):
            if progress is not None:
                progress(f"{directory.name}: already complete")
            continue
        budget = WallBudget(wall_seconds)
        with runtime_evidence(directory, budget):
            run_study(
                directory, study_protocol(config, family, scale, group), workers=workers,
                progress=progress, budget=budget, max_robots=max_robots,
            )


def _reached_fraction(records, methods):
    result = {}
    for method in methods:
        values = np.array(
            [r["robots_reached"] / r["robot_count"] for r in records if r["method"] == method]
        )
        result[method] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "all_reached": int(np.sum(values == 1.0)),
            "none_reached": int(np.sum(values == 0.0)),
        }
    return result


def analyze(config_path, output):
    """Paired inference per (family, size) over every completed group present."""
    config = load_config(config_path)
    output = Path(output)
    order = [m for methods in config["groups"].values() for m in methods]
    analysis = {
        "schema_version": ANALYSIS_SCHEMA,
        "configuration": config,
        "studies": {},
        "cells": {},
    }
    for family, scale in cells(config):
        records, methods = [], []
        for group in config["groups"]:
            directory = output / study_name(family, scale, group)
            state = study_state(directory)
            analysis["studies"][directory.name] = state
            if state not in ("complete", "audited"):
                continue
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            analysis["studies"][directory.name] = {
                "state": state,
                "git_head": manifest["git_head"],
                "git_dirty": manifest["git_dirty"],
                "methods": manifest["protocol"]["methods"],
                "trials": len(manifest["cases"]) * len(manifest["protocol"]["methods"]),
            }
            records += json.loads((directory / "records.json").read_text(encoding="utf-8"))
            methods += manifest["protocol"]["methods"]
        if not methods:
            continue
        methods = sorted(set(methods), key=order.index)
        cell = {
            "methods": methods,
            "per_method": {},
            "robots_reached_fraction": _reached_fraction(records, methods),
            "mechanism": mechanism_summary(records, methods),
            "inference": {},
        }
        for method in methods:
            rows = [r for r in records if r["method"] == method]
            k = int(sum(r["success"] for r in rows))
            cell["per_method"][method] = {
                "successes": k,
                "trials": len(rows),
                "clopper_pearson": list(clopper_pearson(k, len(rows))),
                "terminations": dict(sorted(Counter(r["termination"] for r in rows).items())),
            }
        for reference in REFERENCES:
            if reference in methods and len(methods) > 1:
                cell["inference"][reference] = paired_inference(
                    records,
                    methods,
                    reference=reference,
                    bootstrap_samples=config["bootstrap_samples"],
                    seed=config["bootstrap_seed"],
                )
        analysis["cells"][f"{family}_n{scale:02d}"] = cell
    write_json(output / "analysis.json", analysis)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "analyze"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp4.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group")
    parser.add_argument("--family", nargs="+")
    parser.add_argument("--scale", nargs="+", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--wall-minutes", type=float, default=DEFAULT_WALL_SECONDS / 60)
    parser.add_argument("--max-robots", type=int, default=DEFAULT_MAX_ROBOTS)
    args = parser.parse_args()
    if args.command == "run":
        if args.group is None:
            parser.error("run needs --group")
        run(
            args.config,
            args.output,
            args.group,
            families=args.family,
            scales=args.scale,
            workers=args.workers,
            wall_seconds=args.wall_minutes * 60,
            max_robots=args.max_robots,
        )
    else:
        analyze(args.config, args.output)


if __name__ == "__main__":
    main()
