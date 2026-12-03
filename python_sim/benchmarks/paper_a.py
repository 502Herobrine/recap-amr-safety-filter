"""Reproducible Paper A width sweep, retaining configurations, trials and paired inference.

Run: python -m python_sim.benchmarks.paper_a --output results/paper_a_width
Resume completed groups: add --resume. Failed groups are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from python_sim.stats_and_plots import holm_adjust, paired_inference

from .execution import WallBudget, runtime_evidence
from .fleet_study import mechanism_summary, run_study
from .mainline_recovery import common_config, scenario
from .methods import declared_methods
from .records import write_json
from .stage_one import ROOT, load_config

DEFAULT_PROTOCOL = ROOT / "configs/paper_a_experiments.json"


def width_protocol(protocol, width):
    base = load_config(ROOT / protocol["base_protocol"])
    scene = scenario(base, width, protocol["heading_deg"])
    scene["initial_states"][0][3] = protocol["initial_speed_mps"]
    scene["priorities"]["value"] = protocol["priority"]
    return {
        "base": {"common": common_config(base), "scenario": scene},
        "seed_count": protocol["seed_count"],
        "first_seed": protocol["first_seed"],
        "initial_offset_low": [-0.04, -0.015, -math.radians(2), -0.01, -0.02],
        "initial_offset_high": [0.04, 0.015, math.radians(2), 0.01, 0.02],
        "offset_frame": "body",
        "methods": protocol["methods"],
        "method_declarations": declared_methods(protocol),
        "reference": "full_v3_core",
        "include_standard": True,
        "bootstrap_samples": protocol["bootstrap_samples"],
        "bootstrap_seed": protocol["bootstrap_seed"],
    }


def hard_completion(record):
    return bool(
        record["success"]
        and record["continuous_geometric_clearance_verified"]
        and record["candidate_tier2_solves"] == 0
        and record["candidate_maximum_safety_slack"] == 0
    )


def summarize_width(records, protocol):
    seeded = [r for r in records if r["seed"] is not None]
    # Keep true task success separate from the strict zero-slack definition.
    hard = [{**r, "success": hard_completion(r)} for r in seeded]
    result = {
        "task": paired_inference(
            seeded, protocol["methods"], reference=protocol["reference"],
            bootstrap_samples=protocol["bootstrap_samples"], seed=protocol["bootstrap_seed"],
        ),
        "hard": paired_inference(
            hard, protocol["methods"], reference=protocol["reference"],
            bootstrap_samples=protocol["bootstrap_samples"], seed=protocol["bootstrap_seed"] + 500,
        ),
        "mechanisms": mechanism_summary(seeded, protocol["methods"]),
        "standard": [r for r in records if r["seed"] is None],
        "records": records,
    }
    return result


def collect(output):
    output = Path(output)
    plan = load_config(output / "plan.json")
    protocol = plan["protocol"]
    groups = {}
    for width in protocol["widths_m"]:
        label = f"width_{width:.2f}"
        directory = output / label
        if not (directory / "manifest.json").exists():
            continue
        manifest = load_config(directory / "manifest.json")
        expected = width_protocol(protocol, width)
        if manifest["status"] != "complete":
            continue
        if manifest["protocol"] != expected:
            raise ValueError(f"{label}: completed protocol differs from the plan")
        records = load_config(directory / "records.json")
        groups[label] = {
            "width_m": width,
            **summarize_width(records, expected),
        }
    # Widths reuse the same seeds. Do not pool them into independent binomial trials.
    # Correct all width x baseline tests as one family for each endpoint.
    corrected = {}
    for endpoint in ("task", "hard"):
        tests = {
            f"{name}/{method}": comparison["mcnemar"]["p_value"]
            for name, group in groups.items()
            for method, comparison in group[endpoint]["comparisons"].items()
        }
        corrected[endpoint] = dict(zip(tests, holm_adjust(list(tests.values())), strict=True))
    result = {
        "schema_version": 1,
        "complete": len(groups) == len(protocol["widths_m"]),
        "protocol": protocol,
        "scope": "Synchronous exact Python model; fixed 12-degree heading, shared seeds across widths; parallel timing is not real-time evidence.",
        "groups": groups,
        "holm_across_widths_and_methods": corrected,
    }
    write_json(output / "results.json", result)
    return result


def run(output, protocol_path, workers, resume=False):
    output, protocol_path = Path(output), Path(protocol_path)
    protocol = load_config(protocol_path)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "plan.json", {"protocol": protocol})
    elif load_config(output / "plan.json")["protocol"] != protocol:
        raise ValueError("Resume requires the original protocol")
    for width in protocol["widths_m"]:
        directory = output / f"width_{width:.2f}"
        expected = width_protocol(protocol, width)
        if directory.exists():
            saved = load_config(directory / "manifest.json")
            if saved["status"] != "complete" or saved["protocol"] != expected:
                raise ValueError(f"{directory.name}: incomplete or changed configuration; use a new output")
            print(f"Already complete: {directory.name}", flush=True)
            continue
        budget = WallBudget(protocol["wall_budget_seconds_per_width"])
        with runtime_evidence(directory, budget):
            run_study(directory, expected, workers=workers, budget=budget)
            result = collect(output)
        print(f"Completed width {width:.2f} m; {len(result['groups'])} groups saved", flush=True)
    return collect(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    result = collect(args.output) if args.collect_only else run(
        args.output, args.protocol, args.workers, args.resume
    )
    print(json.dumps({"complete": result["complete"], "groups": len(result["groups"])}))


if __name__ == "__main__":
    main()
