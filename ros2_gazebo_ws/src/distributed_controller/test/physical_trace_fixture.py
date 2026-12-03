"""Synthetic native-log fixtures for acceptance tests; no Gazebo execution."""

import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
from distributed_controller.world_assets import world_xml

from python_sim.core.clearance_budget import apply_clearance_budget, resolve_clearance_budget


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def native_fixture(
    directory, *, pair_gap=0.04, wall_gap=None, required=0.02, rho=None, samples=2001
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    states = [[-(1 + pair_gap) / 2, 0, 0, 0, 0], [(1 + pair_gap) / 2, 0, 0, 0, 0]]
    if wall_gap is not None:
        states[0][1] = 1.5 - 0.3 - wall_gap
    common = {
        "shape": {"half_length": 0.5, "half_width": 0.3},
        "geometry": {"pair_clearance": 0.03, "wall_clearance": 0.05},
        "braking": {},
        "stopping": {},
        "robustness": {"drift_error": 0.0},
        "nominal": {"goal_position_tolerance": 0.08, "goal_heading_tolerance": math.radians(5)},
    }
    if required is not None:
        common["required_clearance_m"] = required
    if rho is not None:
        common["clearance_budget"] = {"rho_m": rho}
        common = apply_clearance_budget(common)
    config = {
        "common": common,
        "scenario": {
            "name": "synthetic_acceptance_fixture",
            "world": {"x_min": -4, "x_max": 4, "width": 3.0},
            "initial_states": states,
            "goals": [s[:3] for s in states],
        },
        "plant": {"execution_delay": 0.0},
        "observation": {"position_error_m": 0.0, "yaw_error_rad": 0.0, "seed": 0},
        "runtime": {"stop_tolerance": 0.001},
        "validation": {"outcome": "mission_complete"},
        "resolved_clearance_budget": asdict(resolve_clearance_budget(common)),
    }
    names = (
        "stamp_ns x y z qx qy qz qw command_stamp_ns watchdog brake "
        "v omega a alpha vx vy raw_v raw_w ref_v ref_w integrating"
    ).split()
    stamps = np.arange(samples, dtype=np.int64) * 1_000_000
    for i, state in enumerate(states):
        trace = np.zeros((samples, len(names)))
        for name, value in (
            ("stamp_ns", stamps),
            ("command_stamp_ns", stamps),
            ("x", state[0]),
            ("y", state[1]),
            ("qw", 1.0),
        ):
            trace[:, names.index(name)] = value
        np.savetxt(
            directory / f"amr_{i}_physics.csv",
            trace,
            delimiter=",",
            header=",".join(names),
            comments="",
            fmt="%.17g",
        )
        (directory / f"amr_{i}.urdf").write_text(f'<robot name="synthetic_fixture_{i}"/>\n')
        write_json(
            directory / f"amr_{i}_controller_status.json",
            {
                "cycles": 1,
                "unpublished_metrics": 0,
                "deactivated_before_shutdown": True,
            },
        )
    (directory / "generated.world").write_text(
        world_xml(config["scenario"]["world"], config["scenario"]["name"])
    )
    (directory / "launch.log").write_text("Synthetic acceptance fixture; no process launched.\n")
    records = [
        {
            "kind": "observation",
            "stamp_ns": int(stamp),
            "states": np.ravel(states).tolist(),
            "modes": ["YIELD_HOLD"] * 2,
            "mission_complete": complete,
        }
        for stamp, complete in ((stamps[0], False), (stamps[-1], True))
    ]
    records += [
        {
            "kind": "controller_metrics",
            "robot_id": i,
            "cycle_index": 1,
            "stamp_ns": 0,
            "tier": 1,
            "slack": 0.0,
            "wall_h": 0.04,
            "algebraic_feasible": True,
            "callback_s": 0.001,
            "mode": "YIELD_HOLD",
        }
        for i in range(2)
    ]
    records.append({"kind": "event", "stamp_ns": 0, "policy_s": 0.001})
    (directory / "telemetry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    manifest = {
        "config": config,
        "robot_descriptions": [f"amr_{i}.urdf" for i in range(2)],
        "world_file": "generated.world",
        "platform": "synthetic unit-test fixture; no Gazebo",
    }
    write_json(directory / "manifest.json", manifest)
    return config


def declared_config(config):
    config = deepcopy(config)
    config["observation"].pop("seed")
    config.pop("resolved_clearance_budget")
    return config


def synthetic_run_report(report):
    """Add synthetic wrapper outcomes; no process or lifecycle operation ran."""
    report = deepcopy(report)
    report["gates"].update(
        launch_exit_success=True,
        requested_run_duration_reached=True,
        fleet_quiesced_before_shutdown=True,
    )
    report["synthetic_run_wrapper"] = True
    report["passed"] = all(report["gates"].values())
    report["passed_20mm_protocol"] = report["passed"] and all(report["protocol_gates"].values())
    return report


def legacy_report(report):
    """Model the original report schema, without modifying any stored report."""
    report = deepcopy(report)
    report["schema_version"] = 1
    for key in (
        "required_pair_m",
        "required_wall_m",
        "clearance_requirement_source",
        "clearance_requirement_declared",
        "clearance_requirement_is_20mm",
        "declared_20mm_clearance_passed",
        "protocol_gates",
        "passed_20mm_protocol",
    ):
        report.pop(key)
    for key in (
        "independent_clearance_requirement_declared",
        "continuous_required_wall_clearance",
        "continuous_required_pair_clearance",
    ):
        report["gates"].pop(key)
    report["passed"] = all(report["gates"].values())
    sweep = report["swept"]
    sweep["schema_version"] = 1
    for key in (
        "required_pair_m",
        "required_wall_m",
        "clearance_requirement_source",
        "clearance_requirement_declared",
        "clearance_requirement_is_20mm",
        "resolved_clearance_budget",
        "required_wall_clearance_passed",
        "required_pair_clearance_passed",
        "required_clearance_passed",
        "declared_20mm_clearance_passed",
    ):
        sweep.pop(key)
    for record in [*sweep["walls"].values(), *sweep["pairs"].values()]:
        for key in ("required_clearance_m", "margin_above_required_m", "meets_required_clearance"):
            record.pop(key)
    return report
