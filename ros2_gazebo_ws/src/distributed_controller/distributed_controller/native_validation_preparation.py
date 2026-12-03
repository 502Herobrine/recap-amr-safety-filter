"""Prepare fixed engineering extensions without changing their geometry or budget."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from python_sim.benchmarks.fleet import METHODS
from python_sim.benchmarks.paths import certify_pocket_pose
from python_sim.benchmarks.world import CorridorWorld
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.core.sqrt_stopping_automaton import PocketBudget

from .calibration import reserve_stopping_budget


def _differences(first, second, prefix=""):
    if isinstance(first, dict) and isinstance(second, dict):
        result = []
        for key in sorted(set(first) | set(second)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in first or key not in second:
                result.append({"path": path, "before": first.get(key), "after": second.get(key)})
            else:
                result.extend(_differences(first[key], second[key], path))
        return result
    return [] if first == second else [{"path": prefix, "before": first, "after": second}]


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare_fixed_extensions(output, *, identification=None, repo_root=None, seed=11):
    root = Path(repo_root or Path(__file__).resolve().parents[4])
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite an engineering-extension preparation")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("The predeclared source-epoch seed must be a nonnegative integer")
    report_path = Path(identification).resolve() if identification is not None else None
    report = json.loads(report_path.read_text()) if report_path is not None else None
    envelope = report.get("envelope") if report is not None else None
    if report is not None and not isinstance(envelope, dict):
        raise ValueError("The current identification report must contain its reserved envelope")
    output.mkdir(parents=True)
    configs = root / "ros2_gazebo_ws/src/distributed_controller/config"
    profiles = {}
    for name in ("exp3", "exp3_cascade"):
        source_path = configs / f"{name}.json"
        original = json.loads(source_path.read_text())
        config = deepcopy(original)
        config.pop("calibration", None)
        config["method"] = {"name": "full_local_static_core", **deepcopy(METHODS["full_local_static_core"])}
        config["runtime"].update(implementation="cpp", execution_protocol="synchronous")
        config["common"].setdefault("required_clearance_m", 0.02)
        config["observation"].update(noise_mode="source_epoch_v1", source_clock_origin_ns=0, seed=seed)
        config["validation"] = {"outcome": "mission_complete", "require_pocket": True}
        if name == "exp3_cascade":
            config["validation"]["cascade"] = True
        reasons = []
        budget_report = None
        if envelope is None:
            reasons.append("current_version_physical_identification_not_bound")
        else:
            config["calibration"] = {
                "identification_path": str(report_path),
                "envelope": deepcopy(envelope),
            }
            try:
                budget_report = reserve_stopping_budget(
                    config, position_bound=envelope["position_m"], yaw_bound=envelope["yaw_rad"],
                    age_bound=envelope["source_to_execution_age_s"], overrun=envelope["stop_overrun"],
                    acceleration_bound=envelope["acceleration"], velocity_bound=envelope["velocity"],
                )
            except (KeyError, ValueError) as error:
                reasons.append(f"calibrated_stopping_budget_invalid: {error}")
            if budget_report is not None and not budget_report["fits_configured_budget"]:
                reasons.append("calibrated_two_channel_stopping_allowance_exceeds_original_budget")
        shape = Rectangle(**config["common"]["shape"])
        budget = PocketBudget(**config["common"].get("pocket_budget", {}))
        world = CorridorWorld(**config["scenario"]["world"])
        scene = config["scenario"]
        slots = scene.get("yielders", [{"robot": 0, "pocket_pose": scene.get("pocket_pose")}])
        certificates = {
            str(slot["robot"]): certify_pocket_pose(
                world, slot["pocket_pose"], shape, budget,
                config["common"]["geometry"]["wall_clearance"], scene["pass_envelope_top"],
            ) for slot in slots
        }
        if not all(item["certified"] for item in certificates.values()):
            reasons.append("original_pocket_tube_does_not_fit_wall_or_passing_envelope")
        if config["scenario"] != original["scenario"] or config["common"].get("pocket_budget", {}) != original["common"].get("pocket_budget", {}):
            raise ValueError("The extension preparation changed an original task or capture budget")
        path = output / f"{name}.json"
        _write(path, config)
        profiles[name] = {
            "source_config": str(source_path),
            "profile": path.name,
            "scenario_unchanged": True, "capture_budget_unchanged": True,
            "original_max_time_s": scene["max_time"],
            "pocket_certificates": certificates, "stopping_budget": budget_report,
            "configuration_differences": _differences(original, config),
            "previous_calibration_reused": False,
            "ready_for_physical_development": not reasons, "blocking_reasons": reasons,
            "requires_primary_clean_passage": True,
            "independent_physical_confirmation": False,
        }
    legacy = root / "scripts/prepare_stage3_validation.py"
    result = {
        "schema_version": 1, "scope": "Separate native Exp 3 engineering extensions; fixed original tasks",
        "prepared_only": True, "physical_runs": 0, "seed": seed,
        "profiles": profiles,
        "legacy_preparation": {
            "path": str(legacy),
            "differences": "The legacy generator derives new pocket poses, pocket_top, cascade boundaries, starts, goals and horizon. These fixed profiles retain the existing exp3/exp3_cascade task and budget instead.",
            "legacy_files_changed": False,
        },
    }
    _write(output / "preparation.json", result)
    return result
