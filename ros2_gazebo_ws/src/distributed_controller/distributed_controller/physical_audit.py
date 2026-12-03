"""Independent continuous rigid-motion envelopes for native Gazebo physics traces.

No CBF/SAT smoothing values enter the certificate. Between successive ODE poses
we bound the entire linearly translated, shortest-quaternion-arc rigid motion.
This is the continuous reconstruction of the discrete simulator trajectory,
not a claim about unresolved contact dynamics of a real robot.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from itertools import combinations
from numbers import Real
from pathlib import Path

import numpy as np

from python_sim.benchmarks.world import CorridorWorld, rectangle_distance
from python_sim.core.clearance_budget import resolve_clearance_budget
from python_sim.core.smooth_sat_cbf import Rectangle

PHYSICS_METADATA_COLUMNS = frozenset({
    "plant_model_version", "calibration_session_id", "calibration_profile_id",
    "main_metadata_binding_code",
})




def load_physics(path, end_epoch_ns=None):
    """Return the numeric view of the direct plugin CSV.

    Identities and planner provenance remain in the original CSV. They do not
    enter geometric calculations; physical numeric columns must still be finite.
    """
    path = Path(path)
    if not path.exists():
        path = path.with_name(path.name + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if not header or len(header) != len(set(header)) or "stamp_ns" not in header:
            raise ValueError(f"Invalid physical CSV header: {path}")
        numeric = tuple(index for index, name in enumerate(header)
                        if name not in PHYSICS_METADATA_COLUMNS and not name.startswith(("planner_", "plant_model_")))
        epoch_index = header.index("stamp_ns")
        def values():
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"Incomplete physical CSV row {reader.line_num}: {path}")
                if end_epoch_ns is not None and int(row[epoch_index]) > end_epoch_ns:
                    break
                try:
                    yield tuple(float(row[index]) for index in numeric)
                except ValueError as error:
                    raise ValueError(f"Incomplete/nonfinite physical trace: {path}") from error
        data = np.fromiter(values(), dtype=[(header[index], float) for index in numeric])
    if len(data) < 2 or not all(np.isfinite(data[key]).all() for key in data.dtype.names):
        raise ValueError(f"Incomplete/nonfinite physical trace: {path}")
    if np.any(np.diff(data["stamp_ns"]) != 1_000_000):
        raise ValueError(f"Missing, duplicate or reversed 1 ms physics epochs: {path}")
    return data


def columns(data, names):
    return np.column_stack([data[name] for name in names.split()])


def pose_envelope(data, shape):
    quaternion = columns(data, "qx qy qz qw")
    norm = np.linalg.norm(quaternion, axis=1)
    if np.max(abs(norm - 1)) > 1e-8:
        raise ValueError("Native trace has nonunit quaternions")
    quaternion /= norm[:, None]
    x, y, z, w = quaternion.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    planar = np.column_stack([data["x"], data["y"], yaw])
    # Every collision link is inside [-.5,.5] x [-.3,.3] x [-.25,.25]
    # relative to base_link. Its yaw-only XY projection is the same rectangle.
    radius = float(np.hypot(shape.radius, 0.25))
    yaw_dot = abs(z * np.sin(yaw / 2) + w * np.cos(yaw / 2))
    tilt_padding = 2 * radius * np.sqrt(np.maximum(0, 1 - yaw_dot**2))
    dot = abs(np.einsum("ij,ij->i", quaternion[:-1], quaternion[1:]))
    angle = 2 * np.arccos(np.clip(dot, 0, 1))
    # For u in [0,1], distance to the nearer endpoint <= half the total
    # translation + R*rotation path length (Hausdorff Lipschitz bound).
    travel = np.linalg.norm(np.diff(columns(data, "x y z"), axis=0), axis=1) + radius * angle
    return planar, tilt_padding, travel


def interval_lower_bound(endpoint_clearance, travel):
    """Lower bound throughout each interval; catches crossing between safe endpoints."""
    return np.minimum(endpoint_clearance[:-1], endpoint_clearance[1:]) - travel / 2


def minimum_record(values, stamps):
    index = int(np.argmin(values))
    return {"lower_bound_m": float(values[index]), "stamp_ns": int(stamps[index])}


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _matches_recorded(actual, expected, name):
    if isinstance(expected, bool):
        return type(actual) is bool and actual == expected
    if isinstance(expected, str):
        return actual == expected
    return math.isclose(_finite_number(actual, name), expected, rel_tol=1e-12, abs_tol=1e-12)


def resolve_audit_clearance(config):
    """Validate frozen distances without replacing any recorded configuration.

    Historical controller distances remain available as diagnostic audit lines.
    The current 20 mm protocol additionally needs an independently declared
    requirement. A cached resolved budget must agree with its source parameters.
    """
    common = config["common"]
    budget = asdict(resolve_clearance_budget(common))
    if "resolved_clearance_budget" in config:
        recorded = config["resolved_clearance_budget"]
        if not isinstance(recorded, Mapping) or set(recorded) != set(budget):
            raise ValueError("The frozen resolved_clearance_budget is incomplete or malformed")
        for name, expected in budget.items():
            if not _matches_recorded(recorded[name], expected, f"resolved_clearance_budget.{name}"):
                raise ValueError(
                    f"The frozen resolved_clearance_budget.{name} conflicts with common"
                )
    if "clearance_budget" in common:
        source = "clearance_budget"
    elif common.get("required_clearance_m") is not None:
        source = "required_clearance_m"
    else:
        source = "legacy_controller_distances"
    declared = source != "legacy_controller_distances"
    return {
        "required_pair_m": budget["required_pair_m"],
        "required_wall_m": budget["required_wall_m"],
        "clearance_requirement_source": source,
        "clearance_requirement_declared": declared,
        "clearance_requirement_is_20mm": declared
        and all(
            budget[key] == 0.020
            for key in ("required_pair_m", "required_wall_m")
        ),
        "resolved_clearance_budget": budget,
    }


def verify_swept_requirement(sweep, config):
    """Check explicit audit outcomes against frozen requirements and every entity.

    Collectors use this without rerunning or rewriting the original physics
    audit. The tolerance below only compares duplicated numerical metadata;
    the required geometric line itself uses an exact ``lower >= required``.
    """
    if sweep.get("schema_version") != 2:
        raise ValueError("An explicit swept-clearance report requires schema_version 2")
    requirement = resolve_audit_clearance(config)
    for key, expected in requirement.items():
        if key == "resolved_clearance_budget":
            recorded = sweep.get(key)
            if not isinstance(recorded, Mapping) or set(recorded) != set(expected):
                raise ValueError("The swept resolved_clearance_budget is incomplete or malformed")
            for name, value in expected.items():
                if not _matches_recorded(recorded[name], value, f"swept.{key}.{name}"):
                    raise ValueError(f"The swept {key}.{name} conflicts with the frozen config")
        elif key not in sweep or not _matches_recorded(sweep[key], expected, f"swept.{key}"):
            raise ValueError(f"The swept {key} conflicts with the frozen config")
    count = len(config["scenario"]["initial_states"])
    if count < 2 or type(sweep.get("robot_count")) is not int or sweep["robot_count"] != count:
        raise ValueError("The swept robot count conflicts with the frozen config")
    groups = (
        ("walls", {str(i) for i in range(count)}, requirement["required_wall_m"]),
        (
            "pairs",
            {f"{i},{j}" for i, j in combinations(range(count), 2)},
            requirement["required_pair_m"],
        ),
    )
    passed, bounds = {}, []
    for group, identities, required in groups:
        records = sweep.get(group)
        if not isinstance(records, Mapping) or set(records) != identities:
            raise ValueError(f"The swept {group} do not contain all frozen robot identities")
        meets = []
        for name, record in records.items():
            if not isinstance(record, Mapping):
                raise ValueError(f"The swept {group}.{name} is malformed")
            lower = _finite_number(
                record.get("lower_bound_m"), f"swept.{group}.{name}.lower_bound_m"
            )
            expected = {
                "required_clearance_m": required,
                "margin_above_required_m": lower - required,
                "meets_required_clearance": lower >= required,
            }
            for key, value in expected.items():
                if key not in record or not _matches_recorded(
                    record[key], value, f"swept.{group}.{name}.{key}"
                ):
                    raise ValueError(
                        f"The swept {group}.{name}.{key} conflicts with its audit line"
                    )
            bounds.append(lower)
            meets.append(lower >= required)
        passed[group] = requirement["clearance_requirement_declared"] and all(meets)
    outcomes = {
        "minimum_swept_clearance_lower_bound_m": min(bounds),
        "strictly_positive": all(lower > 0 for lower in bounds),
        "required_wall_clearance_passed": passed["walls"],
        "required_pair_clearance_passed": passed["pairs"],
        "required_clearance_passed": all(passed.values()),
        "declared_20mm_clearance_passed": requirement["clearance_requirement_is_20mm"]
        and all(passed.values()),
    }
    for key, expected in outcomes.items():
        if key not in sweep or not _matches_recorded(sweep[key], expected, f"swept.{key}"):
            raise ValueError(f"The swept {key} conflicts with its entity records")
    return {**requirement, **outcomes}


def _required_clearance_record(record, required):
    lower = record["lower_bound_m"]
    return {
        **record,
        "required_clearance_m": required,
        "margin_above_required_m": lower - required,
        "meets_required_clearance": lower >= required,
    }


def audit_physics(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = manifest["config"]
    traces = [load_physics(directory / f"amr_{i}_physics.csv")
              for i in range(len(config["scenario"]["initial_states"]))]
    result = audit_traces(config, traces)
    (directory / "swept_audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def audit_traces(config, traces):
    """Apply the same continuous clearance bound to the supplied trace interval."""
    requirement = resolve_audit_clearance(config)
    count = len(config["scenario"]["initial_states"])
    if count < 2:
        raise ValueError("The multi-robot physical audit requires at least two robots")
    world, shape = (
        CorridorWorld(**config["scenario"]["world"]),
        Rectangle(**config["common"]["shape"]),
    )
    data, poses, pads, travels, walls = [], [], [], [], {}
    for i in range(count):
        trace = traces[i]
        pose, pad, travel = pose_envelope(trace, shape)
        lower = interval_lower_bound(world.wall_clearances(pose, shape) - pad, travel)
        walls[str(i)] = _required_clearance_record(
            {
                **minimum_record(lower, trace["stamp_ns"]),
                "samples": len(trace),
                "start_ns": int(trace["stamp_ns"][0]),
                "end_ns": int(trace["stamp_ns"][-1]),
                "max_tilt_projection_padding_m": float(np.max(pad)),
            },
            requirement["required_wall_m"],
        )
        data.append(trace)
        poses.append(pose)
        pads.append(pad)
        travels.append(travel)
    pairs = {}
    for i, j in combinations(range(count), 2):
        # All epochs during simultaneous existence, including startup and hold.
        stamps, ai, aj = np.intersect1d(
            data[i]["stamp_ns"], data[j]["stamp_ns"], return_indices=True
        )
        if len(stamps) < 2 or np.any(np.diff(stamps) != 1_000_000):
            raise ValueError(f"No complete common physical history for pair {i},{j}")
        distance = rectangle_distance(poses[i][ai], poses[j][aj], shape, shape)
        lower = interval_lower_bound(
            distance - pads[i][ai] - pads[j][aj], travels[i][ai[:-1]] + travels[j][aj[:-1]]
        )
        pairs[f"{i},{j}"] = _required_clearance_record(
            {
                **minimum_record(lower, stamps),
                "intervals": len(lower),
                "start_ns": int(stamps[0]),
                "end_ns": int(stamps[-1]),
            },
            requirement["required_pair_m"],
        )
    all_bounds = [value["lower_bound_m"] for value in [*walls.values(), *pairs.values()]]
    wall_passed = requirement["clearance_requirement_declared"] and all(
        value["meets_required_clearance"] for value in walls.values()
    )
    pair_passed = requirement["clearance_requirement_declared"] and all(
        value["meets_required_clearance"] for value in pairs.values()
    )
    result = {
        "schema_version": 2,
        "method": "nearest-endpoint Hausdorff bound; linear translation + shortest SO(3) arc; full collision-link projection envelope",
        "physics_step_s": 0.001,
        "missing_epochs": 0,
        "robot_count": count,
        "walls": walls,
        "pairs": pairs,
        "minimum_swept_clearance_lower_bound_m": min(all_bounds),
        "strictly_positive": all(value > 0 for value in all_bounds),
        **requirement,
        "required_wall_clearance_passed": wall_passed,
        "required_pair_clearance_passed": pair_passed,
        "required_clearance_passed": wall_passed and pair_passed,
        "declared_20mm_clearance_passed": requirement["clearance_requirement_is_20mm"]
        and wall_passed
        and pair_passed,
    }
    return result
