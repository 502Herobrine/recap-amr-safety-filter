"""Replay applied controls and recompute physical metrics from paired raw traces."""

from __future__ import annotations

import numpy as np

from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

from .nominal import NominalParameters, goal_satisfied
from .world import CorridorWorld, rectangle_distance


def audit_trial(result):
    s, a, config = result.summary, result.arrays, result.configuration
    common, scenario = config["common"], config["experiments"]["exp1"]
    if s.get("schema_version") != 2:
        raise ValueError("Historical guarded records require their original Git version")
    if config["comparison_method"]["name"] != s["method"]:
        raise ValueError("Saved controller identity mismatch")
    n = s["control_steps"]
    if s["termination"] == "initial_inadmissible":
        if n or s["success"] or s["admission"]["accepted"]:
            raise ValueError("Invalid initial-rejection accounting")
        if not s["admission"]["rejection_reasons"] or "rejected_backup_states" not in a:
            raise ValueError("Initial rejection needs its actual admission evidence")
        return
    if n < 1:
        raise ValueError("An executed trial needs applied controls")
    dt, substeps = common["stopping"]["dt"], common["safety_substeps"]
    np.testing.assert_array_equal(a["times"], np.arange(n + 1) * dt)
    if s["simulated_time_s"] != a["times"][-1]:
        raise ValueError("Simulation duration differs from the recorded sample grid")
    if s["termination"] in ("time_limit", "stagnation") and a["times"][-1] < s["horizon_s"]:
        raise ValueError("A timeout/stagnation observation must retain the common horizon")
    if len(a["controls"]) != n or len(s["backup_events"]) != n:
        raise ValueError("Incomplete controls or backup telemetry")
    for key in (
        "controls",
        "input_box_lower",
        "input_box_upper",
        "constraint_normal",
        "constraint_offset",
        "constraint_residual",
        "constraint_slack",
        "max_slack",
    ):
        if not np.isfinite(a[key]).all():
            raise ValueError(f"Nonfinite numerical record: {key}")
    tolerance = common["qp"]["feasibility_tolerance"]
    if np.any(a["controls"] < a["input_box_lower"] - tolerance) or np.any(
        a["controls"] > a["input_box_upper"] + tolerance
    ):
        raise ValueError("Executed controls violate the recorded physical input boxes")
    residual = (
        np.einsum(
            "ni,ni->n",
            a["constraint_normal"],
            a["controls"][a["constraint_step"], a["constraint_robot"]],
        )
        + a["constraint_offset"]
    )
    np.testing.assert_allclose(residual, a["constraint_residual"], atol=2e-12, rtol=1e-12)
    sources, tiers = a["control_source"], a["tiers"]
    if not np.all(np.isin(sources, ("qp", "backup", "backup_hold"))) or not np.all(
        np.isin(tiers, (0, 1, 2))
    ):
        raise ValueError("Unknown control source or QP tier")
    if np.any((tiers == 0) != (sources != "qp")[:, None]):
        raise ValueError("QP tier does not match the actual control source")
    row_tiers = tiers[a["constraint_step"], a["constraint_robot"]]
    expected_slack = np.where(row_tiers == 2, np.maximum(0, -residual), 0)
    np.testing.assert_allclose(a["constraint_slack"], expected_slack, atol=tolerance, rtol=0)
    if np.any(a["constraint_slack"] < 0) or np.any(residual + a["constraint_slack"] < -tolerance):
        raise ValueError("Recorded constraints and safety slacks are inconsistent")
    maximum_slack = np.zeros_like(a["max_slack"])
    np.maximum.at(
        maximum_slack,
        (a["constraint_step"], a["constraint_robot"]),
        a["constraint_slack"],
    )
    np.testing.assert_allclose(a["max_slack"], maximum_slack, atol=tolerance, rtol=0)
    if (
        int(np.count_nonzero(sources != "qp")) != s["backup_control_steps"]
        or int(np.count_nonzero(tiers == 2)) != s["tier2_solves"]
        or float(np.max(a["max_slack"])) != s["maximum_safety_slack"]
    ):
        raise ValueError("Actual control and relaxation summaries differ from their samples")
    world, shape = CorridorWorld(**scenario["world"]), Rectangle(**common["shape"])
    drive = DifferentialDrive(DriveParameters(**common["drive"]))
    pair_distances, wall_distances, pair_bounds, wall_bounds = [], [], [], []
    for k in range(n):
        steps = [
            drive.step(State(*state), control, dt, substeps)
            for state, control in zip(a["states"][k], a["controls"][k], strict=True)
        ]
        np.testing.assert_array_equal([step.state.as_array() for step in steps], a["states"][k + 1])
        np.testing.assert_array_equal(
            [step.net_acceleration for step in steps], a["net_accelerations"][k]
        )
        dense = np.array([step.states for step in steps])
        pair = float(np.min(rectangle_distance(dense[0, :, :3], dense[1, :, :3], shape, shape)))
        walls = np.array([np.min(world.wall_clearances(body[:, :3], shape)) for body in dense])
        remainder = (
            np.max(abs(dense[:, :, 3]) + shape.radius * abs(dense[:, :, 4]), axis=1)
            * dt
            / (2 * substeps)
        )
        pair_distances.append(pair)
        wall_distances.append(walls)
        pair_bounds.append(pair - remainder.sum())
        wall_bounds.append(walls - remainder)
    for key, values in (
        ("pair_clearance", pair_distances),
        ("wall_clearance", wall_distances),
        ("pair_clearance_lower_bound", pair_bounds),
        ("wall_clearance_lower_bound", wall_bounds),
    ):
        np.testing.assert_allclose(a[key], values, atol=2e-12, rtol=1e-12)
    for key, value in (
        ("minimum_pair_distance_m", np.min(pair_distances)),
        ("minimum_wall_distance_m", np.min(wall_distances)),
        ("pair_clearance_lower_bound_m", np.min(pair_bounds)),
        ("wall_clearance_lower_bound_m", np.min(wall_bounds)),
    ):
        np.testing.assert_allclose(s[key], value, atol=2e-12, rtol=1e-12)
    geometric = bool(
        np.min(pair_bounds) >= common["geometry"]["pair_clearance"]
        and np.min(wall_bounds) >= common["geometry"]["wall_clearance"]
    )
    nominal = NominalParameters(**common["nominal"])
    goals = [
        goal_satisfied(State(*state), goal, nominal)
        for state, goal in zip(a["states"][-1], scenario["goals"], strict=True)
    ]
    if geometric != s["continuous_geometric_clearance_verified"] or goals != s["goals_reached"]:
        raise ValueError("Replayed clearance or exact-rest goal conclusion mismatch")
    if s["success"] != (geometric and all(goals) and s["failure"] is None):
        raise ValueError("Trial success is inconsistent with replayed execution")
    remaining = np.linalg.norm(
        a["states"][:, :, :2] - np.asarray(scenario["goals"])[None, :, :2], axis=-1
    )
    np.testing.assert_array_equal(a["goal_remaining_m"], remaining)
