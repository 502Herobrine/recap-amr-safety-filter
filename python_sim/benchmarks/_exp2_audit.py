"""Recompute four-car decisions, physical motion and summaries from saved inputs.

Timing samples are retained but never replaced by replay timings. The physical
oracle uses explicit body vertices and all six pairs, independently of the
optimized distance kernel used inside backup admission.
"""

from __future__ import annotations

import json

import numpy as np

from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from python_sim.backup import BackupSupervisor, GuardUnavailable

from . import fleet
from .exp2 import PAIRS, fleet_nominal, setup, snapshot_values, summarize
from .nominal import goal_brake_ready, goal_satisfied
from .stage_one import _json_default
from .world import exact_sat_gap, rectangle_distance


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.loads(json.dumps(value, default=_json_default, allow_nan=False))


def check_rows(a, k, snapshot, controls):
    select = a["constraint_step"] == k
    expected = {
        "robot": [],
        "label": [],
        "family": [],
        "normal": [],
        "offset": [],
        "residual": [],
        "slack": [],
    }
    for robot, local in enumerate(snapshot.rows):
        for index, row in enumerate(local):
            expected["robot"].append(robot)
            expected["label"].append(row.label)
            expected["family"].append(row.family)
            expected["normal"].append(row.normal)
            expected["offset"].append(row.offset)
            expected["residual"].append(row.residual(controls[robot]))
            expected["slack"].append(snapshot.solutions[robot].safety_slack[index])
    for key, value in expected.items():
        saved = a["constraint_" + key][select]
        if key in ("robot", "label", "family"):
            np.testing.assert_array_equal(saved, value)
        else:
            np.testing.assert_allclose(saved, value, atol=2e-10, rtol=2e-12)


def audit_trial(result):
    s, a = result.summary, result.arrays
    config, controller, nominal = setup(result.configuration)
    scene, common = config["experiment"], config["common"]
    require(
        canonical(config) == canonical(result.configuration), "Unresolved or changed configuration"
    )
    require(
        s["experiment"] == "exp2" and s["method"] == "full" and s["robot_count"] == 4,
        "Wrong experiment identity",
    )
    require(
        s.get("schema_version") == 2 and s["require_initial_backup"],
        "Wrong initial-admission record format",
    )
    np.testing.assert_array_equal(a["pair_indices"], PAIRS)
    np.testing.assert_array_equal(s["pair_indices"], PAIRS)
    np.testing.assert_array_equal(a["states"][0], scene["initial_states"])
    n, dt = s["control_steps"], controller.stopping.dt
    require(a["states"].shape == (n + 1, 4, 5), "Incomplete four-robot state trace")
    require(np.isfinite(a["states"]).all(), "Nonfinite physical state")
    np.testing.assert_array_equal(a["times"], np.arange(n + 1) * dt)
    require(s["simulated_time_s"] == a["times"][-1], "Wrong simulation duration")
    remaining = np.linalg.norm(
        a["states"][:, :, :2] - np.asarray(scene["goals"])[None, :, :2], axis=-1
    )
    np.testing.assert_array_equal(a["goal_remaining_m"], remaining)
    if s["termination"] in ("time_limit", "stagnation"):
        require(a["times"][-1] == scene["max_time"], "Timeout was truncated")
    priorities = dict.fromkeys(PAIRS, scene["priority"])
    backup = BackupSupervisor(controller, substeps=common["safety_substeps"])
    states = [State(*row) for row in a["states"][0]]
    try:
        admission = backup.arm(states, priorities=priorities)
    except GuardUnavailable as error:
        require(error.reason == "initial_backup_rejected", "Unexpected initial backup fault")
        require(
            n == 0 and s["failure"] == "initial_inadmissible" and not s["success"],
            "Invalid rejection accounting",
        )
        admission = error.admission
    require(
        admission.accepted == s["initial_backup_admission"]["accepted"], "Initial admission changed"
    )
    for key, value in admission.arrays.items():
        np.testing.assert_array_equal(a["initial_backup_" + key], value)
    if n:
        require(a["controls"].shape == (n, 4, 2), "Incomplete four-robot control trace")
        require(a["pair_clearance"].shape == (n, 6), "All six pairs must be retained")
        row_steps, row_robots = a["constraint_step"], a["constraint_robot"]
        require(np.all((row_steps >= 0) & (row_steps < n)), "Constraint row points outside trace")
        require(np.all((row_robots >= 0) & (row_robots < 4)), "Constraint row has invalid robot")
    braking, goal_events = [False] * 4, []
    for k in range(n):
        modes = []
        for i, state in enumerate(states):
            if not braking[i] and goal_brake_ready(
                state, scene["goals"][i], nominal, controller.stopping
            ):
                braking[i] = True
                goal_events.append({"robot": i, "time_s": k * dt})
            modes.append(
                MotionMode.YIELD_HOLD
                if braking[i] and goal_satisfied(state, scene["goals"][i], nominal)
                else MotionMode.YIELD_BRAKE
                if braking[i]
                else MotionMode.CRUISE
            )
        raw, refs = fleet_nominal(
            controller, states, scene["goals"], modes, nominal, scene["cruise_speed"]
        )
        np.testing.assert_array_equal(a["nominal_controls"][k], raw)
        np.testing.assert_array_equal(a["references"][k], refs)
        decision = fleet.filter_cycle(controller, states, modes, raw, refs, priorities, k)
        np.testing.assert_array_equal(a["controls"][k], decision.controls)
        np.testing.assert_array_equal(a["modes"][k], [m.value for m in decision.modes])
        require(
            a["control_source"][k] == decision.source, "Applied source differs from replayed filter"
        )
        for key, value in snapshot_values(decision.constraints).items():
            np.testing.assert_allclose(a[key][k], value, atol=2e-10, rtol=2e-12)
        check_rows(a, k, decision.constraints, decision.controls)
        require(
            min(
                np.min(residual + solution.safety_slack)
                for residual, solution in zip(
                    decision.residuals, decision.constraints.solutions, strict=True
                )
            )
            >= -controller.solver.parameters.feasibility_tolerance,
            "Applied input and safety slacks violate the recorded rows",
        )
        np.testing.assert_array_equal(
            a["tiers"][k], [solution.tier for solution in decision.constraints.solutions]
        )
        np.testing.assert_array_equal(
            a["max_slack"][k],
            [solution.maximum_slack for solution in decision.constraints.solutions],
        )
        # Plant integration and full-body physical measurements are recomputed
        # independently of the stopping-backup prediction.
        steps = [
            drive.step(state, u, dt, common["safety_substeps"])
            for drive, state, u in zip(controller.drives, states, a["controls"][k], strict=True)
        ]
        np.testing.assert_array_equal(
            a["net_accelerations"][k], [step.net_acceleration for step in steps]
        )
        np.testing.assert_array_equal(
            a["dense_actuator_inputs"][k], [step.actuator_inputs for step in steps]
        )
        for drive, step, box in zip(
            controller.drives, steps, decision.constraints.boxes, strict=True
        ):
            require(
                box.contains(step.actuator_inputs[0], 1e-10), "Applied input exceeds its mode box"
            )
            physical_box = drive.parameters.actuator_box
            require(
                np.all(step.actuator_inputs >= physical_box.lower - 1e-10)
                and np.all(step.actuator_inputs <= physical_box.upper + 1e-10),
                "Between-sample actuator saturation",
            )
        remainder = [
            np.max(abs(step.states[:, 3]) + shape.radius * abs(step.states[:, 4]))
            * np.max(np.diff(step.times))
            / 2
            for step, shape in zip(steps, controller.shapes, strict=True)
        ]
        for pair_index, (i, j) in enumerate(PAIRS):
            first, second = steps[i].states[:, :3], steps[j].states[:, :3]
            distance = float(
                np.min(
                    rectangle_distance(first, second, controller.shapes[i], controller.shapes[j])
                )
            )
            sat = float(
                np.min(exact_sat_gap(first, second, controller.shapes[i], controller.shapes[j]))
            )
            np.testing.assert_allclose(
                a["pair_clearance"][k, pair_index], distance, atol=2e-12, rtol=0
            )
            np.testing.assert_allclose(a["pair_sat_gap"][k, pair_index], sat, atol=2e-12, rtol=0)
            np.testing.assert_allclose(
                a["pair_clearance_lower_bound"][k, pair_index],
                distance - remainder[i] - remainder[j],
                atol=2e-12,
                rtol=0,
            )
        for i, step in enumerate(steps):
            distance = float(
                np.min(controller.world.wall_clearances(step.states[:, :3], controller.shapes[i]))
            )
            np.testing.assert_allclose(a["wall_clearance"][k, i], distance, atol=2e-12, rtol=0)
            np.testing.assert_allclose(
                a["wall_clearance_lower_bound"][k, i], distance - remainder[i], atol=2e-12, rtol=0
            )
        states = [step.state for step in steps]
        np.testing.assert_array_equal(a["states"][k + 1], [state.as_array() for state in states])
    require(s["goal_braking_events"] == goal_events, "Terminal braking record changed")
    expected_failure = None if admission.accepted else "initial_inadmissible"
    if n:
        if min(np.min(a["pair_clearance"]), np.min(a["wall_clearance"])) < 0:
            expected_failure = "physical_collision"
        elif (
            min(
                np.min(a["pair_clearance_lower_bound"]) - controller.geometry.pair_clearance,
                np.min(a["wall_clearance_lower_bound"]) - controller.geometry.wall_clearance,
            )
            < -1e-12
        ):
            expected_failure = "clearance_not_certified"
    require(s["failure"] == expected_failure, "Failure classification differs from execution")
    expected = summarize(
        a,
        config,
        s["initial_backup_admission"],
        s["failure"],
        s["runtime_s"],
        s["initial_backup_seconds"],
    )
    for key, value in expected.items():
        require(canonical(s[key]) == canonical(value), f"Summary differs from replay: {key}")
    return {
        "robots": 4,
        "pairs": 6,
        "joint_intervals": n,
        "controller_decisions_replayed": n,
        "physical_pair_intervals": 6 * n,
        "success": s["success"],
    }
