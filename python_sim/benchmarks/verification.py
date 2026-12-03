"""Deterministic system probes; evidence for explicit hypotheses, not proofs.

Run after the experiments with ``python -m python_sim.benchmarks.verification``.
The backup rollouts apply the candidate backup itself, without substituting the
safety filter's solution. Safe geometry and common QP feasibility are recorded
separately, since one must not silently be inferred from the other.
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from python_sim.backup import BackupAdmissionChecker
from python_sim.core.smooth_sat_cbf import pair_geometry
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    PocketBudget,
    YieldAutomaton,
    net_input_box,
)
from python_sim.dynamics.diff_drive_2nd_order import State

from .nominal import NominalParameters, nominal_net_acceleration, nominal_reference
from .paths import ReversePocketPath
from .stage_one import ExperimentResult, _json_default, load_config, make_filter
from .world import CorridorWorld, swept_clearance_bounds


def _clearance_bounds(steps, world, shapes, dt):
    """Full-body Hausdorff remainder between physical trajectory check samples."""
    pairs, walls = swept_clearance_bounds(steps, world, shapes)
    return min(pairs.values(), default=math.inf), float(min(walls))


def backup_stop_probe(common: dict, world: CorridorWorld, initial_states) -> dict:
    """Use the production admission checker; QP solves below are diagnostic only."""
    controller = make_filter(common, world, len(initial_states))
    admission = BackupAdmissionChecker(
        controller, substeps=common.get("safety_substeps", 10)
    ).assess([State(*row) for row in initial_states])
    tier2 = 0
    for state_rows, modes, controls in zip(
        admission.arrays["states"],
        admission.arrays["modes"],
        admission.arrays["controls"],
        strict=False,
    ):
        states = [State(*row) for row in state_rows]
        filtered = controller.filter(states, modes, controls, np.zeros((len(states), 2)))
        tier2 += sum(solution.tier == 2 for solution in filtered.solutions)
    return {**admission.summary(), "tier2_solves_for_same_states": tier2}


def parallel_stop_conflict_case(common: dict) -> tuple[dict, CorridorWorld, list[State]]:
    """Physical embedding of the frozen R6 stopping/parallel conflict."""
    common = deepcopy(common)
    common.setdefault("geometry", {})["epsilon_s"] = 0.001
    common.setdefault("stopping", {})["v_max"] = 1.0
    shape = make_filter(common, CorridorWorld(-4, 4, 1.6)).shapes[0]
    radius = shape.half_length * 0.001 + shape.half_width * math.sqrt(1 + 0.001**2)
    clearance = common["geometry"].get("wall_clearance", 0.02)
    y = 0.8 - radius - clearance - 0.001
    return (
        common,
        CorridorWorld(-4, 4, 1.6),
        [State(0, y, 0, 1, -0.001), State(-2, -0.15, math.pi)],
    )


def parallel_stop_conflict_probe(common: dict) -> dict:
    common, world, states = parallel_stop_conflict_case(common)
    probe = backup_stop_probe(common, world, [s.as_array() for s in states])
    probe["configuration_overrides"] = {"epsilon_s": 0.001, "v_max": 1.0}
    probe["scope"] = (
        "R6: safe backup geometry alone does not imply stopping/parallel hard-constraint compatibility"
    )
    return probe


def stationary_circulation_probe(common: dict) -> dict:
    world = CorridorWorld(-4, 4, 3.6)
    controller = make_filter(common, world)
    shape, nominal = controller.shapes[0], NominalParameters(**common.get("nominal", {}))
    # A collinear pair on the h=0 boundary has almost no admissible forward
    # acceleration. Bracket a tiny positive h rather than round it negative.
    low, high = 2 * shape.half_length, 3 * shape.half_length
    for _ in range(64):
        distance = (low + high) / 2
        h = pair_geometry(
            [-distance / 2, 0, 0], [distance / 2, 0, math.pi], shape, shape, controller.geometry
        ).value
        if h < 1e-12:
            low = distance
        else:
            high = distance
    boundary = [State(-high / 2, 0, 0), State(high / 2, 0, math.pi)]
    goals = [[3.2, 0, 0], [-3.2, 0, math.pi]]
    modes = [MotionMode.CRUISE] * 2

    def filtered_step(states, parameters):
        h = pair_geometry(states[0].q, states[1].q, shape, shape, controller.geometry).value
        references = [
            nominal_reference(
                state,
                goals[i],
                0.25,
                parameters,
                controller.stopping,
                neighbors=[(states[1 - i], h)],
                circulate=True,
            )
            for i, state in enumerate(states)
        ]
        raw = [
            drive.raw_control(state.nu, nominal_net_acceleration(state, reference, parameters))
            for drive, state, reference in zip(controller.drives, states, references, strict=True)
        ]
        return controller.filter(states, modes, raw, references)

    without = filtered_step(boundary, replace(nominal, circulation_gain=0))
    with_circulation = filtered_step(boundary, nominal)
    boundary_control = np.array([solution.control for solution in with_circulation.solutions])

    # Separately check that direct (unmapped) circulation survives the actual
    # safety filter from rest with clearance. This is a short escape rollout,
    # not a claim of global goal convergence from the boundary above.
    states = [State(-1, 0, 0), State(1, 0, math.pi)]
    pair_bound = wall_bound = math.inf
    tier2 = 0
    for _ in range(math.ceil(1 / controller.stopping.dt)):
        filtered = filtered_step(states, nominal)
        tier2 += sum(solution.tier == 2 for solution in filtered.solutions)
        steps = [
            drive.step(state, solution.control, controller.stopping.dt)
            for drive, state, solution in zip(
                controller.drives, states, filtered.solutions, strict=True
            )
        ]
        bounds = _clearance_bounds(steps, world, controller.shapes, controller.stopping.dt)
        pair_bound, wall_bound = min(pair_bound, bounds[0]), min(wall_bound, bounds[1])
        states = [step.state for step in steps]
    return {
        "boundary_h": pair_geometry(
            boundary[0].q, boundary[1].q, shape, shape, controller.geometry
        ).value,
        "boundary_states": [state.as_array() for state in boundary],
        "without_circulation_control_norm": float(
            np.linalg.norm([s.control for s in without.solutions])
        ),
        "with_circulation_controls": boundary_control,
        "with_circulation_tiers": [s.tier for s in with_circulation.solutions],
        "one_second_final_states": [state.as_array() for state in states],
        "one_second_pair_clearance_lower_bound_m": pair_bound,
        "one_second_wall_clearance_lower_bound_m": wall_bound,
        "one_second_tier2_solves": tier2,
        "scope": "boundary QP excitation and separate finite-clearance short rollout; not Proposition 4 proof",
    }


def blocked_retreat_probe(configuration: dict | None = None) -> dict:
    configuration = load_config() if configuration is None else configuration
    common, scenario = configuration["common"], configuration["experiments"]["exp3"]
    world = CorridorWorld(**scenario["world"])
    # A stopped third vehicle behind the yielding AMR blocks its swept retreat.
    states = [State(*row) for row in scenario["initial_states"]] + [State(-1.1, 0.05, 0)]
    controller = make_filter(common, world, count=3)
    automaton = YieldAutomaton(
        scenario["pocket_pose"],
        controller.stopping,
        PocketBudget(**common.get("pocket_budget", {})),
    )
    pair_bound = wall_bound = math.inf
    certificate = None
    history = [np.array([s.as_array() for s in states])]
    tier2 = 0
    for k in range(math.ceil(2 / controller.stopping.dt)):
        route_clear = False
        if states[0].v == 0 and states[0].omega == 0:
            path = ReversePocketPath(tuple(states[0].q[:2]), tuple(scenario["pocket_pose"][:2]))
            certificate = path.certify(
                world,
                controller.shapes[0],
                controller.geometry.wall_clearance,
                blockers=list(zip(states[1:], controller.shapes[1:], strict=True)),
            )
            route_clear = certificate["clear"]
        mode = automaton.advance(
            states[0], k * controller.stopping.dt, yield_requested=True, route_clear=route_clear
        )
        modes = [mode, MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD]
        raw = []
        for state, motion_mode, drive in zip(states, modes, controller.drives, strict=True):
            box = net_input_box(state, motion_mode, drive, controller.stopping)
            raw.append(drive.raw_control(state.nu, box.clip(-state.nu / controller.stopping.dt)))
        filtered = controller.filter(states, modes, raw, np.zeros((3, 2)))
        tier2 += sum(s.tier == 2 for s in filtered.solutions)
        steps = [
            drive.step(state, solution.control, controller.stopping.dt)
            for drive, state, solution in zip(
                controller.drives, states, filtered.solutions, strict=True
            )
        ]
        bounds = _clearance_bounds(steps, world, controller.shapes, controller.stopping.dt)
        pair_bound, wall_bound = min(pair_bound, bounds[0]), min(wall_bound, bounds[1])
        states = [step.state for step in steps]
        history.append(np.array([s.as_array() for s in states]))
    history = np.array(history)
    return {
        "scenario": "third_vehicle_blocks_retreat",
        "task_success": False,
        "termination": "retreat_blocked",
        "final_mode": automaton.mode.value,
        "route_certificate": certificate,
        "both_channels_stopped": all(s.v == 0 and s.omega == 0 for s in states),
        "reverse_motion_attempted": bool(np.any(history[:, 0, 3] < 0)),
        "initial_states": history[0],
        "final_states": history[-1],
        "last_half_second_pose_variation": float(
            np.max(abs(history[-26:, :, :3] - history[-1, :, :3]))
        ),
        "pair_clearance_lower_bound_m": pair_bound,
        "wall_clearance_lower_bound_m": wall_bound,
        "tier2_solves": tier2,
        "liveness_claim_applicable": False,
        "scope": "blocked-route stop guard; multi-vehicle reservations and waiting-graph resolution remain open",
    }


def build_evidence(results: dict[str, ExperimentResult]) -> dict:
    exp1, exp3 = results["exp1"], results["exp3"]
    cases = [
        ("exp1_initial", exp1, 0),
        (
            "exp1_minimum_wall_clearance",
            exp1,
            int(np.argmin(exp1.arrays["wall_clearance"].min(axis=1))),
        ),
        ("exp1_closest_pair", exp1, int(np.argmin(exp1.arrays["pair_clearance"]))),
        ("exp3_initial", exp3, 0),
    ]
    backups = {}
    for label, result, index in cases:
        scenario = result.configuration["experiments"][result.summary["experiment"]]
        backups[label] = backup_stop_probe(
            result.configuration["common"],
            CorridorWorld(**scenario["world"]),
            result.arrays["states"][index],
        )
        backups[label]["snapshot_time_s"] = float(result.arrays["times"][index])
    dwell = exp3.configuration["common"]["pocket_budget"]["dwell_time"]
    events = exp3.summary["yield_events"]
    hold = next(event["time"] for event in events if event["current"] == "YIELD_HOLD")
    release = next(event["time"] for event in events if event["previous"] == "YIELD_HOLD")
    return {
        "schema_version": 1,
        "experiments": {name: result.summary for name, result in results.items()},
        "backup_stopping_probes": backups,
        "parallel_stop_conflict_probe": parallel_stop_conflict_probe(exp1.configuration["common"]),
        "stationary_circulation_probe": stationary_circulation_probe(exp1.configuration["common"]),
        "blocked_retreat_probe": blocked_retreat_probe(exp3.configuration),
        "hybrid_switch_probe": {
            "yield_switches": len(events),
            "completed_yield_cycles": 1,
            "observed_hold_s": release - hold,
            "required_dwell_s": dwell,
            "conditional_switch_bound_m_emg_zero": 5
            * (math.floor(exp3.summary["simulated_time_s"] / dwell) + 1),
            "finite_goal_arrival_observed": bool(exp3.summary["success"]),
            "scope": "one two-vehicle task under the configured route/priority assumptions; not Theorem 1 proof",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/stage1"))
    parser.add_argument("--output", type=Path, help="Default: <results>/verification.json")
    args = parser.parse_args()
    results = {name: ExperimentResult.load(args.results / name) for name in ("exp1", "exp3")}
    if not all(result.summary["success"] for result in results.values()):
        parser.error("Full successful Exp 1/Exp 3 logs are required for these snapshot probes")
    evidence = build_evidence(results)
    output = args.output or args.results / "verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
