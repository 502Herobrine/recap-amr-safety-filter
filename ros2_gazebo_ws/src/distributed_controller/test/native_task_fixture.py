"""Short numerical fixtures for task wiring; no integrated plant or real OCP."""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from python_sim.baselines.dmpc import DMPC, DMPCParameters, residual_tolerances
from python_sim.baselines.planner_records import PlannerSolution, planner_result
from python_sim.core.sqrt_stopping_automaton import StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = Path(__file__).resolve().parents[1]
ORIGIN = 7_123_456_789


def configuration(name="full_v3_core", *, routes=False):
    config = json.loads((PACKAGE / "config" / "exp1.json").read_text(encoding="utf-8"))
    config["method"] = {"name": name, **deepcopy(METHOD_FIXTURES[name])}
    config["common"]["required_clearance_m"] = 0.020
    config["scenario"].pop("passing_lane_offset")
    config["scenario"].pop("circulation")
    config["scenario"].update(
        {
            "task_protocol": "fleet_task_v1",
            "world": {"x_min": -4, "x_max": 4, "width": 3},
            "initial_states": [[-1.5, -0.4, 0, 0.15, 0], [1.5, 0.4, math.pi, 0.15, 0]],
            "goals": [[1.5, -0.4, 0], [-1.5, 0.4, math.pi]],
            "cruise_speed": 0.3,
            "waypoint_switch_m": 0.2,
            "priorities": {"mode": "rank", "ranks": [1, 0], "high_share": 0.25},
            "routes": None,
            "route_classes": None,
            "route_lanes": None,
        }
    )
    config["observation"].update({"noise_mode": "source_epoch_v1", "start_after_s": 0.04})
    if routes:
        config["scenario"].update(
            {
                "routes": [[[-0.5, -0.4], [0.5, -0.4]], [[0.5, 0.4], [-0.5, 0.4]]],
                "route_classes": [["narrow", "wide", "narrow"], ["narrow", "wide", "narrow"]],
                "route_lanes": {
                    "narrow_offset": 0.05,
                    "wide_offset": 0.08,
                    "ramp_m": 0.2,
                    "wide_circulation": True,
                },
            }
        )
    return config


def source_states(config):
    return tuple(State(*row) for row in config["scenario"]["initial_states"])




def save_case(name, value):
    output = os.environ.get("NATIVE_TASK_EVIDENCE_DIR")
    if output:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.json"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite case evidence {path}")
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def fake_dmpc_factory(monkeypatch, *, rejected=False):
    """Run the real owner wrapper with a declared fake native filter, without OCP."""
    from distributed_controller.fleet_policy import NominalContext
    from distributed_controller.native_runtime import NativeDMPCOwner

    constructed = []

    def create(owner):
        config = owner.config
        context = NominalContext.from_common(config["common"])
        native = SimpleNamespace(
            dmpc=DMPCParameters(**config["resolved_method_options"]["dmpc"]),
            stopping=StoppingParameters(**config["common"]["stopping"]),
            replan_steps=5,
            calls=0,
            drives=context.drives,
            plans=None,
            applied=None,
            diagnostics=[None, None],
            replanning=False,
            replanning_seconds=0.0,
        )
        native.inputs = []
        stop = native.stopping
        native.velocity = (stop.v_min, stop.v_max, stop.omega_max)
        native.limits = tuple(context.drives[0].parameters.net_limits)
        native.applied_box = lambda state, mode, drive: DMPC.applied_box(native, state, mode, drive)
        tolerances = residual_tolerances(native.dmpc)

        def filter_step(states, modes, nominal, references, priorities):
            native.inputs.append(
                {
                    "modes": tuple(modes),
                    "nominal": np.array(nominal).copy(),
                    "references": np.array(references).copy(),
                    "priorities": dict(priorities),
                    "states": tuple(states),
                }
            )
            native.replanning = native.calls % 5 == 0
            native.calls += 1
            applied = {key: value / 2 for key, value in tolerances.items()}
            attempted = {**applied, "dynamics_position_m": 0.009} if rejected else dict(applied)
            native.diagnostics = [
                {
                    "status": "SYNTHETIC_REJECTED" if rejected else "SYNTHETIC_ACCEPTED",
                    "accepted": not rejected,
                    "attempted": dict(attempted),
                    "applied": dict(applied),
                }
                for _ in range(2)
            ]
            boxes = [
                native.applied_box(state, mode, drive)
                for state, mode, drive in zip(states, modes, native.drives, strict=True)
            ]
            net = [box.clip([0.1, 0]) for box in boxes]
            solutions = [
                PlannerSolution(d.raw_control(s.nu, u), 2 if rejected else 1, max(applied.values()))
                for d, s, u in zip(native.drives, states, net, strict=True)
            ]
            return planner_result(
                states,
                native.drives,
                native.stopping,
                boxes,
                solutions,
                np.zeros(2) if native.replanning else np.full(2, np.nan),
                {(0, 1): 0.5},
                [0.5, 0.5],
                priorities,
            )

        native.filter = filter_step
        constructed.append(native)
        return native

    monkeypatch.setattr(NativeDMPCOwner, "_new_controller", create)
    return constructed




def parameter_record(config):
    return asdict(DMPCParameters(**config["method"]["dmpc"]))
