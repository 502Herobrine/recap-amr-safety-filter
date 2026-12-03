"""Static resource precheck of a pocket study protocol (no closed-loop run).

For every planned instance (standard and seeded) this checks, with the Full
controller and independent of any outcome:

* the initial joint stopping backup admission;
* every yielder's reverse retreat route, certified from the backup stop states
  in slot order (rearmost slot first). Yielders already handled are placed at
  rest on their slots; every other body is a blocker.

The minimum certified route margin and the admission count describe whether a
layout satisfies the resource assumptions of the yield protocol for the whole
declared perturbation set. Usage::

    python -m python_sim.benchmarks.pocket_precheck --protocol configs/exp3_pocket_cascade.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from python_sim.dynamics.diff_drive_2nd_order import State

from . import fleet, pocket
from .fleet_study import expand_protocol, shared_instances, trial_configuration
from .paths import ReversePocketPath


def precheck_instance(case_config):
    config, controller, _, _ = pocket.setup(trial_configuration(case_config, "full"))
    scene, common = config["scenario"], config["common"]
    states = [State(*row) for row in scene["initial_states"]]
    priorities = fleet.resolve_priorities(scene["priorities"], len(states))
    admission, failure = fleet.assess_initial_backup(
        controller, states, priorities, common["safety_substeps"]
    )
    stopped = [State(*row) for row in admission.metrics["final_states"]]
    shape = controller.shapes[0]
    clearance = controller.geometry.wall_clearance  # as in pocket.run_trial
    margins = {}
    for spec in sorted(scene["yielders"], key=lambda y: y["pocket_pose"][0]):
        robot = spec["robot"]
        path = ReversePocketPath(tuple(stopped[robot].q[:2]), tuple(spec["pocket_pose"][:2]))
        blockers = [(s, shape) for j, s in enumerate(stopped) if j != robot]
        certificate = path.certify(
            controller.world,
            shape,
            clearance,
            position_tube=pocket.POSITION_TUBE,
            heading_tube=pocket.HEADING_TUBE,
            blockers=blockers,
        )
        margins[robot] = float(certificate["clearance_lower_bound_m"])
        stopped[robot] = State(*spec["pocket_pose"], 0.0, 0.0)  # parked for later routes
    return {
        "admissible": failure is None,
        "minimum_backup_constraint_residual": float(
            admission.metrics["minimum_backup_constraint_residual"]
        ),
        "route_margins_m": margins,
    }


def precheck(protocol):
    rows = []
    for case_id, seed, config in shared_instances(protocol):
        rows.append({"case_id": case_id, "seed": seed, **precheck_instance(config)})
    margins = [m for row in rows for m in row["route_margins_m"].values()]
    return {
        "instances": len(rows),
        "inadmissible": sum(not row["admissible"] for row in rows),
        "minimum_route_margin_m": min(margins),
        "uncertified_routes": sum(m < 0 for m in margins),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = precheck(expand_protocol(json.loads(args.protocol.read_text(encoding="utf-8"))))
    text = json.dumps(report, indent=1)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()
