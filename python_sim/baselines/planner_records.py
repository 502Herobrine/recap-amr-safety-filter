"""Planner outputs in the record shape of the QP filter (NH-ORCA, DMPC).

The fleet runner records, for every step, the per-robot solutions (control,
tier, slack) and the snapshot's pair/static barrier values, responsibility
weights and affine rows. A planner has no affine rows and allocates no pair
responsibility, so its record keeps:

* ``pair_h`` / ``wall_h``: the planner's own pair and static margins (positive
  when its own constraint holds), with drift and psi1 undefined (NaN);
* the raw pair priority as weight, the trivial interval [0, 1] and undefined
  capacities, so the projection counters stay zero;
* no rows: the applied residual is +inf per robot and the summary reports None;
* ``tier`` 1 when every planner constraint holds, 2 when the planner relaxed
  constraints or fell back, with ``maximum_slack`` the largest violation in the
  planner's own units (declared by each planner).

The independent oracle (actual rectangles, sampled-interval lower bounds) is
the same for every method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from python_sim.controller import FilterResult
from python_sim.core.decoupled_responsibility import ResponsibilityInterval


@dataclass(frozen=True)
class PlannerSolution:
    control: np.ndarray
    tier: int
    maximum_slack: float

    def __post_init__(self):
        if self.tier not in (1, 2) or not math.isfinite(self.maximum_slack):
            raise ValueError("Planner tiers are 1 or 2 with a finite slack")


@dataclass(frozen=True)
class PlannerPair:
    h: float
    drift: float = math.nan


@dataclass(frozen=True)
class PlannerAllocation:
    gamma_i: float
    interval: ResponsibilityInterval = field(default_factory=lambda: ResponsibilityInterval(0, 1))
    capacity_i: float = math.nan
    capacity_j: float = math.nan


def planner_result(
    states, drives, stopping, boxes, solutions, seconds, pair_h, static_h, priorities
):
    """FilterResult of one planner step; ``boxes`` are the applied net boxes."""
    count = len(states)
    if not len(drives) == len(boxes) == len(solutions) == len(static_h) == count:
        raise ValueError("Planner records need one entry per robot")
    actuator = [d.actuator_box_for_net(s, b) for d, s, b in zip(drives, states, boxes, strict=True)]
    brakes = [
        d.raw_control(s.nu, b.clip(-s.nu / stopping.dt))
        for d, s, b in zip(drives, states, boxes, strict=True)
    ]
    return FilterResult(
        boxes=actuator,
        rows=[[] for _ in range(count)],
        pairs={pair: PlannerPair(float(h)) for pair, h in pair_h.items()},
        allocations={
            pair: PlannerAllocation(0.5 if priorities is None else priorities.get(pair, 0.5))
            for pair in pair_h
        },
        minimum_wall_h=np.asarray(static_h, dtype=float),
        minimum_wall_psi1=np.full(count, np.nan),
        minimum_wall_drift=np.full(count, np.nan),
        parallel_counts=np.zeros(count, dtype=int),
        brake_inputs=np.array(brakes),
        solutions=list(solutions),
        solve_seconds=np.asarray(seconds, dtype=float),
    )
