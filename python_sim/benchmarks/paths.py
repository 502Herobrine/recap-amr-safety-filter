"""C2 reverse pocket reference with a checked swept-body tracking tube."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.core.sqrt_stopping_automaton import PocketBudget
from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle

from .world import CorridorWorld, rectangle_distance


@dataclass(frozen=True)
class ReversePocketPath:
    """Quintic lane change: increasing s means reverse travel without a U-turn."""

    start: tuple[float, float]
    finish: tuple[float, float]

    def __post_init__(self):
        if not np.all(np.isfinite([*self.start, *self.finish])) or self.finish[0] >= self.start[0]:
            raise ValueError("This stage-one reference requires reverse travel toward decreasing x")

    def evaluate(self, progress) -> np.ndarray:
        s = np.clip(np.asarray(progress, dtype=float), 0, 1)
        dx, dy = np.asarray(self.finish) - self.start
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        derivative = 30 * s**2 * (1 - s) ** 2
        x, y = self.start[0] + dx * s, self.start[1] + dy * blend
        theta = np.arctan2(-dy * derivative, -dx * np.ones_like(s))
        return np.stack([x, y, theta], axis=-1)

    def progress(self, state: State) -> float:
        return float(np.clip((state.x - self.start[0]) / (self.finish[0] - self.start[0]), 0, 1))

    def tracking_error_bounds(self, trajectory, sample_interval: float):
        """Observed maxima and between-sample bounds during one held-net step.

        The reference is evaluated at the current x. Its position derivative
        with respect to x is bounded by hypot(1, 1.875*dy/dx), and its heading
        derivative by 6*abs(dy/dx**2). Speed/yaw-rate extrema occur at endpoints
        under the held net command, so the sample extrema bound the interval.
        """
        trajectory = np.asarray(trajectory)
        dx, dy = np.asarray(self.finish) - self.start
        reference = self.evaluate((trajectory[:, 0] - self.start[0]) / dx)
        angle = trajectory[:, 2] - reference[:, 2]
        observed = np.array(
            [
                np.max(np.linalg.norm(trajectory[:, :2] - reference[:, :2], axis=1)),
                np.max(abs(np.arctan2(np.sin(angle), np.cos(angle)))),
            ]
        )
        speed, yaw_rate = np.max(abs(trajectory[:, 3:]), axis=0)
        rates = np.array(
            [speed * (1 + math.hypot(1, 1.875 * dy / dx)), yaw_rate + 6 * abs(dy / dx**2) * speed]
        )
        return observed, observed + rates * sample_interval / 2

    def tracking_heading(self, state: State, *, reverse: bool, lookahead: float = 0.22) -> float:
        progress = self.progress(state)
        increment = lookahead / abs(self.finish[0] - self.start[0])
        target_s = np.clip(progress + (increment if reverse else -increment), 0, 1)
        target = self.evaluate(target_s)
        delta = target[:2] - state.q[:2]
        if np.linalg.norm(delta) < 1e-8:
            return float(target[2])
        return wrap_angle(math.atan2(delta[1], delta[0]) + (math.pi if reverse else 0))

    def certify(
        self,
        world: CorridorWorld,
        shape: Rectangle,
        clearance: float,
        *,
        position_tube: float = 0.015,
        heading_tube: float = math.radians(2),
        blockers: list[tuple[State, Rectangle]] | None = None,
        samples: int = 501,
    ) -> dict:
        if samples < 2 or min(clearance, position_tube, heading_tube) < 0:
            raise ValueError("Invalid path certification parameters")
        poses = self.evaluate(np.linspace(0, 1, samples))
        margin = world.wall_clearances(poses, shape)
        for state, other_shape in blockers or []:
            margin = np.minimum(margin, rectangle_distance(poses, state.q, shape, other_shape))
        dx, dy = np.asarray(self.finish) - self.start
        # |blend'| <= 1.875, |blend''| <= 6. These global bounds cover every
        # unsampled s, including shoulder corners; the tube adds Hausdorff error.
        position_lipschitz = math.hypot(dx, 1.875 * dy)
        heading_lipschitz = 6 * abs(dy / dx)
        discretization = (position_lipschitz + shape.radius * heading_lipschitz) / (
            2 * (samples - 1)
        )
        tube = position_tube + shape.radius * heading_tube
        certified_margin = float(np.min(margin)) - discretization - tube - clearance
        return {
            "clear": certified_margin >= 0,
            "clearance_lower_bound_m": certified_margin,
            "samples": samples,
            "position_tube_m": position_tube,
            "heading_tube_rad": heading_tube,
            "sampling_remainder_m": discretization,
        }


def certify_pocket_pose(
    world: CorridorWorld,
    pose,
    shape: Rectangle,
    budget: PocketBudget,
    wall_clearance: float,
    pass_envelope_top: float,
) -> dict:
    nominal = float(world.wall_clearances(np.asarray(pose), shape))
    tube = budget.position_tolerance + shape.radius * budget.heading_tolerance
    wall_margin = nominal - tube - wall_clearance
    # The support-radius orientation derivative is bounded by the corner radius.
    heading = float(pose[2])
    lateral_radius = shape.half_length * abs(math.sin(heading)) + shape.half_width * abs(
        math.cos(heading)
    )
    passing_margin = pose[1] - lateral_radius - tube - pass_envelope_top - wall_clearance
    return {
        "certified": wall_margin >= 0 and passing_margin >= 0,
        "wall_clearance_lower_bound_m": wall_margin,
        "pass_envelope_clearance_lower_bound_m": passing_margin,
        "pass_envelope_top_m": pass_envelope_top,
    }
