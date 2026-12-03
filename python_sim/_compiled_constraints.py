"""Adapt immutable public contracts to the Numba array kernel (built-in models only)."""

import math

import numpy as np

from python_sim.benchmarks.world import CorridorWorld, IntersectionWorld, builtin_worlds
from python_sim.core.smooth_sat_cbf import LinearBarrierParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive


def supported(controller):
    return (
        type(controller.world) in builtin_worlds()
        and all(
            type(d) is DifferentialDrive
            and d._custom_damping is None
            and not np.any(d.parameters.residual_bounds)
            for d in controller.drives
        )
        and not getattr(controller, "static_capability_domain", False)
        and not getattr(controller, "corner_wall_cbf", False)
        and not getattr(controller, "keep_separation_branch", False)
        and not getattr(controller, "sampled_separation", False)
        and getattr(controller, "neighbor_radius", None) is None
    )


def world_arrays(world):
    """Finite-face masks exactly as in the built-in maps; no spatial truncation."""
    if isinstance(world, CorridorWorld):
        faces = [
            (
                np.array([0.0, 1.0]),
                world.width / 2,
                o.label + ":bottom_face",
                0,
                o.pose[0],
                o.shape.half_length,
                1,
                world.width / 2,
                -1,
            )
            for o in world.obstacles
        ]
    elif isinstance(world, IntersectionWorld):
        faces = []
        for o in world.obstacles:
            sx, sy = np.sign(o.pose[:2])
            faces.extend(
                [
                    (
                        np.array([sx, 0]),
                        world.width / 2,
                        o.label + ":vertical_face",
                        1,
                        o.pose[1],
                        o.shape.half_width,
                        0,
                        sx * world.width / 2,
                        -sx,
                    ),
                    (
                        np.array([0, sy]),
                        world.width / 2,
                        o.label + ":horizontal_face",
                        0,
                        o.pose[0],
                        o.shape.half_length,
                        1,
                        sy * world.width / 2,
                        -sy,
                    ),
                ]
            )
    else:
        faces = [(w.normal, w.offset, w.label, *mask) for w, *mask in world._rack_faces]
    return (
        np.array([[*w.normal, w.offset] for w in world.walls], dtype=float).reshape(-1, 3),
        np.array([o.pose for o in world.obstacles], dtype=float).reshape(-1, 3),
        np.array(
            [[o.shape.half_length, o.shape.half_width] for o in world.obstacles], dtype=float
        ).reshape(-1, 2),
        np.array(
            [[*normal, offset, *mask] for normal, offset, _, *mask in faces], dtype=float
        ).reshape(-1, 9),
        [label for _, _, label, *_ in faces],
    )


def row_metadata(controller, count, face_labels, keep):
    """Build labels and row indices from the current map and active-row mask."""
    labels, families, robots = [], [], []
    static = [w.label for w in controller.walls] + [o.label for o in controller.obstacles]
    parallel = [
        name + suffix
        for name in [w.label for w in controller.walls] + face_labels
        for suffix in (":parallel+", ":parallel-")
    ]
    for i in range(count):
        pairs = [f"pair:{min(i, j)}:{max(i, j)}" for j in range(count) if j != i]
        labels.extend(static + parallel + pairs)
        families.extend(
            ["wall"] * len(static) + ["parallel"] * len(parallel) + ["vehicle"] * (count - 1)
        )
        robots.extend([i] * (len(static) + len(parallel) + count - 1))
    return (
        np.array(robots)[keep],
        tuple(label for label, active in zip(labels, keep, strict=True) if active),
        tuple(family for family, active in zip(families, keep, strict=True) if active),
    )


class OrdinaryConstraintWorkspace:
    """Own reusable arrays for one controller's ordinary constraint kernel.

    Geometry is reused only within one call, where map and model parameters
    remain fixed. New calls reset sample markers and read the current inputs.
    """

    def __init__(self):
        self.dimensions = None
        self.data = None

    def begin(self, count, static_width):
        dimensions = count, static_width
        if self.dimensions != dimensions:
            pairs = count * (count - 1) // 2
            self.data = (
                np.full((count, 5), np.nan),
                np.full((count, 4), np.nan),
                np.zeros((count, static_width, 2)),
                np.zeros((count, static_width)),
                np.zeros((count, static_width), dtype=bool),
                np.full((count, 3), np.inf),
                np.zeros((pairs, 5)),
                np.zeros((pairs, 2, 2)),
            )
            self.dimensions = dimensions
        self.data[0].fill(np.nan)
        self.data[1].fill(np.nan)
        return self.data


def constraints(
    controller, states, lower, upper, controls, priorities, *, geometry_kind=0, workspace=None
):
    from python_sim._batch_constraints import ConstraintBatch
    from python_sim.core._jit_constraints import kernel_for

    c, g, b, p, r = (
        controller,
        controller.geometry,
        controller.braking,
        controller.parallel,
        controller.robustness,
    )
    if r.k2 != b.k2:
        raise ValueError("Robustness bounds were computed for a different fixed k2")
    count, length = len(c.drives), len(states)
    pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
    weights = np.array([0.5 if priorities is None else priorities.get(pair, 0.5) for pair in pairs])
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in weights):
        raise ValueError("Priority weight must lie in [0,1]")
    walls, obstacles, obstacle_halves, faces, face_labels = world_arrays(c.world)
    kinds, kind_indices = np.unique(np.column_stack((obstacles[:, 2], obstacle_halves)),
                                    axis=0, return_inverse=True)
    halves = np.array([[s.half_length, s.half_width] for s in c.shapes])
    drives = np.array(
        [
            [
                d.parameters.b_v,
                d.parameters.b_omega,
                d.parameters.damping_v_bound,
                d.parameters.damping_omega_bound,
                d.parameters.damping_v_slope,
                d.parameters.damping_omega_slope,
            ]
            for d in c.drives
        ]
    )
    k1 = (
        c.constraint_parameters.k1
        if geometry_kind
        else b.k1
        if isinstance(b, LinearBarrierParameters)
        else -1.0
    )
    smoothing = np.array([g.epsilon_d, g.epsilon_s, g.kappa, g.pair_clearance, g.wall_clearance])
    braking_p = np.array([b.a_eff, b.eta, b.epsilon_h, b.k2, k1])
    activation = np.array([p.angle_activation, p.clearance_activation, p.k_omega])
    robustness = np.array([*r.gain_error, r.drift_error, r.temporal_lipschitz * c.stopping.dt])
    enforce = c.enforce_parallel and geometry_kind == 0
    workspace = c._ordinary_workspace if workspace is None else workspace
    cache = workspace.begin(count, len(walls) + len(obstacles) + 2 * (len(walls) + len(faces)))
    raw = kernel_for(geometry_kind)(
        states,
        lower,
        upper,
        halves,
        drives,
        walls,
        obstacles,
        obstacle_halves,
        faces,
        smoothing,
        braking_p,
        activation,
        robustness,
        weights,
        c.capability_projection,
        enforce,
        kinds,
        kind_indices,
        cache,
    )
    normals, offsets, active, minima, evaluations, gains, allocation = raw
    normals, offsets, active = (
        v.reshape((length, -1, *v.shape[3:])) for v in (normals, offsets, active)
    )
    keep = np.any(active, axis=0)
    robots, labels, families = row_metadata(c, count, face_labels, keep)
    pair_evaluations = {
        pair: (*[evaluations[:, k, j] for j in range(5)], gains[:, k])
        for k, pair in enumerate(pairs)
    }
    allocations = {
        pair: (
            *[allocation[:, k, j] for j in range(7)],
            allocation[:, k, 7].astype(bool),
            allocation[:, k, 8].astype(bool),
        )
        for k, pair in enumerate(pairs)
    }
    result = ConstraintBatch(
        np.ascontiguousarray(normals[:, keep]),
        np.ascontiguousarray(offsets[:, keep]),
        np.ascontiguousarray(active[:, keep]),
        robots,
        labels,
        families,
        minima[:, :, 0],
        {pair: value[0] for pair, value in pair_evaluations.items()},
        minima[:, :, 1],
        minima[:, :, 2],
        pair_evaluations,
        allocations,
        lower,
        upper,
        controls,
    )
    for value in vars(result).values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    for values in (*pair_evaluations.values(), *allocations.values()):
        for value in values:
            value.setflags(write=False)
    return result


def ordinary(controller, states, modes, priorities, *, geometry_kind=0):
    """Reuse validated mode boxes; only the numerical assembly crosses the JIT boundary."""
    from python_sim.core.sqrt_stopping_automaton import net_input_box

    boxes, brake = [], []
    for state, mode, drive in zip(states, modes, controller.drives, strict=True):
        net_box = net_input_box(
            state, mode, drive, controller.stopping, linear_stopping=controller.linear_stopping
        )
        boxes.append(drive.actuator_box_for_net(state, net_box))
        brake.append(drive.raw_control(state.nu, net_box.clip(-state.nu / controller.stopping.dt)))
    packed = constraints(
        controller,
        np.array([[s.as_array() for s in states]]),
        np.array([[box.lower for box in boxes]]),
        np.array([[box.upper for box in boxes]]),
        np.array([brake]),
        priorities,
        geometry_kind=geometry_kind,
    )
    return packed.materialize(0)
