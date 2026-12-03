"""Synchronous fleet trials with explicit methods and complete physical records.

Each trial supplies common model parameters, a scene and a method declaration.
The runner builds nominal guidance, applies the chosen controller, advances the
held-input plant and checks full-rectangle clearance. Current methods come from
benchmarks.methods; historical studies explicitly supply their declarations.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from copy import deepcopy
from dataclasses import asdict

import numpy as np

from python_sim import acceleration
from python_sim.backup import ControlDecision
from python_sim.baselines.disk_hocbf import DiskHOCBF, LinearHOCBFParameters
from python_sim.baselines.nh_orca import NHORCA, ORCAParameters
from python_sim.baselines.poly_cbf import PolyCBF
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.clearance_budget import apply_clearance_budget, resolve_clearance_budget
from python_sim.core.control_frame_gc import ControlFrameGC
from python_sim.core.decoupled_responsibility import RobustnessBounds
from python_sim.core.lexicographic_hocbf_qp import QPParameters
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryParameters,
    LinearBarrierParameters,
    ParallelParameters,
    Rectangle,
    WallSamplingParameters,
    pair_geometry,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

from .methods import METHODS as METHODS
from .methods import method_options
from .nominal import (
    APPROACH_GAIN,
    NominalParameters,
    goal_brake_ready,
    goal_satisfied,
    lane_directions,
    nominal_net_acceleration,
    nominal_reference,
    route_targets,
    straight_lane_guidance,
)
from .stage_one import ExperimentResult, _json_default
from .terminal_recovery import TerminalRecovery, configure_recovery, recovery_summary
from .world import (
    CorridorWorld,
    IntersectionWorld,
    compiled_interval_minima,
    packed_clearance_map,
    pair_minima,
    rectangle_distance,
)

SCHEMA_VERSION = 2
LINEAR_HOCBF_FILTERS = {"disk_hocbf": DiskHOCBF, "poly_cbf": PolyCBF}
PLANNERS = {"nh_orca": "orca", "dmpc": "dmpc"}
CONTROLLERS = ("rectangle", *LINEAR_HOCBF_FILTERS, *PLANNERS)
PASSTHROUGH = ("goal_braking_events",)  # loop events kept by audits, checked by replay
TRACE_MODES = ("full", "compact")
# A compact trace (Exp 4: up to 276 pairs over thousands of steps) stores one
# minimum per step for every clearance-like row and the per-step counts that the
# summary sums, and drops the remaining pair-level and nominal diagnostics.
# Everything the summary, the plant/oracle recheck and the replay read is such
# a minimum or count of the full rows, so both modes give the same summary.
COMPACT_MINIMA = (
    "pair_clearance",
    "pair_clearance_lower_bound",
    "wall_clearance",
    "wall_clearance_lower_bound",
    "pair_h",
    "wall_h",
    "candidate_pair_drift",
)
COMPACT_DROPPED = (
    "nominal_controls",
    "references",
    "net_accelerations",
    "candidate_controls",
    "gamma",
    "candidate_gamma",
    "candidate_responsibility_bounds",
    "candidate_responsibility_feasible",
    "candidate_priority_outside_interval",
    "candidate_capacities",
)
TIMING_ARRAYS = ("qp_seconds", "controller_seconds", "step_seconds")
DIAGNOSTIC_TIMING_ARRAYS = (
    "constraint_build_seconds",
    "geometry_seconds",
    "assembly_seconds",
    "responsibility_seconds",
)
OPTIONAL_TIMING_ARRAYS = (
    "recovery_stop_precheck_seconds",
    "recovery_reference_stop_precheck_seconds",
    "dmpc_round_seconds",
)
TIMING_FIELDS = (
    "runtime_s",
    "initial_backup_seconds",
    "qp_ms",
    "controller_ms",
    "step_ms",
    "controller_over_10ms",
)

def pair_indices(count):
    return tuple(itertools.combinations(range(count), 2))


def build_world(spec):
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "rigid":
        from .rigid_world import RigidWorld

        return RigidWorld(build_world(spec["base"]), spec["angle"], tuple(spec["translation"]))
    if kind == "intersection":
        return IntersectionWorld(**spec)
    if kind == "corridor":
        return CorridorWorld(**spec)
    if kind == "warehouse":
        from .warehouse import WarehouseWorld

        return WarehouseWorld(**spec)
    raise ValueError(f"Unknown world type: {kind}")


def stop_tolerance(method):
    """Numeric stop threshold: 0 (exact zero) unless the linear stopping map is declared."""
    linear = method.get("linear_stopping")
    return 0.0 if linear is None else float(linear["stop_tolerance"])


def _lazy_planner_types(kind):
    if kind == "nh_orca":
        return NHORCA, ORCAParameters
    if kind == "dmpc":
        from python_sim.baselines.dmpc import DMPC, DMPCParameters

        return DMPC, DMPCParameters
    raise KeyError(kind)


def controller_factors(options, braking):
    """Map the optional single-factor declarations onto filter arguments."""
    extra = {}
    if "enforce_parallel" in options:
        if type(options["enforce_parallel"]) is not bool:
            raise ValueError("enforce_parallel must be boolean")
        extra["enforce_parallel"] = options["enforce_parallel"]
    for flag_key in (
        "static_capability_domain",
        "corner_wall_cbf",
        "keep_separation_branch",
        "nonrotating_braking_candidates",
        "four_vertex_wall_braking",
        "whole_body_branches",
        "prefer_sat",
        "sampled_separation",
        "sampled_wall_braking",
        "static_frozen_axis_recovery",
        "pair_frozen_axis_recovery",
        "pair_braking_continuation",
        "exact_hold_responsibility",
    ):
        if flag_key in options:
            if type(options[flag_key]) is not bool:
                raise ValueError(f"{flag_key} must be boolean")
            extra[flag_key] = options[flag_key]

    k1 = options.get("linear_barrier_k1")
    if k1 is not None:
        braking = LinearBarrierParameters(**asdict(braking), k1=float(k1))
    linear = options.get("linear_stopping")
    if linear is not None:
        if set(linear) != {"gains", "stop_tolerance"} or not 0 < linear["stop_tolerance"] < 0.01:
            raise ValueError("linear_stopping needs gains and a small positive stop tolerance")
        extra["linear_stopping"] = tuple(float(g) for g in linear["gains"])
    penalty = options.get("single_stage_penalty")
    if penalty is not None:
        extra["single_stage_penalty"] = float(penalty)
    if "successor_guard" in options:
        raise ValueError("successor_guard is retired and is not a controller factor")
    if type(options.get("route_lanes", True)) is not bool:
        raise ValueError("route_lanes must be boolean")
    if type(options.get("route_tangent_circulation", False)) is not bool:
        raise ValueError("route_tangent_circulation must be boolean")
    if type(options.get("terminal_feasible_braking", False)) is not bool:
        raise ValueError("terminal_feasible_braking must be boolean")
    if options.get("terminal_feasible_braking", False) and (
        not options.get("terminal_recovery", False)
    ):
        raise ValueError("Terminal mode recovery requires terminal guidance")
    if type(options.get("terminal_finite_inward_stop_target", False)) is not bool:
        raise ValueError("terminal_finite_inward_stop_target must be boolean")
    if options.get("terminal_finite_inward_stop_target", False) and (
        not options.get("terminal_recovery", False)
        or not options.get("terminal_feasible_braking", False)
    ):
        raise ValueError("Finite inward soft targets require legal terminal stop recovery")
    if type(options.get("terminal_reference_stop_release", False)) is not bool:
        raise ValueError("terminal_reference_stop_release must be boolean")
    kind = options.get("controller", "rectangle")
    if "static_distance" in options:
        from python_sim.core.static_distance_filter import StaticDistanceParameters

        if kind != "rectangle" or not isinstance(options["static_distance"], dict):
            raise ValueError("Static distance filtering requires rectangle parameter declarations")
        extra["static_distance"] = StaticDistanceParameters(**options["static_distance"])
    if options.get("terminal_reference_stop_release", False) and (
        not options.get("terminal_recovery", False)
        or not options.get("terminal_feasible_braking", False)
        or linear is not None
    ):
        raise ValueError("Reference stop release requires original square-root terminal stop")
    if kind not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {kind}")
    if options.get("terminal_reference_stop_release", False):
        if kind == "rectangle":
            if not options.get("sampled_separation", False) or not options.get("pair_braking_continuation", False):
                raise ValueError("Full reference stop release requires the original complete period/B interfaces")
        elif kind in LINEAR_HOCBF_FILTERS:
            if options.get("terminal_finite_inward_stop_target", False) or options.get("sampled_separation", False):
                raise ValueError("Native shared reference stop does not borrow Full soft-target or sampled factors")
        else:
            raise ValueError("Reference stop release supports only rectangle, disk_hocbf and poly_cbf controllers")
    if options.get("static_frozen_axis_recovery", False) and kind != "rectangle":
        raise ValueError("Static frozen-axis recovery requires the rectangle controller")
    if options.get("pair_frozen_axis_recovery", False) and kind != "rectangle":
        raise ValueError("Pair frozen-axis recovery requires the rectangle controller")
    if options.get("pair_braking_continuation", False) and kind != "rectangle":
        raise ValueError("Pair braking continuation requires the rectangle controller")
    if options.get("exact_hold_responsibility", False) and (
        kind != "rectangle" or not options.get("pair_braking_continuation", False)
    ):
        raise ValueError("Exact HOLD responsibility requires rectangle pair continuation")
    if kind != "rectangle" and (k1 is not None or linear is not None or penalty is not None):
        raise ValueError("Single-factor ablation keys apply to the rectangle framework only")
    if (kind in LINEAR_HOCBF_FILTERS) != ("linear_hocbf_k1" in options):
        raise ValueError("Exactly the linear-HOCBF baselines declare linear_hocbf_k1")
    if kind in LINEAR_HOCBF_FILTERS:
        extra["linear"] = LinearHOCBFParameters(k1=float(options["linear_hocbf_k1"]))
    for name, key in PLANNERS.items():
        if (kind == name) != (key in options):
            raise ValueError(f"Exactly the {name} baseline declares {key}")
        if kind == name:
            _, parameters = _lazy_planner_types(kind)
            extra[key] = parameters(**options[key])
    return braking, extra


def resolve_priorities(spec, count):
    """Pair weight gamma_ij is robot i's share for i < j; never outcome-tuned."""
    pairs = pair_indices(count)
    mode = spec["mode"]
    if mode == "uniform":
        values = dict.fromkeys(pairs, float(spec["value"]))
    elif mode == "index_order":
        # Lower index has higher priority: it takes ``high_share`` of each pair.
        values = dict.fromkeys(pairs, float(spec["high_share"]))
    elif mode == "rank":
        rank = spec["ranks"]
        if sorted(rank) != list(range(count)):
            raise ValueError("Ranks must be a permutation of robot indices")
        share = float(spec["high_share"])
        values = {(i, j): share if rank[i] < rank[j] else 1 - share for i, j in pairs}
    else:
        raise ValueError(f"Unknown priority mode: {mode}")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError("Pair priorities must lie in [0, 1]")
    return values


def make_controller(common, world, count, options, drive_overrides=None, *, pose_error_bounds=(0.0, 0.0)):
    common = apply_clearance_budget(common)
    clearance = resolve_clearance_budget(common)
    shape = Rectangle(**common.get("shape", {}))
    overrides = drive_overrides or [None] * count
    if len(overrides) != count:
        raise ValueError("One drive override (or null) is required per robot")
    drives = [
        DifferentialDrive(DriveParameters(**{**common.get("drive", {}), **(extra or {})}))
        for extra in overrides
    ]
    braking, extra = controller_factors(options, BrakingParameters(**common.get("braking", {})))
    kind = options.get("controller", "rectangle")
    filter_type = (
        _lazy_planner_types(kind)[0]
        if kind in PLANNERS
        else LINEAR_HOCBF_FILTERS.get(kind, DistributedSafetyFilter)
    )
    if kind == "rectangle":
        extra["pose_error_bounds"] = pose_error_bounds
        # Missing keys belong to the archived pre-rollback method declaration;
        # this preference now affects only static obstacle branches.
        extra["prefer_sat"] = options.get("prefer_sat", False)
        extra["wall_sampling"] = WallSamplingParameters(
            dt=common.get("stopping", {}).get("dt", 0.02),
            substeps=common.get("safety_substeps", 10),
            reserve=clearance.wall_sampling_reserve_m,
            state_assertions_in_qp=options.get("wall_state_assertions_in_qp", True),
        )
        if options.get("sampled_separation", False):
            extra["pair_sampling_reserve"] = clearance.pair_sampling_reserve_m
        if "admission" in options:
            extra["neighbor_radius"] = options["admission"]["neighbor_radius"]
        elif "neighbor_radius" in options:
            extra["neighbor_radius"] = options["neighbor_radius"]
    return filter_type(
        world,
        [shape] * count,
        drives,
        geometry=GeometryParameters(**common.get("geometry", {})),
        braking=braking,
        parallel=ParallelParameters(**common.get("parallel", {})),
        stopping=StoppingParameters(**common.get("stopping", {})),
        qp=QPParameters(**common.get("qp", {})),
        robustness=RobustnessBounds(**common.get("robustness", {})),
        capability_projection=options.get("capability_projection", True),
        configuration_version=common.get("configuration_version", 0),
        **extra,
    )


def base_braking(braking):
    """Shared braking fields only; a declared k1 lives in the method, not in common."""
    return {key: value for key, value in asdict(braking).items() if key != "k1"}


def setup(configuration):
    """Validate and expand one trial; returns (config, controller, nominal, options)."""
    config = deepcopy(configuration)
    config["common"] = apply_clearance_budget(config["common"])
    common, scene, method = config["common"], config["scenario"], config["method"]
    options = method_options(method)
    if "terminal_drift_share" in options:
        scene["terminal_recovery"] = {
            **scene.get("terminal_recovery", {}),
            "interior_drift_share": options["terminal_drift_share"],
        }
    if "terminal_feasible_braking" in options:
        scene["terminal_recovery"] = {
            **scene.get("terminal_recovery", {}),
            "feasible_braking": options["terminal_feasible_braking"],
        }
    if "terminal_finite_inward_stop_target" in options:
        scene["terminal_recovery"] = {
            **scene.get("terminal_recovery", {}),
            "finite_inward_stop_target": options["terminal_finite_inward_stop_target"],
        }
    if "terminal_reference_stop_release" in options:
        scene["terminal_recovery"] = {
            **scene.get("terminal_recovery", {}),
            "reference_stop_release": options["terminal_reference_stop_release"],
        }
    configure_recovery(scene, enabled=options.get("terminal_recovery"))
    initial, goals = np.asarray(scene["initial_states"]), np.asarray(scene["goals"])
    count = len(initial)
    if (
        count < 2
        or initial.shape != (count, 5)
        or goals.shape != (count, 3)
        or not np.isfinite(initial).all()
        or not np.isfinite(goals).all()
    ):
        raise ValueError("A fleet needs at least two finite states and one goal pose each")
    routes = scene.get("routes")
    if routes is not None:
        switch = scene.get("waypoint_switch_m")
        if (
            len(routes) != count
            or any(np.asarray(r, dtype=float).reshape(-1, 2).shape != (len(r), 2) for r in routes)
            or not all(np.isfinite(np.asarray(r, dtype=float)).all() for r in routes)
            or not isinstance(switch, (int, float))
            or not math.isfinite(switch)
            or switch <= 0
        ):
            raise ValueError("Routes need finite waypoint lists per robot and a switch distance")
    lanes = scene.get("route_lanes")
    if lanes is not None:
        classes = scene.get("route_classes")
        if (
            routes is None
            or set(lanes) != {"narrow_offset", "wide_offset", "ramp_m", "wide_circulation"}
            or type(lanes["wide_circulation"]) is not bool
            or not all(
                type(lanes[k]) in (int, float) and math.isfinite(lanes[k]) and lanes[k] > 0
                for k in ("narrow_offset", "wide_offset", "ramp_m")
            )
            or classes is None
            or len(classes) != count
            or any(
                len(c) != len(r) + 1 or not set(c) <= {"narrow", "wide"}
                for c, r in zip(classes, routes, strict=True)
            )
        ):
            raise ValueError("Route lanes need routes, segment classes and positive offsets")
    if scene.get("early_stop") == "exact_guard_fixed_point":
        scene["early_stop"] = "exact_fixed_point"
    if scene.get("early_stop", "none") not in ("none", "exact_fixed_point"):
        raise ValueError("Unknown early-stop rule")
    if scene.get("trace", "full") not in TRACE_MODES:
        raise ValueError("Unknown trace mode")
    world = build_world(scene["world"])
    observation = config.get("observation", {})
    controller = make_controller(common, world, count, options, scene.get("drive_overrides"),
        pose_error_bounds=(observation.get("position_error_m", 0.0), observation.get("yaw_error_rad", 0.0)))
    if "single_factor_diagnostics" in common:
        if type(common["single_factor_diagnostics"]) is not bool:
            raise ValueError("single_factor_diagnostics must be boolean")
        if common["single_factor_diagnostics"] and options.get("controller", "rectangle") != "rectangle":
            raise ValueError("Single-factor diagnostics require the rectangle controller")
        controller.collect_factor_diagnostics = common["single_factor_diagnostics"]
    if options.get("terminal_reference_stop_release", False) and options.get("controller", "rectangle") in LINEAR_HOCBF_FILTERS:
        # The native inherited filter validates this same-source synchronous
        # hold. Its constraints, responsibility and per-robot QP are unchanged.
        controller._shared_reference_stop_execution = True
    if type(scene.get("review_metrics", False)) is not bool:
        raise ValueError("review_metrics must be boolean")
    controller.profile_stages = scene.get("review_metrics", False)
    nominal = NominalParameters(**common.get("nominal", {}))
    # ``peer_circulation: false`` is a scene rule shared by every method (e.g. a
    # parked peer in another lane must not push the mover towards a wall).
    if not options["circulation"] or not scene.get("peer_circulation", True):
        nominal = NominalParameters(**{**asdict(nominal), "circulation_gain": 0.0})
    elif nominal.circulation_gain <= 0:
        raise ValueError("Circulation methods require a positive circulation gain")
    stop = controller.stopping
    substeps = common.get("safety_substeps", 10)
    if type(substeps) is not int or substeps < 1:
        raise ValueError("safety_substeps must be a positive integer")
    if not 0 < scene["cruise_speed"] <= stop.v_max:
        raise ValueError("Cruise speed must be positive and legal")
    for key in (
        "max_time",
        "stagnation_window_s",
        "stagnation_position_span_m",
        "stagnation_goal_progress_m",
    ):
        if not math.isfinite(scene[key]) or scene[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    intervals = scene["max_time"] / stop.dt
    if abs(intervals - round(intervals)) > 1e-8:
        raise ValueError("Horizon must be an integer number of control intervals")
    resolve_priorities(scene["priorities"], count)
    for key, value in (
        ("shape", controller.shapes[0]),
        ("drive", DriveParameters(**common.get("drive", {}))),
        ("geometry", controller.geometry),
        ("parallel", controller.parallel),
        ("stopping", stop),
        ("qp", controller.solver.parameters),
        ("robustness", controller.robustness),
        ("nominal", NominalParameters(**common.get("nominal", {}))),
    ):
        common[key] = asdict(value)
    common["braking"] = base_braking(controller.braking)
    common["safety_substeps"] = substeps
    # Optional audit requirement below the controller clearance: the controller
    # then carries a declared intersample reserve, the audit checks the task value.
    required = common.get("required_clearance_m")
    if required is not None and not (
        type(required) in (int, float)
        and 0
        <= required
        <= min(controller.geometry.pair_clearance, controller.geometry.wall_clearance)
    ):
        raise ValueError("required_clearance_m must lie in [0, controller clearances]")
    return config, controller, nominal, options


def fleet_nominal(
    controller,
    states,
    goals,
    modes,
    parameters,
    cruise_speed,
    pairs,
    guidance=None,
    *,
    route_tangent_circulation=False,
):
    """Goal tracking plus the pair circulation summed over all peers, no ID bias.

    With declared route lanes, ``guidance`` holds each robot's lane ray, which
    replaces the goal ray, and whether circulation is added on that segment.
    """
    circulate = [
        parameters.circulation_gain != 0 and (guidance is None or guidance[1][i])
        for i in range(len(states))
    ]
    if type(route_tangent_circulation) is not bool:
        raise ValueError("route_tangent_circulation must be boolean")
    if (
        acceleration.ENABLED
        and type(controller.geometry) is GeometryParameters
        and all(type(shape) is Rectangle for shape in controller.shapes)
        and all(
            type(drive) is DifferentialDrive and drive._custom_damping is None
            for drive in controller.drives
        )
    ):
        # These references depend on the shared geometry and nominal drive
        # model, independently of the controller's safety-row implementation.
        # Custom models retain the public Python reference and compensation.
        from ._jit_nominal import fleet_references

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
                for d in controller.drives
            ]
        )
        geometry = controller.geometry
        return fleet_references(
            np.array([s.as_array() for s in states]),
            np.asarray(goals, dtype=float),
            np.array([[s.half_length, s.half_width] for s in controller.shapes]),
            drives,
            np.asarray(circulate),
            np.empty((0, 2)) if guidance is None else np.asarray(guidance[0], dtype=float),
            np.array([m in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD) for m in modes]),
            np.array(
                [
                    parameters.speed_gain,
                    parameters.heading_gain,
                    parameters.omega_gain,
                    parameters.circulation_gain,
                    parameters.circulation_beta,
                    parameters.goal_position_tolerance,
                    APPROACH_GAIN,
                ]
            ),
            np.array(
                [
                    geometry.epsilon_d,
                    geometry.epsilon_s,
                    geometry.kappa,
                    geometry.pair_clearance,
                ]
            ),
            cruise_speed,
            controller.stopping.omega_max,
            route_tangent_circulation,
        )
    gaps = {
        (i, j): pair_geometry(
            states[i].q,
            states[j].q,
            controller.shapes[i],
            controller.shapes[j],
            controller.geometry,
        ).value
        for i, j in pairs
        if circulate[i] or circulate[j]
    }
    references, controls = [], []
    for i, (state, drive) in enumerate(zip(states, controller.drives, strict=True)):
        reference = nominal_reference(
            state,
            goals[i],
            cruise_speed,
            parameters,
            controller.stopping,
            neighbors=[
                (other, gaps[tuple(sorted((i, j)))]) for j, other in enumerate(states) if i != j
            ]
            if circulate[i]
            else [],
            circulate=circulate[i],
            route_direction=None if guidance is None else guidance[0][i],
            route_tangent_circulation=route_tangent_circulation,
        )
        if modes[i] in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_HOLD):
            reference = np.zeros(2)
        references.append(reference)
        controls.append(
            drive.raw_control(state.nu, nominal_net_acceleration(state, reference, parameters))
        )
    return np.asarray(controls), np.asarray(references)


def physical_interval(steps, world, shapes, pairs):
    """Explicit-vertex samples and continuous motion bounds on the actual NET hold."""
    dense = np.stack([step.states for step in steps])
    if acceleration.ENABLED and packed_clearance_map(world) is not None:
        common = steps[0].times
        if all(np.array_equal(step.times, common) for step in steps[1:]):
            values, wall, remainders = compiled_interval_minima(
                dense[None], float(np.max(np.diff(common))) / 2, world, shapes, oracle=True
            )
            # Callers may request a subset or a different pair order.
            canonical = pair_indices(len(shapes))
            selection = [canonical.index(pair) for pair in pairs]
            pair, wall, remainders = values[selection, 0], wall[0], remainders[0]
            first, second = np.asarray(pairs).T
            return {
                "pair_clearance": pair,
                "wall_clearance": wall,
                "pair_clearance_lower_bound": pair - (remainders[first] + remainders[second]),
                "wall_clearance_lower_bound": wall - remainders,
            }
    remainders = np.array(
        [
            np.max(abs(step.states[:, 3]) + shape.radius * abs(step.states[:, 4]))
            * np.max(np.diff(step.times))
            / 2
            for step, shape in zip(steps, shapes, strict=True)
        ]
    )
    first, second = np.asarray(pairs).T
    minima = pair_minima(list(dense[:, :, :3]), shapes, rectangle_distance)
    pair = np.array([minima[i, j] for i, j in pairs], dtype=float)
    wall = np.array(
        [
            np.min(world.wall_clearances(body[:, :3], shape))
            for body, shape in zip(dense, shapes, strict=True)
        ]
    )
    from .world import held_plane_clearance_bound

    wall_bounds = wall - remainders
    for i, (step, shape) in enumerate(zip(steps, shapes, strict=True)):
        plane_bound = held_plane_clearance_bound(step, world, shape)
        if plane_bound is not None:
            wall_bounds[i] = plane_bound
    return {
        "pair_clearance": pair,
        "wall_clearance": wall,
        "pair_clearance_lower_bound": pair - (remainders[first] + remainders[second]),
        "wall_clearance_lower_bound": wall_bounds,
    }


def allocation_values(snapshot, pairs, priorities):
    allocations = [snapshot.allocations[pair] for pair in pairs]
    gamma = np.array([a.gamma_i for a in allocations])
    lower = np.array([a.interval.lower for a in allocations])
    upper = np.array([a.interval.upper for a in allocations])
    feasible = np.array([a.interval.feasible for a in allocations])
    priority = np.array([priorities[pair] for pair in pairs])
    return {
        "gamma": gamma,
        "responsibility_bounds": np.column_stack((lower, upper)),
        "responsibility_feasible": feasible,
        "priority_outside_interval": feasible & ((priority < lower) | (priority > upper)),
        "capacities": np.array([[a.capacity_i, a.capacity_j] for a in allocations]),
        "pair_h": np.array([snapshot.pairs[pair].h for pair in pairs]),
        "pair_drift": np.array([snapshot.pairs[pair].drift for pair in pairs]),
    }


def minimum_residuals(snapshot, controls):
    from python_sim.core._constraint_rows import minimum_residuals as evaluate

    return evaluate(snapshot.rows, controls)


def step_minima(rows):
    """Per-step minimum of every row, as a compact trace stores it."""
    return {key: np.array([np.min(value)]) for key, value in rows.items()}


def compact_record(record, priorities):
    """One compact-trace step: row minima and the summed counts, no pair rows."""
    kept = {k: v for k, v in record.items() if k not in COMPACT_MINIMA + COMPACT_DROPPED}
    kept.update(step_minima({k: record[k] for k in COMPACT_MINIMA}))
    feasible = np.asarray(record["candidate_responsibility_feasible"], dtype=bool)
    gamma = np.asarray(record["candidate_gamma"], dtype=float)
    kept["candidate_empty_responsibility_count"] = int(np.sum(~feasible))
    kept["candidate_priority_outside_count"] = int(
        np.sum(record["candidate_priority_outside_interval"])
    )
    kept["candidate_changed_weight_count"] = int(np.sum(np.abs(gamma - priorities) > 1e-12))
    return kept


def assess_initial_backup(controller, states, priorities, substeps):
    """Return the joint stopping admission and an initial-rejection reason."""
    from python_sim.backup import BackupSupervisor, GuardUnavailable

    supervisor = BackupSupervisor(controller, substeps=substeps)
    try:
        admission = supervisor.arm(states, priorities=priorities)
        return admission, None
    except GuardUnavailable as error:
        if error.reason != "initial_backup_rejected" or error.admission is None:
            raise
        return error.admission, "initial_inadmissible"


def filter_cycle(
    controller, states, modes, raw, references, priorities, epoch, *, pair_axis_history=None,
    plant_observation=None,
) -> ControlDecision:
    """Apply the controller with this epoch's continuation/execution inputs."""
    extra = {}
    if getattr(controller, "pair_braking_continuation", False):
        from python_sim.core.execution_contract import SynchronousExecutionContract

        dt = controller.stopping.dt
        count = len(states)
        extra = {
            "pair_axis_history": pair_axis_history,
            "execution_contract": SynchronousExecutionContract(
                (epoch,) * count, (epoch * dt,) * count, (epoch * dt,) * count, (dt,) * count
            ),
        }
        if plant_observation is not None:
            extra["plant_observation"] = plant_observation.for_modes(modes)
    elif getattr(controller, "_shared_reference_stop_execution", False):
        if type(controller) not in (DiskHOCBF, PolyCBF):
            raise ValueError("Shared native reference execution requires an original Disk/Poly filter")
        from python_sim.core.execution_contract import SynchronousExecutionContract

        dt, count = controller.stopping.dt, len(states)
        contract = SynchronousExecutionContract(
            (epoch,) * count, (epoch * dt,) * count, (epoch * dt,) * count, (dt,) * count
        )
        if contract.validate(count, dt) != epoch:
            raise ValueError("Shared native reference execution epoch differs")
        extra["execution_contract"] = contract
    filtered = controller.filter(states, modes, raw, references, priorities, **extra)
    return ControlDecision(
        np.array([solution.control for solution in filtered.solutions]),
        tuple(modes),
        "qp",
        filtered,
        filtered,
    )


def _pose_observation_setup(config, controller):
    """Validate pose-only errors with exact velocities and synchronous NET holds."""
    if "observation" not in config:
        if "observation_seed" in config:
            raise ValueError("observation_seed requires an explicit pose-observation object")
        return None
    from .pose_observation import PoseObservationParameters

    parameters = PoseObservationParameters.from_mapping(config["observation"])
    if "admission" in config["method"]:
        raise ValueError("The admission initializer has no observed-pose route-anchor hook")
    seed = config.get("observation_seed")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Pose observations require an explicit nonnegative integer observation_seed")
    if any(
        type(drive) is not DifferentialDrive
        or drive._custom_damping is not None
        or np.any(drive.parameters.residual_bounds != 0.0)
        for drive in controller.drives
    ):
        raise ValueError("Pose observations require the original exact compensated NET plant")
    clearance = resolve_clearance_budget(config["common"])
    if not clearance.explicit:
        raise ValueError("Pose observations require an explicit clearance_budget with separate rho and reserves")
    if min(clearance.required_pair_m, clearance.required_wall_m) < 0.020:
        raise ValueError("Pose observations must retain the 20 mm true physical audit line")
    config["observation"] = asdict(parameters)
    config["observation_seed"] = int(seed)
    return parameters


def _pose_observation_record(ledger, nominal_net, actual_net, *, plant_qualification_available):
    """Keep recorder-only truth and input checks separate from the policy state."""
    return {
        "pose_source_states": ledger.source_states,
        "observed_states": ledger.observed_states,
        "pose_noise_increments": ledger.pose_noise_increments,
        "pose_source_epoch_ns": ledger.source_epoch_ns,
        "pose_source_clock_origin_ns": ledger.source_clock_origin_ns,
        "pose_noise_onset_epoch_ns": ledger.noise_onset_epoch_ns,
        "pose_source_seed": ledger.seed,
        "pose_source_robot_ids": ledger.robot_ids,
        "pose_source_age_s": 0.0,
        "pose_source_fresh": True,
        "pose_noise_active": ledger.active,
        "pose_effective_position_bounds_m": ledger.effective_position_bounds_m,
        "pose_effective_yaw_bounds_rad": ledger.effective_yaw_bounds_rad,
        "pose_velocity_errors_mps_radps": ledger.velocity_errors_mps_radps,
        "pose_required_hold_rho_m": ledger.required_hold_rho_m,
        "pose_configured_rho_m": ledger.configured_rho_m,
        "pose_hold_time_s": ledger.hold_time_s,
        "pose_nominal_speed_bounds_mps": ledger.nominal_speed_bounds_mps,
        "pose_static_far_uncovered_position_error_m": ledger.static_far_uncovered_position_error_m,
        "pose_qualification_frame": ledger.qualification_frame,
        "pose_exact_plant_hold_provenance_available": plant_qualification_available,
        "pose_nominal_net_accelerations": nominal_net,
        "pose_actual_net_matches_nominal": np.all(nominal_net == actual_net, axis=1),
    }


def run_trial(configuration, *, progress=None):
    config, controller, nominal, options = setup(configuration)
    observation_parameters = _pose_observation_setup(config, controller)
    common, scene = config["common"], config["scenario"]
    observation_clearances = None
    if observation_parameters is not None:
        from python_sim.core.clearance_budget import ClearanceBudget

        observation_clearances = ClearanceBudget(**common["clearance_budget"])
    count = len(scene["initial_states"])
    pairs = pair_indices(count)
    states = [State(*row) for row in scene["initial_states"]]
    goals, stop = np.asarray(scene["goals"]), controller.stopping
    recovery_parameters = configure_recovery(scene)
    recovery = (
        TerminalRecovery(recovery_parameters, count, stop.dt)
        if recovery_parameters.enabled
        else None
    )
    priorities = resolve_priorities(scene["priorities"], count)
    tolerance = stop_tolerance(config["method"])
    required_pair, required_wall = required_clearances(common)
    routes = scene.get("routes")
    lanes = scene.get("route_lanes") if options.get("route_lanes", True) else None
    route_index, starts = [0] * count, [s.q[:2].copy() for s in states]
    # An exact fixed point requires an unchanged physical state and unchanged
    # controller memory over the full stagnation window. Indexed pose draws
    # disable this time-independent shortcut below.
    fixed_point = recovery is None and scene.get("early_stop", "none") == "exact_fixed_point"
    if observation_parameters is not None and (
        observation_parameters.position_error_m or observation_parameters.yaw_error_rad
    ):
        # Future indexed draws (including a delayed onset) invalidate an exact
        # time-independent fixed-point shortcut. Keep the original horizon.
        fixed_point = False
    frozen_steps, frozen_needed, early_stop = 0, None, None
    if fixed_point:
        frozen_needed = round(scene["stagnation_window_s"] / stop.dt)
    history, records = [[s.as_array() for s in states]], []
    goal_events = []
    started = time.perf_counter()
    admission, failure = None, None
    initialization = 0.0
    braking = [False] * count
    compact = scene.get("trace", "full") == "compact"
    priority_row = np.array([priorities[pair] for pair in pairs])
    pair_axis_history = None
    control_frame_gc = ControlFrameGC()
    for k in range(round(scene["max_time"] / stop.dt)) if failure is None else ():
        with control_frame_gc:
            begin_step = time.perf_counter()
            if all(
                goal_satisfied(s, g, nominal, stop_tolerance=tolerance)
                for s, g in zip(states, goals, strict=True)
            ):
                break
            # Opt-in profiling keeps the archived trace schema unchanged. Includes
            # task guidance, nominal input, constraints, and QP/planning; excludes
            # plant integration, physical auditing and record serialization.
            profile_control_chain = scene.get("profile_control_chain", False)
            begin_control_chain = time.perf_counter() if profile_control_chain else None
            observed_states, observation_ledger = states, None
            if observation_parameters is not None:
                from .pose_observation import observe_pose_states

                observed_states, observation_ledger = observe_pose_states(
                    states, observation_parameters, seed=config["observation_seed"],
                    robot_ids=tuple(range(count)),
                    source_epoch_ns=(
                        observation_parameters.source_clock_origin_ns + round(k * stop.dt * 1e9)
                    ),
                    clearances=observation_clearances,
                    shape_radii_m=[shape.radius for shape in controller.shapes],
                    nominal_speed_bounds_mps=[max(stop.v_max, abs(stop.v_min))] * count,
                    hold_time_s=stop.dt,
                )
                if k == 0:
                    # The policy's route anchors come from its first observation.
                    starts = [state.q[:2].copy() for state in observed_states]
            targets = goals
            if routes is not None:
                targets, route_index = route_targets(
                    observed_states, goals, routes, route_index, starts, scene["waypoint_switch_m"]
                )
            modes = []
            for i, state in enumerate(observed_states):
                route_done = routes is None or route_index[i] == len(routes[i])
                if not braking[i] and route_done and goal_brake_ready(state, goals[i], nominal, stop):
                    braking[i] = True
                    goal_events.append({"robot": i, "time_s": k * stop.dt})
                modes.append(
                    MotionMode.YIELD_HOLD
                    if braking[i] and goal_satisfied(state, goals[i], nominal, stop_tolerance=tolerance)
                    else MotionMode.YIELD_BRAKE
                    if braking[i]
                    else MotionMode.CRUISE
                )
            guidance = None
            if lanes is not None:
                guidance = lane_directions(
                    observed_states,
                    goals,
                    routes,
                    scene["route_classes"],
                    route_index,
                    starts,
                    lanes,
                    nominal.lane_tracking_gain,
                )
            elif routes is None and type(controller.world) is CorridorWorld:
                guidance = straight_lane_guidance(observed_states, goals, nominal)
            raw, references = fleet_nominal(
                controller,
                observed_states,
                targets,
                modes,
                nominal,
                scene["cruise_speed"],
                pairs,
                guidance,
                route_tangent_circulation=options.get("route_tangent_circulation", False),
            )
            if options.get("terminal_capture", False):
                from .nominal import terminal_capture_reference

                for i, state in enumerate(observed_states):
                    if (routes is None or route_index[i] == len(routes[i])) and not braking[i]:
                        references[i] = terminal_capture_reference(
                            state,
                            goals[i],
                            references[i],
                            nominal,
                            stop,
                            radius=recovery_parameters.terminal_radius_m,
                        )
                        raw[i] = controller.drives[i].raw_control(
                            state.nu, nominal_net_acceleration(state, references[i], nominal)
                        )
            plant_observation = None
            if options.get("exact_hold_responsibility", False) and (
                observation_ledger is None or not observation_ledger.active
            ):
                from python_sim.core.exact_hold import F1PlantObservation
                from python_sim.core.execution_contract import SynchronousExecutionContract

                # This is the deterministic plant owner. Native sensor/quantizer
                # paths never synthesize this qualification from observed zeros.
                plant_observation = F1PlantObservation.capture(
                    controller, states, modes, epoch=k,
                    execution_contract=SynchronousExecutionContract(
                        (k,) * count, (k * stop.dt,) * count, (k * stop.dt,) * count, (stop.dt,) * count
                    ),
                )
            step_priorities, recovery_record = priorities, {}
            if recovery is not None:
                recovery_execution = {}
                if recovery_parameters.reference_stop_release:
                    from python_sim.core.execution_contract import SynchronousExecutionContract

                    recovery_execution["execution_contract"] = SynchronousExecutionContract(
                        (k,) * count, (k * stop.dt,) * count, (k * stop.dt,) * count, (stop.dt,) * count
                    )
                modes, references, raw, step_priorities, recovery_record = recovery.apply(
                    controller,
                    observed_states,
                    goals,
                    modes,
                    references,
                    raw,
                    priorities,
                    [routes is None or route_index[i] == len(routes[i]) for i in range(count)],
                    nominal,
                    k * stop.dt,
                    guarded=False,
                    pair_axis_history=pair_axis_history,
                    observation_epoch=k,
                    plant_observation=plant_observation,
                    **recovery_execution,
                )
            if hasattr(controller, "observe_task"):  # planner baselines see the same task
                controller.observe_task(
                    {
                        "goals": goals,
                        "targets": targets,
                        "guidance": guidance,
                        "routes": routes,
                        "route_classes": scene.get("route_classes"),
                        "route_index": list(route_index),
                        "starts": starts,
                        "lanes": lanes,
                        "switch_m": scene.get("waypoint_switch_m"),
                        "cruise_speed": scene["cruise_speed"],
                        "nominal": nominal,
                    }
                )
            begin_controller = time.perf_counter()
            decision = filter_cycle(
                controller,
                observed_states,
                modes,
                raw,
                references,
                step_priorities,
                k,
                pair_axis_history=pair_axis_history,
                plant_observation=plant_observation,
            )
            candidate, snapshot, controls = decision.filtered, decision.constraints, decision.controls
            continuation_record = {}
            if options.get("pair_braking_continuation", False):
                from python_sim.core.execution_contract import SynchronousExecutionContract
                from python_sim.core.pair_braking_continuation import certify_applied_continuation

                accepted = certify_applied_continuation(
                    controller,
                    snapshot,
                    observed_states,
                    controls,
                    decision.modes,
                    execution_contract=SynchronousExecutionContract(
                        (k,) * count, (k * stop.dt,) * count, (k * stop.dt,) * count, (stop.dt,) * count
                    ),
                )
                endpoint_choices = [snapshot.pair_cycle_certificates.get(pair) for pair in pairs]
                endpoints = [
                    None if choice is None else choice.endpoint_certificate
                    for choice in endpoint_choices
                ]
                continuation_record = {
                    "pair_endpoint_admitted": [
                        endpoint is not None and endpoint.admissible for endpoint in endpoints
                    ],
                    "pair_endpoint_initial_minimum_h_m": [
                        np.nan if endpoint is None else endpoint.minimum_initial_h
                        for endpoint in endpoints
                    ],
                    "pair_endpoint_initial_minimum_psi1_mps": [
                        np.nan if endpoint is None else endpoint.minimum_initial_psi
                        for endpoint in endpoints
                    ],
                    "pair_endpoint_position_remainder_rate": [
                        np.nan
                        if choice is None or not choice.certificate.rows
                        else choice.certificate.rows[0].remainder_rate
                        for choice in endpoint_choices
                    ],
                    "pair_endpoint_velocity_remainder_rate": [
                        np.nan if endpoint is None else endpoint.velocity_remainder_rate
                        for endpoint in endpoints
                    ],
                    "pair_endpoint_strengthened_rows": [
                        0
                        if endpoint is None
                        else sum(
                            row.allocation_row.required_acceleration
                            > row.period_row.required_acceleration
                            for row in endpoint.rows
                        )
                        for endpoint in endpoints
                    ],
                    "pair_endpoint_lower_bound_m": accepted.endpoint_h,
                    "pair_endpoint_velocity_lower_bound_mps": accepted.endpoint_d,
                    "pair_endpoint_psi1_lower_bound_mps": accepted.endpoint_psi,
                    "pair_endpoint_robust_minimum_residual": accepted.minimum_residual,
                    "pair_continuation_execution_certified": accepted.certified,
                    "pair_continuation_reasons": accepted.reasons,
                    "pair_continuation_axis_source": [
                        "unavailable" if choice is None else choice.axis_source
                        for choice in endpoint_choices
                    ],
                    "pair_continuation_history_status": snapshot.pair_observation_context.history_status,
                    "pair_continuation_observation_epoch": k,
                    "pair_continuation_history_committed": accepted.history is not None,
                    "pair_continuation_configuration_version": controller.configuration_version,
                    "pair_continuation_history_input_epoch": -1
                    if pair_axis_history is None
                    else pair_axis_history.target_epoch,
                    "pair_continuation_history_target_epoch": -1
                    if accepted.history is None
                    else accepted.history.target_epoch,
                }
            controller_seconds = time.perf_counter() - begin_controller
            control_chain_seconds = (
                time.perf_counter() - begin_control_chain if profile_control_chain else None
            )
        steps = [
            drive.step(state, u, stop.dt, common["safety_substeps"])
            for drive, state, u in zip(controller.drives, states, controls, strict=True)
        ]
        observation_record = {}
        if observation_ledger is not None:
            nominal_net = np.asarray([
                drive.net_acceleration(state, control)
                for drive, state, control in zip(controller.drives, observed_states, controls, strict=True)
            ])
            actual_net = np.asarray([step.net_acceleration for step in steps])
            observation_record = _pose_observation_record(
                observation_ledger, nominal_net, actual_net,
                plant_qualification_available=plant_observation is not None,
            )
        if options.get("pair_braking_continuation", False):
            # All candidate/prechecks used the same old history. Advance once
            # only after every simulated drive successfully applied the hold.
            pair_axis_history = (
                accepted.history
                if not observation_record
                or np.all(observation_record["pose_actual_net_matches_nominal"])
                else None
            )
            if observation_record and not np.all(observation_record["pose_actual_net_matches_nominal"]):
                continuation_record.update(
                    pair_continuation_execution_certified=[False] * len(pairs),
                    pair_continuation_reasons=[
                        "pose_raw_net_contract_violation" if reason == "accepted"
                        else reason + ";pose_raw_net_contract_violation"
                        for reason in accepted.reasons
                    ],
                    pair_continuation_history_committed=False,
                    pair_continuation_history_target_epoch=-1,
                )
        physical = physical_interval(steps, controller.world, controller.shapes, pairs)
        applied = allocation_values(snapshot, pairs, step_priorities)
        record = {
            **physical,
            **recovery_record,
            **continuation_record,
            "controls": controls,
            "net_accelerations": [s.net_acceleration for s in steps],
            "nominal_controls": raw,
            "references": references,
            "modes": [m.value for m in decision.modes],
            "requested_modes": [m.value for m in modes],
            "control_source": decision.source,
            "gamma": applied["gamma"],
            "pair_h": applied["pair_h"],
            "wall_h": snapshot.minimum_wall_h,
            "applied_minimum_residual": minimum_residuals(snapshot, controls),
            "qp_seconds": candidate.solve_seconds,
            "controller_seconds": controller_seconds,
        }
        if profile_control_chain:
            record["control_chain_seconds"] = control_chain_seconds
        if common.get("single_factor_diagnostics", False):
            from python_sim.core.single_factor_diagnostics import record_applied_input

            diagnostics = deepcopy(snapshot.single_factor_diagnostics)
            if diagnostics is None:
                raise ValueError("Enabled single-factor diagnostics require an actual per-step collector")
            record_applied_input(
                diagnostics, controls, np.asarray([step.net_acceleration for step in steps]),
                decision.source, truth_states=[state.as_array() for state in states],
                observed_states=[state.as_array() for state in observed_states],
            )
            record["single_factor_diagnostics"] = json.dumps(
                diagnostics, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                default=_json_default, allow_nan=False,
            )
        if options.get("exact_hold_responsibility", False):
            from python_sim.core.exact_hold import exact_hold_record

            record.update(exact_hold_record(snapshot, pairs))
        if "wall_state_assertions_in_qp" in options:
            record["wall_cycle_budget_m"] = snapshot.wall_cycle_lower_bound
            record["wall_start_budget_mps"] = snapshot.wall_start_budget
        if scene.get("review_metrics", False):
            from python_sim.core._constraint_rows import row_arrays, row_families

            record["assembled_row_counts"] = [len(rows) for rows in snapshot.rows]
            record["selected_branch_labels"] = [
                snapshot.selected_branches.get(pair, "unavailable") for pair in pairs
            ]
            record.update(snapshot.stage_seconds)
            if controller.sampled_separation:
                cycle_axes = np.full((len(pairs), 2), np.nan)
                cycle_admitted = np.zeros(len(pairs), dtype=bool)
                cycle_lower, cycle_residual = (
                    np.full(len(pairs), np.nan),
                    np.full(len(pairs), np.nan),
                )
                cycle_margins = np.array(
                    [
                        controller.robustness.margin(
                            box, controller.stopping.dt, fixed_k2=controller.braking.k2
                        )
                        for box in snapshot.boxes
                    ]
                )
                static_cycle_margins = np.array(
                    [
                        controller.robustness.margin(
                            box, controller.stopping.dt, fixed_k2=controller.braking.k2, share=1
                        )
                        for box in snapshot.boxes
                    ]
                )
                for number, pair in enumerate(pairs):
                    choice = snapshot.pair_cycle_certificates.get(pair)
                    if choice is None:
                        continue
                    certificate = choice.certificate
                    cycle_axes[number] = certificate.axis
                    cycle_admitted[number] = choice.admitted
                    if certificate.admissible:
                        joint = controls[list(pair)]
                        # Gap above the protected clearance; the audit keeps its
                        # original physical distances and independent 20 mm line.
                        cycle_lower[number] = certificate.minimum_cycle_lower_bound(joint)
                        cycle_residual[number] = min(
                            row.residual(joint) for row in certificate.rows
                        )
                record["selected_cycle_axes"] = cycle_axes
                record["pair_cycle_admitted"] = cycle_admitted
                record["pair_cycle_lower_bound_m"] = cycle_lower
                record["pair_cycle_minimum_residual"] = cycle_residual
                if controller.pair_frozen_axis_recovery:
                    attempted = np.zeros(len(pairs), dtype=bool)
                    accepted = np.zeros(len(pairs), dtype=bool)
                    axis_trials = np.zeros(len(pairs), dtype=int)
                    state_rejections = np.zeros(len(pairs), dtype=int)
                    order_attempts = np.zeros(len(pairs), dtype=int)
                    order_blocker = np.full(len(pairs), -1, dtype=int)
                    group_order = np.full((len(pairs), 32), -1, dtype=int)
                    order_accepted = np.zeros(len(pairs), dtype=bool)
                    order_axis_attempts = np.zeros(len(pairs), dtype=int)
                    order_blockers = np.full((len(pairs), 32), -1, dtype=int)
                    order_terminal_blocker = np.full(len(pairs), -1, dtype=int)
                    order_stop_reason = np.full(len(pairs), "not_attempted", dtype="U32")
                    for number, pair in enumerate(pairs):
                        pair_choice = snapshot.pair_recovery_choices.get(pair)
                        if pair_choice is not None:
                            attempted[number] = True
                            accepted[number] = pair_choice.admitted
                            axis_trials[number] = pair_choice.axis_trials
                            state_rejections[number] = pair_choice.state_rejections
                            order_attempts[number] = pair_choice.group_order_attempts
                            order_blocker[number] = pair_choice.group_order_blocker
                            if pair_choice.group_order:
                                group_order[number] = pair_choice.group_order
                            order_accepted[number] = pair_choice.group_order_accepted
                            order_axis_attempts[number] = pair_choice.group_order_axis_attempts
                            blockers = pair_choice.group_order_blockers
                            order_blockers[number, : len(blockers)] = blockers
                            order_terminal_blocker[number] = (
                                pair_choice.group_order_terminal_blocker
                            )
                            order_stop_reason[number] = pair_choice.group_order_stop_reason
                    record["pair_recovery_attempted"] = attempted
                    record["pair_recovery_accepted"] = accepted
                    record["pair_recovery_axis_trials"] = axis_trials
                    record["pair_recovery_state_rejections"] = state_rejections
                    if controller.pair_braking_continuation:
                        record["pair_group_order_attempts"] = order_attempts
                        record["pair_group_order_blocker"] = order_blocker
                        record["pair_group_order"] = group_order
                        record["pair_group_order_accepted"] = order_accepted
                        record["pair_group_order_axis_attempts"] = order_axis_attempts
                        record["pair_group_order_blockers"] = order_blockers
                        record["pair_group_order_terminal_blocker"] = order_terminal_blocker
                        record["pair_group_order_stop_reason"] = order_stop_reason
                robust_pair_residual = np.array(
                    [
                        cycle_residual[number] - np.sum(cycle_margins[list(pair)])
                        for number, pair in enumerate(pairs)
                    ]
                )
                record["pair_cycle_robust_minimum_residual"] = robust_pair_residual
                record["common_feasible"] = snapshot.common_feasible
                record["static_support_nonempty"] = snapshot.static_support_nonempty
                final_support = np.array(
                    [
                        cycle_admitted[number] and np.all(snapshot.common_feasible[list(pair)])
                        for number, pair in enumerate(pairs)
                    ],
                    dtype=bool,
                )
                tier_one = np.array(
                    [
                        candidate.solutions[i].tier == 1
                        and np.array_equal(candidate.solutions[i].control, controls[i])
                        for i in range(count)
                    ]
                )
                record["pair_cycle_accepted_on_final_support"] = final_support
                # Convert the declared distance rounding allowance over the
                # hold into acceleration-row units (m/s^2).
                residual_tolerance = 2e-12 / controller.stopping.dt**2
                record["pair_cycle_execution_certified"] = np.array(
                    [
                        final_support[number]
                        and np.all(tier_one[list(pair)])
                        and cycle_lower[number] >= -1e-12
                        and robust_pair_residual[number] >= -residual_tolerance
                        for number, pair in enumerate(pairs)
                    ],
                    dtype=bool,
                )
                static_lower = np.full(count, np.inf)
                static_residual = np.full(count, np.inf)
                static_admitted = np.ones(count, dtype=bool)
                for (i, _), choice in snapshot.static_cycle_certificates.items():
                    static_admitted[i] &= choice.admitted
                    certificate = choice.certificate
                    if certificate.admissible:
                        joint = np.vstack((controls[i], np.zeros(2)))
                        static_lower[i] = min(
                            static_lower[i], certificate.minimum_cycle_lower_bound(joint)
                        )
                        static_residual[i] = min(
                            static_residual[i],
                            min(row.residual(joint) for row in certificate.rows)
                            - static_cycle_margins[i],
                        )
                    else:
                        static_lower[i] = np.nan
                        static_residual[i] = np.nan
                inactive_certified = np.ones(count, dtype=bool)
                if (
                    controller.static_distance_parameters is not None
                    and snapshot.static_distance_selection is not None
                ):
                    from python_sim.core.static_distance_filter import (
                        certify_inactive_static,
                        static_coverage_complete,
                    )

                    selection = snapshot.static_distance_selection
                    inactive_certified = certify_inactive_static(
                        controller, snapshot, observed_states, decision.modes, controls
                    )
                    complete_coverage = static_coverage_complete(controller, snapshot, count)
                    inactive_certified &= complete_coverage
                    inactive_shape = (count, len(controller.obstacles))
                    inactive_lower = np.zeros(inactive_shape)
                    inactive_psi = np.zeros(inactive_shape)
                    obstacle_numbers = {
                        obstacle.label: number
                        for number, obstacle in enumerate(controller.obstacles)
                    }
                    for (i, label), certificate in snapshot.inactive_static_certificates.items():
                        number = obstacle_numbers[label]
                        inactive_lower[i, number] = certificate.minimum_cycle_lower_bound_m
                        inactive_psi[i, number] = certificate.minimum_psi_lower_bound_mps
                        static_lower[i] = min(
                            static_lower[i], certificate.minimum_cycle_lower_bound_m
                        )
                        static_admitted[i] &= certificate.admissible
                    record.update(
                        static_distance_obstacle_labels=np.asarray(
                            selection.obstacle_labels, dtype=str
                        ),
                        static_distance_active_mask=selection.active_mask,
                        static_distance_center_distances_m=selection.center_distances_m,
                        static_distance_effective_ranges_m=selection.effective_ranges_m,
                        static_distance_configured_range_m=selection.parameters.range_m,
                        static_distance_position_transport_bounds_m=(
                            selection.position_transport_bounds_m
                        ),
                        static_distance_held_center_motion_bounds_m=(
                            selection.held_center_motion_bounds_m
                        ),
                        static_distance_corner_speed_bounds_mps=selection.corner_speed_bounds_mps,
                        static_distance_braking_gap_bounds_m=selection.braking_gap_bounds_m,
                        static_inactive_cycle_lower_bound_m=inactive_lower,
                        static_inactive_psi_lower_bound_mps=inactive_psi,
                        static_inactive_execution_certified=inactive_certified,
                        static_entity_coverage_complete=np.full(
                            count, complete_coverage, dtype=bool
                        ),
                        static_full_period_entity_count=np.array(
                            [
                                sum(robot == i for robot, _ in snapshot.static_cycle_certificates)
                                for i in range(count)
                            ],
                            dtype=int,
                        ),
                        static_inactive_entity_count=np.sum(~selection.active_mask, axis=1),
                    )
                record["static_cycle_lower_bound_m"] = static_lower
                record["static_cycle_admitted"] = static_admitted
                record["static_cycle_robust_minimum_residual"] = static_residual
                record["static_cycle_execution_certified"] = (
                    static_admitted
                    & snapshot.common_feasible
                    & tier_one
                    & (static_lower >= -1e-12)
                    & (static_residual >= -residual_tolerance)
                    & inactive_certified
                )
                if controller.static_frozen_axis_recovery:
                    obstacles_by_label = {
                        obstacle.label: number
                        for number, obstacle in enumerate(controller.obstacles)
                    }
                    static_shape = (count, len(controller.obstacles))
                    attempted = np.zeros(static_shape, dtype=bool)
                    accepted = np.zeros(static_shape, dtype=bool)
                    axis_trials = np.zeros(static_shape, dtype=int)
                    state_rejections = np.zeros(static_shape, dtype=int)
                    selected_axis = np.full((*static_shape, 2), np.nan)
                    for (robot, label), static_choice in snapshot.static_recovery_choices.items():
                        position = robot, obstacles_by_label[label]
                        attempted[position] = True
                        accepted[position] = static_choice.admitted
                        axis_trials[position] = static_choice.axis_trials
                        state_rejections[position] = static_choice.state_rejections
                        if static_choice.admitted:
                            selected_axis[position] = static_choice.cycle.certificate.axis
                    record["static_recovery_obstacle_labels"] = list(obstacles_by_label)
                    record["static_recovery_attempted"] = attempted
                    record["static_recovery_accepted"] = accepted
                    record["static_recovery_axis_trials"] = axis_trials
                    record["static_recovery_state_rejections"] = state_rejections
                    record["static_recovery_selected_axis"] = selected_axis
            # Native diagnostics remain separate from a predeclared normalized
            # residual. One native row unit is the scale floor.
            native, normalized = [], []
            for rows, u, box in zip(snapshot.rows, controls, snapshot.boxes, strict=True):
                normal, offset = row_arrays(rows)
                families = np.asarray(row_families(rows), dtype=str)
                violation = np.maximum(0, -(normal @ u + offset))
                scale = np.maximum(
                    1,
                    np.maximum(
                        abs(offset), abs(normal) @ np.maximum(abs(box.lower), abs(box.upper))
                    ),
                )
                native.append(
                    [
                        float(np.max(violation[families == f], initial=0))
                        for f in ("wall", "vehicle", "parallel", "velocity")
                    ]
                )
                normalized.append(
                    [
                        float(np.max((violation / scale)[families == f], initial=0))
                        for f in ("wall", "vehicle", "parallel", "velocity")
                    ]
                )
            record["affine_family_violation"] = native
            record["affine_family_normalized_violation"] = normalized
        if (
            scene.get("review_metrics", False)
            and options.get("controller") == "dmpc"
            and isinstance(controller, _lazy_planner_types("dmpc")[0])
        ):
            from python_sim.baselines.dmpc import RESIDUAL_CATEGORIES

            record["dmpc_replanning"] = controller.replanning
            record["dmpc_round_seconds"] = controller.replanning_seconds
            record["dmpc_attempted_residuals"] = [
                [np.nan] * len(RESIDUAL_CATEGORIES)
                if d is None
                else [d["attempted"][key] for key in RESIDUAL_CATEGORIES]
                for d in controller.diagnostics
            ]
            record["dmpc_applied_residuals"] = [
                [np.nan] * len(RESIDUAL_CATEGORIES)
                if d is None
                else [d["applied"][key] for key in RESIDUAL_CATEGORIES]
                for d in controller.diagnostics
            ]
            record["dmpc_solver_status"] = [
                "not_solved" if d is None else d["status"] for d in controller.diagnostics
            ]
        if routes is not None:
            record["route_index"] = list(route_index)
        values = allocation_values(candidate, pairs, step_priorities)
        candidate_controls = np.array([s.control for s in candidate.solutions])
        record.update(
            candidate_controls=candidate_controls,
            candidate_tiers=[s.tier for s in candidate.solutions],
            candidate_max_slack=[s.maximum_slack for s in candidate.solutions],
            candidate_minimum_residual=minimum_residuals(candidate, candidate_controls),
            candidate_gamma=values["gamma"],
            candidate_responsibility_bounds=values["responsibility_bounds"],
            candidate_responsibility_feasible=values["responsibility_feasible"],
            candidate_priority_outside_interval=values["priority_outside_interval"],
            candidate_capacities=values["capacities"],
            candidate_pair_drift=values["pair_drift"],
        )
        states = [step.state for step in steps]
        history.append([s.as_array() for s in states])
        record["step_seconds"] = time.perf_counter() - begin_step
        effective_row = (
            np.array([step_priorities[pair] for pair in pairs]) if recovery else priority_row
        )
        if observation_record and not np.all(observation_record["pose_actual_net_matches_nominal"]):
            for key in (
                "pair_cycle_execution_certified", "static_cycle_execution_certified",
                "static_inactive_execution_certified",
            ):
                if key in record:
                    record[key] = np.zeros_like(record[key], dtype=bool)
        saved_record = compact_record(record, effective_row) if compact else record
        if compact and (
            options.get("exact_hold_responsibility", False)
            or options.get("terminal_finite_inward_stop_target", False)
            or options.get("terminal_reference_stop_release", False)
        ):
            saved_record["net_accelerations"] = record["net_accelerations"]
        if observation_record:
            saved_record.update(observation_record)
            # Every noisy method, including native baselines, records the same
            # actual held NET for the independent physical input audit.
            saved_record["net_accelerations"] = record["net_accelerations"]
        if "single_factor_diagnostics" in record:
            saved_record["single_factor_diagnostics"] = record["single_factor_diagnostics"]
        records.append(saved_record)
        if observation_record and not np.all(observation_record["pose_actual_net_matches_nominal"]):
            failure = "pose_raw_net_contract_violation"
            break
        if min(np.min(physical["pair_clearance"]), np.min(physical["wall_clearance"])) < 0:
            failure = "physical_collision"
            break
        if (
            min(
                np.min(physical["pair_clearance_lower_bound"]) - required_pair,
                np.min(physical["wall_clearance_lower_bound"]) - required_wall,
            )
            < -1e-12
        ):
            failure = "clearance_not_certified"
            break
        if fixed_point:
            unchanged = decision.source == "qp"
            unchanged = unchanged and np.array_equal(history[-1], history[-2])
            # A planner with memory (DMPC plans) must repeat it as well.
            unchanged = unchanged and getattr(controller, "memory_unchanged", True)
            frozen_steps = frozen_steps + 1 if unchanged else 0
            if frozen_steps >= frozen_needed:
                early_stop = {"rule": "exact_fixed_point", "time_s": (k + 1) * stop.dt}
                break
        if progress is not None and k % 500 == 0:
            progress(k * stop.dt, states, decision.source)
    arrays = {key: np.asarray([r[key] for r in records]) for key in records[0]} if records else {}
    arrays.update(
        states=np.asarray(history),
        times=np.arange(len(history)) * stop.dt,
        pair_indices=np.asarray(pairs, dtype=int).reshape(-1, 2),
        priorities=np.array([priorities[pair] for pair in pairs]),
    )
    arrays["goal_remaining_m"] = np.linalg.norm(
        arrays["states"][:, :, :2] - goals[None, :, :2], axis=-1
    )
    terminal_observed_states, terminal_observation_ledger = None, None
    if observation_parameters is not None:
        from .pose_observation import observe_pose_states

        # The simulator's shared true-goal evaluator decides task completion
        # at the loop boundary. Record the independent fresh terminal sensor
        # frame even when that evaluator stops before another policy call.
        terminal_observed_states, terminal_observation_ledger = observe_pose_states(
            states, observation_parameters, seed=config["observation_seed"],
            robot_ids=tuple(range(count)),
            source_epoch_ns=(
                observation_parameters.source_clock_origin_ns + round(len(records) * stop.dt * 1e9)
            ),
            clearances=observation_clearances,
            shape_radii_m=[shape.radius for shape in controller.shapes],
            nominal_speed_bounds_mps=[max(stop.v_max, abs(stop.v_min))] * count,
            hold_time_s=stop.dt,
        )
        arrays.update(
            pose_terminal_source_states=terminal_observation_ledger.source_states,
            pose_terminal_observed_states=terminal_observation_ledger.observed_states,
            pose_terminal_noise_increments=terminal_observation_ledger.pose_noise_increments,
            pose_terminal_source_epoch_ns=np.asarray(terminal_observation_ledger.source_epoch_ns),
        )
    if admission is not None:
        arrays.update({"initial_backup_" + k: v for k, v in admission.arrays.items()})
    summary = summarize(
        arrays,
        config,
        None if admission is None else admission.summary(),
        failure,
        time.perf_counter() - started,
        initialization,
    )
    summary["goal_braking_events"] = goal_events
    if "single_factor_diagnostics" in common:
        summary["single_factor_diagnostics"] = common["single_factor_diagnostics"]
    if observation_parameters is not None:
        summary["pose_observation"] = {
            "noise_mode": observation_parameters.noise_mode,
            "source_seed": config["observation_seed"],
            "source_clock_origin_ns": observation_parameters.source_clock_origin_ns,
            "position_error_bound_m": observation_parameters.position_error_m,
            "yaw_error_bound_rad": observation_parameters.yaw_error_rad,
            "active_source_steps": int(np.sum(arrays.get("pose_noise_active", []))),
            "truth_trajectory_key": "states",
            "observed_policy_state_key": "observed_states",
            "qualification_frame": "observed_nominal_current_epoch",
            "true_goal_and_full_map_audit": True,
            "actual_net_matches_observed_nominal": bool(np.all(
                arrays.get("pose_actual_net_matches_nominal", np.ones((0, count), dtype=bool))
            )),
            "configured_rho_m": resolve_clearance_budget(common).rho_m,
            "maximum_required_hold_rho_m": (
                float(np.max(arrays["pose_required_hold_rho_m"])) if records else 0.0
            ),
            "termination_evaluator": "shared_external_true_goal_and_physical_oracle",
            "terminal_source_epoch_ns": terminal_observation_ledger.source_epoch_ns,
            "terminal_true_goals_reached": summary["goals_reached"],
            "terminal_observed_goals_reached": [
                bool(goal_satisfied(state, goal, nominal, stop_tolerance=tolerance))
                for state, goal in zip(terminal_observed_states, goals, strict=True)
            ],
            "terminal_observation_policy_calls": 0,
        }
        summary["pose_observation"]["true_observed_terminal_goal_agreement"] = (
            summary["pose_observation"]["terminal_true_goals_reached"]
            == summary["pose_observation"]["terminal_observed_goals_reached"]
        )
    if fixed_point:
        summary["early_stop"] = early_stop
    return ExperimentResult(summary, arrays, config)


def required_clearances(common):
    """Audited (pair, wall) clearance: the controller's unless a task value is declared."""
    clearance = resolve_clearance_budget(common)
    return clearance.required_pair_m, clearance.required_wall_m


def summarize(arrays, config, initial_admission, failure, runtime, initialization):
    a, common, scene = arrays, config["common"], config["scenario"]
    n, count = len(a["times"]) - 1, len(scene["initial_states"])
    nominal = NominalParameters(**common["nominal"])
    tolerance = stop_tolerance(config["method"])
    reached = [
        bool(goal_satisfied(State(*s), g, nominal, stop_tolerance=tolerance))
        for s, g in zip(a["states"][-1], scene["goals"], strict=True)
    ]
    pair_bound = float(np.min(a["pair_clearance_lower_bound"])) if n else None
    wall_bound = float(np.min(a["wall_clearance_lower_bound"])) if n else None
    required_pair, required_wall = required_clearances(common)
    geometric = bool(n and pair_bound >= required_pair and wall_bound >= required_wall)
    success = geometric and all(reached) and failure is None
    start = int(np.searchsorted(a["times"], max(0, a["times"][-1] - scene["stagnation_window_s"])))
    span = float(np.max(np.linalg.norm(np.ptp(a["states"][start:, :, :2], axis=0), axis=-1)))
    progress = float(np.sum(a["goal_remaining_m"][start] - a["goal_remaining_m"][-1]))
    # An exact fixed point (``early_stop``) holds this state until the horizon.
    fixed = scene.get("early_stop", "none") != "none" and a["times"][-1] < scene["max_time"]
    stagnant = bool(
        not all(reached)
        and failure is None
        and (fixed or a["times"][-1] >= scene["max_time"])
        and a["times"][-1] >= scene["stagnation_window_s"]
        and span <= scene["stagnation_position_span_m"]
        and abs(progress) <= scene["stagnation_goal_progress_m"]
    )
    termination = failure or (
        "goals_reached" if success else "stagnation" if stagnant else "time_limit"
    )
    tiers = a["candidate_tiers"] if n else np.zeros((0, count))
    priorities = a["priorities"]
    if scene.get("trace", "full") == "compact":
        empty, outside, changed = (
            int(np.sum(a[key])) if n else 0
            for key in (
                "candidate_empty_responsibility_count",
                "candidate_priority_outside_count",
                "candidate_changed_weight_count",
            )
        )
    else:
        candidate_gamma = a["candidate_gamma"] if n else np.zeros((0, len(priorities)))
        empty = int(np.sum(~a["candidate_responsibility_feasible"])) if n else 0
        outside = int(np.sum(a["candidate_priority_outside_interval"])) if n else 0
        effective = (
            a["effective_priorities"]
            if n and "effective_priorities" in a
            else priorities[None, :]
        )
        changed = int(np.sum(np.abs(candidate_gamma - effective) > 1e-12))
    # Planner baselines have no affine rows: their residual is +inf, reported as None.
    residual = float(np.min(a["applied_minimum_residual"])) if n else None
    residual = residual if residual is None or math.isfinite(residual) else None
    result = {
        "schema_version": SCHEMA_VERSION,
        "experiment": scene["name"],
        "method": config["method"]["name"],
        "robot_count": count,
        "success": success,
        "failure": failure,
        "termination": termination,
        "goals_reached": reached,
        "robots_reached": int(sum(reached)),
        "final_goal_remaining_m": a["goal_remaining_m"][-1].tolist(),
        "simulated_time_s": float(a["times"][-1]),
        "control_steps": n,
        "horizon_s": scene["max_time"],
        "initial_backup_admission": initial_admission,
        "initial_backup_seconds": initialization,
        "runtime_s": runtime,
        "candidate_tier2_solves": int(np.sum(tiers == 2)),
        "candidate_maximum_safety_slack": float(np.nanmax(a["candidate_max_slack"]))
        if n
        else 0.0,
        "candidate_empty_responsibility_intervals": empty,
        "candidate_priority_outside_interval": outside,
        "candidate_projection_changed_weight": changed,
        "applied_minimum_constraint_residual": residual,
        "continuous_geometric_clearance_verified": geometric,
        "pair_clearance_lower_bound_m": pair_bound,
        "wall_clearance_lower_bound_m": wall_bound,
        "minimum_pair_distance_m": float(np.min(a["pair_clearance"])) if n else None,
        "minimum_wall_distance_m": float(np.min(a["wall_clearance"])) if n else None,
        "mean_speed_mps": float(np.mean(np.abs(a["states"][:, :, 3]))),
        "stagnation_observed": stagnant,
        "last_window_position_span_m": span,
        "last_window_goal_progress_m": progress,

    }
    for key in TIMING_ARRAYS:
        values = a[key][np.isfinite(a[key])] * 1000 if n else np.array([])
        result[key.replace("_seconds", "_ms")] = dict(
            zip(
                ("p50", "p95", "p99", "max"),
                np.percentile(values, [50, 95, 99, 100]).tolist() if values.size else [None] * 4,
                strict=True,
            )
        )
    result["controller_over_10ms"] = int(np.sum(a["controller_seconds"] > 0.01)) if n else 0
    if scene.get("terminal_recovery", {}).get("enabled", False):
        result["terminal_recovery"] = recovery_summary(a)
    return result


def comparable_summary(summary):
    """Everything in a trial summary that must replay exactly: no wall-clock data."""
    kept = json.loads(json.dumps(summary, default=_json_default))
    for key in TIMING_FIELDS:
        kept.pop(key, None)
    if kept.get("initial_backup_admission") is not None:
        kept["initial_backup_admission"].pop("assessment_seconds", None)
    return kept


def replay_trial(result):
    """Re-execute a saved trial and require identical non-timing arrays and summary."""
    replayed = run_trial(result.configuration)
    saved, fresh = result.arrays, replayed.arrays
    if set(saved) != set(fresh):
        raise ValueError("Replayed trace has different arrays")
    for key in saved:
        if key in (
            *TIMING_ARRAYS,
            *DIAGNOSTIC_TIMING_ARRAYS,
            *OPTIONAL_TIMING_ARRAYS,
            "control_chain_seconds",
        ):
            continue
        a, b = np.asarray(saved[key]), np.asarray(fresh[key])
        if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
            raise ValueError(f"Replay changed the layout of {key}")
        same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
        if not same:
            raise ValueError(f"Replay differs in {key}")
    saved, fresh = comparable_summary(result.summary), comparable_summary(replayed.summary)
    for key in fresh:  # a study adds its own identity fields, audited separately
        if saved.get(key) != fresh[key]:
            raise ValueError(f"Replay summary differs in {key}")
    return replayed
