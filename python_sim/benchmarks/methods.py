"""Current fleet presets: two main task references, three paper factors and baselines.

Historical combinations are data in configs/history, never generated at import.
A complete method declaration can also be passed directly to the runner.
"""

import json
from copy import deepcopy
from pathlib import Path

LINEAR_BARRIER = {"linear_barrier_k1": 2.0}
LINEAR_STOPPING = {"linear_stopping": {"gains": [4.0, 4.0], "stop_tolerance": 1e-3}}
SOFT_PENALTY = {"single_stage_penalty": 1e6}
SHARED_REFERENCE_AUXILIARIES = {
    "route_tangent_circulation": True,
    "terminal_capture": True,
    "terminal_recovery": True,
    "terminal_drift_share": False,
}

MAIN_METHODS = ("full_local_static_core", "full_local_static_local")
PAPER_ABLATIONS = (
    "local_static_without_nonrotating_core",
    "local_static_without_four_vertex_core",
    "local_static_without_static_support_core",
    "local_static_without_nonrotating_local",
    "local_static_without_four_vertex_local",
    "local_static_without_static_support_local",
)
BASELINE_METHODS = (
    "disk_hocbf",
    "poly_cbf",
    "nh_orca",
    "dmpc",
    "dmpc_core",
    "disk_hocbf_shared_reference_stop_terminal",
    "poly_cbf_shared_reference_stop_terminal",
)

_MAIN_CORE = {
    "capability_projection": True,
    "circulation": True,
    "static_capability_domain": True,
    "corner_wall_cbf": True,
    "keep_separation_branch": True,
    "prefer_sat": True,
    "wall_state_assertions_in_qp": False,
    "terminal_capture": True,
    "terminal_recovery": True,
    "terminal_drift_share": False,
    "sampled_separation": True,
    "terminal_feasible_braking": True,
    "static_frozen_axis_recovery": True,
    "pair_frozen_axis_recovery": True,
    "pair_braking_continuation": True,
    "terminal_finite_inward_stop_target": True,
    "terminal_reference_stop_release": True,
    "exact_hold_responsibility": True,
    "static_distance": {"range_m": 2.5},
}

_MAIN_LOCAL = {
    "capability_projection": True,
    "circulation": True,
    "static_capability_domain": True,
    "corner_wall_cbf": True,
    "keep_separation_branch": True,
    "prefer_sat": True,
    "wall_state_assertions_in_qp": False,
    "terminal_capture": True,
    "terminal_recovery": True,
    "terminal_drift_share": False,
    "sampled_separation": True,
    "route_tangent_circulation": True,
    "neighbor_radius": 4.0,
    "terminal_feasible_braking": True,
    "static_frozen_axis_recovery": True,
    "pair_frozen_axis_recovery": True,
    "pair_braking_continuation": True,
    "terminal_finite_inward_stop_target": True,
    "exact_hold_responsibility": True,
    "static_distance": {"range_m": 2.5},
}

METHODS = {
    "full_local_static_core": _MAIN_CORE,
    "full_local_static_local": _MAIN_LOCAL,
    "local_static_without_nonrotating_core": {
        **_MAIN_CORE,
        "nonrotating_braking_candidates": False,
    },
    "local_static_without_four_vertex_core": {**_MAIN_CORE, "four_vertex_wall_braking": False},
    "local_static_without_static_support_core": {**_MAIN_CORE, "static_capability_domain": False},
    "local_static_without_nonrotating_local": {
        **_MAIN_LOCAL,
        "nonrotating_braking_candidates": False,
    },
    "local_static_without_four_vertex_local": {**_MAIN_LOCAL, "four_vertex_wall_braking": False},
    "local_static_without_static_support_local": {**_MAIN_LOCAL, "static_capability_domain": False},
    "disk_hocbf": {
        "controller": "disk_hocbf",
        "linear_hocbf_k1": 2.0,
        "capability_projection": True,
        "circulation": True,
    },
    "poly_cbf": {
        "controller": "poly_cbf",
        "linear_hocbf_k1": 2.0,
        "capability_projection": False,
        "circulation": True,
    },
    "nh_orca": {
        "controller": "nh_orca",
        "orca": {
            "tracking_error": 0.05,
            "alignment_time": 0.5,
            "time_horizon": 5.0,
            "obstacle_time_horizon": 2.0,
            "max_speed": 0.6,
            "rays": 48,
        },
        "capability_projection": False,
        "circulation": False,
    },
    "dmpc": {
        "controller": "dmpc",
        "dmpc": {
            "planning_step": 0.1,
            "horizon_steps": 20,
            "neighbor_range": 4.0,
            "obstacle_range": 2.5,
            "pair_margin": 0.05,
            "static_margin": 0.03,
            "position_weight": 10.0,
            "heading_weight": 1.0,
            "speed_weight": 1.0,
            "terminal_weight": 50.0,
            "acceleration_weight": 0.1,
            "angular_acceleration_weight": 0.1,
            "tolerance": 1e-06,
            "acceptable_tolerance": 0.0001,
            "feasibility_tolerance": 1e-06,
            "max_iterations": 200,
        },
        "capability_projection": False,
        "circulation": False,
    },
    "dmpc_core": {
        "controller": "dmpc",
        "dmpc": {
            "planning_step": 0.1,
            "horizon_steps": 20,
            "neighbor_range": 4.0,
            "obstacle_range": 2.5,
            "pair_margin": 0.0,
            "static_margin": 0.0,
            "position_weight": 10.0,
            "heading_weight": 1.0,
            "speed_weight": 1.0,
            "terminal_weight": 50.0,
            "acceleration_weight": 0.1,
            "angular_acceleration_weight": 0.1,
            "tolerance": 1e-06,
            "acceptable_tolerance": 0.0001,
            "feasibility_tolerance": 1e-06,
            "max_iterations": 200,
        },
        "capability_projection": False,
        "circulation": False,
    },
    "disk_hocbf_shared_reference_stop_terminal": {
        "controller": "disk_hocbf",
        "linear_hocbf_k1": 2.0,
        "capability_projection": True,
        "circulation": True,
        "route_tangent_circulation": True,
        "terminal_capture": True,
        "terminal_recovery": True,
        "terminal_drift_share": False,
        "terminal_feasible_braking": True,
        "terminal_reference_stop_release": True,
        "terminal_finite_inward_stop_target": False,
    },
    "poly_cbf_shared_reference_stop_terminal": {
        "controller": "poly_cbf",
        "linear_hocbf_k1": 2.0,
        "capability_projection": False,
        "circulation": True,
        "route_tangent_circulation": True,
        "terminal_capture": True,
        "terminal_recovery": True,
        "terminal_drift_share": False,
        "terminal_feasible_braking": True,
        "terminal_reference_stop_release": True,
        "terminal_finite_inward_stop_target": False,
    },
}


METHOD_OPTION_KEYS = frozenset(
    (
        "capability_projection",
        "circulation",
        "controller",
        "corner_wall_cbf",
        "dmpc",
        "enforce_parallel",
        "exact_hold_responsibility",
        "four_vertex_wall_braking",
        "keep_separation_branch",
        "linear_barrier_k1",
        "linear_hocbf_k1",
        "linear_stopping",
        "neighbor_radius",
        "nonrotating_braking_candidates",
        "orca",
        "pair_braking_continuation",
        "pair_frozen_axis_recovery",
        "prefer_sat",
        "route_lanes",
        "route_tangent_circulation",
        "sampled_separation",
        "sampled_wall_braking",
        "single_stage_penalty",
        "static_capability_domain",
        "static_distance",
        "static_frozen_axis_recovery",
        "terminal_capture",
        "terminal_drift_share",
        "terminal_feasible_braking",
        "terminal_finite_inward_stop_target",
        "terminal_recovery",
        "terminal_reference_stop_release",
        "wall_state_assertions_in_qp",
        "whole_body_branches",
    )
)


def method_options(method, registry=None):
    """Resolve a named preset or return the explicit declaration for parameter validation."""
    if (
        not isinstance(method, dict)
        or not isinstance(method.get("name"), str)
        or not method["name"]
    ):
        raise ValueError("A method needs a nonempty name")
    name = method["name"]
    if set(method) == {"name"}:
        presets = METHODS if registry is None else registry
        if name not in presets:
            raise ValueError(f"Unknown method preset: {name}; provide a complete declaration")
        options = deepcopy(presets[name])
    else:
        options = {key: value for key, value in method.items() if key != "name"}
    # Old saved declarations may state that retired options were disabled.
    # They are not effective controller options; an enable request is rejected.
    if "successor_guard" in options and options.pop("successor_guard") is not False:
        raise ValueError("successor_guard is retired; use the original Git version for that policy")
    if "motion_coordination" in options and options.pop("motion_coordination") not in (False, None):
        raise ValueError("motion coordination is retired; use pre-cleanup Git history for that prototype")
    if "admission" in options and options.pop("admission") not in (False, None):
        raise ValueError("route admission is retired; use pre-cleanup Git history for that prototype")
    if unknown := set(options) - METHOD_OPTION_KEYS:
        raise ValueError(f"Unknown method options: {sorted(unknown)}")
    return deepcopy(options)


def declared_methods(protocol, *, names=None, default=None):
    """Read declarations explicitly selected by a protocol or its historical record."""
    names = protocol["methods"] if names is None else names
    if "method_record" in protocol:
        root = Path(__file__).resolve().parents[2]
        source = json.loads((root / protocol["method_record"]).read_text(encoding="utf-8"))[
            "methods"
        ]
    else:
        source = protocol.get("method_declarations", METHODS if default is None else default)
    if not isinstance(source, dict) or any(
        not isinstance(name, str) or name not in source for name in names
    ):
        raise ValueError("Protocol methods must have explicit declarations or current presets")
    if any(not isinstance(source[name], dict) for name in names):
        raise ValueError("Each method declaration must be a parameter dictionary")
    declarations = {name: deepcopy(source[name]) for name in names}
    if "method_record" in protocol:
        for declaration in declarations.values():
            declaration.pop("successor_guard", None)
    return declarations
