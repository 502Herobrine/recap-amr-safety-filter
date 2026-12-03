"""Compose frozen coefficients and solve one independent two-input QP per AMR.

All local problems use the same beginning-of-step observation. No robot is
integrated before its peer's constraints have been constructed and solved.
"""

from __future__ import annotations

import time
from collections.abc import MutableSequence
from dataclasses import dataclass, field, replace

import numpy as np

from python_sim import acceleration
from python_sim.benchmarks.world import CorridorWorld, IntersectionWorld
from python_sim.core._batch_geometry import obstacle_geometries
from python_sim.core._jit_geometry import fast_corner_wall_rows
from python_sim.core._polytope import feasible_polygon
from python_sim.core.constraint_timing import ConstraintTiming
from python_sim.core.decoupled_responsibility import (
    ResponsibilityAllocation,
    RobustnessBounds,
    allocate_responsibility,
    allocate_row_group,
)
from python_sim.core.lexicographic_hocbf_qp import (
    LexicographicQP,
    QPParameters,
    QPResult,
    SingleStagePenaltyQP,
)
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryEvaluation,
    GeometryParameters,
    HOCBFEvaluation,
    LinearBarrierParameters,
    ParallelParameters,
    Rectangle,
    WallSamplingParameters,
    alpha_brk,
    braking_hocbf,
    corner_wall_constraints,
    iter_certified_pair_branches,
    pair_geometry,
    parallel_wall_constraints,
    wall_geometry,
    wall_interval_bounds,
    wall_sample_array,
)
from python_sim.core.sqrt_stopping_automaton import (
    MotionMode,
    StoppingParameters,
    linear_stopping_gains,
    net_input_box,
)
from python_sim.core.types import AffineConstraint, CLFConstraint, InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def wall_row_publication(group, wall, dt, sampled_separation, sampled_wall_braking, braking_count):
    """Return the published braking prefix or the retained initial assertion."""
    rows, minimum_h, minimum_psi, _ = group
    if sampled_wall_braking:
        rows = []
        if minimum_h < 0 or minimum_psi < 0:
            rows.append(AffineConstraint(
                np.zeros(2), min(minimum_h / dt**2, minimum_psi / dt),
                wall.label + ":initial_braking", "wall",
            ))
    elif sampled_separation:
        rows = rows[:braking_count]
    return rows


@dataclass(frozen=True)
class ConstraintSnapshot:
    """The same hard rows/boxes used by the QP and backup admission."""

    boxes: list[InputBox]
    rows: list[MutableSequence[AffineConstraint]]
    pairs: dict[tuple[int, int], HOCBFEvaluation]
    allocations: dict[tuple[int, int], ResponsibilityAllocation]
    minimum_wall_h: np.ndarray
    minimum_wall_psi1: np.ndarray
    minimum_wall_drift: np.ndarray
    parallel_counts: np.ndarray
    brake_inputs: np.ndarray
    pair_groups: dict = field(default_factory=dict, kw_only=True)
    group_allocations: dict = field(default_factory=dict, kw_only=True)
    branch_admitted: dict = field(default_factory=dict, kw_only=True)
    active_pairs: tuple = field(default=(), kw_only=True)
    wall_cycle_lower_bound: np.ndarray | None = field(default=None, kw_only=True)
    wall_start_budget: np.ndarray | None = field(default=None, kw_only=True)
    selected_branches: dict = field(default_factory=dict, kw_only=True)
    pair_cycle_certificates: dict = field(default_factory=dict, kw_only=True)
    static_cycle_certificates: dict = field(default_factory=dict, kw_only=True)
    inactive_static_certificates: dict = field(default_factory=dict, kw_only=True)
    static_distance_selection: object = field(default=None, kw_only=True)
    static_recovery_choices: dict = field(default_factory=dict, kw_only=True)
    pair_recovery_choices: dict = field(default_factory=dict, kw_only=True)
    pair_observation_context: object = field(default=None, kw_only=True)
    exact_hold_context: object = field(default=None, kw_only=True)
    common_feasible: np.ndarray | None = field(default=None, kw_only=True)
    static_support_nonempty: np.ndarray | None = field(default=None, kw_only=True)
    stage_seconds: dict = field(default_factory=dict, kw_only=True)
    single_factor_diagnostics: dict | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class FilterResult(ConstraintSnapshot):
    solutions: list[QPResult]
    solve_seconds: np.ndarray


def tracking_clf(
    state: State, drive: DifferentialDrive, reference, gain: float = 1.0
) -> CLFConstraint:
    """Velocity CLF with the current mode's reference frozen for this local QP."""
    error = state.nu - np.asarray(reference)
    return CLFConstraint(
        error * drive.parameters.gains,
        float(error @ drive.damping(state.nu) + gain * 0.5 * (error @ error)),
    )


class DistributedSafetyFilter:
    def __init__(
        self,
        world: CorridorWorld | IntersectionWorld,
        shapes: list[Rectangle],
        drives: list[DifferentialDrive],
        *,
        geometry: GeometryParameters,
        braking: BrakingParameters,
        parallel: ParallelParameters,
        stopping: StoppingParameters,
        qp: QPParameters,
        robustness: RobustnessBounds,
        enforce_parallel: bool = True,
        capability_projection: bool = True,
        linear_stopping: tuple[float, float] | None = None,
        single_stage_penalty: float | None = None,
        static_capability_domain: bool = False,
        corner_wall_cbf: bool = False,
        keep_separation_branch: bool = False,
        nonrotating_braking_candidates: bool = True,
        four_vertex_wall_braking: bool = True,
        whole_body_branches: bool = False,
        wall_sampling: WallSamplingParameters | None = None,
        neighbor_radius: float | None = None,
        branch_activation_distance: float = 1.0,
        prefer_sat: bool = True,
        sampled_separation: bool = False,
        sampled_wall_braking: bool = False,
        static_frozen_axis_recovery: bool = False,
        pair_frozen_axis_recovery: bool = False,
        pair_braking_continuation: bool = False,
        exact_hold_responsibility: bool = False,
        pair_sampling_reserve: float = 0.0,
        static_distance=None,
        configuration_version: int = 0,
        pose_error_bounds=(0.0, 0.0),
    ):
        from python_sim.core.types import configuration_version as checked_version

        self._configuration_version = checked_version(configuration_version)
        self.pose_error_bounds = pose_error_bounds
        from python_sim._compiled_constraints import OrdinaryConstraintWorkspace

        self._ordinary_workspace = OrdinaryConstraintWorkspace()
        if len(shapes) != len(drives) or not shapes:
            raise ValueError("One shape and drive model are required for every robot")
        if robustness.k2 != braking.k2:
            raise ValueError("Robust margin gain must match the fixed HOCBF gain")
        if not isinstance(enforce_parallel, bool):
            raise ValueError("enforce_parallel must be a boolean")
        if not isinstance(capability_projection, bool):
            raise ValueError("capability_projection must be a boolean")
        for flag_name, flag_val in (
            ("static_capability_domain", static_capability_domain),
            ("corner_wall_cbf", corner_wall_cbf),
            ("keep_separation_branch", keep_separation_branch),
            ("nonrotating_braking_candidates", nonrotating_braking_candidates),
            ("four_vertex_wall_braking", four_vertex_wall_braking),
            ("whole_body_branches", whole_body_branches),
            ("prefer_sat", prefer_sat),
            ("sampled_separation", sampled_separation),
            ("sampled_wall_braking", sampled_wall_braking),
            ("static_frozen_axis_recovery", static_frozen_axis_recovery),
            ("pair_frozen_axis_recovery", pair_frozen_axis_recovery),
            ("pair_braking_continuation", pair_braking_continuation),
            ("exact_hold_responsibility", exact_hold_responsibility),
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a boolean")
        if static_frozen_axis_recovery and not (sampled_separation and keep_separation_branch):
            raise ValueError("Static frozen-axis recovery requires complete sampled branches")
        if sampled_wall_braking and not (sampled_separation and corner_wall_cbf and four_vertex_wall_braking):
            raise ValueError("Sampled wall braking requires complete sampled vertices")
        if pair_frozen_axis_recovery and not (sampled_separation and keep_separation_branch):
            raise ValueError("Pair frozen-axis recovery requires complete sampled branches")
        if pair_braking_continuation and not (
            sampled_separation and keep_separation_branch and pair_frozen_axis_recovery
        ):
            raise ValueError("Pair braking continuation requires sampled complete pair recovery")
        if exact_hold_responsibility and not pair_braking_continuation:
            raise ValueError("Exact HOLD responsibility requires complete pair continuation")
        if static_distance is not None:
            from python_sim.core.static_distance_filter import StaticDistanceParameters

            if type(static_distance) is not StaticDistanceParameters:
                raise ValueError("Static distance filtering requires typed parameters")
            if not (sampled_separation and keep_separation_branch):
                raise ValueError("Static distance filtering requires complete sampled branches")
        self.world, self.shapes, self.drives = world, shapes, drives
        self.geometry, self.braking, self.parallel = geometry, braking, parallel
        self.stopping, self.robustness = stopping, robustness
        self.solver = (
            LexicographicQP(qp)
            if single_stage_penalty is None
            else SingleStagePenaltyQP(qp, single_stage_penalty)
        )
        self.walls, self.obstacles = world.walls, world.obstacles
        if sampled_separation:
            labels = [entity.label for entity in (*self.walls, *self.obstacles)]
            if any(not isinstance(label, str) or not label for label in labels):
                raise ValueError("Sampled static entities require nonempty string labels")
            if len(set(labels)) != len(labels):
                raise ValueError(
                    "Sampled static entity labels must be unique across walls and obstacles"
                )
        self.obstacle_geometry = replace(geometry, pair_clearance=geometry.wall_clearance)
        # Ablation-1 removes this family both from the QP and from the
        # responsibility support domain. All other formulas remain identical.
        self.enforce_parallel = enforce_parallel
        # Ablation-3 keeps the fixed margins and the diagnostic interval, but
        # uses the raw pair priority instead of its feasible projection.
        self.capability_projection = capability_projection
        # Ablation-5 replaces the stopping map only in the ordinary QP boxes; the
        # admitted stopping backup keeps its own certified law and rollout.
        self.linear_stopping = linear_stopping_gains(linear_stopping)
        self.static_capability_domain = static_capability_domain
        self.corner_wall_cbf = corner_wall_cbf
        self.keep_separation_branch = keep_separation_branch
        self.nonrotating_braking_candidates = nonrotating_braking_candidates
        self.four_vertex_wall_braking = four_vertex_wall_braking
        self.whole_body_branches = whole_body_branches
        self.prefer_sat = prefer_sat
        self.sampled_separation = sampled_separation
        self.sampled_wall_braking = sampled_wall_braking
        self.static_frozen_axis_recovery = static_frozen_axis_recovery
        self.pair_frozen_axis_recovery = pair_frozen_axis_recovery
        self.pair_braking_continuation = pair_braking_continuation
        self.exact_hold_responsibility = exact_hold_responsibility
        self.static_distance_parameters = static_distance
        self.profile_stages = False
        self.collect_factor_diagnostics = False
        self._factor_diagnostics = None
        if (
            not np.isfinite(pair_sampling_reserve)
            or not 0 <= pair_sampling_reserve <= geometry.pair_clearance
        ):
            raise ValueError("Pair numerical reserve must lie within its controller clearance")
        self.pair_sampling_reserve = float(pair_sampling_reserve)
        self.wall_sampling = wall_sampling or WallSamplingParameters(dt=stopping.dt)
        if self.wall_sampling.dt != stopping.dt:
            raise ValueError("Wall sample time must equal the control sample time")
        if neighbor_radius is not None and (
            not np.isfinite(neighbor_radius) or neighbor_radius <= 0
        ):
            raise ValueError("Neighbor radius must be finite and positive")
        if neighbor_radius is not None:
            # A pair outside this radius remains geometrically separated for
            # one cycle under the legal center-speed bound, even before its
            # next CBF activation. This does not certify psi1 at activation.
            min_radius = max(a.radius + b.radius for a in shapes for b in shapes)
            min_radius += geometry.pair_clearance + 2 * stopping.v_max * stopping.dt
            if neighbor_radius <= min_radius:
                raise ValueError("Neighbor radius must cover body radii and one-cycle approach")
        self.neighbor_radius = neighbor_radius
        self.branch_activation_distance = branch_activation_distance
        from python_sim.core._construction_workspace import ConstructionWorkspace

        self._construction_workspace = ConstructionWorkspace(self)
        from python_sim.core._static_distance_workspace import prepare_static_distance_workspace

        prepare_static_distance_workspace(self)
        if pair_braking_continuation and any(
            type(drive) is not DifferentialDrive or drive._custom_damping is not None
            for drive in self.drives
        ):
            raise ValueError("Pair continuation requires the nominal compensated drive")

    @property
    def configuration_version(self):
        """Version of this fixed configuration; construct a new owner for an update."""
        return self._configuration_version

    def capability_rows(self, actual_rows):
        """Choose support rows without changing the actual acceptance prefix.

        The sampled child uses the wall switch in every allocation path. Prior
        vehicle rows and parallel rows remain in the support domain when walls
        are removed. With walls enabled, return the original row object so its
        normal default numeric path is preserved.
        """
        if self.static_capability_domain:
            return actual_rows
        return [row for row in actual_rows if row.family != "wall"]

    def capability_options(self, first_rows, second_rows):
        """Optional support domains for a group with full actual prefixes."""
        options = (
            {}
            if self.static_capability_domain
            else {
                "capability_i": self.capability_rows(first_rows),
                "capability_j": self.capability_rows(second_rows),
            }
        )
        if self._factor_diagnostics is not None:
            options["diagnostics"] = self._factor_diagnostics
        return options

    def constraints(
        self,
        states: list[State],
        modes: list[MotionMode],
        priorities=None,
        *,
        local_index: int | None = None,
        pair_axis_history=None,
        observation_epoch: int | None = None,
        plant_observation=None,
        nominal_controls=None,
        references=None,
        pair_branch_replay=None,
    ) -> ConstraintSnapshot:
        """Build all rows, or the complete rows for one local QP.

        Branch costs use both robots' complete preceding pair rows, so local
        construction retains the shared pair order whenever branch selection
        or sampled separation is enabled. Other methods may skip pairs that
        cannot contribute a row to the requested local QP.
        Pair selection uses the supplied joint QP targets, or zero targets for
        a constraint-only inspection. prefer_sat applies only to static branches.
        Offline row replay supplies recorded pair labels and reconstructs their
        original domains without evaluating the branch-selection objective.
        """
        workspace = self._construction_workspace
        active = workspace.begin() if workspace is not None and self.sampled_separation else None
        try:
            return self._constraints_body(
                states,
                modes,
                priorities,
                local_index=local_index,
                pair_axis_history=pair_axis_history,
                observation_epoch=observation_epoch,
                plant_observation=plant_observation,
                nominal_controls=nominal_controls,
                references=references,
                pair_branch_replay=pair_branch_replay,
                workspace=active,
            )
        finally:
            if active is not None:
                active.end()

    def _constraints_body(
        self,
        states: list[State],
        modes: list[MotionMode],
        priorities=None,
        *,
        local_index: int | None = None,
        pair_axis_history=None,
        observation_epoch: int | None = None,
        plant_observation=None,
        nominal_controls=None,
        references=None,
        pair_branch_replay=None,
        workspace=None,
    ) -> ConstraintSnapshot:
        """Build all rows, or the complete rows for one local QP.

        Local construction retains every robot's static capability domain, but
        skips pairs that cannot contribute a row to the requested local QP.
        Other robots' rows in that snapshot are therefore incomplete.
        """
        count = len(self.drives)
        if not (len(states) == len(modes) == count):
            raise ValueError("State and mode arrays must have one entry per robot")
        if local_index is not None and not 0 <= local_index < count:
            raise ValueError("local_index outside the fleet")
        if plant_observation is not None and not self.exact_hold_responsibility:
            raise ValueError("Plant HOLD qualification requires the explicit responsibility factor")
        pair_context = None
        if self.pair_braking_continuation:
            from python_sim.core.pair_braking_continuation import observation_context

            pair_context = observation_context(
                self, states, modes, observation_epoch, pair_axis_history
            )
        elif pair_axis_history is not None:
            raise ValueError("Pair axis history requires an explicitly enabled continuation factor")
        if (
            local_index is None
            and acceleration.ENABLED
            and type(self) is DistributedSafetyFilter
            and not self.collect_factor_diagnostics
        ):
            from python_sim._compiled_constraints import ordinary, supported

            if supported(self):
                return ordinary(self, states, modes, priorities)
        begin_constraints = time.perf_counter()
        if self.collect_factor_diagnostics:
            if self.sampled_wall_braking:
                raise ValueError("Continuous-wall factor diagnostics do not describe sampled wall braking")
            from python_sim.core.single_factor_diagnostics import FactorDiagnostics

            self._factor_diagnostics = FactorDiagnostics(self, observation_epoch)
        else:
            self._factor_diagnostics = None
        factor_diagnostics = self._factor_diagnostics
        timing = ConstraintTiming(self.profile_stages)
        boxes, net_boxes, rows, parallel_rows = [], [], [], []
        static_cycles, pair_cycles, selected_branches = {}, {}, {}
        static_recoveries = {}
        pair_recoveries = {}
        cycle_lower = np.full(count, np.inf)
        start_budget = np.full(count, np.inf)
        finite_faces = [self.world.parallel_faces(s) for s in states]
        min_h, min_psi, min_drift = (
            np.full(count, np.inf),
            np.full(count, np.inf),
            np.full(count, np.inf),
        )
        brake_inputs = []
        # Reuse the same exact jets within this observation, including custom
        # damping. No cache survives a state/model update or a control period.
        kinematics = [
            timing.call("geometry", drive.kinematics, state)
            for drive, state in zip(self.drives, states, strict=True)
        ]
        static_selection = None
        selected_obstacles = [self.obstacles] * count
        if self.static_distance_parameters is not None and self.obstacles:
            from python_sim.core.static_distance_filter import select_static_obstacles

            static_selection = timing.call(
                "geometry",
                select_static_obstacles,
                self,
                states,
                modes,
                observation_epoch=observation_epoch,
            )
            selected_obstacles = [
                [obstacle for obstacle, active in zip(self.obstacles, mask, strict=True) if active]
                for mask in static_selection.active_mask
            ]
            obstacles = timing.call(
                "geometry",
                obstacle_geometries,
                [state.q[None, :] for state in states],
                self.shapes,
                self.obstacles,
                self.obstacle_geometry,
                obstacles_by_robot=selected_obstacles,
            )
        else:
            obstacles = timing.call(
                "geometry",
                obstacle_geometries,
                [state.q[None, :] for state in states],
                self.shapes,
                self.obstacles,
                self.obstacle_geometry,
            )
        brk_p = None
        if self.corner_wall_cbf:
            if workspace is None:
                brk_p = np.array(
                    [
                        self.braking.a_eff,
                        self.braking.eta,
                        self.braking.epsilon_h,
                        self.braking.k2,
                        self.braking.k1
                        if isinstance(self.braking, LinearBarrierParameters)
                        else -1.0,
                    ]
                )
            else:
                brk_p = workspace.braking
                brk_p[0], brk_p[1], brk_p[2], brk_p[3] = (
                    self.braking.a_eff,
                    self.braking.eta,
                    self.braking.epsilon_h,
                    self.braking.k2,
                )
                brk_p[4] = (
                    self.braking.k1 if isinstance(self.braking, LinearBarrierParameters) else -1.0
                )
        for index, (state, mode, shape, drive) in enumerate(
            zip(states, modes, self.shapes, self.drives, strict=True)
        ):
            net_box = (
                static_selection.net_boxes[index]
                if static_selection is not None
                else net_input_box(
                    state, mode, drive, self.stopping, linear_stopping=self.linear_stopping
                )
            )
            net_boxes.append(net_box)
            box = drive.actuator_box_for_net(state, net_box)
            boxes.append(box)
            brake_inputs.append(
                drive.raw_control(state.nu, net_box.clip(-state.nu / self.stopping.dt))
            )
            local = [] if workspace is None else workspace.rows[index].reset()
            parallel_local = []
            margin = self.robustness.margin(
                box, self.stopping.dt, fixed_k2=self.braking.k2, share=1
            )
            if self.corner_wall_cbf:
                braking_count = 4 if self.four_vertex_wall_braking else 1
                p = drive.parameters
                if workspace is None:
                    d_arr = np.array(
                        [
                            p.b_v,
                            p.b_omega,
                            p.damping_v_bound,
                            p.damping_omega_bound,
                            p.damping_v_slope,
                            p.damping_omega_slope,
                        ]
                    )
                    h_rect = np.array([shape.half_length, shape.half_width])
                    active_walls = list(
                        {
                            w.label: w
                            for w in [
                                *self.walls,
                                *([] if self.sampled_separation else finite_faces[index]),
                            ]
                        }.values()
                    )
                    current_walls = np.array([[*w.normal, w.offset] for w in active_walls]).reshape(
                        -1, 3
                    )
                else:
                    # Sampled true planes have unique labels, checked at
                    # initialization. Finite faces keep their own rectangles.
                    active_walls = self.walls
                    d_arr, h_rect = workspace.drive_values[index], workspace.halves[index]
                    d_arr[0], d_arr[1] = p.b_v, p.b_omega
                    d_arr[2], d_arr[3] = p.damping_v_bound, p.damping_omega_bound
                    d_arr[4], d_arr[5] = p.damping_v_slope, p.damping_omega_slope
                    h_rect[0], h_rect[1] = shape.half_length, shape.half_width
                    if len(active_walls) > len(workspace.wall_values):
                        workspace.wall_values = np.empty((len(active_walls), 3), dtype=float)
                        workspace.wall_labels = tuple(
                            f"wall:c{number}" for number in range(10 * len(active_walls))
                        )
                    current_walls = workspace.wall_values[: len(active_walls)]
                    for wall_number, wall in enumerate(active_walls):
                        current_walls[wall_number, :2] = wall.normal
                        current_walls[wall_number, 2] = wall.offset
                fast_walls = (
                    acceleration.ENABLED
                    and drive._custom_damping is None
                    and self.four_vertex_wall_braking
                    and not self.sampled_wall_braking
                )
                wall_evaluations = (
                    None
                    if factor_diagnostics is None
                    else {wall.label: [] for wall in active_walls}
                )
                if fast_walls:
                    wn, wo, mh, mp, md = timing.call(
                        "geometry",
                        fast_corner_wall_rows,
                        state.q,
                        state.nu,
                        d_arr,
                        h_rect,
                        current_walls,
                        self.geometry.wall_clearance,
                        brk_p,
                        margin,
                        not self.sampled_separation,
                        timing.call(
                            "geometry",
                            wall_sample_array,
                            state,
                            drive,
                            shape,
                            self.wall_sampling,
                            net_box,
                        ),
                        self.wall_sampling.state_assertions_in_qp,
                    )
                else:
                    groups = [
                        timing.call(
                            "geometry",
                            corner_wall_constraints,
                            state,
                            drive,
                            w,
                            shape,
                            self.geometry,
                            self.braking,
                            margin,
                            self.wall_sampling,
                            net_box,
                            four_vertex_braking=self.four_vertex_wall_braking,
                            evaluation_collector=None
                            if wall_evaluations is None
                            else wall_evaluations[w.label],
                        )
                        for w in active_walls
                    ]
                    groups = [
                        (wall_row_publication(
                            group, wall, self.stopping.dt,
                            self.sampled_separation, self.sampled_wall_braking, braking_count,
                        ), *group[1:])
                        for wall, group in zip(active_walls, groups, strict=True)
                    ]
                    wn = np.array([r.normal for group in groups for r in group[0]])
                    wn = wn.reshape(-1, 2)
                    wo = np.array([r.offset for group in groups for r in group[0]])
                    mh, mp, md = (min(group[k] for group in groups) for k in (1, 2, 3))
                if factor_diagnostics is not None:
                    # Keep the actual numeric producer and emitted arrays. For
                    # the batched JIT emitter, reconstruct only the wall spans
                    # and jets and bind every span to its actual affine rows.
                    if fast_walls:
                        groups = [
                            corner_wall_constraints(
                                state,
                                drive,
                                wall,
                                shape,
                                self.geometry,
                                self.braking,
                                margin,
                                self.wall_sampling,
                                net_box,
                                evaluation_collector=wall_evaluations[wall.label],
                            )
                            for wall in active_walls
                        ]
                        groups = [
                            (wall_row_publication(
                                group, wall, self.stopping.dt, self.sampled_separation, False,
                                braking_count,
                            ), *group[1:])
                            for wall, group in zip(active_walls, groups, strict=True)
                        ]
                    position, prefix = 0, list(local)
                    for wall, group in zip(active_walls, groups, strict=True):
                        actual_group = [
                            AffineConstraint(wn[k], float(wo[k]), f"wall:c{k}", "wall")
                            for k in range(position, position + len(group[0]))
                        ]
                        for actual_row, expected_row in zip(actual_group, group[0], strict=True):
                            difference = box.vertices() @ (actual_row.normal - expected_row.normal)
                            difference += actual_row.offset - expected_row.offset
                            if np.max(abs(difference)) > 1e-10 * (
                                1
                                + abs(actual_row.offset)
                                + np.linalg.norm(actual_row.normal) * abs(box.vertices()).max()
                            ):
                                raise ValueError(
                                    "factor wall diagnostics are not bound to actual emitted rows"
                                )
                        factor_diagnostics.wall_group(
                            index,
                            wall,
                            actual_group,
                            wall_evaluations[wall.label],
                            self.four_vertex_wall_braking,
                            bool(len(feasible_polygon(box, prefix + actual_group))),
                        )
                        prefix.extend(actual_group)
                        position += len(group[0])
                    if position != len(wo):
                        raise ValueError("factor wall diagnostics do not cover all emitted rows")
                cycle_lower[index] = min(
                    float(
                        np.min(
                            timing.call(
                                "geometry",
                                wall_interval_bounds,
                                state,
                                drive,
                                w,
                                shape,
                                self.geometry,
                                self.wall_sampling,
                                net_box,
                            )[3]
                        )
                    )
                    for w in active_walls
                )
                start_budget[index] = (
                    2
                    * (self.wall_sampling.reserve + cycle_lower[index])
                    / self.wall_sampling.dt_sub
                    - abs(state.v)
                    - shape.radius * abs(state.omega)
                )
                min_h[index] = min(min_h[index], mh)
                min_psi[index] = min(min_psi[index], mp)
                min_drift[index] = min(min_drift[index], md)
                if workspace is not None:
                    local.append_arrays(wn, wo, workspace.wall_labels, "wall")
                else:
                    for r_idx in range(len(wo)):
                        local.append(
                            AffineConstraint(wn[r_idx], float(wo[r_idx]), f"wall:c{r_idx}", "wall")
                        )
            else:
                for wall in self.walls:
                    geometry = timing.call(
                        "geometry", wall_geometry, state.q, wall, shape, self.geometry
                    )
                    evaluation = timing.call(
                        "geometry",
                        braking_hocbf,
                        geometry,
                        [state],
                        [drive],
                        self.braking,
                        kinematics=[kinematics[index]],
                    )
                    local.append(
                        AffineConstraint(
                            evaluation.gains[0], evaluation.drift - margin, wall.label, "wall"
                        )
                    )
                    min_h[index] = min(min_h[index], evaluation.h)
                    min_psi[index] = min(min_psi[index], evaluation.psi1)
                    min_drift[index] = min(min_drift[index], evaluation.drift)
                    if self.enforce_parallel:
                        parallel_local.extend(
                            timing.call(
                                "geometry",
                                parallel_wall_constraints,
                                state,
                                drive,
                                wall,
                                geometry,
                                shape,
                                self.geometry,
                                self.braking,
                                self.parallel,
                            )
                        )
            if self.sampled_separation:
                from python_sim.core.sampled_constraints import (
                    static_period_rows,
                    static_wall_endpoint_rows,
                )
                from python_sim.core.sampled_separation import wall_cycle_rows

                # True boundary planes keep their original four-vertex braking
                # and endpoint rows. Finite shelves are certified as complete
                # rectangles below, rather than extending a face into a plane.
                for wall in self.walls:
                    certificate = timing.call(
                        "geometry",
                        wall_cycle_rows,
                        state,
                        shape,
                        drive,
                        wall,
                        self.geometry.wall_clearance - self.wall_sampling.reserve,
                        self.stopping.dt,
                        net_box,
                        yaw_error_bound=self.pose_error_bounds[1],
                        workspace=workspace,
                    )
                    if self.sampled_wall_braking:
                        from python_sim.core.wall_braking_continuation import (
                            wall_endpoint_certificate,
                        )

                        endpoint = timing.call("geometry", wall_endpoint_certificate, certificate,
                            state, shape, drive, net_box, self.wall_sampling.reserve, self.braking,
                            self.pose_error_bounds)
                        choice = timing.call("responsibility", static_wall_endpoint_rows,
                            certificate, endpoint, box, local + parallel_local, margin, wall.label,
                            workspace=workspace)
                    else:
                        choice = timing.call(
                            "responsibility", static_period_rows, certificate, box,
                            local + parallel_local, margin, wall.label, workspace=workspace,
                        )
                    static_cycles[index, wall.label] = choice
                    local.extend(choice.rows)
            for obstacle, packed in zip(selected_obstacles[index], obstacles[index], strict=True):
                geometry = GeometryEvaluation(float(packed[0][0]), packed[1][0], packed[2][0])
                if self.keep_separation_branch:
                    obs_state = (
                        State(*obstacle.pose, 0.0, 0.0)
                        if workspace is None
                        else workspace.static_state(obstacle)
                    )
                    obs_cands = iter_certified_pair_branches(
                        [state, obs_state],
                        [shape, obstacle.shape],
                        [drive, drive],
                        self.obstacle_geometry,
                        self.braking,
                        walls=[*self.walls, *finite_faces[index]],
                        kinematics=[kinematics[index], drive.kinematics(obs_state)],
                        activation_distance=self.branch_activation_distance,
                        include_nonrotating=self.nonrotating_braking_candidates,
                        diagnostics=factor_diagnostics,
                        diagnostic_key=f"static:{index}:{obstacle.label}",
                    )
                    scored = []
                    for branch in timing.iterate("geometry", obs_cands):
                        branch_rows = [
                            AffineConstraint(
                                e.gains[0],
                                e.drift
                                - margin
                                - float(
                                    abs(e.gains[0] / drive.parameters.gains)
                                    @ drive.parameters.residual_bounds
                                ),
                                f"{obstacle.label}:{branch.label}:{k}",
                                "wall",
                            )
                            for k, e in enumerate(branch.rows)
                        ]
                        choice = None
                        admitted = bool(
                            len(
                                timing.call(
                                    "responsibility", feasible_polygon, box, local + branch_rows
                                )
                            )
                        )
                        if self.sampled_separation:
                            from python_sim.core.sampled_constraints import static_rectangle_period

                            choice = timing.call(
                                "responsibility",
                                static_rectangle_period,
                                self,
                                state,
                                shape,
                                drive,
                                obstacle,
                                net_box,
                                box,
                                local + parallel_local + branch_rows,
                                margin,
                                timing=timing,
                                workspace=workspace,
                            )
                            branch_rows.extend(choice.rows)
                            admitted = admitted and choice.admitted
                        if factor_diagnostics is not None:
                            factor_diagnostics.domain(
                                f"static:{index}:{obstacle.label}", branch.label, admitted
                            )
                        score = (
                            admitted,
                            self.prefer_sat and branch.label == "sat",
                            min(e.drift for e in branch.rows),
                            min(e.psi1 for e in branch.rows),
                        )
                        scored.append((score, branch, branch_rows, choice))
                        if admitted and self.prefer_sat and branch.label == "sat":
                            break
                    if self.static_frozen_axis_recovery and not any(item[0][0] for item in scored):
                        from python_sim.core.sampled_constraints import recover_static_rectangle

                        recovery = timing.call(
                            "responsibility",
                            recover_static_rectangle,
                            self,
                            state,
                            shape,
                            drive,
                            obstacle,
                            net_box,
                            box,
                            local + parallel_local,
                            margin,
                            kinematics=kinematics[index],
                            timing=timing,
                            diagnostic_key=f"static:{index}:{obstacle.label}",
                            workspace=workspace,
                        )
                        static_recoveries[index, obstacle.label] = recovery
                        if recovery.admitted:
                            branch = recovery.branch
                            score = (
                                True,
                                False,
                                min(e.drift for e in branch.rows),
                                min(e.psi1 for e in branch.rows),
                            )
                            scored.append((score, branch, list(recovery.rows), recovery.cycle))
                    if scored:
                        _, branch, branch_rows, choice = max(scored, key=lambda item: item[0])
                        local.extend(branch_rows)
                        if factor_diagnostics is not None:
                            factor_diagnostics.selected(
                                f"static:{index}:{obstacle.label}",
                                branch.label,
                                {index: branch_rows[: len(branch.rows)]},
                            )
                        if choice is not None:
                            static_cycles[index, obstacle.label] = choice
                        evaluation = branch.representative
                        min_h[index] = min(min_h[index], evaluation.h)
                        min_psi[index] = min(min_psi[index], min(e.psi1 for e in branch.rows))
                        min_drift[index] = min(min_drift[index], min(e.drift for e in branch.rows))
                        continue
                    if not self.sampled_separation:
                        local.append(
                            AffineConstraint([0, 0], -1.0, obstacle.label + ":not_admitted", "wall")
                        )
                evaluation = timing.call(
                    "geometry",
                    braking_hocbf,
                    geometry,
                    [state],
                    [drive],
                    self.braking,
                    kinematics=[kinematics[index]],
                )
                if factor_diagnostics is not None:
                    factor_diagnostics.generated(
                        f"static:{index}:{obstacle.label}",
                        "sat_recovery",
                        (evaluation,),
                        evaluation.h >= 0 and evaluation.psi1 >= 0,
                        source="fallback",
                    )
                local.append(
                    AffineConstraint(
                        evaluation.gains[0], evaluation.drift - margin, obstacle.label, "wall"
                    )
                )
                if factor_diagnostics is not None:
                    factor_diagnostics.selected(
                        f"static:{index}:{obstacle.label}", "sat_recovery", {index: local[-1:]}
                    )
                if self.sampled_separation:
                    from python_sim.core.sampled_constraints import static_rectangle_period

                    choice = timing.call(
                        "responsibility",
                        static_rectangle_period,
                        self,
                        state,
                        shape,
                        drive,
                        obstacle,
                        net_box,
                        box,
                        local + parallel_local,
                        margin,
                        timing=timing,
                        workspace=workspace,
                    )
                    static_cycles[index, obstacle.label] = choice
                    local.extend(choice.rows)
                min_h[index] = min(min_h[index], evaluation.h)
                min_psi[index] = min(min_psi[index], evaluation.psi1)
                min_drift[index] = min(min_drift[index], evaluation.drift)
            if not self.corner_wall_cbf:
                for face in (
                    self.world.parallel_faces(state)
                    if self.enforce_parallel and not self.sampled_separation
                    else ()
                ):
                    geometry = timing.call(
                        "geometry", wall_geometry, state.q, face, shape, self.geometry
                    )
                    parallel_local.extend(
                        timing.call(
                            "geometry",
                            parallel_wall_constraints,
                            state,
                            drive,
                            face,
                            geometry,
                            shape,
                            self.geometry,
                            self.braking,
                            self.parallel,
                        )
                    )
            if workspace is None:
                rows.append(local + parallel_local)
                parallel_rows.append(
                    local + parallel_local if self.static_capability_domain else parallel_local
                )
            else:
                local.extend(parallel_local)
                rows.append(local)
                parallel_rows.append(
                    local.prefix() if self.static_capability_domain else parallel_local
                )
        pairs, allocations, pair_groups, group_allocations, admitted_groups = {}, {}, {}, {}, {}
        static_nonempty = (
            np.array(
                [
                    bool(len(timing.call("responsibility", feasible_polygon, box, local)))
                    for box, local in zip(boxes, rows, strict=True)
                ]
            )
            if self.sampled_separation
            else None
        )
        active_pairs = []
        hold_context = None
        if self.exact_hold_responsibility:
            from python_sim.core.exact_hold import exact_hold_context

            hold_context = exact_hold_context(
                self, states, modes, net_boxes, boxes, pair_context, plant_observation
            )
        for first in range(count):
            for second in range(first + 1, count):
                if (
                    local_index is not None
                    and local_index not in (first, second)
                    and not self.sampled_separation
                    and not self.keep_separation_branch
                ):
                    continue
                priority = 0.5 if priorities is None else priorities.get((first, second), 0.5)
                exact_hold = (
                    None
                    if hold_context is None
                    else (hold_context.qualified[first], hold_context.qualified[second])
                )
                cached_axis = (
                    None if pair_context is None else pair_context.axis_for((first, second))
                )
                distance = np.linalg.norm(states[first].q[:2] - states[second].q[:2])
                if self.neighbor_radius is not None and distance > self.neighbor_radius:
                    gap = (
                        distance
                        - self.shapes[first].radius
                        - self.shapes[second].radius
                        - self.geometry.pair_clearance
                    )
                    psi = alpha_brk(gap, self.braking)
                    pair = HOCBFEvaluation(
                        gap, 0.0, 0.0, psi, self.braking.k2 * psi, np.zeros((2, 2))
                    )
                    pairs[first, second] = pair
                    allocations[first, second] = timing.call(
                        "responsibility",
                        allocate_responsibility,
                        *pair.gains,
                        pair.drift,
                        boxes[first],
                        boxes[second],
                        priority=priority,
                        fixed_k2=self.braking.k2,
                        dt=self.stopping.dt,
                        bounds_i=self.robustness,
                        bounds_j=self.robustness,
                    )
                    selected_branches[first, second] = "outside_radius"
                    if self.sampled_separation:
                        from python_sim.core.sampled_constraints import pair_period_allocation

                        choice = timing.call(
                            "responsibility",
                            pair_period_allocation,
                            self,
                            first,
                            second,
                            states,
                            net_boxes,
                            boxes,
                            rows,
                            priority,
                            timing=timing,
                            cached_axis=cached_axis,
                            workspace=workspace,
                        )
                        pair_cycles[first, second] = choice
                        rows[first].extend(a.row_i for a in choice.allocations)
                        rows[second].extend(a.row_j for a in choice.allocations)
                    continue
                active_pairs.append((first, second))
                if self.keep_separation_branch:
                    candidates = iter_certified_pair_branches(
                        [states[first], states[second]],
                        [self.shapes[first], self.shapes[second]],
                        [self.drives[first], self.drives[second]],
                        self.geometry,
                        self.braking,
                        kinematics=[kinematics[first], kinematics[second]],
                        walls=[*self.walls, *finite_faces[first], *finite_faces[second]],
                        activation_distance=self.branch_activation_distance,
                        include_nonrotating=self.nonrotating_braking_candidates,
                        diagnostics=factor_diagnostics,
                        diagnostic_key=f"pair:{first}:{second}",
                    )
                    best_pair, best_group, best_score, best_branch, best_admitted, best_cycle = (
                        None,
                        None,
                        None,
                        None,
                        False,
                        None,
                    )
                    for cand in timing.iterate("geometry", candidates):
                        if pair_branch_replay is not None and cand.label != pair_branch_replay.get((first, second)):
                            continue
                        group, admitted, _, _ = timing.call(
                            "responsibility",
                            allocate_row_group,
                            cand.rows,
                            boxes[first],
                            boxes[second],
                            priority=priority,
                            fixed_k2=self.braking.k2,
                            dt=self.stopping.dt,
                            bounds_i=self.robustness,
                            bounds_j=self.robustness,
                            static_i=rows[first]
                            if self.sampled_separation
                            else parallel_rows[first],
                            static_j=rows[second]
                            if self.sampled_separation
                            else parallel_rows[second],
                            residual_i=self.drives[first].parameters.residual_bounds,
                            residual_j=self.drives[second].parameters.residual_bounds,
                            input_gains_i=self.drives[first].parameters.gains,
                            input_gains_j=self.drives[second].parameters.gains,
                            label=f"pair:{first}:{second}",
                            project=self.capability_projection,
                            exact_hold=exact_hold,
                            **(
                                self.capability_options(rows[first], rows[second])
                                if self.sampled_separation
                                else {}
                            ),
                        )
                        choice = None
                        if self.sampled_separation:
                            from python_sim.core.sampled_constraints import pair_period_allocation

                            existing = list(rows)
                            existing[first] = rows[first] + [a.row_i for a in group]
                            existing[second] = rows[second] + [a.row_j for a in group]
                            choice = timing.call(
                                "responsibility",
                                pair_period_allocation,
                                self,
                                first,
                                second,
                                states,
                                net_boxes,
                                boxes,
                                existing,
                                priority,
                                timing=timing,
                                cached_axis=cached_axis,
                                workspace=workspace,
                            )
                            group = group + choice.allocations
                            admitted = admitted and choice.admitted
                        if factor_diagnostics is not None:
                            factor_diagnostics.domain(
                                f"pair:{first}:{second}", cand.label, admitted
                            )
                        cost = np.inf
                        if admitted and pair_branch_replay is None:
                            from python_sim.core.sampled_constraints import pair_candidate_cost

                            admitted, cost = pair_candidate_cost(
                                self, (first, second), states, boxes, rows, group, choice,
                                static_cycles, brake_inputs, nominal_controls, references,
                            )
                        slack = min(a.interval.upper - a.interval.lower for a in group)
                        score = (True, -cost, 0.0, 0.0, 0.0) if admitted else (
                            False, 0.0, min(e.drift for e in cand.rows),
                            min(e.psi1 for e in cand.rows), slack,
                        )
                        if best_score is None or score > best_score:
                            best_pair, best_group, best_score = cand.representative, group, score
                            best_branch, best_admitted = cand, admitted
                            best_cycle = choice
                    if pair_branch_replay is not None and best_branch is None:
                        raise ValueError("Recorded pair branch is not geometrically admitted")
                    if self.pair_frozen_axis_recovery and not best_admitted:
                        from python_sim.core.sampled_constraints import recover_pair_rectangle

                        recovery = timing.call(
                            "responsibility",
                            recover_pair_rectangle,
                            self,
                            first,
                            second,
                            states,
                            net_boxes,
                            boxes,
                            rows,
                            priority,
                            kinematics=[kinematics[first], kinematics[second]],
                            timing=timing,
                            cached_axis=cached_axis,
                            workspace=workspace,
                        )
                        pair_recoveries[first, second] = recovery
                        if recovery.admitted:
                            best_branch, best_group, best_cycle = (
                                recovery.branch,
                                recovery.allocations,
                                recovery.cycle,
                            )
                            best_pair, best_admitted = best_branch.representative, True
                    if best_pair is not None:
                        pair, allocation = best_pair, best_group[0]
                        pair_groups[first, second] = best_branch.rows + (
                            () if best_cycle is None else best_cycle.evaluations
                        )
                        group_allocations[first, second] = best_group
                        admitted_groups[first, second] = best_admitted
                        selected_branches[first, second] = best_branch.label
                        if best_cycle is not None:
                            pair_cycles[first, second] = best_cycle
                        pairs[first, second], allocations[first, second] = pair, allocation
                        if factor_diagnostics is not None:
                            braking_group = best_group[: len(best_branch.rows)]
                            factor_diagnostics.selected(
                                f"pair:{first}:{second}",
                                best_branch.label,
                                {
                                    first: [a.row_i for a in braking_group],
                                    second: [a.row_j for a in braking_group],
                                },
                            )
                        rows[first].extend(a.row_i for a in best_group)
                        rows[second].extend(a.row_j for a in best_group)
                        continue
                    if not self.sampled_separation:
                        rows[first].append(AffineConstraint([0, 0], -1.0, "pair:not_admitted"))
                        rows[second].append(AffineConstraint([0, 0], -1.0, "pair:not_admitted"))
                geometry = timing.call(
                    "geometry",
                    pair_geometry,
                    states[first].q,
                    states[second].q,
                    self.shapes[first],
                    self.shapes[second],
                    self.geometry,
                )
                pair = timing.call(
                    "geometry",
                    braking_hocbf,
                    geometry,
                    [states[first], states[second]],
                    [self.drives[first], self.drives[second]],
                    self.braking,
                )
                if factor_diagnostics is not None:
                    factor_diagnostics.generated(
                        f"pair:{first}:{second}",
                        "sat_recovery",
                        (pair,),
                        pair.h >= 0 and pair.psi1 >= 0,
                        source="fallback",
                    )
                allocation = timing.call(
                    "responsibility",
                    allocate_responsibility,
                    *pair.gains,
                    pair.drift,
                    boxes[first],
                    boxes[second],
                    priority=priority,
                    fixed_k2=self.braking.k2,
                    dt=self.stopping.dt,
                    bounds_i=self.robustness,
                    bounds_j=self.robustness,
                    parallel_i=self.capability_rows(rows[first])
                    if self.sampled_separation
                    else parallel_rows[first],
                    parallel_j=self.capability_rows(rows[second])
                    if self.sampled_separation
                    else parallel_rows[second],
                    label=f"pair:{first}:{second}",
                    project=self.capability_projection,
                    extra_margin_i=float(
                        abs(pair.gains[0] / self.drives[first].parameters.gains)
                        @ self.drives[first].parameters.residual_bounds
                    ),
                    extra_margin_j=float(
                        abs(pair.gains[1] / self.drives[second].parameters.gains)
                        @ self.drives[second].parameters.residual_bounds
                    ),
                    exact_hold=exact_hold,
                    **(
                        {}
                        if factor_diagnostics is None
                        else {
                            "diagnostics": factor_diagnostics,
                            "actual_i": rows[first],
                            "actual_j": rows[second],
                            "diagnostic_evaluation": pair,
                        }
                    ),
                )
                pairs[first, second], allocations[first, second] = pair, allocation
                rows[first].append(allocation.row_i)
                rows[second].append(allocation.row_j)
                if factor_diagnostics is not None:
                    factor_diagnostics.selected(
                        f"pair:{first}:{second}",
                        "sat_recovery",
                        {first: [allocation.row_i], second: [allocation.row_j]},
                    )
                selected_branches[first, second] = "sat_recovery"
                if self.sampled_separation:
                    from python_sim.core.sampled_constraints import pair_period_allocation

                    choice = timing.call(
                        "responsibility",
                        pair_period_allocation,
                        self,
                        first,
                        second,
                        states,
                        net_boxes,
                        boxes,
                        rows,
                        priority,
                        timing=timing,
                        cached_axis=cached_axis,
                        workspace=workspace,
                    )
                    pair_cycles[first, second] = choice
                    rows[first].extend(a.row_i for a in choice.allocations)
                    rows[second].extend(a.row_j for a in choice.allocations)
        common_feasible = (
            np.array(
                [
                    bool(len(timing.call("responsibility", feasible_polygon, box, local)))
                    for box, local in zip(boxes, rows, strict=True)
                ]
            )
            if self.sampled_separation
            else None
        )
        if workspace is not None:
            rows = [local.snapshot() for local in rows]
        stage_seconds = timing.finish(time.perf_counter() - begin_constraints)
        snapshot = ConstraintSnapshot(
            boxes,
            rows,
            pairs,
            allocations,
            min_h,
            min_psi,
            min_drift,
            np.array([len(group) for group in parallel_rows]),
            np.array(brake_inputs),
            pair_groups=pair_groups,
            group_allocations=group_allocations,
            branch_admitted=admitted_groups,
            active_pairs=tuple(active_pairs),
            wall_cycle_lower_bound=cycle_lower,
            wall_start_budget=start_budget,
            selected_branches=selected_branches,
            pair_cycle_certificates=pair_cycles,
            static_cycle_certificates=static_cycles,
            inactive_static_certificates=(
                {} if static_selection is None else static_selection.inactive_certificates
            ),
            static_distance_selection=static_selection,
            static_recovery_choices=static_recoveries,
            pair_recovery_choices=pair_recoveries,
            pair_observation_context=pair_context,
            exact_hold_context=hold_context,
            common_feasible=common_feasible,
            static_support_nonempty=static_nonempty,
            stage_seconds=stage_seconds,
            single_factor_diagnostics=None
            if factor_diagnostics is None
            else factor_diagnostics.records,
        )
        if factor_diagnostics is not None:
            factor_diagnostics.complete_snapshot(snapshot)
        return snapshot

    def filter(
        self,
        states: list[State],
        modes: list[MotionMode],
        nominal_controls,
        references=None,
        priorities=None,
        *,
        execution_contract=None,
        pair_axis_history=None,
        observation_epoch: int | None = None,
        plant_observation=None,
    ) -> FilterResult:
        count = len(self.drives)
        if len(nominal_controls) != count or (references is not None and len(references) != count):
            raise ValueError("Nominal and reference arrays must have one entry per robot")
        if self.pair_braking_continuation and execution_contract is None:
            raise ValueError("Pair continuation filter requires a synchronous execution contract")
        if not self.pair_braking_continuation and pair_axis_history is not None:
            raise ValueError("Pair axis history requires an explicitly enabled continuation factor")
        if execution_contract is not None:
            contract_epoch = execution_contract.validate(count, self.stopping.dt)
            if self.pair_braking_continuation:
                if observation_epoch is not None and observation_epoch != contract_epoch:
                    raise ValueError("Pair continuation observation and execution epochs differ")
                observation_epoch = contract_epoch
        if plant_observation is not None:
            from python_sim.core.exact_hold import F1PlantObservation

            if (
                type(plant_observation) is not F1PlantObservation
                or plant_observation.execution_contract != execution_contract
            ):
                raise ValueError("Plant qualification and actual execution contracts differ")
        if self.pair_braking_continuation or type(self) is DistributedSafetyFilter:
            snapshot = self.constraints(
                states,
                modes,
                priorities,
                pair_axis_history=pair_axis_history,
                observation_epoch=observation_epoch,
                plant_observation=plant_observation,
                nominal_controls=nominal_controls,
                references=references,
            )
        else:
            # Native baseline subclasses retain their original constraint API.
            snapshot = self.constraints(states, modes, priorities)
        solutions, solve_times = [], []
        for index, (state, drive) in enumerate(zip(states, self.drives, strict=True)):
            clf = tracking_clf(state, drive, references[index]) if references is not None else None
            start = time.perf_counter()
            solution = self.solver.solve(
                nominal_controls[index],
                snapshot.boxes[index],
                snapshot.rows[index],
                clf=clf,
                brake=snapshot.brake_inputs[index],
            )
            solve_times.append(time.perf_counter() - start)
            solutions.append(solution)
        if snapshot.single_factor_diagnostics is not None:
            self._factor_diagnostics.executed(solutions)
        return FilterResult(
            **vars(snapshot),
            solutions=solutions,
            solve_seconds=np.array(solve_times),
        )
