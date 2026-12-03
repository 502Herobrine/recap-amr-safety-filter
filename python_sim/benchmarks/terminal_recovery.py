"""Optional terminal guidance: stagnation, brake, reverse, stop, align.

Only final goals are eligible; route following and pocket resource ownership
remain with their runners. All references pass through the normal safety filter.
The successor guard keeps its armed priority context, so dynamic drift sharing
is confined to unguarded trials.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from python_sim.core._polytope import feasible_polygon
from python_sim.core.sqrt_stopping_automaton import MotionMode, stopping_distance_sampled
from python_sim.dynamics.diff_drive_2nd_order import wrap_angle

from .nominal import goal_brake_ready, goal_satisfied, nominal_net_acceleration


@dataclass(frozen=True)
class RecoveryParameters:
    enabled: bool = False
    reverse_mode: bool = True
    interior_drift_share: bool = True
    feasible_braking: bool = False
    finite_inward_stop_target: bool = False
    reference_stop_release: bool = False
    window_s: float = 2.0
    position_span_m: float = 0.005
    heading_span_rad: float = 0.02
    terminal_radius_m: float = 0.8
    behind_m: float = 0.02
    release_m: float = 0.01
    stop_margin_m: float = 0.01
    max_reverse_s: float = 20.0
    interior_h_m: float = 0.05

    def __post_init__(self):
        for key, value in vars(self).items():
            if key in ("enabled", "reverse_mode", "interior_drift_share", "feasible_braking", "finite_inward_stop_target", "reference_stop_release"):
                if type(value) is not bool:
                    raise ValueError(f"terminal_recovery.{key} must be boolean")
            elif not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"terminal_recovery.{key} must be finite and positive")
        if self.release_m >= self.behind_m:
            raise ValueError("Recovery release distance must be smaller than entry distance")
        if self.finite_inward_stop_target and not (self.enabled and self.feasible_braking):
            raise ValueError("Finite inward soft targets require enabled legal terminal stop recovery")
        if self.reference_stop_release and not (self.enabled and self.reverse_mode and self.feasible_braking):
            raise ValueError("Reference stop release requires enabled reverse guidance and legal stop recovery")


def configure_recovery(scene, *, enabled=None):
    """Validate opt-in configuration; preserve the absent/disabled trace schema."""
    value = scene.get("terminal_recovery", {})
    if not isinstance(value, dict):
        raise ValueError("terminal_recovery must be a parameter object")
    if enabled is not None:
        value = {**value, "enabled": enabled}
    parameters = RecoveryParameters(**value)
    if "terminal_recovery" in scene or enabled is not None:
        expanded = asdict(parameters)
        if not parameters.finite_inward_stop_target:
            expanded.pop("finite_inward_stop_target")
        if not parameters.reference_stop_release:
            expanded.pop("reference_stop_release")
        scene["terminal_recovery"] = expanded
    return parameters


def _constraint_options_for_modes(constraint_options, modes):
    """Rebind only candidate modes; retain the original plant/source/epoch."""
    options = dict(constraint_options)
    plant = options.get("plant_observation")
    if plant is not None:
        options["plant_observation"] = plant.for_modes(modes)
    return options


def _complete_original_hard_domain(controller, snapshot):
    """The original feasible-recovery acceptance predicate, on complete rows."""
    complete = all(
        len(feasible_polygon(box, rows))
        for box, rows in zip(snapshot.boxes, snapshot.rows, strict=True)
    )
    if controller.sampled_separation:
        from python_sim.core.static_distance_filter import static_coverage_complete

        complete = complete and all(
            choice.admitted and choice.certificate.admissible
            for choice in (
                *snapshot.static_cycle_certificates.values(),
                *snapshot.pair_cycle_certificates.values(),
            )
        )
        if getattr(controller, "static_distance_parameters", None) is not None:
            complete = complete and static_coverage_complete(controller, snapshot)
            complete = complete and all(
                certificate.admissible
                for certificate in snapshot.inactive_static_certificates.values()
            )
    return complete


def _validate_reference_stop_execution(controller, dt, time_s, observation_epoch, execution_contract):
    """Bind the added proposal to the original supported nominal stop model."""
    from python_sim.controller import DistributedSafetyFilter
    from python_sim.core.execution_contract import SynchronousExecutionContract
    from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive

    from .terminal_reference_stop import registered_static_world

    if type(controller) is not DistributedSafetyFilter or not registered_static_world(controller.world):
        raise ValueError("Reference stop release requires the registered rectangle filter and complete static map")
    if not (controller.sampled_separation and controller.pair_braking_continuation):
        raise ValueError("Reference stop release requires the original complete period and endpoint/B interfaces")
    if controller.linear_stopping is not None:
        raise ValueError("Reference stop release does not qualify linear-stop ablations")
    if controller.neighbor_radius is not None:
        raise ValueError("Reference stop release requires the original complete physical-pair domain")
    if controller.walls is not controller.world.walls or controller.obstacles is not controller.world.obstacles:
        raise ValueError("Reference stop release requires the controller's complete registered static map")
    if controller.stopping.dt != dt or controller.wall_sampling.dt != dt:
        raise ValueError("Reference stop release requires the original common sample period")
    for drive in controller.drives:
        if type(drive) is not DifferentialDrive or drive._custom_damping is not None:
            raise ValueError("Reference stop release requires the original supported compensated drive")
        if np.any(drive.parameters.residual_bounds):
            raise ValueError("Reference stop release does not qualify nonzero residual acceleration")
        av, aw = drive.parameters.net_limits
        if controller.stopping.a_stop > av / 2 or controller.stopping.alpha_stop > aw / 2:
            raise ValueError("Reference stop release requires the exact original half-authority stopping assumption")
    uncertainty = controller.robustness
    if np.any(uncertainty.gain_error) or uncertainty.drift_error != 0 or uncertainty.temporal_lipschitz != 0:
        raise ValueError("Reference stop release requires the original nominal observation/model contract")
    if type(execution_contract) is not SynchronousExecutionContract:
        raise ValueError("Reference stop release requires an explicit synchronous execution contract")
    epoch = execution_contract.validate(len(controller.drives), dt)
    if type(epoch) is not int or type(observation_epoch) is not int or observation_epoch < 0 or epoch != observation_epoch:
        raise ValueError("Reference stop release observation and execution epochs differ")
    if execution_contract.observation_times[0] != time_s or time_s != observation_epoch * dt:
        raise ValueError("Reference stop release observation time differs from the declared original epoch")


class TerminalRecovery:
    def __init__(self, parameters, count, dt):
        self.parameters = parameters
        self.dt = dt
        self.window = math.ceil(parameters.window_s / dt) + 1
        self.history = [deque(maxlen=self.window) for _ in range(count)]
        self.phase = ["idle"] * count
        self.since = np.zeros(count)
        self.origin = np.zeros((count, 2))
        if parameters.reference_stop_release:
            self.reference_stop_epoch = np.full(count, -1, dtype=np.int64)
            self.reference_stop_status = ["none"] * count
            self.reference_stop_invalid_reason = [""] * count

    def reference(self, i, state, goal, mode, eligible, nominal, stop, time_s):
        """Return a mode/reference override and entry flag, or preserve guidance."""
        p = self.parameters
        stopped = state.v == 0.0 and state.omega == 0.0
        delta = np.asarray(goal[:2]) - state.q[:2]
        distance = float(np.linalg.norm(delta))
        along = float(delta @ np.array([math.cos(state.theta), math.sin(state.theta)]))
        history = self.history[i]
        entered = False
        if goal_satisfied(state, goal, nominal):
            history.clear()
            self.phase[i] = "idle"
            return mode, None, entered
        if not eligible:
            # Eligibility is controlled by the route/pocket owner. It cannot be
            # revoked mid-reverse without first stopping the negative velocity.
            history.clear()
            if self.phase[i] != "idle":
                self.phase[i] = "stop" if state.v < 0 else "brake"
            else:
                return mode, None, entered
        if self.phase[i] == "idle":
            history.append(state.q.copy())
            if len(history) < self.window:
                return mode, None, entered
            poses = np.asarray(history)
            angular_span = np.ptp([wrap_angle(q[2] - poses[0, 2]) for q in poses])
            stagnant = (
                np.linalg.norm(np.ptp(poses[:, :2], axis=0)) <= p.position_span_m
                and angular_span <= p.heading_span_rad
            )
            if not (stagnant and distance <= p.terminal_radius_m and along < -p.behind_m):
                return mode, None, entered
            self.phase[i] = "brake" if p.reverse_mode else "share"
            self.since[i] = time_s
            self.origin[i] = state.q[:2]
            entered = True
            history.clear()
        if self.phase[i] == "share":
            if not eligible or distance > p.terminal_radius_m:
                self.phase[i] = "idle"
                history.clear()
            return mode, None, entered
        if self.phase[i] == "brake":
            if not stopped:
                braking = MotionMode.YIELD_REV_STOP if state.v < 0 else MotionMode.YIELD_BRAKE
                return braking, np.zeros(2), entered
            if not eligible:
                self.phase[i] = "idle"
                return mode, None, entered
            self.phase[i] = "reverse"
            self.since[i] = time_s
        if self.phase[i] == "reverse":
            budget = stopping_distance_sampled(state.v, stop.a_stop, stop.gamma_v, stop.dt)
            if (
                goal_brake_ready(state, goal, nominal, stop)
                or distance <= max(0.03, budget + p.stop_margin_m)
                or along >= -p.release_m
                or time_s - self.since[i] >= p.max_reverse_s
                or np.linalg.norm(state.q[:2] - self.origin[i]) >= p.terminal_radius_m
            ):
                self.phase[i] = "stop"
            else:
                error = wrap_angle(math.atan2(-delta[1], -delta[0]) - state.theta)
                return (
                    MotionMode.YIELD_REV_CRUISE,
                    np.array(
                        [
                            max(stop.v_min, -1.5 * distance) * max(0.0, math.cos(error)),
                            np.clip(
                                nominal.heading_gain * error,
                                -stop.omega_max_reverse,
                                stop.omega_max_reverse,
                            ),
                        ]
                    ),
                    entered,
                )
        if self.phase[i] == "stop":
            if not stopped:
                return MotionMode.YIELD_REV_STOP, np.zeros(2), entered
            self.phase[i] = "align"
        if not eligible or distance > nominal.goal_position_tolerance:
            self.phase[i] = "idle"
            history.clear()
            return mode, None, entered
        if goal_brake_ready(state, goal, nominal, stop):
            return MotionMode.YIELD_BRAKE, np.zeros(2), entered
        error = wrap_angle(goal[2] - state.theta)
        return (
            MotionMode.CRUISE,
            np.array([0.0, np.clip(nominal.heading_gain * error, -stop.omega_max, stop.omega_max)]),
            entered,
        )

    def _recover_stop_modes(
        self, controller, states, modes, references, raw, priorities, *, constraint_options=None
    ):
        """Recover a terminal stop whose forced rate conflicts with static safety.

        No wall, pair, endpoint or cycle row is removed. A compatible legal
        forward/reverse running mode is accepted only if every local hard
        domain, and each declared cycle certificate, admits it. The QP then
        targets one-step rest with a zero-velocity CLF reference. Original
        stopping is requested again on the next observation.
        """
        started = time.perf_counter()
        count = len(states)
        changed, rejected = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
        requested = [mode.value for mode in modes]
        stop_indices = [
            i
            for i, mode in enumerate(modes)
            if self.phase[i] in ("brake", "stop")
            and mode in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP)
        ]
        checks = 0
        constraint_options = constraint_options or {}
        soft_records = [None] * count if self.parameters.finite_inward_stop_target else None
        if stop_indices:
            snapshot = controller.constraints(states, modes, priorities, **_constraint_options_for_modes(constraint_options, modes))
            checks += 1
            unavailable = [
                i
                for i in stop_indices
                if not len(
                    feasible_polygon(
                        snapshot.boxes[i],
                        [row for row in snapshot.rows[i] if row.family in ("wall", "parallel")],
                    )
                )
            ]
            if unavailable:
                candidate_modes = list(modes)
                for i in unavailable:
                    candidate_modes[i] = (
                        MotionMode.YIELD_REV_CRUISE
                        if modes[i] == MotionMode.YIELD_REV_STOP
                        else MotionMode.CRUISE
                    )
                candidate = controller.constraints(
                    states, candidate_modes, priorities, **_constraint_options_for_modes(constraint_options, candidate_modes)
                )
                checks += 1
                complete = _complete_original_hard_domain(controller, candidate)
                if complete:
                    original_modes = list(modes)
                    modes = candidate_modes
                    for i in unavailable:
                        references[i] = 0.0
                        raw[i] = controller.drives[i].raw_control(
                            states[i].nu, -states[i].nu / controller.stopping.dt
                        )
                        changed[i] = True
                        if soft_records is not None:
                            from .terminal_soft_target import finite_inward_soft_target

                            soft_raw, soft_reference, soft_record = finite_inward_soft_target(
                                controller, states, original_modes, candidate_modes, snapshot, candidate, i
                            )
                            soft_records[i] = soft_record
                            if soft_record["accepted"]:
                                raw[i], references[i] = soft_raw, soft_reference
                else:
                    rejected[unavailable] = True
        soft_record = {}
        if soft_records is not None:
            # Complete local audit data stays outside the regular npz trace;
            # per-step trace fields have fixed numerical/string shapes.
            self.last_stop_finite_inward_targets = soft_records
            soft_record = {
                "recovery_stop_finite_inward_attempted": np.array([value is not None for value in soft_records], dtype=bool),
                "recovery_stop_finite_inward_accepted": np.array([bool(value and value["accepted"]) for value in soft_records], dtype=bool),
                "recovery_stop_finite_inward_reason": ["" if value is None else value["reason"] for value in soft_records],
                "recovery_stop_finite_inward_lambda": np.array([math.nan if value is None else value.get("lambda_selected", math.nan) for value in soft_records]),
            }
        return (
            modes,
            references,
            raw,
            {
                "recovery_stop_requested_modes": requested,
                "recovery_stop_mode_changed": changed,
                "recovery_stop_mode_rejected": rejected,
                "recovery_stop_prechecks": checks,
                "recovery_stop_precheck_seconds": time.perf_counter() - started,
                **soft_record,
            },
        )

    def _release_reference_stop(
        self, controller, states, goals, modes, references, raw, priorities, eligible, nominal,
        observation_epoch, *, constraint_options,
    ):
        """Propose stop after pure geometry; commit the phase after original admission."""
        from .terminal_reference_stop import reference_stop_geometry
        from .terminal_shared_reference import (
            native_reference_domain_coverage,
            reference_stop_acceptance_kind,
        )

        started = time.perf_counter()
        acceptance_kind = reference_stop_acceptance_kind(controller)
        count = len(states)
        attempted = np.array([phase == "reverse" and eligible[i] for i, phase in enumerate(self.phase)])
        qualified, accepted = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
        reason = ["not_in_eligible_reverse"] * count
        budget, angular, envelope, margin = (np.full(count, np.nan) for _ in range(4))
        entity_counts = np.zeros(count, dtype=np.int64)
        qualifications = [None] * count
        for i in np.flatnonzero(attempted):
            value = reference_stop_geometry(
                states[i], goals[i], controller.shapes[i], controller.world, controller.stopping,
                nominal.goal_position_tolerance, controller.geometry.wall_clearance,
            )
            qualifications[i] = value
            qualified[i], reason[i] = value.qualified, value.reason
            for destination, number in (
                (budget, value.longitudinal_budget_upper), (angular, value.angular_budget_upper),
                (envelope, value.position_envelope_upper), (margin, value.static_margin_lower),
            ):
                if number is not None:
                    destination[i] = number
            entity_counts[i] = len(value.static_entities)
        self.last_reference_stop_qualifications = qualifications
        self.last_reference_stop_snapshot = None
        prechecks = 0
        nonempty = np.zeros(count, dtype=bool)
        complete = periods = endpoints = coverage = False
        if np.any(qualified):
            candidate_modes = list(modes)
            for i in np.flatnonzero(qualified):
                candidate_modes[i] = MotionMode.YIELD_REV_STOP
            candidate = controller.constraints(states, candidate_modes, priorities, **_constraint_options_for_modes(constraint_options, candidate_modes))
            self.last_reference_stop_snapshot = candidate
            prechecks = 1
            complete = _complete_original_hard_domain(controller, candidate)
            nonempty = np.array([
                bool(len(feasible_polygon(box, rows)))
                for box, rows in zip(candidate.boxes, candidate.rows, strict=True)
            ])
            if acceptance_kind == "full_period_B":
                periods = all(
                    choice.admitted and choice.certificate.admissible
                    for choice in (*candidate.static_cycle_certificates.values(), *candidate.pair_cycle_certificates.values())
                )
                endpoints = all(
                    choice.endpoint_certificate is not None and choice.endpoint_certificate.admissible
                    for choice in candidate.pair_cycle_certificates.values()
                )
                from python_sim.core.static_distance_filter import static_coverage_complete

                periods = periods and all(
                    certificate.admissible
                    for certificate in candidate.inactive_static_certificates.values()
                )
                expected_pairs = {(i, j) for i in range(count) for j in range(i + 1, count)}
                coverage = (
                    len(candidate.boxes) == len(candidate.rows) == count
                    and static_coverage_complete(controller, candidate, count)
                    and set(candidate.pair_cycle_certificates) == expected_pairs
                )
            else:
                # Empty native certificate dictionaries confer no period/B
                # qualification. The native hard-domain acceptance is named.
                periods = endpoints = False
                coverage = native_reference_domain_coverage(controller, candidate)
            if complete and coverage and (endpoints or acceptance_kind == "native_affine_hard_domains"):
                modes = candidate_modes
                for i in np.flatnonzero(qualified):
                    self.phase[i] = "stop"
                    references[i] = 0.0
                    raw[i] = controller.drives[i].raw_control(
                        states[i].nu, nominal_net_acceleration(states[i], references[i], nominal)
                    )
                    accepted[i] = True
                    reason[i] = (
                        "original_complete_stop_domain_admitted" if acceptance_kind == "full_period_B"
                        else "native_affine_hard_domains_admitted"
                    )
                    self.reference_stop_epoch[i] = observation_epoch
                    self.reference_stop_status[i] = (
                        "stopped" if states[i].v == 0 and states[i].omega == 0 else "stopping"
                    )
                    self.reference_stop_invalid_reason[i] = ""
            else:
                for i in np.flatnonzero(qualified):
                    reason[i] = (
                        "incomplete_original_certificate_coverage" if not coverage
                        else "original_period_or_endpoint_not_admissible" if acceptance_kind == "full_period_B" and (not periods or not endpoints)
                        else "original_complete_stop_domain_empty"
                    )
        record = {
            "recovery_reference_stop_geometry_attempted": attempted,
            "recovery_reference_stop_geometry_qualified": qualified,
            "recovery_reference_stop_accepted": accepted,
            "recovery_reference_stop_reason": reason,
            "recovery_reference_stop_budget_upper": budget,
            "recovery_reference_stop_angular_budget_upper": angular,
            "recovery_reference_stop_position_envelope_upper": envelope,
            "recovery_reference_stop_static_margin_lower": margin,
            "recovery_reference_stop_static_entities_checked": entity_counts,
            "recovery_reference_stop_prechecks": prechecks,
            "recovery_reference_stop_precheck_nonempty": nonempty,
            "recovery_reference_stop_precheck_period_admissible": periods,
            "recovery_reference_stop_precheck_endpoint_admissible": endpoints,
            "recovery_reference_stop_precheck_complete_coverage": coverage,
            "recovery_reference_stop_precheck_seconds": time.perf_counter() - started,
        }
        if acceptance_kind == "native_affine_hard_domains":
            record.update({
                "recovery_reference_stop_acceptance_kind": acceptance_kind,
                "recovery_reference_stop_native_algorithm": type(controller).__name__,
                "recovery_reference_stop_native_row_counts": np.array(
                    [len(rows) for rows in self.last_reference_stop_snapshot.rows]
                    if self.last_reference_stop_snapshot is not None else [0] * count,
                    dtype=np.int64,
                ),
            })
        return modes, references, raw, record

    def apply(
        self,
        controller,
        states,
        goals,
        modes,
        references,
        raw,
        priorities,
        eligible,
        nominal,
        time_s,
        *,
        guarded,
        pair_axis_history=None,
        observation_epoch=None,
        execution_contract=None,
        plant_observation=None,
    ):
        if self.parameters.feasible_braking and guarded:
            raise ValueError("Terminal mode recovery requires an unguarded safety filter")
        if self.parameters.reference_stop_release:
            from .terminal_shared_reference import (
                reference_stop_acceptance_kind,
                validate_reference_stop_execution,
            )

            validate_reference_stop_execution(
                controller, self.dt, time_s, observation_epoch, execution_contract
            )
            if reference_stop_acceptance_kind(controller) == "native_affine_hard_domains" and self.parameters.finite_inward_stop_target:
                raise ValueError("Shared native reference does not use Full finite inward targets")
            if reference_stop_acceptance_kind(controller) == "native_affine_hard_domains" and (
                pair_axis_history is not None or plant_observation is not None
            ):
                raise ValueError("Shared native reference does not borrow Full history or plant qualification")
            for i, state in enumerate(states):
                if self.reference_stop_status[i] == "stopping" and state.v == 0 and state.omega == 0:
                    self.reference_stop_status[i] = "stopped"
        modes, references, raw = list(modes), references.copy(), raw.copy()
        constraint_options = (
            {"pair_axis_history": pair_axis_history, "observation_epoch": observation_epoch}
            if getattr(controller, "pair_braking_continuation", False)
            else {}
        )
        entered = []
        for i, state in enumerate(states):
            modes[i], override, trigger = self.reference(
                i, state, goals[i], modes[i], eligible[i], nominal, controller.stopping, time_s
            )
            entered.append(trigger)
            if override is not None:
                references[i] = override
                raw[i] = controller.drives[i].raw_control(
                    state.nu, nominal_net_acceleration(state, override, nominal)
                )
        if plant_observation is not None:
            constraint_options["plant_observation"] = plant_observation.for_modes(modes)
        effective = dict(priorities)
        shared = 0
        active = [phase != "idle" for phase in self.phase]
        if (
            self.parameters.interior_drift_share
            and not guarded
            and any(active)
            and any(value != 0.5 for value in priorities.values())
        ):
            snapshot = controller.constraints(states, modes, priorities, **_constraint_options_for_modes(constraint_options, modes))
            for pair, certificate in snapshot.pairs.items():
                allocation = snapshot.allocations[pair]
                if (
                    any(active[i] for i in pair)
                    and certificate.h >= self.parameters.interior_h_m
                    and certificate.psi1 >= 0
                    and certificate.drift > 0
                    and allocation.interval.lower <= 0.5 <= allocation.interval.upper
                    and not allocation.parallel_box_fallback_i
                    and not allocation.parallel_box_fallback_j
                    and priorities[pair] != 0.5
                ):
                    effective[pair] = 0.5
                    shared += 1
        reference_stop_record = {}
        if self.parameters.reference_stop_release:
            modes, references, raw, reference_stop_record = self._release_reference_stop(
                controller, states, goals, modes, references, raw, effective, eligible, nominal,
                observation_epoch, constraint_options=constraint_options,
            )
        stop_record = {}
        if self.parameters.feasible_braking:
            modes, references, raw, stop_record = self._recover_stop_modes(
                controller,
                states,
                modes,
                references,
                raw,
                effective,
                constraint_options=constraint_options,
            )
        if self.parameters.reference_stop_release:
            invalidated = np.zeros(len(states), dtype=bool)
            for i, status in enumerate(self.reference_stop_status):
                if status == "stopping" and modes[i] not in (MotionMode.YIELD_BRAKE, MotionMode.YIELD_REV_STOP):
                    self.reference_stop_status[i] = "invalidated"
                    self.reference_stop_invalid_reason[i] = "original_stop_recovery_changed_to_running"
                    invalidated[i] = True
            reference_stop_record.update({
                "recovery_reference_stop_epoch": self.reference_stop_epoch.copy(),
                "recovery_reference_stop_episode_status": list(self.reference_stop_status),
                "recovery_reference_stop_budget_retained": np.array([
                    status in ("stopping", "stopped") for status in self.reference_stop_status
                ]),
                "recovery_reference_stop_budget_invalidated": invalidated,
                "recovery_reference_stop_budget_invalid_reason": list(self.reference_stop_invalid_reason),
            })
        record = {
            **stop_record,
            **reference_stop_record,
            "recovery_phase": list(self.phase),
            "recovery_entered": entered,
            "recovery_shared_pairs": shared,
            "effective_priorities": [effective[pair] for pair in sorted(effective)],
        }
        return modes, references, raw, effective, record


def recovery_summary(arrays):
    phases = arrays.get("recovery_phase", np.empty((0, 0)))
    result = {
        "entries": int(np.sum(arrays.get("recovery_entered", []))),
        "active_robot_steps": int(np.sum(phases != "idle")),
        "reverse_robot_steps": int(np.sum(phases == "reverse")),
        "shared_pair_steps": int(np.sum(arrays.get("recovery_shared_pairs", []))),
    }
    if "recovery_stop_mode_changed" in arrays:
        result.update(
            stop_mode_changed_robot_steps=int(np.sum(arrays["recovery_stop_mode_changed"])),
            stop_mode_rejected_robot_steps=int(np.sum(arrays["recovery_stop_mode_rejected"])),
            stop_mode_prechecks=int(np.sum(arrays["recovery_stop_prechecks"])),
        )
    if "recovery_stop_finite_inward_attempted" in arrays:
        result.update(
            finite_inward_attempted_robot_steps=int(np.sum(arrays["recovery_stop_finite_inward_attempted"])),
            finite_inward_accepted_robot_steps=int(np.sum(arrays["recovery_stop_finite_inward_accepted"])),
        )
    if "recovery_reference_stop_accepted" in arrays:
        result.update(
            reference_stop_geometry_qualified_robot_steps=int(np.sum(arrays["recovery_reference_stop_geometry_qualified"])),
            reference_stop_accepted_robot_steps=int(np.sum(arrays["recovery_reference_stop_accepted"])),
            reference_stop_budget_invalidations=int(np.sum(arrays["recovery_reference_stop_budget_invalidated"])),
        )
    return result
