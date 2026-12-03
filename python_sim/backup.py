"""Admission and execution of a cooperative, whole-fleet stopping backup.

Admission checks the candidate itself, including the terminal hold. It never
replaces a failed candidate by a QP solution and then calls that backup safe.
The execution contract is exact nominal replay: every peer participates, the
model/map/priority context stays fixed, and all observed states match the plan.
Configuration updates construct a newer controller and call reconfigure;
in-place model changes are outside this fixed-configuration contract.
This is a finite-trajectory check, not a robust invariant-set certificate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from python_sim._backup_rollout import stopping_rollout
from python_sim.benchmarks.world import swept_clearance_bounds
from python_sim.controller import ConstraintSnapshot, DistributedSafetyFilter, FilterResult
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.core.types import finite_vector
from python_sim.dynamics.diff_drive_2nd_order import State, StepResult, wrap_angle


class GuardUnavailable(RuntimeError):
    def __init__(self, message, reason=None, admission=None):
        super().__init__(message)
        self.reason, self.admission = reason, admission


@dataclass(frozen=True)
class TerminalPose:
    robot: int
    pose: np.ndarray
    position_tolerance: float
    heading_tolerance: float

    def __post_init__(self):
        object.__setattr__(self, "pose", finite_vector(self.pose, 3, "terminal pose"))
        if not isinstance(self.robot, int) or self.robot < 0:
            raise ValueError("Terminal robot index must be a nonnegative integer")
        if not all(
            math.isfinite(v) and v > 0 for v in (self.position_tolerance, self.heading_tolerance)
        ):
            raise ValueError("Terminal pose tolerances must be finite and positive")


@dataclass(frozen=True)
class BackupIssue:
    code: str
    step: int
    time_s: float
    robot: int | None = None
    label: str = ""
    value: float | None = None
    required: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class BackupAdmission:
    issues: tuple[BackupIssue, ...]
    metrics: dict
    arrays: dict[str, np.ndarray]
    _checked: tuple[ConstraintSnapshot, ...] | None = field(default=None, repr=False, compare=False)

    @property
    def accepted(self) -> bool:
        return not self.issues

    def summary(self) -> dict:
        return {
            **self.metrics,
            "accepted": self.accepted,
            "rejection_reasons": [vars(issue) for issue in self.issues],
            "scope": "joint nominal stopping and hold; exact peer replay; not recursive feasibility under normal control",
        }


class BackupAdmissionChecker:
    def __init__(
        self,
        controller: DistributedSafetyFilter,
        *,
        max_time: float = 10.0,
        substeps: int = 10,
        batch: bool = True,
        braking_fraction=(1.0, 1.0),
    ):
        if not math.isfinite(max_time) or max_time <= 0:
            raise ValueError("Backup horizon must be finite and positive")
        if not isinstance(substeps, int) or substeps < 1:
            raise ValueError("Backup physical check substeps must be a positive integer")
        self.controller, self.max_time, self.substeps = controller, max_time, substeps
        self.batch = batch
        fraction = finite_vector(braking_fraction, 2, "braking fraction")
        if np.any(fraction < 0) or np.any(fraction > 1):
            raise ValueError("Braking fractions must lie between the slow and fast box endpoints")
        self.braking_fraction = tuple(float(x) for x in fraction)

    @property
    def rule(self):
        if self.braking_fraction == (1.0, 1.0):
            return "maximum admissible dual-channel square-root stopping"
        return f"fixed box-fraction square-root stopping {self.braking_fraction}"

    def _controls(self, states, modes, snapshot):
        if self.braking_fraction == (1.0, 1.0):
            return snapshot.brake_inputs
        controls = []
        fraction = np.asarray(self.braking_fraction)
        for s, m, d in zip(states, modes, self.controller.drives, strict=True):
            box = net_input_box(s, m, d, self.controller.stopping)
            slow, fast = (
                np.minimum(abs(box.lower), abs(box.upper)),
                np.maximum(abs(box.lower), abs(box.upper)),
            )
            magnitude = np.where(fraction == 1, fast, slow + fraction * (fast - slow))
            controls.append(d.raw_control(s.nu, np.where(s.nu >= 0, -magnitude, magnitude)))
        return np.asarray(controls)

    def assess(self, initial_states, *, priorities=None, terminal_poses=()) -> BackupAdmission:
        start = time.perf_counter()
        c = self.controller
        states = list(initial_states)
        if len(states) != len(c.drives) or any(p.robot >= len(states) for p in terminal_poses):
            raise ValueError("Backup states and terminal requirements must match the fleet")
        rollout = None
        # Prediction only batches motion. Every constraint sample uses the
        # current controller, including custom or advanced implementations.
        if self.batch and c.linear_stopping is None:
            rollout = stopping_rollout(c, states, self.max_time, self.substeps, self.braking_fraction)
        used_motion = False
        snapshots = []
        dt, tolerance = c.stopping.dt, c.solver.parameters.feasibility_tolerance
        issues: dict[tuple, BackupIssue] = {}

        def note(code, k, robot=None, label="", value=None, required=None, detail=""):
            issue = BackupIssue(code, k, k * dt, robot, label, value, required, detail)
            key = (code, robot, label)
            old = issues.get(key)
            if old is None or (value is not None and value < old.value):
                issues[key] = issue

        history = [np.array([s.as_array() for s in states])]
        trace = {
            key: []
            for key in (
                "controls",
                "modes",
                "minimum_h",
                "minimum_residual",
                "minimum_parallel_residual",
                "pair_clearance_lower_bound",
                "wall_clearance_lower_bound",
            )
        }
        minimum_h = minimum_residual = pair_bound = wall_bound = math.inf
        worst_row = None
        violated_rows = 0
        stopped = terminal_hold_verified = False
        input_verified = True
        # Stop within the horizon, then check one stationary hold interval.
        max_steps = math.floor(self.max_time / dt + 1e-12)
        for k in range(max_steps + 1):
            stopped = all(s.v == 0 and s.omega == 0 for s in states)
            modes = [
                MotionMode.YIELD_HOLD
                if s.v == 0 and s.omega == 0
                else MotionMode.YIELD_REV_STOP
                if s.v < 0
                else MotionMode.YIELD_BRAKE
                for s in states
            ]
            try:
                snapshot = c.constraints(states, modes, priorities)
            except ValueError as error:
                note("invalid_stop_domain", k, detail=str(error))
                input_verified = False
                break
            snapshots.append(snapshot)
            controls = self._controls(states, modes, snapshot)
            h = min(
                float(np.min(snapshot.minimum_wall_h)),
                min((p.h for p in snapshot.pairs.values()), default=math.inf),
            )
            minimum_h = min(minimum_h, h)
            for i, wall_h in enumerate(snapshot.minimum_wall_h):
                if wall_h < 0:
                    note("sampled_wall_h", k, i, value=float(wall_h), required=0.0)
            for pair, evaluation in snapshot.pairs.items():
                if evaluation.h < 0:
                    note(
                        "sampled_pair_h",
                        k,
                        label=f"pair:{pair[0]}:{pair[1]}",
                        value=evaluation.h,
                        required=0.0,
                    )
            residual = parallel_residual = math.inf
            terminal_hold_verified = stopped
            for i, (box, rows, control) in enumerate(
                zip(snapshot.boxes, snapshot.rows, controls, strict=True)
            ):
                if not box.contains(control, tolerance):
                    note("stop_input_box", k, i)
                    input_verified = terminal_hold_verified = False
                for row in rows:
                    value = row.residual(control)
                    residual = min(residual, value)
                    if row.family == "parallel":
                        parallel_residual = min(parallel_residual, value)
                    if value < minimum_residual:
                        minimum_residual = value
                        worst_row = {
                            "time_s": k * dt,
                            "robot": i,
                            "label": row.label,
                            "normal": row.normal,
                            "offset": row.offset,
                            "control": control,
                        }
                    if value < -tolerance:
                        violated_rows += 1
                        terminal_hold_verified = False
                        note(
                            "terminal_hold_constraint" if stopped else f"{row.family}_constraint",
                            k,
                            i,
                            row.label,
                            value,
                            -tolerance,
                        )
            if k == max_steps and not stopped:
                note(
                    "stop_horizon_exceeded", k, detail="Both channels must stop within the horizon"
                )
                break
            try:
                motion_matches = (
                    rollout is not None
                    and k < len(rollout.states)
                    and np.array_equal(np.array([state.as_array() for state in states]), rollout.states[k])
                    and np.array_equal(controls, rollout.controls[k])
                )
                if motion_matches:
                    actual_net = np.array([
                        drive.net_acceleration(state, control)
                        for drive, state, control in zip(c.drives, states, controls, strict=True)
                    ])
                    motion_matches = np.array_equal(actual_net, rollout.net_accelerations[k])
                if motion_matches:
                    steps = []
                    for i, drive in enumerate(c.drives):
                        dense = rollout.dense[k, i]
                        inputs = (actual_net[i] - drive.damping_batch(dense[:, 3:])) / drive.parameters.gains
                        steps.append(StepResult(State(*dense[-1]), actual_net[i], rollout.times, dense, inputs))
                    used_motion = True
                else:
                    rollout = None
                    steps = [
                        drive.step(state, control, dt, self.substeps)
                        for drive, state, control in zip(c.drives, states, controls, strict=True)
                    ]
            except ValueError as error:
                note("actuator_or_compensation", k, detail=str(error))
                input_verified = terminal_hold_verified = False
                break
            pairs, walls = swept_clearance_bounds(steps, c.world, c.shapes)
            local_pair = min(pairs.values(), default=math.inf)
            pair_bound, wall_bound = min(pair_bound, local_pair), min(wall_bound, float(min(walls)))
            for pair, bound in pairs.items():
                if bound < c.geometry.pair_clearance:
                    note(
                        "pair_clearance",
                        k,
                        label=f"pair:{pair[0]}:{pair[1]}",
                        value=bound,
                        required=c.geometry.pair_clearance,
                    )
            for i, bound in enumerate(walls):
                if bound < c.geometry.wall_clearance:
                    note(
                        "wall_clearance",
                        k,
                        i,
                        value=float(bound),
                        required=c.geometry.wall_clearance,
                    )
            for key, value in {
                "controls": controls,
                "modes": [m.value for m in modes],
                "minimum_h": h,
                "minimum_residual": residual,
                "minimum_parallel_residual": parallel_residual
                if math.isfinite(parallel_residual)
                else np.nan,
                "pair_clearance_lower_bound": local_pair,
                "wall_clearance_lower_bound": walls,
            }.items():
                trace[key].append(value)
            if stopped:
                for requirement in terminal_poses:
                    state = states[requirement.robot]
                    position = float(np.linalg.norm(state.q[:2] - requirement.pose[:2]))
                    heading = abs(wrap_angle(state.theta - requirement.pose[2]))
                    for label, error, limit in [
                        ("position", position, requirement.position_tolerance),
                        ("heading", heading, requirement.heading_tolerance),
                    ]:
                        if error > limit:
                            note(
                                "terminal_pose",
                                k,
                                requirement.robot,
                                label,
                                limit - error,
                                0.0,
                                f"error={error}; tolerance={limit}",
                            )
                break
            states = [step.state for step in steps]
            history.append(np.array([s.as_array() for s in states]))
        arrays = {key: np.asarray(value) for key, value in trace.items()}
        arrays.update(
            states=np.array(history),
            times=np.arange(len(history)) * dt,
            check_times=np.arange(len(trace["controls"])) * dt,
        )
        for array in arrays.values():
            array.setflags(write=False)
        geometry_verified = bool(
            minimum_h >= 0
            and math.isfinite(wall_bound)
            and pair_bound >= c.geometry.pair_clearance
            and wall_bound >= c.geometry.wall_clearance
        )

        # None denotes an unevaluated metric or the absence of a robot pair.
        def finite_or_none(value):
            return float(value) if math.isfinite(value) else None

        metrics = {
            "initial_states": history[0],
            "final_states": history[-1],
            "backup_rule": self.rule,
            "braking_fraction": self.braking_fraction,
            "both_channels_stopped": stopped,
            "stop_time_s": (len(history) - 1) * dt if stopped else None,
            "minimum_sampled_h": finite_or_none(minimum_h),
            "pair_clearance_lower_bound_m": finite_or_none(pair_bound),
            "wall_clearance_lower_bound_m": finite_or_none(wall_bound),
            "geometry_verified": geometry_verified,
            "minimum_backup_constraint_residual": finite_or_none(minimum_residual),
            "worst_row": worst_row,
            "backup_violated_rows": violated_rows,
            "backup_common_feasible": input_verified and violated_rows == 0,
            "input_verified": input_verified,
            "terminal_hold_verified": terminal_hold_verified,
            "terminal_pose_verified": stopped
            and not any(i.code == "terminal_pose" for i in issues.values()),
            "lookahead_limit_s": self.max_time,
            "check_interval_s": dt / self.substeps,
            "constraint_tolerance": tolerance,
            "assessment_seconds": time.perf_counter() - start,
            "assessment_backend": "batch_motion" if used_motion else "scalar",
        }
        return BackupAdmission(tuple(issues.values()), metrics, arrays, tuple(snapshots))

@dataclass(frozen=True)
class ControlDecision:
    controls: np.ndarray
    modes: tuple[MotionMode, ...]
    source: str
    constraints: ConstraintSnapshot
    filtered: FilterResult | None
    event: dict | None = None

    @property
    def residuals(self) -> list[np.ndarray]:
        return [
            np.array([r.residual(u) for r in rows])
            for rows, u in zip(self.constraints.rows, self.controls, strict=True)
        ]


class BackupSupervisor:
    """Select an admitted joint backup, otherwise execute the ordinary QP.

    A rejected or invalidated plan provides no safety guarantee. The ordinary
    QP can return Tier 2; callers must retain its slack/failure diagnostics.
    A completed backup remains in joint hold until explicit release.
    """

    def __init__(
        self,
        controller: DistributedSafetyFilter,
        *,
        max_time=10.0,
        substeps=10,
        fractions=((1.0, 1.0), (0.0, 0.0)),
    ):
        self.controller = controller
        self.checkers = tuple(
            BackupAdmissionChecker(
                controller, max_time=max_time, substeps=substeps, braking_fraction=f
            )
            for f in fractions
        )
        self.checker = self.checkers[0]
        self.last_admission: BackupAdmission | None = None
        self._plan: BackupAdmission | None = None
        self._index = 0
        self._context = None

    def arm(self, states, priorities=None):
        """Check initial state backup admission."""
        last_adm = None
        for checker in self.checkers:
            last_adm = checker.assess(states, priorities=priorities)
            if last_adm.accepted:
                self.last_admission = last_adm
                return last_adm
        self.last_admission = last_adm
        if last_adm is None or not last_adm.accepted:
            raise GuardUnavailable("initial_backup_rejected", reason="initial_backup_rejected", admission=self.last_admission)
        return self.last_admission

    @property
    def active(self) -> bool:
        return self._plan is not None

    def release(self):
        """Explicitly return to the normal controller; no successor-set claim."""
        self._plan, self._index, self._context = None, 0, None

    def reconfigure(self, controller: DistributedSafetyFilter):
        """Bind a newer fixed configuration and discard its predecessor's plan."""
        if controller.configuration_version <= self.controller.configuration_version:
            raise ValueError("Backup configuration updates require a newer configuration_version")
        checkers = tuple(
            BackupAdmissionChecker(
                controller,
                max_time=checker.max_time,
                substeps=checker.substeps,
                batch=checker.batch,
                braking_fraction=checker.braking_fraction,
            )
            for checker in self.checkers
        )
        self.release()
        self.controller, self.checkers = controller, checkers
        self.checker = checkers[0]
        self.last_admission = None

    def _context_key(self, priorities):
        c = self.controller
        priority = tuple(
            (i, j, 0.5 if priorities is None else priorities.get((i, j), 0.5))
            for i in range(len(c.drives))
            for j in range(i + 1, len(c.drives))
        )
        return c.configuration_version, priority

    def step(
        self,
        states,
        modes,
        nominal_controls,
        references=None,
        priorities=None,
        *,
        request_backup=False,
        terminal_poses=(),
    ) -> ControlDecision:
        c, event = self.controller, None
        if self._plan is not None:
            observed = np.array([s.as_array() for s in states])
            if not np.array_equal(observed, self._plan.arrays["states"][self._index]):
                event = {"status": "invalidated", "reason": "state_mismatch"}
                self.release()
            elif self._context != self._context_key(priorities):
                event = {"status": "invalidated", "reason": "context_changed"}
                self.release()
        if request_backup and self._plan is None:
            admission = None
            for checker in self.checkers:
                admission = checker.assess(
                    states, priorities=priorities, terminal_poses=terminal_poses
                )
                if admission.accepted:
                    break
            self.last_admission = admission
            event = {
                "status": "accepted" if admission.accepted else "rejected",
                "admission": admission.summary(),
                "previous_event": event,
            }
            if admission.accepted:
                self._plan, self._index = admission, 0
                self._context = self._context_key(priorities)
        if self._plan is not None:
            k, plan = self._index, self._plan
            backup_modes = tuple(MotionMode(mode) for mode in plan.arrays["modes"][k])
            snapshot = (
                c.constraints(states, backup_modes, priorities)
                if plan._checked is None
                else plan._checked[k]
            )
            controls = plan.arrays["controls"][k]
            holding = k == len(plan.arrays["states"]) - 1
            self._index += int(not holding)
            event = event or {
                "status": "backup_suffix",
                "sample_index": k,
                "reasons": ("backup_active",),
                "prepare_seconds": 0.0,
                "candidate_attempts": (),
                "candidate_tiers": [],
                "candidate_maximum_slack": [],
                "candidate_controls": [],
                "candidate_modes": [m.value for m in backup_modes],
            }
            event.setdefault("candidate_tiers", [])
            event.setdefault("candidate_maximum_slack", [])
            event.setdefault("candidate_controls", [])
            event.setdefault("candidate_modes", [m.value for m in backup_modes])
            return ControlDecision(
                controls,
                backup_modes,
                "backup_hold" if holding else "backup",
                snapshot,
                None,
                event,
            )
        filtered = c.filter(states, modes, nominal_controls, references, priorities)
        default_event = {
            "status": "normal_admitted",
            "sample_index": 0,
            "reasons": (),
            "prepare_seconds": 0.0,
            "candidate_attempts": (),
            "candidate_tiers": [s.tier for s in filtered.solutions],
            "candidate_maximum_slack": [s.maximum_slack for s in filtered.solutions],
            "candidate_controls": [s.control.tolist() for s in filtered.solutions],
            "candidate_modes": [m.value for m in modes],
        }
        if event is None:
            event = default_event
        else:
            for key, val in default_event.items():
                event.setdefault(key, val)
        return ControlDecision(
            np.array([s.control for s in filtered.solutions]),
            tuple(modes),
            "qp",
            filtered,
            filtered,
            event,
        )
