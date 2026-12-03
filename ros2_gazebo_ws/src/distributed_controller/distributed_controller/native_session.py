"""Common source-clock task/noise wiring for native numerical candidates."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from python_sim.dynamics.diff_drive_2nd_order import State, wrap_angle
from python_sim.core.types import configuration_version as checked_version

from .fleet_policy import FleetTaskPolicy, PolicyStep, TaskView, _number
from .native_runtime import (
    NativeFleetStep,
    NativeLocalStep,
    SourceEpochError,
    StrictSourceGrid,
    build_native_runtime,
    resolve_native_config,
)
from .runtime import BoundedNoise, quantize_rest


def load_native_task_config(path, *, source_clock_origin_ns):
    """Read exact baseline declarations directly, before any legacy QP loader."""
    config = resolve_native_config(json.loads(Path(path).read_text(encoding="utf-8")))
    return config, TaskView.from_config(config, source_clock_origin_ns=source_clock_origin_ns)


def _epoch_or_none(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None
    return int(value) if value >= 0 else None


def _state_arrays(states):
    return [s.as_array().tolist() for s in states]


@dataclass(frozen=True)
class SessionClockRecord:
    source_clock_origin_ns: int
    before: tuple
    after: tuple
    recovery_epoch_ns: int | None

    def to_dict(self):
        return {
            "source_clock_origin_ns": self.source_clock_origin_ns,
            "before": dict(self.before),
            "after": dict(self.after),
            "recovery_epoch_ns": self.recovery_epoch_ns,
        }


@dataclass(frozen=True)
class ObservationRecord:
    source_epoch_ns: int
    received_epoch_ns: int
    source_index: int
    source_states: tuple
    injected_states: tuple
    observed_states: tuple
    noise_active: bool
    noise_seed: int
    noise_onset_ns: int
    rest_quantization_tolerance: float

    def to_dict(self):
        increments, quantization = [], []
        for source, injected, observed in zip(
            self.source_states, self.injected_states, self.observed_states, strict=True
        ):
            delta = injected.as_array() - source.as_array()
            delta[2] = wrap_angle(injected.theta - source.theta)
            residual = observed.as_array() - injected.as_array()
            residual[2] = wrap_angle(observed.theta - injected.theta)
            increments.append(delta.tolist())
            quantization.append(residual.tolist())
        return {
            "source_epoch_ns": self.source_epoch_ns,
            "received_epoch_ns": self.received_epoch_ns,
            "observation_age_ns": self.received_epoch_ns - self.source_epoch_ns,
            "source_index": self.source_index,
            "robot_ids": [0, 1],
            "source_states": _state_arrays(self.source_states),
            "injected_states": _state_arrays(self.injected_states),
            "observed_states": _state_arrays(self.observed_states),
            "noise_active": self.noise_active,
            "noise_mode": BoundedNoise.INDEXED,
            "noise_seed": self.noise_seed,
            "noise_onset_ns": self.noise_onset_ns,
            "noise_keys": [
                f"amr-bounded-noise/source_epoch_v1/{self.noise_seed}/{i}/{self.source_epoch_ns}"
                for i in range(2)
            ]
            if self.noise_active
            else [],
            "pose_noise_increment": increments,
            "rest_quantization_residual": quantization,
            "rest_quantization_tolerance": self.rest_quantization_tolerance,
        }


@dataclass(frozen=True)
class NativeSessionStep:
    status: str
    reason: str | None
    source_epoch_ns: int | None
    received_epoch_ns: int | None
    configuration_version: int
    observation: ObservationRecord | None
    policy: PolicyStep | None
    local_steps: tuple[NativeLocalStep, ...]
    fleet_step: NativeFleetStep | None
    candidate_net_controls: tuple | None
    transport_brake_required: bool
    policy_seconds: float | None
    complete_seconds: float
    rejected_source_epoch_repr: str | None = None
    rejected_received_epoch_repr: str | None = None
    source_snapshot: tuple | str | None = None
    clock: SessionClockRecord | None = None


class NativeTaskSession:
    """One source observation, one policy step, and two local QPs or one owner.

    Rejected observations produce no command candidate and require a transport
    fault brake. A native owner may return its own numerical brake candidate
    after a native failure. Neither path publishes or verifies execution.
    """

    def __init__(self, config, *, source_clock_origin_ns, seed=0):
        self._config = resolve_native_config(config)
        self.task = TaskView.from_config(
            self._config, source_clock_origin_ns=source_clock_origin_ns
        )
        runtime, observation = self._config["runtime"], self._config.get("observation", {})
        if observation.get("noise_mode") != BoundedNoise.INDEXED:
            raise ValueError("Native task sessions require explicit source_epoch_v1 noise")
        self.noise = BoundedNoise(
            seed,
            observation.get("position_error_m", 0.0),
            observation.get("yaw_error_rad", 0.0),
            observation.get("bias_y_m", 0.0),
            mode=BoundedNoise.INDEXED,
        )
        if "seed" in observation and observation["seed"] != self.noise.seed:
            raise ValueError("The declared observation seed must match the session seed")
        onset = _number(observation.get("start_after_s", 0.0), "start_after_s")
        if round(onset * 1e9) >= self.task.max_time_ns:
            raise ValueError("Noise onset must lie inside the original task horizon")
        self.noise_onset_ns = self.task.source_clock_origin_ns + round(onset * 1e9)
        self.max_age_ns = round(
            _number(runtime["max_observation_age_s"], "max_observation_age_s", positive=True) * 1e9
        )
        if self.max_age_ns == 0:
            raise ValueError("Observation age budget must be at least one nanosecond")
        delay = _number(observation.get("delay_s", 0.0), "delay_s")
        if delay > 1:
            raise ValueError("Declared observation transport delay must lie in [0, 1] seconds")
        blackout = runtime.get("observation_blackout")
        self.blackout_ns = None
        if blackout:
            if set(blackout) != {"after_s", "duration_s"}:
                raise ValueError("Blackout must declare exactly after_s and duration_s")
            after = round(_number(blackout["after_s"], "blackout.after_s") * 1e9)
            duration = round(
                _number(blackout["duration_s"], "blackout.duration_s", positive=True) * 1e9
            )
            if duration == 0 or after + duration > self.task.max_time_ns:
                raise ValueError("Blackout must have positive duration inside the task horizon")
            self.blackout_ns = (after, after + duration)
        self.policy = FleetTaskPolicy(self._config, self.task)
        self.grid = StrictSourceGrid(self.task.source_clock_origin_ns)
        self.configuration_version = checked_version(self._config["common"].get("configuration_version", 0))
        self.backend = (
            "native_dmpc_owner"
            if self._config["resolved_method_options"].get("controller") == "dmpc"
            else "native_local_qp"
        )
        self.owner = None
        self.local_filters = ()
        if self.backend == "native_dmpc_owner":
            self.owner = build_native_runtime(
                self._config,
                task=self.task.to_dmpc_task(),
                source_clock_origin_ns=self.task.source_clock_origin_ns,
            )
        else:
            self.local_filters = tuple(
                build_native_runtime(self._config, robot_id=i) for i in range(2)
            )
        self.valid, self.failure_reason, self.recovery_epoch_ns = True, None, None
        self.local_qp_calls = [0, 0]

    @property
    def config(self):
        return deepcopy(self._config)

    def _clock_state(self):
        return tuple(
            sorted(
                {
                    "expected_ns": self.grid.expected_ns,
                    "last_seen_ns": self.grid.last_seen_ns,
                    "session_valid": self.valid,
                    "policy_steps": self.policy.steps,
                    "owner_generation": None if self.owner is None else self.owner.generation,
                    "owner_calls": None if self.owner is None else self.owner.controller.calls,
                    "local_qp_calls": tuple(self.local_qp_calls),
                }.items()
            )
        )

    def _clock_record(self, before):
        return SessionClockRecord(
            self.task.source_clock_origin_ns, before, self._clock_state(), self.recovery_epoch_ns
        )

    def _reject(
        self,
        status,
        reason,
        source_epoch_ns,
        received_epoch_ns,
        started,
        *,
        before,
        source_snapshot,
        ignored=False,
    ):
        if not ignored:
            self.valid, self.failure_reason = False, reason
            self.grid.record(source_epoch_ns)
            if self.owner is not None:
                self.owner.invalidate(reason)
                self.owner.grid.record(source_epoch_ns)
        source, received = _epoch_or_none(source_epoch_ns), _epoch_or_none(received_epoch_ns)
        return NativeSessionStep(
            status,
            reason,
            source,
            received,
            self.configuration_version,
            None,
            None,
            (),
            None,
            None,
            not ignored,
            None,
            time.perf_counter() - started,
            None if source is not None else repr(source_epoch_ns),
            None if received is not None else repr(received_epoch_ns),
            source_snapshot,
            self._clock_record(before),
        )

    def recover(self, source_epoch_ns):
        """Explicit recovery at a future original boundary; never replay missing calls."""
        if self.valid:
            raise ValueError("An active session does not need recovery")
        self.grid.check(source_epoch_ns, consecutive=False)
        if self.recovery_epoch_ns is not None and int(source_epoch_ns) <= self.recovery_epoch_ns:
            raise ValueError("Recovery must advance beyond the previous recovery boundary")
        if int(source_epoch_ns) >= self.task.source_clock_origin_ns + self.task.max_time_ns:
            raise ValueError("A timed-out original task cannot recover with a longer horizon")
        relative = int(source_epoch_ns) - self.task.source_clock_origin_ns
        if self.blackout_ns is not None and self.blackout_ns[0] <= relative < self.blackout_ns[1]:
            raise ValueError("Recovery cannot resume inside the declared source blackout")
        if self.owner is not None:
            self.owner.recover(source_epoch_ns)
        self.grid.expected_ns = int(source_epoch_ns)
        self.valid, self.failure_reason = True, None
        self.recovery_epoch_ns = int(source_epoch_ns)

    def observe(self, source_epoch_ns, source_states, received_epoch_ns):
        started = time.perf_counter()
        before = self._clock_state()
        try:
            source_states = tuple(source_states)
            source_snapshot = tuple(
                tuple(float(v) for v in state.as_array())
                if isinstance(state, State)
                else repr(state)
                for state in source_states
            )
        except TypeError:
            source_snapshot = repr(source_states)
        try:
            index = self.grid.check(source_epoch_ns, consecutive=self.valid)
        except SourceEpochError as error:
            ignored = error.reason in ("duplicate", "out_of_order")
            return self._reject(
                ("ignored_" if ignored else "rejected_") + error.reason,
                error.reason,
                source_epoch_ns,
                received_epoch_ns,
                started,
                before=before,
                source_snapshot=source_snapshot,
                ignored=ignored,
            )
        epoch, received = int(source_epoch_ns), _epoch_or_none(received_epoch_ns)
        reason = None
        if received is None:
            reason = "invalid_received_epoch"
        elif received < epoch:
            reason = "received_before_source"
        elif received - epoch > self.max_age_ns:
            reason = "observation_expired"
        relative = epoch - self.task.source_clock_origin_ns
        if relative >= self.task.max_time_ns:
            reason = "original_task_timeout"
        elif self.blackout_ns is not None and self.blackout_ns[0] <= relative < self.blackout_ns[1]:
            reason = "observation_blackout"
        elif not self.valid and reason is None:
            reason = "session_invalid_requires_recovery"
        if reason is not None:
            return self._reject(
                "rejected_" + reason,
                reason,
                epoch,
                received_epoch_ns,
                started,
                before=before,
                source_snapshot=source_snapshot,
            )
        try:
            states = tuple(source_states)
            if len(states) != 2 or any(not isinstance(s, State) for s in states):
                raise ValueError("Source snapshot must contain two finite State values")
            active = epoch >= self.noise_onset_ns
            injected = (
                tuple(self.noise.apply(states, source_epoch_ns=epoch, robot_ids=(0, 1)))
                if active
                else states
            )
            observed = tuple(quantize_rest(injected, self.task.rest_quantization_tolerance))
            envelope = ObservationRecord(
                epoch,
                received,
                index,
                states,
                injected,
                observed,
                active,
                self.noise.seed,
                self.noise_onset_ns,
                self.task.rest_quantization_tolerance,
            )
            policy_started = time.perf_counter()
            policy = self.policy.step(observed, epoch)
            policy_seconds = time.perf_counter() - policy_started
        except (TypeError, ValueError) as error:
            return self._reject(
                "rejected_observation_or_policy",
                f"{type(error).__name__}:{error}",
                epoch,
                received,
                started,
                before=before,
                source_snapshot=source_snapshot,
            )
        local, fleet, net, brake_required, status, native_reason = (
            (),
            None,
            None,
            False,
            "native",
            None,
        )
        partial_local = []
        try:
            arguments = (
                observed,
                policy.effective_modes,
                policy.raw_nominal_controls,
                policy.references,
                policy.priorities,
            )
            if self.owner is not None:
                fleet = self.owner.step(epoch, *arguments)
                status = fleet.status
                net = fleet.net_controls
                brake_required = bool(fleet.metrics.get("transport_brake_required", False))
                if status != "native":
                    self.valid = False
                    native_reason = self.failure_reason = self.owner.failure_reason
            else:
                for i, adapter in enumerate(self.local_filters):
                    self.local_qp_calls[i] += 1
                    partial_local.append(adapter.solve(*arguments))
                local = tuple(partial_local)
                net = [step.net_control for step in local]
            if net is not None:
                array = np.array(net, dtype=float)
                if array.shape != (2, 2) or not np.isfinite(array).all():
                    raise ValueError("A candidate must contain two finite native NET controls")
                net = tuple(tuple(float(v) for v in row) for row in array)
        except Exception as error:
            local = tuple(partial_local)
            self.valid, self.failure_reason = (
                False,
                f"native_call_failed:{type(error).__name__}:{error}",
            )
            status, native_reason, net, brake_required = (
                "native_call_failed",
                self.failure_reason,
                None,
                True,
            )
            if self.owner is not None:
                self.owner.invalidate(self.failure_reason)
                self.owner.grid.record(epoch)
        self.grid.record(epoch)
        return NativeSessionStep(
            status,
            native_reason,
            epoch,
            received,
            self.configuration_version,
            envelope,
            policy,
            local,
            fleet,
            net,
            brake_required,
            policy_seconds,
            time.perf_counter() - started,
            source_snapshot=source_snapshot,
            clock=self._clock_record(before),
        )
