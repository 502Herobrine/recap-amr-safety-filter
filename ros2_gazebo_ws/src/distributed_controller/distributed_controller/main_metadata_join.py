"""Optional MAIN exact-epoch metadata join; no ROS/core/noise/policy imports.

The existing scenario first constructs one observation from declared observed
states. This helper attaches typed plants to that already constructed object.
It never reads or changes states/references, reruns noise, or changes a deadline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TICK_NS = 1_000_000
PERIOD_NS = 20_000_000


def epoch_ns(message):
    return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec


@dataclass
class _Slot:
    plants: dict = field(default_factory=dict)
    observation: object = None


class MainMetadataJoin:
    """One optional shared aid for Full/Poly/DMPC, disabled by default.

    Received PlantSample messages are retained as immutable callback objects.
    A conflicting/duplicate/stale packet is refused instead of replacing the
    first packet. reset() is an explicit metadata lifecycle operation only.
    """

    def __init__(self, count, *, enabled=False, capacity=10, synchronous=True):
        if not 1 <= count <= 8 or capacity < 1:
            raise ValueError("invalid metadata join capacity/fleet")
        self.count, self.enabled = count, enabled
        self.capacity, self.synchronous = capacity, synchronous
        self._pending, self._last, self._sessions = {}, -1, None
        self._minimum_epoch = -1

    def reset(self):
        self._pending.clear()
        self._last, self._sessions = -1, None
        self._minimum_epoch = -1

    def _slot(self, epoch):
        if epoch <= self._last or epoch < self._minimum_epoch:
            raise ValueError("stale metadata/observation epoch")
        if epoch not in self._pending:
            if len(self._pending) >= self.capacity:
                raise ValueError("metadata join capacity exhausted")
            self._pending[epoch] = _Slot()
        return self._pending[epoch]

    def remember_plant(self, robot_id, plant):
        if not self.enabled:
            return "disabled"
        epoch = epoch_ns(plant)
        if (plant.header.frame_id != "world" or plant.execution_scope != 0
                or plant.robot_id != robot_id or not 0 <= robot_id < self.count
                or plant.fleet_count != self.count or epoch < TICK_NS
                or epoch % PERIOD_NS or plant.next_force_epoch_ns != epoch):
            raise ValueError("plant MAIN/frame/robot/fleet/epoch mismatch")
        if (plant.actuator_metadata_schema_version != 3 or not plant.memory_valid
                or plant.memory_phase != 1 or plant.memory_last_force_epoch_ns != epoch - TICK_NS
                or plant.next_force_dt_ns != TICK_NS or not plant.reference_pre_valid
                or plant.reference_pre_phase != 1 or plant.reference_pre_epoch_ns != epoch):
            raise ValueError("plant PRE phase/reference/force-step mismatch")
        if (plant.calibration_session_id or plant.calibration_profile_id
                or plant.independent_gain_supported or plant.pointwise_supported or plant.finite_supported):
            raise ValueError("MAIN metadata cannot carry calibration/support authority")
        if self._sessions is not None:
            expected = self._sessions[robot_id]
            if (plant.session_generation, plant.session_barrier_steady_ns) != expected:
                raise ValueError("plant lifecycle identity changed without reset")
        slot = self._slot(epoch)
        if robot_id in slot.plants:
            raise ValueError("duplicate plant at source epoch")
        slot.plants[robot_id] = plant
        return "remembered"

    def remember_observation(self, observation):
        if not self.enabled:
            # Exact same object; no new plants/scope fields or source timing.
            return observation
        epoch = epoch_ns(observation)
        if observation.header.frame_id != "world" or epoch < TICK_NS or epoch % PERIOD_NS:
            raise ValueError("observation source epoch/frame mismatch")
        slot = self._slot(epoch)
        if slot.observation is not None:
            raise ValueError("duplicate already constructed observation")
        slot.observation = observation
        return None

    def pop_ready(self):
        if not self.enabled:
            return None
        eligible = [e for e, slot in self._pending.items() if slot.observation is not None]
        if not eligible:
            return None
        epoch = min(eligible)
        slot = self._pending[epoch]
        if len(slot.plants) != self.count:
            return None
        plants = [slot.plants[i] for i in range(self.count)]
        if len({p.plant_model_version for p in plants}) != 1:
            raise ValueError("fleet physical model tokens disagree")
        if self.synchronous and (len({p.source_steady_ns for p in plants}) != 1
                or len({p.session_barrier_steady_ns for p in plants}) != 1):
            raise ValueError("synchronous source wall/barrier mismatch")
        # This pins plugin lifecycle provenance, not a calibrated model identity.
        sessions = tuple((p.session_generation, p.session_barrier_steady_ns) for p in plants)
        if self._sessions is not None and sessions != self._sessions:
            raise ValueError("queued source contains an old plant lifecycle")
        self._sessions = sessions
        out = slot.observation
        out.observation_scope, out.plants = 0, plants
        self._last = epoch
        self._pending = {e: s for e, s in self._pending.items() if e > epoch}
        return out

    def oldest_observation_epoch(self):
        """Identify one refused fleet packet without exposing geometry."""
        epochs = [e for e, slot in self._pending.items() if slot.observation is not None]
        return min(epochs) if epochs else None

    def discard(self, epoch):
        """Refuse one metadata packet without latching a controller fault.

        Return the already constructed opaque observation, if any, so a
        metadata-only caller can publish its original MAIN payload with no
        metadata. Preserve original source+delay; do not rerun noise/policy.
        """
        slot = self._pending.pop(epoch, None)
        self._last = max(self._last, epoch)
        self._pending = {e: s for e, s in self._pending.items() if e > self._last}
        return None if slot is None else slot.observation

    def expire_before(self, earliest_source_epoch_ns):
        """Report/drop metadata slots under the caller's unchanged age limit.

        Return source epochs so the existing event stream can save missing
        packets. This does not extend delay/deadline/watchdog or qualify motion.
        """
        self._minimum_epoch = max(self._minimum_epoch, earliest_source_epoch_ns)
        expired = tuple(sorted(e for e in self._pending if e < self._minimum_epoch))
        for epoch in expired:
            del self._pending[epoch]
        return expired
