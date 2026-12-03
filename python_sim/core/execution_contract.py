"""Explicit nominal contract for a shared observation and simultaneous hold."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SynchronousExecutionContract:
    observation_epochs: tuple[int, ...]
    observation_times: tuple[float, ...]
    application_times: tuple[float, ...]
    hold_periods: tuple[float, ...]

    def validate(self, count, dt):
        arrays = (
            self.observation_epochs,
            self.observation_times,
            self.application_times,
            self.hold_periods,
        )
        if any(len(x) != count for x in arrays):
            raise ValueError("One execution-contract entry is required per robot")
        if any(not math.isfinite(t) for group in arrays[1:] for t in group):
            raise ValueError("Execution-contract times must be finite")
        if len(set(self.observation_epochs)) != 1:
            raise ValueError("Mismatched observation epoch invalidates the shared certificate")
        if len(set(self.observation_times)) != 1:
            raise ValueError("Mismatched observation time invalidates the shared certificate")
        if any(t != self.observation_times[0] for t in self.application_times):
            raise ValueError("Stale observation or asynchronous actuation needs an error budget")
        if any(t != dt for t in self.hold_periods):
            raise ValueError("Hold intervals must equal the certified sample period")
        return self.observation_epochs[0]


def joint_share_condition(drift, share_i, share_j):
    """Correct condition for a common drift; different estimates need another budget."""
    if not all(math.isfinite(x) for x in (drift, share_i, share_j)):
        raise ValueError("Drift and shares must be finite")
    return (share_i + share_j) * drift <= drift
