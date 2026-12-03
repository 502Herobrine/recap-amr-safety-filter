"""Optional disjoint measurements inside a constraint construction call."""

from __future__ import annotations

import time


class ConstraintTiming:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.seconds = {"geometry": 0.0, "responsibility": 0.0}
        self._frames = []

    def call(self, category, function, *args, **kwargs):
        if not self.enabled:
            return function(*args, **kwargs)
        frame = [time.perf_counter(), 0.0]
        self._frames.append(frame)
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - frame[0]
            self._frames.pop()
            self.seconds[category] += elapsed - frame[1]
            if self._frames:
                self._frames[-1][1] += elapsed

    def iterate(self, category, iterable):
        iterator = iter(iterable)
        while True:
            try:
                value = self.call(category, next, iterator)
            except StopIteration:
                return
            yield value

    def finish(self, total):
        result = {"constraint_build_seconds": total}
        if self.enabled:
            result.update({f"{key}_seconds": value for key, value in self.seconds.items()})
            result["assembly_seconds"] = total - sum(self.seconds.values())
        return result
