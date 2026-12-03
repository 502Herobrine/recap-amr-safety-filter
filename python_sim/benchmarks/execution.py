"""Wall-clock budgets and bounded process pools for complete experimental studies."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager

DEFAULT_WALL_SECONDS = 40 * 60
DEFAULT_MAX_ROBOTS = 8
DEFAULT_WORKERS = max(1, min(12, os.cpu_count() or 1))
_THREAD_LIMITER = None


class WallTimeLimitExceeded(TimeoutError):
    """The study is incomplete; this must never be treated as a simulated failure."""


class WallBudget:
    def __init__(self, seconds=DEFAULT_WALL_SECONDS, *, prior_elapsed=0.0):
        if not math.isfinite(seconds) or not 0 < seconds <= DEFAULT_WALL_SECONDS:
            raise ValueError("Wall-clock budget must be positive and at most 2400 seconds")
        if not math.isfinite(prior_elapsed) or prior_elapsed < 0:
            raise ValueError("Prior elapsed time must be finite and nonnegative")
        self.seconds = float(seconds)
        self.prior_elapsed = float(prior_elapsed)
        self.started = time.perf_counter()
        # Leave time for terminating owned workers and writing failure evidence.
        self.deadline = (
            self.started + self.seconds - self.prior_elapsed - min(5.0, self.seconds * 0.05)
        )

    @property
    def elapsed(self):
        return self.prior_elapsed + self.attempt_elapsed

    @property
    def attempt_elapsed(self):
        return time.perf_counter() - self.started

    def remaining(self):
        value = self.deadline - time.perf_counter()
        if value <= 0:
            raise WallTimeLimitExceeded(
                f"Study exceeded its {self.seconds:g}s wall-clock budget; incomplete results retained"
            )
        return value


def validate_scope(max_robots):
    if type(max_robots) is not int or not 2 <= max_robots <= DEFAULT_MAX_ROBOTS:
        raise ValueError("Current experimental scope requires 2 <= max_robots <= 8")


def worker_count(workers):
    count = DEFAULT_WORKERS if workers is None else workers
    if type(count) is not int or count < 1:
        raise ValueError("workers must be a positive integer")
    return count


@contextmanager
def runtime_evidence(directory, budget, *, audit_only=False):
    """Record success or interruption; resumed audits include the saved run time.

    This file is intentionally outside the manifest's immutable trial artifacts.
    An audit-only invocation reports only that invocation and never claims a new
    end-to-end measurement. Exp 4 resumes an unaudited run using prior_elapsed.
    """
    from pathlib import Path

    from python_sim import acceleration

    from .records import write_json

    evidence = {
        "status": "running",
        "limit_seconds": budget.seconds,
        "prior_elapsed_seconds": budget.prior_elapsed,
        "measurement": "audit_only" if audit_only else "run_and_audit",
        "includes": ["plant_and_oracle_audit", "declared_replays", "statistics"]
        if audit_only
        else ["setup", "run", "save", "plant_and_oracle_audit", "declared_replays", "statistics"],
        "acceleration": acceleration.environment(),
    }
    try:
        budget.remaining()
        yield evidence
        if budget.elapsed > budget.seconds:
            raise WallTimeLimitExceeded(f"Study exceeded its {budget.seconds:g}s wall-clock budget")
        evidence["status"] = "complete"
    except BaseException as error:
        evidence.update(
            status="wall_time_exceeded" if isinstance(error, WallTimeLimitExceeded) else "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        evidence.update(wall_seconds=budget.elapsed, attempt_wall_seconds=budget.attempt_elapsed)
        evidence["within_limit"] = evidence["wall_seconds"] <= budget.seconds
        directory = Path(directory)
        if directory.exists():
            filename = "audit_runtime.json" if audit_only else "runtime.json"
            write_json(directory / filename, evidence)


def _initialize_worker():
    global _THREAD_LIMITER

    from python_sim import acceleration

    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # The pre-import environment still limits native libraries.
        _THREAD_LIMITER = None
    else:
        _THREAD_LIMITER = threadpool_limits(limits=1)
    if acceleration.ENABLED:
        import numba

        numba.set_num_threads(1)


def _abort_pool(pool):
    # Python 3.14 has a public API. On 3.10-3.13 the owned Process objects are
    # retained BEFORE shutdown; no name-based killing or unrelated PIDs.
    if hasattr(pool, "terminate_workers"):
        pool.terminate_workers()
        return
    processes = list((pool._processes or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=0.2)
        if process.is_alive():
            process.kill()
            process.join(timeout=0.2)


@contextmanager
def study_pool(workers=None):
    """One native thread per process, including before NumPy/CasADi child imports."""
    count = worker_count(workers)
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ[name] = "1"
    pool = ProcessPoolExecutor(max_workers=count, initializer=_initialize_worker)
    try:
        yield pool
    except BaseException:
        _abort_pool(pool)
        raise
    else:
        pool.shutdown(wait=True)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def completed(futures, budget, progress=None):
    """Yield completed work; a stalled worker cannot hold the pool past its deadline."""
    pending = set(futures)
    while pending:
        done, pending = wait(
            pending, timeout=min(30, budget.remaining()), return_when=FIRST_COMPLETED
        )
        if not done and progress is not None:
            progress(f"[running] elapsed={budget.elapsed:.1f}s, pending={len(pending)}")
        for future in done:
            budget.remaining()
            yield future
