"""A wall deadline is an interrupted study, never a simulated failure or censored trial."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from python_sim.benchmarks import exp4
from python_sim.benchmarks.execution import (
    WallBudget,
    WallTimeLimitExceeded,
    completed,
    runtime_evidence,
    study_pool,
    validate_scope,
)


def _worker_pid():
    return os.getpid()


def _slow_work():
    time.sleep(30)
    return "too late"


def _deadline_probe():
    processes = []
    before = None
    with pytest.raises(WallTimeLimitExceeded):
        with study_pool(1) as pool:
            pool.submit(_worker_pid).result(timeout=45)  # startup is not this timeout test
            processes = list(pool._processes.values())
            budget = WallBudget(0.25)
            before = time.perf_counter()
            list(completed([pool.submit(_slow_work)], budget))
    # The executor's waitpid can reap a worker before publishing its returncode.
    # In that interval join sees ECHILD while is_alive still reports True.
    def exited(process):
        return not process.is_alive() or not Path(f"/proc/{process.pid}").exists()

    while time.perf_counter() - before < 3 and not all(exited(p) for p in processes):
        time.sleep(min(0.01, max(0.0, 3 - (time.perf_counter() - before))))
    assert time.perf_counter() - before < 3
    assert processes and all(exited(p) for p in processes)


def test_deadline_terminates_owned_worker_without_waiting_for_its_task():
    result = subprocess.run(
        [sys.executable, "-c", "from tests.test_execution import _deadline_probe; _deadline_probe()"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_budget_and_scope_validation():
    for value in (0, -1, float("nan"), float("inf"), 2401):
        with pytest.raises(ValueError):
            WallBudget(value)
    for value in (1, 9, 8.0, True):
        with pytest.raises(ValueError):
            validate_scope(value)
    with pytest.raises(ValueError):
        WallBudget(prior_elapsed=-1)


def test_runtime_retains_failures_and_distinguishes_audit_only(tmp_path):
    with pytest.raises(WallTimeLimitExceeded):
        with runtime_evidence(tmp_path, WallBudget(100, prior_elapsed=101)):
            pytest.fail("exhausted resumed study must not run")
    result = json.loads((tmp_path / "runtime.json").read_text())
    assert result["status"] == "wall_time_exceeded" and result["wall_seconds"] >= 101
    original = (tmp_path / "runtime.json").read_bytes()
    with runtime_evidence(tmp_path, WallBudget(), audit_only=True):
        pass
    assert (tmp_path / "runtime.json").read_bytes() == original
    assert json.loads((tmp_path / "audit_runtime.json").read_text())["measurement"] == "audit_only"




def test_audited_but_over_budget_study_is_excluded_from_completed_studies(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "complete"}))
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit" / "audit.json").write_text(json.dumps({"status": "pass"}))
    assert exp4.study_state(tmp_path) == "audited"  # Historical untimed evidence remains valid.
    (tmp_path / "runtime.json").write_text(
        json.dumps({"status": "wall_time_exceeded", "within_limit": False})
    )
    assert exp4.study_state(tmp_path) == "incomplete"
