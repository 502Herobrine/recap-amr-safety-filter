import json
import os
from pathlib import Path

# The study pools require one Numba thread, fixed before any compiled import.
os.environ["NUMBA_NUM_THREADS"] = "1"

import pytest

from python_sim.benchmarks.stage_one import _json_default, run_experiment
from python_sim.benchmarks.verification import build_evidence


def pytest_addoption(parser):
    parser.addoption(
        "--stage1-output",
        type=Path,
        default=None,
        help="Save the integration runs and system probes in this directory",
    )


@pytest.fixture(scope="session")
def stage1_results(request):
    output = request.config.getoption("--stage1-output")
    results = {}
    for name in ("exp1", "exp3"):
        result = run_experiment(name)
        if output is not None:
            result.save(output / name)
        results[name] = result
    return results


@pytest.fixture(scope="session")
def initial_backup_stage1_results(request):
    output = request.config.getoption("--stage1-output")
    results = {}
    for name in ("exp1", "exp3"):
        result = run_experiment(name, require_initial_backup=True)
        if output is not None:
            result.save(output / "initial_backup" / name)
        results[name] = result
    return results


@pytest.fixture(scope="session")
def system_evidence(stage1_results, request):
    evidence = build_evidence(stage1_results)
    output = request.config.getoption("--stage1-output")
    if output is not None:
        (output / "verification.json").write_text(
            json.dumps(
                evidence, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
    return evidence
