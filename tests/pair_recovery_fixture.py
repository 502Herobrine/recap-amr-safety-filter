"""Standalone pair-recovery fixture for single-factor ablation and diagnostics tests."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from python_sim.benchmarks import fleet
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

FAILED_STATES = np.array(
    [
        [3.4116615845531246, -5.1499998501369, 5.565951768851907e-7, 0.34999999999634107, -3.302244046313966e-6],
        [-4.7743237901406195, 4.084720359512814, -0.007972225300777574, 0.34010231541075725, -0.299510258223256],
        [-6.776248778720437, 4.421140147606524, 3.133858388993594, 0.0, 0.0],
        [6.780986410732316, 13.202264732682476, 0.0399212804158493, 0.0, 0.0],
    ]
)

_BASE_CONFIG = json.loads(
    (Path(__file__).resolve().parent / "fixtures/pair_recovery_warehouse_1006.json").read_text(encoding="utf-8")
)


def pair_recovery_fixture(method: str = "full_local_static_local"):
    config = deepcopy(_BASE_CONFIG)
    config["method"] = {"name": method, **deepcopy(METHOD_FIXTURES[method])}
    _, controller, _, _ = fleet.setup(config)
    return (
        controller,
        [State(*row) for row in FAILED_STATES],
        [MotionMode.CRUISE, MotionMode.CRUISE, MotionMode.YIELD_HOLD, MotionMode.YIELD_HOLD],
        fleet.resolve_priorities(config["scenario"]["priorities"], 4),
    )
