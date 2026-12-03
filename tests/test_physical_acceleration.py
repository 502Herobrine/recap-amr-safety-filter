"""Bulk physical checking against the original sample-by-sample path."""

from copy import deepcopy

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.benchmarks import fleet, fleet_study, world
from python_sim.benchmarks.exp4 import load_config, study_protocol
from python_sim.benchmarks.warehouse import WarehouseWorld
from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State
from tests.method_fixtures import METHOD_FIXTURES

pytestmark = pytest.mark.skipif(not acceleration.ENABLED, reason="Numba backend is disabled")


@pytest.mark.parametrize("count", [2, 4, 8])
@pytest.mark.parametrize("map_kind", ["intersection", "warehouse"])
def test_bulk_minima_preserve_every_sample_and_the_original_remainder_order(
    monkeypatch, count, map_kind
):
    rng = np.random.default_rng(821)
    shapes = [Rectangle(0.5 + 0.01 * (i % 2), 0.3) for i in range(count)]
    mapped = world.IntersectionWorld(4, 3.6) if map_kind == "intersection" else WarehouseWorld()
    drives = [DifferentialDrive() for _ in range(count)]
    initial = rng.uniform(-3, 3, (count, 5))
    initial[:, 3:] *= 0.1
    initial[0, 3:] = 0  # heterogeneous stationary peers exercise broadcast-equivalent reuse
    states = [State(*row) for row in initial]
    sequence = []
    for _ in range(5):
        net = rng.uniform(-0.1, 0.1, (count, 2))
        net[0] = 0
        steps = [
            drive.step(state, drive.raw_control(state.nu, command), 0.02, 10)
            for drive, state, command in zip(drives, states, net, strict=True)
        ]
        states = [s.state for s in steps]
        sequence.append(steps)
    pairs = fleet.pair_indices(count)
    dense = np.array([[s.states for s in steps] for steps in sequence])
    times = sequence[0][0].times
    with monkeypatch.context() as reference:
        reference.setattr(world, "packed_clearance_map", lambda _: None)
        reference.setattr(fleet, "packed_clearance_map", lambda _: None)
        expected_batch = world.swept_clearance_bounds_batch(dense, times, mapped, shapes)
        expected_guard = [world.swept_clearance_bounds(s, mapped, shapes) for s in sequence]
        expected_oracle = [fleet.physical_interval(s, mapped, shapes, pairs) for s in sequence]
    actual_batch = world.swept_clearance_bounds_batch(dense, times, mapped, shapes)
    for key in actual_batch[0]:
        np.testing.assert_array_equal(actual_batch[0][key], expected_batch[0][key])
    np.testing.assert_array_equal(actual_batch[1], expected_batch[1])
    for steps, guard, oracle in zip(sequence, expected_guard, expected_oracle, strict=True):
        actual_guard = world.swept_clearance_bounds(steps, mapped, shapes)
        assert actual_guard[0] == guard[0]
        np.testing.assert_array_equal(actual_guard[1], guard[1])
        actual_oracle = fleet.physical_interval(steps, mapped, shapes, pairs)
        for key in oracle:
            np.testing.assert_array_equal(actual_oracle[key], oracle[key])


@pytest.mark.parametrize("compact", [False, True])
def test_bulk_plant_replay_uses_controls_and_detects_trace_tampering(monkeypatch, compact):
    config = load_config("configs/exp4.json")
    config["scenario"].update(max_time=0.1, trace="compact" if compact else "full")
    config["families"]["random"]["seed_count"] = 1
    case = fleet_study.shared_instances(
        fleet_study.expand_protocol(study_protocol(config, "random", 4, "framework"))
    )[0][2]
    result = fleet.run_trial(fleet_study.trial_configuration(case, "full", METHOD_FIXTURES))
    assert fleet_study.check_physical(result) == 5
    with monkeypatch.context() as reference:
        reference.setattr(world, "packed_clearance_map", lambda _: None)
        reference.setattr(fleet, "packed_clearance_map", lambda _: None)
        assert fleet_study.check_physical(result) == 5
    for key in ("states", "controls", "pair_clearance", "wall_clearance_lower_bound"):
        corrupt = deepcopy(result)
        corrupt.arrays[key][2].flat[-1] += 1e-8
        with pytest.raises(ValueError, match="replay|recomputation"):
            fleet_study.check_physical(corrupt)
    corrupt = deepcopy(result)
    corrupt.arrays["states"] = corrupt.arrays["states"][:-1]
    with pytest.raises(ValueError, match="complete state and control"):
        fleet_study.check_physical(corrupt)
