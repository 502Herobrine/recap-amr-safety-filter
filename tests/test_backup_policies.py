"""A slower candidate has its own trajectory and preserves the original rejection."""

import numpy as np
import pytest

from python_sim.backup import BackupAdmissionChecker
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.world import CorridorWorld, swept_clearance_bounds
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State


def wall_witness():
    return [
        State(
            1.3759888329945558,
            -0.2833711379059009,
            0.46262685399333975,
            0.3722409737207953,
            0.5484353831698532,
        ),
        State(
            -1.3757669350068367,
            0.28337113697549826,
            3.6042195107961947,
            0.3722409742635005,
            0.5484353763749511,
        ),
    ]


@pytest.mark.parametrize("fraction", [(0, 0), (1, 0), (0.35, 0.6)])
def test_box_fraction_rollout_matches_scalar_and_actual_execution(fraction):
    c = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    states = wall_witness()
    fast = BackupAdmissionChecker(c, braking_fraction=fraction).assess(states)
    slow = BackupAdmissionChecker(c, braking_fraction=fraction, batch=False).assess(states)
    assert fast.accepted == slow.accepted
    assert {(i.code, i.robot, i.label) for i in fast.issues} == {
        (i.code, i.robot, i.label) for i in slow.issues
    }
    for key in ("states", "controls", "modes"):
        np.testing.assert_array_equal(fast.arrays[key], slow.arrays[key])
    for key in ("minimum_h", "minimum_residual", "wall_clearance_lower_bound"):
        np.testing.assert_allclose(fast.arrays[key], slow.arrays[key], atol=3e-11)
    for k, controls in enumerate(fast.arrays["controls"]):
        np.testing.assert_array_equal([s.as_array() for s in states], fast.arrays["states"][k])
        modes = [MotionMode(m) for m in fast.arrays["modes"][k]]
        scalar = c.constraints(states, modes)
        np.testing.assert_array_equal(fast._checked[k].brake_inputs, scalar.brake_inputs)
        steps = [
            d.step(s, u, c.stopping.dt) for d, s, u in zip(c.drives, states, controls, strict=True)
        ]
        if fast.accepted:
            pairs, walls = swept_clearance_bounds(steps, c.world, c.shapes)
            assert min(pairs.values()) >= c.geometry.pair_clearance
            assert min(walls) >= c.geometry.wall_clearance
        states = [step.state for step in steps]
    assert all(s.v == s.omega == 0 for s in states)


def test_slower_candidate_is_admitted_without_relabelling_maximum_candidate():
    c = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    maximum = BackupAdmissionChecker(c).assess(wall_witness())
    slow = BackupAdmissionChecker(c, braking_fraction=(0, 0)).assess(wall_witness())
    assert not maximum.accepted and slow.accepted
    assert maximum.metrics["backup_rule"] != slow.metrics["backup_rule"]
    assert slow.metrics["stop_time_s"] > maximum.metrics["stop_time_s"]
    assert slow.metrics["minimum_backup_constraint_residual"] > 0.3
    assert slow.metrics["wall_clearance_lower_bound_m"] > 0.024


def test_invalid_fraction_is_rejected():
    c = make_filter(load_config()["common"], CorridorWorld(-4, 4, 1.6))
    with pytest.raises(ValueError):
        BackupAdmissionChecker(c, braking_fraction=(1, -0.1))
