"""Fleet coupling, blocked retreat and ordered release of two physical pocket slots."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.runtime import (
    LocalFilter,
    StampJoin,
    load_config,
    make_policy,
    pair_priorities,
)

from python_sim.benchmarks.nominal import nominal_net_acceleration
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State


def configuration():
    return load_config(Path(__file__).resolve().parents[1] / "config/exp3_cascade.json")


def test_third_snapshot_participant_cannot_be_replaced_by_a_different_epoch():
    join = StampJoin(count=3)
    a, b, c = State(0, 0, 0), State(1, 0, 0), State(2, 0, 0)
    assert join.add(0, 20, a) is None
    assert join.add(1, 20, b) is None
    assert join.add(2, 40, c) is None
    assert join.add(2, 20, c) == [a, b, c]
    assert join.add(1, 20, b) is None


def test_rear_robot_opens_the_front_retreat_then_waits_for_front_exit():
    config = configuration()
    policy = make_policy(config)
    states = [State(*row) for row in config["scenario"]["initial_states"]]
    policy.step(states, 0.0)
    modes, refs, _ = policy.step(states, 0.02)
    assert modes[0] == MotionMode.YIELD_BRAKE
    assert modes[2] == MotionMode.YIELD_REV_CRUISE
    assert np.all(refs[0] == 0) and refs[1, 0] == 0 and refs[2, 0] < 0
    assert (
        json.loads(json.dumps(policy.pop_events(), allow_nan=False))[-1]["route"]["clear"] is True
    )
    slots = {s["robot"]: s["pocket_pose"] for s in config["scenario"]["yielders"]}
    states[2] = State(*slots[2])
    policy.step(states, 0.04)
    modes, refs, _ = policy.step(states, 0.06)
    assert modes[0] == MotionMode.YIELD_REV_CRUISE
    assert modes[2] == MotionMode.YIELD_HOLD
    assert refs[1, 0] == 0
    states[0] = State(*slots[0])
    policy.step(states, 0.08)
    modes, refs, _ = policy.step(states, 0.10)
    assert modes[0] == modes[2] == MotionMode.YIELD_HOLD
    assert refs[1, 0] > 0
    states[1] = State(-4.0, 0.0, np.pi)
    modes, _, _ = policy.step(states, 1.0)
    assert modes[0] == MotionMode.CRUISE
    assert modes[2] == MotionMode.YIELD_HOLD
    states[0] = State(*config["scenario"]["initial_states"][0])
    policy.step(states, 1.02)
    modes, _, _ = policy.step(states, 1.04)
    assert modes[2] == MotionMode.CRUISE


@pytest.mark.parametrize("phase", ["initial", "approach", "retreat", "hold"])
def test_three_local_qps_match_the_full_fleet_constraints(phase):
    config = configuration()
    policy = make_policy(config)
    states = [State(*row) for row in config["scenario"]["initial_states"]]
    modes, refs, _ = policy.step(states, 0.0)
    if phase == "approach":
        states = [State(s.x, s.y + 0.04, s.theta + 0.03, 0.12, 0.02) for s in states]
        modes = [MotionMode.CRUISE] * 3
    elif phase in ("retreat", "hold"):
        for spec in config["scenario"]["yielders"]:
            i = spec["robot"]
            states[i] = State(*spec["pocket_pose"], -0.06 if phase == "retreat" else 0.0, 0.0)
            modes[i] = MotionMode.YIELD_REV_CRUISE if phase == "retreat" else MotionMode.YIELD_HOLD
    c = policy.filter
    nominal = [
        d.raw_control(s.nu, nominal_net_acceleration(s, ref, policy.nominal))
        for d, s, ref in zip(c.drives, states, refs, strict=True)
    ]
    priority = pair_priorities(config)
    assert priority == {(0, 1): 0.75, (0, 2): 0.25, (1, 2): 0.25}
    expected = c.filter(states, modes, nominal, refs, priority)
    for i in range(3):
        local = c.constraints(
            states, modes, priority, local_index=i, nominal_controls=nominal, references=refs
        )
        assert local.selected_branches == expected.selected_branches
        assert local.branch_admitted == expected.branch_admitted
        assert len(local.pairs) == len(expected.pairs) == 3
        assert len(local.rows[i]) == len(expected.rows[i])
        for actual, full in zip(local.rows[i], expected.rows[i], strict=True):
            assert actual.label == full.label
            np.testing.assert_array_equal(actual.normal, full.normal)
            assert actual.offset == full.offset
        net, metrics = LocalFilter(config, i).solve(states, modes, refs, 0.5)
        np.testing.assert_allclose(
            net, c.drives[i].net_acceleration(states[i], expected.solutions[i].control), atol=1e-10
        )
        assert metrics["algebraic_feasible"]


def test_nominally_disjoint_slots_with_overlapping_stopping_tubes_are_rejected():
    config = deepcopy(configuration())
    config["scenario"]["yielders"][1]["pocket_pose"][0] = -2.5
    with pytest.raises(ValueError, match="stopping tubes overlap"):
        make_policy(config)
