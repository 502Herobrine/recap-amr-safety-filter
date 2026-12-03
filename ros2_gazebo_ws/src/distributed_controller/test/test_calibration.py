"""Calibration must expose budget insufficiency instead of reducing measured error."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from distributed_controller.calibration import reserve_stopping_budget
from distributed_controller.runtime import load_config


def test_sensor_and_latency_allowances_do_not_fit_original_pocket_budget():
    config = load_config(Path(__file__).resolve().parents[1] / "config/exp3.json")
    reserve = reserve_stopping_budget(
        config,
        position_bound=0.03,
        yaw_bound=0.02617993877991494,
        age_bound=0.1,
        overrun=[0.004, 0.001],
    )
    assert not reserve["fits_configured_budget"]
    assert reserve["required_tolerances"][0] > 0.08
    updated = deepcopy(config)
    updated["common"]["pocket_budget"] = dict(position_tolerance=0.2, heading_tolerance=0.2)
    assert reserve_stopping_budget(
        updated,
        position_bound=0.03,
        yaw_bound=0.02617993877991494,
        age_bound=0.1,
        overrun=[0.004, 0.001],
    )["fits_configured_budget"]


def test_negative_latency_cannot_artificially_reduce_the_budget():
    config = load_config(Path(__file__).resolve().parents[1] / "config/exp3.json")
    with pytest.raises(ValueError, match="nonnegative"):
        reserve_stopping_budget(
            config, position_bound=0.03, yaw_bound=0.02, age_bound=-0.1, overrun=[0, 0]
        )


def test_delay_remainder_uses_physical_acceleration_including_model_mismatch():
    config = load_config(Path(__file__).resolve().parents[1] / "config/exp3.json")
    arguments = dict(position_bound=0.03, yaw_bound=0.026, age_bound=0.16, overrun=[0.005, 0.001])
    command_only = reserve_stopping_budget(config, **arguments)
    config["calibration"] = {"envelope": {"acceleration": [2.0, 1.5]}}
    physical = reserve_stopping_budget(config, **arguments)
    assert np.all(
        np.array(physical["required_tolerances"]) - command_only["required_tolerances"]
        > [0.0064, 0.0064]
    )
    np.testing.assert_allclose(physical["braking_start_rate_bounds"], [0.421, 0.391])


def test_delay_reserve_brakes_from_reachable_speed_using_frozen_lemma3():
    from python_sim.core.sqrt_stopping_automaton import stopping_distance_sampled

    config = load_config(Path(__file__).resolve().parents[1] / "config/exp3.json")
    result = reserve_stopping_budget(
        config, position_bound=0.03, yaw_bound=0.026, age_bound=0.16,
        overrun=[0.005, 0.001], acceleration_bound=[2, 1.5], velocity_bound=[0.5, 0.2],
    )
    assert result["required_tolerances"][0] == pytest.approx(
        0.02 + 0.03 + 0.101 * 0.16 + 0.5 * 2 * 0.16**2 + 0.005
        + stopping_distance_sampled(0.421, 0.5, 9.0, 0.02)
    )
    assert result["braking_start_rate_bounds"][1] == 0.2
