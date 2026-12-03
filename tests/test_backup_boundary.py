"""Boundary evidence must distinguish geometry from complete candidate feasibility."""

import numpy as np

from python_sim.backup import BackupAdmissionChecker
from python_sim.benchmarks.backup_boundary import scan_boundary
from python_sim.benchmarks.stage_one import make_filter
from python_sim.benchmarks.world import CorridorWorld
from python_sim.dynamics.diff_drive_2nd_order import State


def test_boundary_scan_preserves_actual_inputs_and_scalar_decisions():
    result = scan_boundary(points=4, repeats=1, warmup=0)
    arrays = result.arrays
    assert result.summary["grid_states"] == 48
    assert result.summary["accepted"] > 0
    assert result.summary["geometry_safe_but_control_infeasible"] > 0
    np.testing.assert_allclose(
        arrays["actual_initial_h"], arrays["parameters_h_v_omega"][:, 0], atol=1e-16, rtol=0
    )
    assert np.all(arrays["wall_ms"] > 0)
    assert np.all(arrays["thread_cpu_ms"] >= 0)
    c = make_filter(
        result.configuration["common"], CorridorWorld(**result.configuration["world"]), 1
    )
    for witness in result.summary["witnesses"].values():
        k = witness["index"]
        reference = BackupAdmissionChecker(c, batch=False).assess(
            [State(*arrays["initial_states"][k])]
        )
        assert arrays["accepted"][k] == reference.accepted
        assert arrays["geometry_verified"][k] == reference.metrics["geometry_verified"]
        assert arrays["common_feasible"][k] == reference.metrics["backup_common_feasible"]
        np.testing.assert_allclose(
            arrays["minimum_residual"][k],
            reference.metrics["minimum_backup_constraint_residual"],
            atol=3e-11,
        )
