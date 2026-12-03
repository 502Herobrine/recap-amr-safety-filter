"""Shared physical stop proposal, with explicit original-algorithm acceptance."""
from __future__ import annotations

from collections import Counter

import numpy as np


def reference_stop_acceptance_kind(controller):
    from python_sim.baselines.disk_hocbf import DiskHOCBF
    from python_sim.baselines.poly_cbf import PolyCBF
    from python_sim.controller import DistributedSafetyFilter

    if type(controller) is DistributedSafetyFilter:
        return "full_period_B"
    if type(controller) in (DiskHOCBF, PolyCBF):
        return "native_affine_hard_domains"
    raise ValueError("Shared reference stop supports only the registered Full, Disk and Poly filters")


def validate_reference_stop_execution(controller, dt, time_s, observation_epoch, execution_contract):
    """Keep Full's original gate; native filters share physical/synchronous facts."""
    if reference_stop_acceptance_kind(controller) == "full_period_B":
        from .terminal_recovery import _validate_reference_stop_execution

        return _validate_reference_stop_execution(controller, dt, time_s, observation_epoch, execution_contract)
    from python_sim.core.execution_contract import SynchronousExecutionContract
    from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters

    from .terminal_reference_stop import registered_static_world

    if not registered_static_world(controller.world):
        raise ValueError("Shared native stop requires the complete registered static map")
    if controller.walls is not controller.world.walls or controller.obstacles is not controller.world.obstacles:
        raise ValueError("Shared native stop requires every registered static entity")
    if controller.stopping.dt != dt or controller.wall_sampling.dt != dt:
        raise ValueError("Shared native stop requires the original common sample period")
    if any(getattr(controller, name, False) for name in (
        "sampled_separation", "pair_braking_continuation", "exact_hold_responsibility",
        "static_frozen_axis_recovery", "pair_frozen_axis_recovery",
    )) or controller.linear_stopping is not None or controller.neighbor_radius is not None:
        raise ValueError("Shared native stop keeps its own original complete affine constraints")
    if getattr(controller, "_shared_reference_stop_execution", False) is not True:
        raise ValueError("Shared native stop requires its declared actual-filter execution binding")
    for drive in controller.drives:
        if type(drive) is not DifferentialDrive or type(drive.parameters) is not DriveParameters or drive._custom_damping is not None:
            raise ValueError("Shared native stop requires the built-in compensated drive")
        if np.any(drive.parameters.residual_bounds):
            raise ValueError("Shared native stop does not qualify nonzero residual acceleration")
        av, aw = drive.parameters.net_limits
        if controller.stopping.a_stop > av / 2 or controller.stopping.alpha_stop > aw / 2:
            raise ValueError("Shared native stop requires the original half-authority stopping assumption")
    uncertainty = controller.robustness
    if np.any(uncertainty.gain_error) or uncertainty.drift_error != 0 or uncertainty.temporal_lipschitz != 0:
        raise ValueError("Shared native stop requires the nominal observation/model contract")
    if type(execution_contract) is not SynchronousExecutionContract:
        raise ValueError("Shared native stop requires an explicit synchronous execution contract")
    epoch = execution_contract.validate(len(controller.drives), dt)
    if type(epoch) is not int or type(observation_epoch) is not int or observation_epoch < 0 or epoch != observation_epoch:
        raise ValueError("Shared native stop observation and execution epochs differ")
    if execution_contract.observation_times[0] != time_s or time_s != observation_epoch * dt:
        raise ValueError("Shared native stop observation time differs from the original epoch")


def native_reference_domain_coverage(controller, snapshot):
    """Cover native boxes, every original static row and every physical pair.

    This is not a period/B certificate. Each native constraint constructor and
    original QP keeps its own barrier, gains and responsibility allocation.
    """
    if reference_stop_acceptance_kind(controller) != "native_affine_hard_domains":
        raise ValueError("Native row coverage is separate from Full period/B coverage")
    count = len(controller.drives)
    expected_pairs = {(i, j) for i in range(count) for j in range(i + 1, count)}
    if not (len(snapshot.boxes) == len(snapshot.rows) == count
            and set(snapshot.pairs) == set(snapshot.allocations) == expected_pairs):
        return False
    static = [(entity.label, "wall") for entity in (*controller.walls, *controller.obstacles)]
    for i, rows in enumerate(snapshot.rows):
        expected = Counter(static + [(f"pair:{min(i, j)}:{max(i, j)}", "vehicle")
                                     for j in range(count) if j != i])
        actual = Counter((row.label, row.family) for row in rows)
        if actual != expected:
            return False
    return True
