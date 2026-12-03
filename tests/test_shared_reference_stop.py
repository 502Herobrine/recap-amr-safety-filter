"""Shared information and native acceptance without an added Full controller/QP."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from python_sim.benchmarks import fleet
from python_sim.benchmarks.nominal import nominal_net_acceleration
from python_sim.benchmarks.terminal_recovery import RecoveryParameters, TerminalRecovery
from python_sim.benchmarks.terminal_reference_stop import reference_stop_geometry
from python_sim.benchmarks.terminal_shared_reference import (
    native_reference_domain_coverage,
    reference_stop_acceptance_kind,
    validate_reference_stop_execution,
)
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.execution_contract import SynchronousExecutionContract
from python_sim.core.lexicographic_hocbf_qp import LexicographicQP
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State
from tests.method_fixtures import METHOD_FIXTURES

SOURCE = Path(__file__).resolve().parents[1]
# Frozen from actual Git ed89d8ed88bf5b4024fac53954ac3b72823f62d7.
# These expectations travel with the test in a clean repository checkout.

NATIVE_METHODS = ("disk_hocbf_shared_reference_stop_terminal", "poly_cbf_shared_reference_stop_terminal")


def configuration(method):
    result = json.loads(
        (SOURCE / "tests/fixtures/terminal_reference_stop_configuration.json").read_bytes()
    )
    result["method"] = {"name": method, **METHOD_FIXTURES[method]}
    return result


def local_inputs(method):
    config, controller, nominal, options = fleet.setup(configuration(method))
    states = [State(3.1561163381830095, -0.04639045293289961, -1.0348349969013102, 0.0, -0.39155948279568126),
              State(-3.2, 0.0, math.pi, 0.0, 0.0)]
    modes = [MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_HOLD]
    references = np.zeros((2, 2))
    raw = np.array([drive.raw_control(state.nu, nominal_net_acceleration(state, reference, nominal))
                    for drive, state, reference in zip(controller.drives, states, references, strict=True)])
    priorities = fleet.resolve_priorities(config["scenario"]["priorities"], 2)
    return config, controller, nominal, options, states, modes, references, raw, priorities


def contract(epoch):
    return SynchronousExecutionContract((epoch, epoch), (epoch*.02, epoch*.02),
                                        (epoch*.02, epoch*.02), (.02, .02))


def test_three_methods_get_the_same_pure_geometry_proposal():
    methods = ("full_sampled_continuation_pair_static_finite_reference_stop_terminal_core", *NATIVE_METHODS)
    results = []
    for method in methods:
        config, controller, nominal, _, states, *_ = local_inputs(method)
        results.append(reference_stop_geometry(states[0], config["scenario"]["goals"][0],
            controller.shapes[0], controller.world, controller.stopping,
            nominal.goal_position_tolerance, controller.geometry.wall_clearance))
    assert results[0].qualified
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_native_proposal_keeps_own_complete_rows_and_no_full_certificate(method):
    _, controller, _, _, states, modes, *_ = local_inputs(method)
    modes[0] = MotionMode.YIELD_REV_STOP
    snapshot = controller.constraints(states, modes)
    assert native_reference_domain_coverage(controller, snapshot)
    assert not snapshot.static_cycle_certificates and not snapshot.pair_cycle_certificates
    assert reference_stop_acceptance_kind(controller) == "native_affine_hard_domains"
    missing = [list(rows) for rows in snapshot.rows]
    missing[0].pop(0)
    assert not native_reference_domain_coverage(controller, replace(snapshot, rows=missing))
    assert not native_reference_domain_coverage(controller, replace(snapshot, pairs={}))


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_native_release_and_actual_decision_use_only_the_two_original_QPs(method, monkeypatch):
    config, controller, nominal, _, states, modes, references, raw, priorities = local_inputs(method)
    epoch = 1857
    recovery = TerminalRecovery(RecoveryParameters(enabled=True, feasible_braking=True,
        reference_stop_release=True, interior_drift_share=False), 2, .02)
    recovery.phase[0] = "reverse"
    recovery.since[0] = epoch*.02
    recovery.origin[0] = states[0].q[:2]
    validate_reference_stop_execution(controller, .02, epoch*.02, epoch, contract(epoch))
    calls = {"full_constraints": 0, "full_body": 0, "full_object": 0, "original_QP": 0}
    original_init, original_solve = DistributedSafetyFilter.__init__, LexicographicQP.solve
    original_filter = DistributedSafetyFilter.filter
    forwarded = []

    def deny(name):
        def denied(*args, **kwargs):
            calls[name] += 1
            raise AssertionError("Native shared proposal invoked " + name)
        return denied

    def original_native_init(instance, *args, **kwargs):
        if type(instance) is DistributedSafetyFilter:
            return deny("full_object")()
        return original_init(instance, *args, **kwargs)

    def original_qp(instance, *args, **kwargs):
        calls["original_QP"] += 1
        return original_solve(instance, *args, **kwargs)

    def original_native_filter(instance, *args, **kwargs):
        forwarded.append(kwargs.get("execution_contract"))
        return original_filter(instance, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(DistributedSafetyFilter, "__init__", original_native_init)
        patch.setattr(DistributedSafetyFilter, "constraints", deny("full_constraints"))
        patch.setattr(DistributedSafetyFilter, "_constraints_body", deny("full_body"))
        patch.setattr(DistributedSafetyFilter, "filter", original_native_filter)
        patch.setattr(LexicographicQP, "solve", original_qp)
        modes, references, raw, effective, record = recovery.apply(controller, states,
            config["scenario"]["goals"], modes, references, raw, priorities, [True, True], nominal,
            epoch*.02, guarded=False, observation_epoch=epoch, execution_contract=contract(epoch))
        assert record["recovery_reference_stop_accepted"][0]
        assert record["recovery_reference_stop_acceptance_kind"] == "native_affine_hard_domains"
        assert not record["recovery_reference_stop_precheck_period_admissible"]
        assert not record["recovery_reference_stop_precheck_endpoint_admissible"]
        assert record["recovery_reference_stop_precheck_complete_coverage"]
        assert calls["original_QP"] == 0
        assert modes[0] == MotionMode.YIELD_REV_STOP
        decision = fleet.filter_cycle(controller, states, modes, raw, references, effective, epoch)
    assert calls == {"full_constraints": 0, "full_body": 0, "full_object": 0, "original_QP": 2}
    assert forwarded == [contract(epoch)]
    assert all(solution.tier == 1 and solution.maximum_slack == 0 for solution in decision.filtered.solutions)


@pytest.mark.parametrize("method", NATIVE_METHODS)
@pytest.mark.parametrize("failure", ("missing_contract", "late_contract", "wrong_epoch", "residual",
                                     "half_authority", "uncertainty", "missing_binding", "full_factor"))
def test_native_physical_or_execution_mismatch_refuses_shared_B_before_QP(method, failure):
    _, controller, *_ = local_inputs(method)
    epoch, declared = 1857, contract(1857)
    if failure == "missing_contract":
        declared = None
    elif failure == "late_contract":
        declared = replace(declared, application_times=(epoch*.02+.001, epoch*.02+.001))
    elif failure == "wrong_epoch":
        declared = contract(epoch+1)
    elif failure == "residual":
        controller.drives[0] = DifferentialDrive(DriveParameters(residual_v_bound=.001))
    elif failure == "half_authority":
        controller.stopping = replace(controller.stopping, alpha_stop=.50000000001)
    elif failure == "uncertainty":
        controller.robustness = replace(controller.robustness, drift_error=.001)
    elif failure == "missing_binding":
        controller._shared_reference_stop_execution = False
    else:
        controller.sampled_separation = True
    with pytest.raises(ValueError):
        validate_reference_stop_execution(controller, .02, epoch*.02, epoch, declared)


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_native_shared_reference_cannot_borrow_full_history_or_plant(method):
    config, controller, nominal, _, states, modes, references, raw, priorities = local_inputs(method)
    recovery = TerminalRecovery(RecoveryParameters(enabled=True, feasible_braking=True,
        reference_stop_release=True), 2, .02)
    for borrowed in ({"pair_axis_history": object()}, {"plant_observation": object()}):
        with pytest.raises(ValueError, match="borrow Full"):
            recovery.apply(controller, states, config["scenario"]["goals"], modes, references,
                raw, priorities, [True, True], nominal, 0.0, guarded=False, observation_epoch=0,
                execution_contract=contract(0), **borrowed)


@pytest.mark.parametrize("method", NATIVE_METHODS)
def test_expanded_full_scene_cannot_leak_its_finite_target_into_native_reference(method):
    expanded = configuration(method)
    expanded["scenario"]["terminal_recovery"] = {
        "enabled": True,
        "feasible_braking": True,
        "finite_inward_stop_target": True,
    }
    config, controller, nominal, _ = fleet.setup(expanded)
    assert METHOD_FIXTURES[method]["terminal_finite_inward_stop_target"] is False
    assert not config["scenario"]["terminal_recovery"].get("finite_inward_stop_target", False)
    bad = TerminalRecovery(
        RecoveryParameters(
            enabled=True,
            feasible_braking=True,
            reference_stop_release=True,
            finite_inward_stop_target=True,
        ),
        2,
        0.02,
    )
    _, _, _, _, states, modes, references, raw, priorities = local_inputs(method)
    with pytest.raises(ValueError, match="Full finite inward"):
        bad.apply(
            controller,
            states,
            config["scenario"]["goals"],
            modes,
            references,
            raw,
            priorities,
            [True, True],
            nominal,
            0.0,
            guarded=False,
            observation_epoch=0,
            execution_contract=contract(0),
        )
