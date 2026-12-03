"""Explicit deterministic F1 plant provenance for an exact HOLD input.

Synchronous timestamps alone do not establish plant rest.
Only the F1 plant owner supplies this optional immutable observation. The
controller binds it to the current effective modes and rejects transformed,
noisy, stale, asynchronous or unsupported inputs. Native/F2 callers supply no
qualification until their true terminal/execution contract is established.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from python_sim.controller import DistributedSafetyFilter
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

from .execution_contract import SynchronousExecutionContract
from .sqrt_stopping_automaton import MotionMode
from .types import InputBox

F1_PLANT_SOURCE = "deterministic_f1_compensated_plant"


@dataclass(frozen=True)
class F1PlantObservation:
    """An assertion by the deterministic plant owner, separate from hat states.

    State objects are immutable. Their values must match the
    states subsequently supplied to the controller. ``for_modes`` changes only
    the controller's candidate mode binding, never the plant provenance.
    """

    source: str
    observation_epoch: int
    states: tuple[State, ...]
    modes: tuple[MotionMode, ...]
    configuration_version: int
    execution_contract: SynchronousExecutionContract

    @classmethod
    def capture(cls, controller, plant_states, modes, *, epoch, execution_contract):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("F1 plant epoch must be a nonnegative integer")
        if type(execution_contract) is not SynchronousExecutionContract:
            raise ValueError("F1 plant requires the nominal synchronous execution contract")
        if execution_contract.validate(len(plant_states), controller.stopping.dt) != epoch:
            raise ValueError("F1 plant and execution epochs differ")
        if not getattr(controller, "pair_braking_continuation", False):
            raise ValueError("F1 exact-HOLD provenance requires complete pair continuation")
        if len(plant_states) != len(controller.drives) or len(modes) != len(plant_states):
            raise ValueError("F1 plant states and modes must cover the complete fleet")
        if any(type(state) is not State for state in plant_states):
            raise ValueError("F1 plant requires immutable built-in State objects")
        return cls(
            F1_PLANT_SOURCE,
            epoch,
            tuple(plant_states),
            tuple(MotionMode(mode) for mode in modes),
            controller.configuration_version,
            execution_contract,
        )

    def for_modes(self, modes):
        if len(modes) != len(self.states):
            raise ValueError("F1 candidate modes must cover the complete fleet")
        return replace(self, modes=tuple(MotionMode(mode) for mode in modes))


@dataclass(frozen=True)
class ExactHoldContext:
    source: str
    observation_epoch: int
    configuration_version: int
    qualified: tuple[bool, ...]
    reasons: tuple[str, ...]
    raw_bounds: tuple
    net_bounds: tuple
    execution_contract: SynchronousExecutionContract | None


def _zero_singleton(box):
    return type(box) is InputBox and bool(np.all(box.lower == 0.0) and np.all(box.upper == 0.0))


def exact_hold_context(controller, states, modes, net_boxes, raw_boxes, pair_context, plant):
    """Qualify actual zero input without relaxing any physical or row budget."""
    count = len(states)
    source = "unavailable" if type(plant) is not F1PlantObservation else plant.source
    epoch = pair_context.observation_epoch
    from .pair_braking_continuation import observation_values

    version = pair_context.configuration_version
    problem = None
    if plant is None:
        problem = "plant_observation_missing"
    elif type(plant) is not F1PlantObservation or source != F1_PLANT_SOURCE:
        problem = "unsupported_plant_source"
    elif not isinstance(controller, DistributedSafetyFilter):
        problem = "unsupported_controller"
    elif version != controller.configuration_version:
        problem = "plant_configuration_version_mismatch"
    elif (pair_context.state_values, pair_context.mode_values) != observation_values(states, modes):
        problem = "plant_observation_binding_mismatch"
    elif plant.observation_epoch != epoch:
        problem = "plant_epoch_mismatch"
    elif plant.configuration_version != version:
        problem = "plant_configuration_version_mismatch"
    elif (
        tuple((s.x, s.y, s.theta, s.v, s.omega) for s in plant.states) != pair_context.state_values
    ):
        problem = "observed_states_are_not_actual_plant_states"
    elif plant.modes != tuple(modes):
        problem = "plant_mode_binding_mismatch"
    elif type(plant.execution_contract) is not SynchronousExecutionContract:
        problem = "unsupported_plant_execution_contract"
    else:
        try:
            if plant.execution_contract.validate(count, controller.stopping.dt) != epoch:
                problem = "plant_execution_epoch_mismatch"
        except (TypeError, ValueError):
            problem = "plant_execution_not_synchronous"
    # Every peer participates in the same joint row and held-input certificate.
    # An unsupported receiver cannot leave the other endpoint qualified.
    if problem is None:
        for drive in controller.drives:
            if (
                type(drive) is not DifferentialDrive
                or type(drive.parameters) is not DriveParameters
                or drive._custom_damping is not None
            ):
                problem = "unsupported_compensated_drive"
                break
            if np.any(drive.parameters.residual_bounds != 0.0):
                problem = "nonzero_execution_residual"
                break
    if problem is None and controller.linear_stopping is not None:
        problem = "linear_stopping_has_no_exact_hold_contract"
    bounds = controller.robustness
    if problem is None and (
        np.any(np.asarray(bounds.gain_error) != 0.0)
        or bounds.drift_error != 0.0
        or bounds.temporal_lipschitz != 0.0
    ):
        problem = "nonzero_robust_bounds"
    qualified, reasons = [], []
    for i, (state, mode) in enumerate(zip(states, modes, strict=True)):
        reason = problem
        if reason is None and mode is not MotionMode.YIELD_HOLD:
            reason = "mode_is_not_hold"
        if reason is None and (state.v != 0.0 or state.omega != 0.0):
            reason = "plant_is_not_exact_rest"
        if reason is None and not _zero_singleton(net_boxes[i]):
            reason = "net_box_is_not_exact_zero_singleton"
        if reason is None and not _zero_singleton(raw_boxes[i]):
            reason = "raw_box_is_not_exact_zero_singleton"
        qualified.append(reason is None)
        reasons.append("qualified_exact_plant_hold" if reason is None else reason)
    return ExactHoldContext(
        source,
        epoch,
        version,
        tuple(qualified),
        tuple(reasons),
        tuple((tuple(box.lower), tuple(box.upper)) for box in raw_boxes),
        tuple((tuple(box.lower), tuple(box.upper)) for box in net_boxes),
        plant.execution_contract if type(plant) is F1PlantObservation else None,
    )


def exact_hold_record(snapshot, pairs):
    """Typed fixed-size records for the adopted ordinary candidate rows.

    There are at most 4x4 ordinary vertex rows. Period and complete-recovery
    allocations retain their original allocator and carry no hold decision.
    Their complete certificates remain in the existing separate B traces.
    """
    context = snapshot.exact_hold_context
    if context is None:
        raise ValueError("An enabled exact-HOLD factor requires qualification diagnostics")
    shape = (len(pairs), 16)
    present = np.zeros(shape, dtype=bool)
    selected, changed = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    side = np.full(shape, -1, dtype=int)
    reasons = np.full(shape, "not_declared_on_this_row", dtype="U64")
    scalar_names = (
        "baseline_gamma",
        "boundary_gamma",
        "actual_gamma",
        "interval_lower",
        "interval_upper",
        "drift_mps2",
        "margin_i_mps2",
        "margin_j_mps2",
        "released_drift_mps2",
        "held_residual_mps2",
        "capacity_i_mps2",
        "capacity_j_mps2",
        "offset_i_mps2",
        "offset_j_mps2",
    )
    values = {name: np.zeros(shape) for name in scalar_names}
    normals_i, normals_j = np.zeros((*shape, 2)), np.zeros((*shape, 2))
    for number, pair in enumerate(pairs):
        group = snapshot.group_allocations.get(pair, (snapshot.allocations[pair],))
        for k, allocation in enumerate(group):
            decision = allocation.hold_decision
            if decision is None:
                continue
            if k >= shape[1]:
                raise ValueError("Unexpected exact-HOLD decision outside an ordinary vertex group")
            index = number, k
            present[index], selected[index], changed[index] = (
                True,
                decision.selected,
                decision.changed,
            )
            side[index], reasons[index] = decision.held_side, decision.reason
            for name, value in (
                ("baseline_gamma", decision.baseline_gamma),
                ("boundary_gamma", decision.boundary_gamma),
                ("actual_gamma", allocation.gamma_i),
                ("interval_lower", allocation.interval.lower),
                ("interval_upper", allocation.interval.upper),
                ("drift_mps2", decision.drift),
                ("margin_i_mps2", allocation.margin_i),
                ("margin_j_mps2", allocation.margin_j),
                ("released_drift_mps2", decision.released_drift),
                ("held_residual_mps2", decision.held_residual),
                ("capacity_i_mps2", allocation.capacity_i),
                ("capacity_j_mps2", allocation.capacity_j),
                ("offset_i_mps2", allocation.row_i.offset),
                ("offset_j_mps2", allocation.row_j.offset),
            ):
                values[name][index] = value
            normals_i[index], normals_j[index] = allocation.row_i.normal, allocation.row_j.normal
    return {
        "exact_hold_source": context.source,
        "exact_hold_observation_epoch": context.observation_epoch,
        "exact_hold_configuration_version": context.configuration_version,
        "exact_hold_qualified": np.array(context.qualified, dtype=bool),
        "exact_hold_qualification_reasons": np.array(context.reasons, dtype="U64"),
        "exact_hold_raw_boxes": np.array(context.raw_bounds),
        "exact_hold_net_boxes": np.array(context.net_bounds),
        **{
            "exact_hold_execution_" + name: np.array(
                getattr(context.execution_contract, name)
                if context.execution_contract is not None
                else (-1,) * len(context.qualified),
                dtype=int if name == "observation_epochs" else float,
            )
            for name in (
                "observation_epochs",
                "observation_times",
                "application_times",
                "hold_periods",
            )
        },
        "exact_hold_row_present": present,
        "exact_hold_row_selected": selected,
        "exact_hold_row_changed": changed,
        "exact_hold_row_held_side": side,
        "exact_hold_row_reasons": reasons,
        "exact_hold_row_counts": np.sum(present, axis=1),
        "exact_hold_row_normal_i": normals_i,
        "exact_hold_row_normal_j": normals_j,
        **{"exact_hold_row_" + name: value for name, value in values.items()},
    }
