"""A static certificate must identify every physical entity without key collisions."""

from types import SimpleNamespace

import pytest

from python_sim.benchmarks.world import StaticRectangle
from python_sim.controller import DistributedSafetyFilter
from python_sim.core.decoupled_responsibility import RobustnessBounds
from python_sim.core.lexicographic_hocbf_qp import QPParameters
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryParameters,
    ParallelParameters,
    Rectangle,
    Wall,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


def _world(wall_labels=("north", "south"), obstacle_labels=("shelf",)):
    return SimpleNamespace(
        walls=[
            Wall([0, 1 if index == 0 else -1], 2, label) for index, label in enumerate(wall_labels)
        ],
        obstacles=[
            StaticRectangle((4 + 2 * index, 0, 0), Rectangle(), label)
            for index, label in enumerate(obstacle_labels)
        ],
        parallel_faces=lambda _state: [],
    )


def _filter(world, *, sampled=True):
    return DistributedSafetyFilter(
        world,
        [Rectangle()],
        [DifferentialDrive()],
        geometry=GeometryParameters(),
        braking=BrakingParameters(),
        parallel=ParallelParameters(),
        stopping=StoppingParameters(),
        qp=QPParameters(),
        robustness=RobustnessBounds(),
        sampled_separation=sampled,
        corner_wall_cbf=True,
        keep_separation_branch=True,
    )


@pytest.mark.parametrize(
    "walls,obstacles",
    [(("same", "same"), ()), ((), ("same", "same")), (("same",), ("same",))],
)
def test_colliding_physical_labels_are_rejected_before_sampled_assembly(walls, obstacles):
    world = _world(walls, obstacles)
    with pytest.raises(ValueError, match="unique across walls and obstacles"):
        _filter(world)
    # Preserve the archived constructor's input semantics.
    assert not _filter(world, sampled=False).sampled_separation


@pytest.mark.parametrize("label", ["", None, 3])
def test_sampled_entity_identity_requires_a_semantic_label(label):
    with pytest.raises(ValueError, match="nonempty string labels"):
        _filter(_world((label,), ()))


def test_each_unique_physical_static_entity_gets_a_complete_certificate():
    controller = _filter(_world())
    snapshot = controller.constraints([State(0, 0, 0, 0, 0)], [MotionMode.CRUISE])
    assert set(snapshot.static_cycle_certificates) == {(0, "north"), (0, "south"), (0, "shelf")}
    assert all(choice.admitted for choice in snapshot.static_cycle_certificates.values())
    assert all(
        len(choice.certificate.rows) == 4 for choice in snapshot.static_cycle_certificates.values()
    )
    assert snapshot.static_support_nonempty.tolist() == snapshot.common_feasible.tolist() == [True]
