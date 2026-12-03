"""Local circle selection, independent physical holds and actual binding."""

import math
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from python_sim.benchmarks.world import StaticRectangle
from python_sim.core import static_distance_filter as distance
from python_sim.core.pair_braking_continuation import observation_values
from python_sim.core.smooth_sat_cbf import (
    BrakingParameters,
    GeometryParameters,
    LinearBarrierParameters,
    Rectangle,
    Wall,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode, StoppingParameters
from python_sim.core.static_distance_filter import (
    StaticDistanceParameters,
    braking_gap_for_speed,
    certify_inactive_static,
    select_static_obstacles,
    static_coverage_complete,
)
from python_sim.core.types import InputBox
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State


def controller(obstacles=None, *, parameters=None, drives=None, dt=0.02, braking=None):
    drives = [DifferentialDrive()] if drives is None else drives
    return SimpleNamespace(
        configuration_version=0,
        walls=[Wall([0, 1], 20, "north")],
        obstacles=[StaticRectangle((5, 0, 0), Rectangle(0.4, 0.3), "rack")]
        if obstacles is None
        else obstacles,
        shapes=[Rectangle()] * len(drives),
        drives=drives,
        static_distance_parameters=parameters or StaticDistanceParameters(),
        sampled_separation=True,
        keep_separation_branch=True,
        linear_stopping=None,
        stopping=StoppingParameters(dt=dt),
        geometry=GeometryParameters(wall_clearance=0.0205),
        braking=braking or BrakingParameters(),
    )


def snapshot_for(value, states, modes, epoch=7):
    selection = select_static_obstacles(value, states, modes, observation_epoch=epoch)
    near = {(robot, wall.label): object() for robot in range(len(states)) for wall in value.walls}
    near.update(
        {
            (robot, label): object()
            for robot, mask in enumerate(selection.active_mask)
            for position, label in enumerate(selection.obstacle_labels)
            if mask[position]
        }
    )
    snapshot = SimpleNamespace(
        boxes=[InputBox(budget.raw_lower, budget.raw_upper) for budget in selection.budgets],
        static_cycle_certificates=near,
        inactive_static_certificates=dict(selection.inactive_certificates),
        static_distance_selection=selection,
        pair_observation_context=SimpleNamespace(
            observation_epoch=epoch, state_values=observation_values(states, modes)[0],
            mode_values=observation_values(states, modes)[1], configuration_version=0
        ),
    )
    net = np.array([(box.lower + box.upper) / 2 for box in selection.net_boxes])
    raw = np.array(
        [
            drive.raw_control(state.nu, command)
            for drive, state, command in zip(value.drives, states, net, strict=True)
        ]
    )
    return snapshot, raw


@pytest.mark.parametrize(
    "field,value",
    [
        ("range_m", 0),
        ("range_m", -1),
        ("range_m", True),
        ("position_error_m", -0.1),
        ("velocity_error_mps", math.nan),
        ("omega_error_radps", math.inf),
        ("observation_age_s", -1),
        ("map_error_m", "0.1"),
    ],
)
def test_invalid_parameters_cannot_enable_far_decisions(field, value):
    with pytest.raises(ValueError):
        StaticDistanceParameters(**{field: value})


@pytest.mark.parametrize(
    "braking",
    [
        BrakingParameters(),
        BrakingParameters(a_eff=0.12, eta=0.7, epsilon_h=0.02),
        LinearBarrierParameters(k1=0.7),
    ],
)
def test_braking_inverse_matches_independent_root_expression(braking):
    for speed in (0, 1e-8, 0.2, 0.95, 2):
        gap = braking_gap_for_speed(speed, braking)
        actual = (
            braking.k1 * gap
            if isinstance(braking, LinearBarrierParameters)
            else math.sqrt(2 * braking.eta * braking.a_eff)
            * (math.sqrt(gap + braking.epsilon_h) - math.sqrt(braking.epsilon_h))
        )
        assert actual == pytest.approx(speed, abs=2e-15, rel=3e-14)


def test_default_selection_matches_the_dmpc_circle_range_and_keeps_boundary():
    obstacle = Rectangle(0.4, 0.3)
    threshold = 2.5 + obstacle.radius
    boxes = [
        StaticRectangle((distance, 0, 0), obstacle, label)
        for distance, label in (
            (threshold - 0.01, "near"),
            (threshold, "boundary"),
            (threshold + 0.01, "far"),
        )
    ]
    value = controller(boxes)
    states, modes = [State(0, 0, 0, 0.35, 0.2)], [MotionMode.CRUISE]
    selection = select_static_obstacles(value, states, modes)
    assert selection.effective_ranges_m.tolist() == [2.5]
    assert selection.active_mask.tolist() == [[True, True, False]]
    assert list(selection.inactive_certificates) == [(0, "far")]
    assert selection.active_obstacles(boxes) == ((boxes[0], boxes[1]),)
    assert value.obstacles == boxes
    assert not selection.active_mask.flags.writeable
    certificate = selection.inactive_certificates[0, "far"]
    assert not certificate.axis.flags.writeable
    with pytest.raises(FrozenInstanceError):
        certificate.dt = 0.2


def test_long_rack_circle_is_conservative_and_not_an_obb_rewrite():
    rack = StaticRectangle((0, 0, 0.6), Rectangle(10, 0.3), "long")
    value = controller([rack])
    # The large obstacle circle includes this position although it can lie far
    # from the actual thin rectangle. The agreed first version keeps DMPC's test.
    selection = select_static_obstacles(value, [State(0, 5, 0)], [MotionMode.CRUISE])
    assert selection.active_mask[0, 0]
    assert not selection.inactive_certificates


def test_rigid_transform_preserves_selection_motion_bounds_and_certificate_axis():
    value = controller(
        [
            StaticRectangle((1.5, 0.3, 0.1), Rectangle(0.4, 0.3), "near"),
            StaticRectangle((5.3, 1.2, -0.7), Rectangle(0.7, 0.3), "far"),
        ]
    )
    state = State(-0.2, 0.1, 0.3, 0.35, -0.2)
    original = select_static_obstacles(value, [state], [MotionMode.CRUISE])
    angle, shift = 0.77, np.array([12.3, -4.2])
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    transformed = controller(
        [
            StaticRectangle(
                (
                    *tuple(rotation @ np.asarray(obstacle.pose[:2]) + shift),
                    obstacle.pose[2] + angle,
                ),
                obstacle.shape,
                obstacle.label,
            )
            for obstacle in value.obstacles
        ]
    )
    point = rotation @ state.q[:2] + shift
    mapped = select_static_obstacles(
        transformed, [State(*point, state.theta + angle, state.v, state.omega)], [MotionMode.CRUISE]
    )
    np.testing.assert_array_equal(original.active_mask, mapped.active_mask)
    np.testing.assert_allclose(original.center_distances_m, mapped.center_distances_m, atol=2e-15)
    np.testing.assert_array_equal(original.effective_ranges_m, mapped.effective_ranges_m)
    np.testing.assert_allclose(
        mapped.inactive_certificates[0, "far"].axis,
        rotation @ original.inactive_certificates[0, "far"].axis,
        atol=1e-15,
    )


def test_dynamic_range_and_age_velocity_errors_expand_before_filtering():
    base = controller(parameters=StaticDistanceParameters(range_m=0.1))
    states, modes = [State(0, 0, 0, 0.6, 0.6)], [MotionMode.CRUISE]
    clean = select_static_obstacles(base, states, modes)
    noisy_parameters = StaticDistanceParameters(
        range_m=0.1,
        position_error_m=0.02,
        map_error_m=0.01,
        velocity_error_mps=0.1,
        omega_error_radps=0.08,
        observation_age_s=0.2,
    )
    noisy = select_static_obstacles(controller(parameters=noisy_parameters), states, modes)
    assert noisy.effective_ranges_m[0] > clean.effective_ranges_m[0] > 0.1
    budget = noisy.budgets[0]
    assert budget.effective_range_m == pytest.approx(
        budget.radius_m
        + budget.clearance_m
        + budget.position_transport_bound_m
        + budget.held_center_motion_bound_m
        + budget.braking_gap_bound_m
    )
    assert noisy.position_transport_bounds_m[0] > 0.03
    assert noisy.speed_bounds_mps[0] >= 0.7
    assert noisy.omega_bounds_radps[0] >= 0.68


@pytest.mark.parametrize("offset", [0, np.spacing(3.0), -np.spacing(3.0)])
def test_adjacent_nominal_thresholds_are_retained(offset):
    value = controller([StaticRectangle((3.0 + offset, 0, 0), Rectangle(0.4, 0.3), "boundary")])
    assert select_static_obstacles(value, [State(0, 0, 0)], [MotionMode.CRUISE]).active_mask[0, 0]


def test_derived_safety_boundary_retains_the_entity_before_braking_initial_values_can_fail():
    value = controller(parameters=StaticDistanceParameters(range_m=0.1))
    states, modes = [State(0, 0, 0, 0.6, 0.6)], [MotionMode.CRUISE]
    original = select_static_obstacles(value, states, modes)
    threshold = original.effective_ranges_m[0] + value.obstacles[0].shape.radius
    value.obstacles[0] = replace(value.obstacles[0], pose=(threshold, 0, 0))
    assert select_static_obstacles(value, states, modes).active_mask[0, 0]
    value.obstacles[0] = replace(value.obstacles[0], pose=(threshold + 1e-8, 0, 0))
    far = select_static_obstacles(value, states, modes)
    certificate = far.inactive_certificates[0, "rack"]
    assert certificate.minimum_cycle_lower_bound_m >= original.braking_gap_bounds_m[0]
    assert certificate.minimum_psi_lower_bound_mps > 0
    assert select_static_obstacles(value, [replace(states[0], x=2e-8)], modes).active_mask[0, 0]


@pytest.mark.parametrize(
    "mode,v,w",
    [
        (MotionMode.CRUISE, 0.35, 0.2),
        (MotionMode.PASS, 0.35, -0.2),
        (MotionMode.YIELD_BRAKE, 0.35, 0.2),
        (MotionMode.YIELD_REV_CRUISE, -0.08, -0.2),
        (MotionMode.YIELD_REV_STOP, -0.08, 0.2),
        (MotionMode.YIELD_HOLD, 0, 0),
    ],
)
def test_all_legal_modes_bind_the_original_boxes(mode, v, w):
    value, states, modes = controller(), [State(0, 0, 0.3, v, w)], [mode]
    snapshot, raw = snapshot_for(value, states, modes)
    assert static_coverage_complete(value, snapshot)
    assert certify_inactive_static(value, snapshot, states, modes, raw).tolist() == [True]


@pytest.mark.parametrize("mode", list(MotionMode))
def test_residual_stopping_incompatibility_is_preserved(mode):
    drive = DifferentialDrive(DriveParameters(residual_v_bound=0.01, residual_omega_bound=0.02))
    value = controller(drives=[drive])
    state = State(
        0,
        0,
        0,
        -0.05 if mode in (MotionMode.YIELD_REV_CRUISE, MotionMode.YIELD_REV_STOP) else 0.3,
        0.1,
    )
    if mode in (MotionMode.CRUISE, MotionMode.PASS):
        selection = select_static_obstacles(value, [state], [mode])
        clean = select_static_obstacles(controller(), [state], [mode])
        assert selection.speed_bounds_mps[0] > clean.speed_bounds_mps[0]
        assert selection.omega_bounds_radps[0] > clean.omega_bounds_radps[0]
    else:
        with pytest.raises(ValueError, match="zero residual"):
            select_static_obstacles(value, [state], [mode])


def independent_hold(state, shape, command, times):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    tau = 0.5 * times[:, None] * (nodes + 1)
    theta = state.theta + state.omega * tau + command[1] * tau**2 / 2
    velocity = state.v + command[0] * tau
    centers = state.q[:2] + np.column_stack(
        (
            0.5 * times * ((velocity * np.cos(theta)) @ weights),
            0.5 * times * ((velocity * np.sin(theta)) @ weights),
        )
    )
    angles = state.theta + state.omega * times + command[1] * times**2 / 2
    local = np.array(
        [
            [-shape.half_length, -shape.half_width],
            [shape.half_length, -shape.half_width],
            [-shape.half_length, shape.half_width],
            [shape.half_length, shape.half_width],
        ]
    )
    c, s = np.cos(angles), np.sin(angles)
    rotation = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)
    offsets = np.einsum("tij,kj->tki", rotation, local)
    omega = state.omega + command[1] * times
    velocities = (state.v + command[0] * times)[:, None, None] * np.column_stack((c, s))[:, None, :]
    velocities = velocities + omega[:, None, None] * np.stack(
        (-offsets[..., 1], offsets[..., 0]), axis=-1
    )
    return centers[:, None, :] + offsets, velocities


@pytest.mark.parametrize("dt", [0.02, 0.1])
def test_far_certificate_bounds_every_corner_over_independent_noisy_residual_holds(dt):
    parameters = StaticDistanceParameters(
        range_m=0.1,
        position_error_m=0.025,
        map_error_m=0.01,
        velocity_error_mps=0.08,
        omega_error_radps=0.06,
        observation_age_s=0.05,
    )
    drive = DifferentialDrive(DriveParameters(residual_v_bound=0.012, residual_omega_bound=0.02))
    value = controller(parameters=parameters, drives=[drive], dt=dt)
    state = State(0, 0, 0.3, 0.35, -0.2)
    selection = select_static_obstacles(value, [state], [MotionMode.CRUISE])
    certificate = selection.inactive_certificates[0, "rack"]
    budget, axis = certificate.budget, certificate.axis
    age_error = budget.position_transport_bound_m - parameters.map_error_m
    actual_state = State(
        *(state.q[:2] + age_error * axis),
        state.theta + 0.9,
        state.v
        + parameters.velocity_error_mps
        + (drive.parameters.net_limits[0] + drive.parameters.residual_bounds[0])
        * parameters.observation_age_s,
        state.omega - parameters.omega_error_radps,
    )
    obstacle = value.obstacles[0]
    obstacle_pose = np.array(obstacle.pose, dtype=float)
    obstacle_pose[:2] -= parameters.map_error_m * axis
    support = np.min(obstacle.shape.corners(obstacle_pose) @ axis)
    times = np.linspace(0, dt, 401)
    for command in selection.net_boxes[0].vertices():
        for residual_sign in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            actual_command = command + np.array(residual_sign) * drive.parameters.residual_bounds
            points, velocities = independent_hold(
                actual_state, value.shapes[0], actual_command, times
            )
            gap = support - points @ axis - value.geometry.wall_clearance
            rate = -velocities @ axis
            alpha = math.sqrt(2 * value.braking.eta * value.braking.a_eff) * (
                np.sqrt(gap + value.braking.epsilon_h) - math.sqrt(value.braking.epsilon_h)
            )
            assert np.min(gap) >= certificate.minimum_cycle_lower_bound_m - 2e-14
            assert np.min(rate + alpha) >= certificate.minimum_psi_lower_bound_mps - 2e-14


def test_original_box_outside_command_and_changed_box_are_rejected():
    value, states, modes = controller(), [State(0, 0, 0.2, 0.35, 0.1)], [MotionMode.CRUISE]
    snapshot, raw = snapshot_for(value, states, modes)
    assert certify_inactive_static(value, snapshot, states, modes, raw)[0]
    outside = raw.copy()
    outside[0, 0] = snapshot.boxes[0].upper[0] + 1e-6
    assert not certify_inactive_static(value, snapshot, states, modes, outside)[0]
    snapshot.boxes[0] = InputBox(snapshot.boxes[0].lower - 0.001, snapshot.boxes[0].upper)
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]
    snapshot, raw = snapshot_for(value, states, modes)
    box = snapshot.static_distance_selection.net_boxes[0]
    snapshot.static_distance_selection = replace(
        snapshot.static_distance_selection,
        net_boxes=(InputBox(box.lower - 0.001, box.upper),),
    )
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]


def test_epoch_state_mode_label_and_missing_or_overlapping_certificates_are_rejected():
    value, states, modes = controller(), [State(0, 0, 0.2, 0.35, 0.1)], [MotionMode.CRUISE]
    snapshot, raw = snapshot_for(value, states, modes)
    snapshot.pair_observation_context.observation_epoch += 1
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]
    snapshot, raw = snapshot_for(value, states, modes)
    assert not certify_inactive_static(value, snapshot, [replace(states[0], x=0.01)], modes, raw)[0]
    assert not certify_inactive_static(value, snapshot, states, [MotionMode.PASS], raw)[0]
    snapshot.inactive_static_certificates.clear()
    assert not static_coverage_complete(value, snapshot)
    snapshot, raw = snapshot_for(value, states, modes)
    snapshot.static_cycle_certificates[0, "rack"] = object()
    assert not static_coverage_complete(value, snapshot)
    snapshot, raw = snapshot_for(value, states, modes)
    certificate = snapshot.inactive_static_certificates[0, "rack"]
    snapshot.inactive_static_certificates[0, "rack"] = replace(
        certificate, minimum_cycle_lower_bound_m=certificate.minimum_cycle_lower_bound_m + 0.1
    )
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]


def test_selection_reenters_and_stale_map_or_clearance_cannot_reuse_omission():
    value, states, modes = controller(), [State(0, 0, 0, 0.35)], [MotionMode.CRUISE]
    snapshot, raw = snapshot_for(value, states, modes)
    assert not snapshot.static_distance_selection.active_mask[0, 0]
    closer = [replace(states[0], x=2.1)]
    assert select_static_obstacles(value, closer, modes).active_mask[0, 0]
    assert not certify_inactive_static(value, snapshot, closer, modes, raw)[0]
    value.obstacles[0] = replace(value.obstacles[0], pose=(1.5, 0, 0))
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]
    value = controller()
    snapshot, raw = snapshot_for(value, states, modes)
    value.geometry = replace(value.geometry, wall_clearance=0.03)
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]


def test_disabled_coverage_keeps_all_original_static_entities():
    value = controller()
    value.static_distance_parameters = None
    snapshot = SimpleNamespace(
        static_cycle_certificates={(0, "north"): object(), (0, "rack"): object()}
    )
    assert static_coverage_complete(value, snapshot)
    assert certify_inactive_static(value, snapshot, [], [], None).tolist() == [True]
    del snapshot.static_cycle_certificates[0, "rack"]
    assert not static_coverage_complete(value, snapshot)


def test_invalid_geometry_and_overflow_distances_never_get_far_qualification():
    value = controller([StaticRectangle((-1e308, 0, 0), Rectangle(), "extreme")])
    selection = select_static_obstacles(value, [State(1e308, 0, 0)], [MotionMode.CRUISE])
    assert selection.active_mask.tolist() == [[True]]
    assert not selection.inactive_certificates
    value.obstacles[0] = SimpleNamespace(pose=(5, 0, math.nan), shape=Rectangle(), label="bad")
    with pytest.raises(ValueError, match="Finite"):
        select_static_obstacles(value, [State(0, 0, 0)], [MotionMode.CRUISE])


@pytest.mark.parametrize("location", ["snapshot", "selection"])
@pytest.mark.parametrize(
    "field",
    [
        "robot",
        "label",
        "obstacle_pose",
        "obstacle_dimensions",
        "obstacle_radius_m",
        "center_distance_m",
        "axis",
        "gap_lower_m",
        "minimum_cycle_lower_bound_m",
        "minimum_psi_lower_bound_mps",
        "roundoff_guard_m",
        "budget",
    ],
)
def test_every_saved_certificate_field_is_still_checked_in_both_dictionaries(location, field):
    value, states, modes = controller(), [State(0, 0, 0.2, 0.35, 0.1)], [MotionMode.CRUISE]
    snapshot, raw = snapshot_for(value, states, modes)
    certificate = snapshot.inactive_static_certificates[0, "rack"]
    replacements = {
        "robot": 1,
        "label": "changed",
        "obstacle_pose": (5.1, 0, 0),
        "obstacle_dimensions": (0.41, 0.3),
        "axis": np.array([0.8, 0.6]),
        "budget": replace(certificate.budget, clearance_m=0.1),
    }
    replacement = replacements.get(field)
    if replacement is None:
        replacement = getattr(certificate, field) + 0.01
    changed = replace(certificate, **{field: replacement})
    target = (
        snapshot.inactive_static_certificates
        if location == "snapshot"
        else snapshot.static_distance_selection.inactive_certificates
    )
    target[0, "rack"] = changed
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]


def test_actual_validation_does_not_construct_fresh_far_certificate_objects(monkeypatch):
    value, states, modes = controller(), [State(0, 0, 0.2, 0.35, 0.1)], [MotionMode.CRUISE]
    snapshot, raw = snapshot_for(value, states, modes)
    calls = []
    original = distance.InactiveStaticCertificate.__post_init__

    def count_construction(certificate):
        calls.append(certificate.label)
        original(certificate)

    monkeypatch.setattr(distance.InactiveStaticCertificate, "__post_init__", count_construction)
    assert certify_inactive_static(value, snapshot, states, modes, raw)[0]
    assert calls == []
    select_static_obstacles(value, states, modes)
    assert calls == ["rack"]




def test_distinct_equal_budget_and_certificate_objects_remain_accepted_then_rechecked():
    value, states, modes = controller(), [State(0, 0, 0.2, 0.35, 0.1)], [MotionMode.CRUISE]
    snapshot, raw = snapshot_for(value, states, modes)
    certificate = snapshot.inactive_static_certificates[0, "rack"]
    budget_copy = replace(certificate.budget)
    snapshot.inactive_static_certificates[0, "rack"] = replace(certificate, budget=budget_copy)
    assert certify_inactive_static(value, snapshot, states, modes, raw)[0]
    object.__setattr__(budget_copy, "clearance_m", 0.1)
    assert not certify_inactive_static(value, snapshot, states, modes, raw)[0]
