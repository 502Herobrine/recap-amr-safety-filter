"""Exp 4 warehouse map, aisle graph, task sampling, route following and fast checks."""

import json
import math
from copy import deepcopy

import numpy as np
import pytest

from python_sim.backup import BackupAdmissionChecker
from python_sim.benchmarks import fleet
from python_sim.benchmarks.fleet_study import (
    audit_study,
    expand_protocol,
    run_study,
    shared_instances,
    trial_configuration,
)
from python_sim.benchmarks.nominal import route_lane_direction, smoothstep
from python_sim.benchmarks.stage_one import load_config, make_filter
from python_sim.benchmarks.warehouse import (
    WarehouseWorld,
    adversarial_tasks,
    corners,
    path_length,
    sample_tasks,
    segment_classes,
    task_instance,
)
from python_sim.benchmarks.world import (
    exact_wall_clearance,
    pair_minima,
    rectangle_distance,
    swept_clearance_bounds,
)
from python_sim.core._rectangle_distance import rectangle_distance_relative
from python_sim.core.smooth_sat_cbf import (
    GeometryParameters,
    Rectangle,
    Wall,
    pair_geometry,
)
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
from tests.method_fixtures import METHOD_FIXTURES

WORLD = WarehouseWorld()
BAYS = WarehouseWorld(bay_length=2.6)
LANES = {"narrow_offset": 0.38, "wide_offset": 0.75, "ramp_m": 2.0, "wide_circulation": True}


def compact_protocol(
    count=4,
    family="random",
    horizon=0.1,
    seeds=1,
    world=None,
    lanes=None,
    early_stop=None,
    trace=None,
):
    scenario = {
        "name": "warehouse_test",
        "world": world or {"type": "warehouse"},
        "layout": {
            "type": "warehouse_tasks",
            "family": family,
            "count": count,
            "length_band": [8, 24],
            "standard_seed": 0,
        },
        "cruise_speed": 0.35,
        "max_time": horizon,
        "priorities": {"mode": "uniform", "value": 0.5},
        "waypoint_switch_m": 0.5,
        "stagnation_window_s": 5.0,
        "stagnation_position_span_m": 0.01,
        "stagnation_goal_progress_m": 0.01,
    }
    if lanes is not None:
        scenario["route_lanes"] = lanes
    if early_stop is not None:
        scenario["early_stop"] = early_stop
    if trace is not None:
        scenario["trace"] = trace
    return {
        "common_from": "configs/exp2.json",
        "scenario": scenario,
        "seed_count": seeds,
        "first_seed": 3,
        "initial_offset_low": [0.0] * 5,
        "initial_offset_high": [0.0] * 5,
        "methods": ["full", "ablation4"],
        "method_declarations": METHOD_FIXTURES,
        "reference": "full",
        "bootstrap_samples": 200,
    }


def test_map_dimensions_match_the_declared_aisle_classes():
    assert WORLD.block_size == pytest.approx(5.2)
    assert WORLD.perimeter_aisle == WORLD.main_aisle
    assert WORLD.obstacles == WORLD.racks and len(WORLD.racks) == 2 * WORLD.blocks**2
    shape = Rectangle()
    assert 2 * 2 * shape.half_width + 0.04 < WORLD.narrow_aisle < 2 * shape.radius * 2
    assert WORLD.main_aisle > 2 * 2 * shape.radius
    for rack in WORLD.racks:  # every rack lies strictly inside the boundary
        for other in WORLD.racks:
            if other is not rack:
                gap = rectangle_distance(rack.pose, other.pose, rack.shape, other.shape)
                assert gap >= WORLD.narrow_aisle - 1e-9
    poses = []
    for station in WORLD.stations:  # aligned with every incident aisle segment
        for other in WORLD.graph[station]:
            poses.append([*station, math.atan2(other[1] - station[1], other[0] - station[0])])
    clearance = WORLD.wall_clearances(np.array(poses), shape)
    assert np.all(clearance >= 0.5 - 1e-9)


def test_parking_spots_sit_on_wide_aisles_beside_every_narrow_aisle_end():
    stations = WORLD.stations
    assert len(stations) == len(set(stations)) == 2 * (WORLD.blocks + 1) * 2 * WORLD.blocks
    assert not set(stations) & set(WORLD.narrow_centers)
    assert len(WORLD.narrow_aisles) == len(WORLD.narrow_centers) == WORLD.blocks**2
    for ends in WORLD.narrow_aisles:
        for end in ends:
            spots = WORLD.adjacent_spots(end)
            assert len(spots) == 2 and set(spots) <= set(stations)
            assert sorted(math.dist(s, end) for s in spots) == pytest.approx(
                [WORLD.parking_offset] * 2
            )
    with pytest.raises(ValueError, match="parking spots"):
        WORLD.adjacent_spots(stations[0])
    with pytest.raises(ValueError):
        WarehouseWorld(parking_offset=0.7)  # inside a narrow-aisle mouth
    for centre in WORLD.narrow_centers:  # reached only through its own aisle ends
        assert len(WORLD.graph[centre]) == 2
        assert all(end in sum(WORLD.narrow_aisles, ()) for end in WORLD.graph[centre])


def test_aisle_graph_connects_every_station_by_deterministic_shortest_paths():
    stations = WORLD.stations
    for a in stations[::3]:
        for b in stations:
            if a != b:
                path = WORLD.shortest_path(a, b)
                assert path[0] == a and path[-1] == b
                back = WORLD.shortest_path(b, a)
                assert path_length(path) == pytest.approx(path_length(back), abs=1e-9)
                assert path == WORLD.shortest_path(a, b)
    with pytest.raises(ValueError, match="graph nodes"):
        WORLD.shortest_path((0.1, 0.2), stations[0])


def test_rack_bays_split_racks_without_changing_the_free_space():
    assert len(BAYS.obstacles) == 2 * len(BAYS.racks)
    assert len({b.label for b in BAYS.obstacles}) == len(BAYS.obstacles)
    rack_area = sum(4 * r.shape.half_length * r.shape.half_width for r in BAYS.racks)
    bay_area = sum(4 * b.shape.half_length * b.shape.half_width for b in BAYS.obstacles)
    assert bay_area == pytest.approx(rack_area)
    rng = np.random.default_rng(44)
    poses = rng.uniform(-BAYS.half, BAYS.half, (3000, 3))
    shape = Rectangle()
    racks = np.min([rectangle_distance(poses, r.pose, shape, r.shape) for r in BAYS.racks], axis=0)
    bays = np.min(
        [rectangle_distance(poses, b.pose, shape, b.shape) for b in BAYS.obstacles], axis=0
    )
    free = racks > 0
    np.testing.assert_allclose(bays[free], racks[free], atol=1e-12)
    assert np.all(bays[~free] <= 1e-12)
    # Faces, exact clearance and drawings still use the solid racks.
    np.testing.assert_array_equal(
        BAYS.wall_clearances(poses, shape), WORLD.wall_clearances(poses, shape)
    )
    assert [w.label for w, _ in BAYS.parallel_face_masks(poses)] == [
        w.label for w, _ in WORLD.parallel_face_masks(poses)
    ]
    assert len(BAYS.rack_polygons()) == len(WORLD.racks)
    # The certificate keeps only the support penalty of the shorter box: aligned
    # 0.38 m off the centre-aisle centreline (0.12 m from the rack face), mid-rack.
    # Aligned, two of the four axes tie, so the soft maximum loses log(2)/kappa.
    geometry = GeometryParameters(epsilon_s=0.02, epsilon_d=0.001, kappa=100.0)
    q = np.array([-0.38, 0.0, math.pi / 2])
    rack = min(WORLD.racks, key=lambda r: rectangle_distance(q, r.pose, shape, r.shape))
    bay = min(BAYS.obstacles, key=lambda b: rectangle_distance(q, b.pose, shape, b.shape))
    true = rectangle_distance(q, rack.pose, shape, rack.shape)
    assert true == pytest.approx(0.12)
    assert rectangle_distance(q, bay.pose, shape, bay.shape) == pytest.approx(true)
    fixed = 0.001 + geometry.pair_clearance + math.log(2) / 100
    for box, half in ((rack, 2.6), (bay, 1.3)):
        value = pair_geometry(q, box.pose, shape, box.shape, geometry).value
        assert true - value == pytest.approx(0.02 * (half + shape.half_length) + fixed, abs=1e-3)
    for bad in (0.0, -2.0, 2.0, math.nan):
        with pytest.raises(ValueError, match="bays"):
            WarehouseWorld(bay_length=bad)


def reference_face_masks(world, poses):
    poses = np.asarray(poses)
    x, y = poses[..., 0], poses[..., 1]
    faces = []
    for rack in world.racks:
        cx, cy, _ = rack.pose
        hx, hy = rack.shape.half_length, rack.shape.half_width
        along_x, along_y = abs(x - cx) <= hx, abs(y - cy) <= hy
        faces.extend(
            [
                (Wall([-1, 0], -(cx + hx), rack.label + ":east_face"), along_y & (x >= cx + hx)),
                (Wall([1, 0], cx - hx, rack.label + ":west_face"), along_y & (x <= cx - hx)),
                (Wall([0, -1], -(cy + hy), rack.label + ":north_face"), along_x & (y >= cy + hy)),
                (Wall([0, 1], cy - hy, rack.label + ":south_face"), along_x & (y <= cy - hy)),
            ]
        )
    return faces


def test_vector_face_masks_and_grouped_rack_distances_equal_the_plain_loops():
    rng = np.random.default_rng(41)
    poses = rng.uniform(-WORLD.half, WORLD.half, (13, 11, 3))
    poses[0, 0, :2] = [-0.8, 0.0]  # exactly on a rack face
    expected = reference_face_masks(WORLD, poses)
    actual = WORLD.parallel_face_masks(poses)
    assert len(actual) == len(expected) == 4 * len(WORLD.racks)
    for (wall, mask), (reference, reference_mask) in zip(actual, expected, strict=True):
        assert wall.label == reference.label and wall.offset == reference.offset
        np.testing.assert_array_equal(wall.normal, reference.normal)
        np.testing.assert_array_equal(mask, reference_mask)
    state = State(-0.5, 0.2, math.pi / 2, 0.1, 0.0)  # inside the centre narrow aisle
    labels = {w.label for w in WORLD.parallel_faces(state)}
    assert labels == {w.label for w, m in reference_face_masks(WORLD, state.q) if m}
    assert {"rack_11w:east_face", "rack_11e:west_face"} <= labels
    shape = Rectangle()
    for distance in (rectangle_distance, rectangle_distance_relative):
        clearance = np.minimum.reduce(
            [exact_wall_clearance(poses, wall, shape) for wall in WORLD.walls]
        )
        for rack in WORLD.racks:
            clearance = np.minimum(clearance, distance(poses, rack.pose, shape, rack.shape))
        np.testing.assert_array_equal(WORLD._wall_clearances(poses, shape, distance), clearance)
    single = WORLD._wall_clearances(poses[0, 0], shape, rectangle_distance_relative)
    assert np.ndim(single) == 0 and single == clearance[0, 0]


def test_pair_minima_are_bitwise_equal_to_separate_pair_calls():
    rng = np.random.default_rng(42)
    shapes = [Rectangle(), Rectangle(0.45, 0.25), Rectangle(), Rectangle(0.45, 0.25)]
    for sample in range(40):
        poses = [rng.uniform(-1.5, 1.5, (6, 11, 3)) for _ in shapes]
        poses[sample % 4] = poses[sample % 4][0, 0]  # one stationary robot
        for distance in (rectangle_distance_relative, rectangle_distance):
            found = pair_minima(poses, shapes, distance)
            assert list(found) == [(i, j) for i in range(4) for j in range(i + 1, 4)]
            for (i, j), value in found.items():
                reference = distance(poses[i], poses[j], shapes[i], shapes[j])
                reference = np.min(reference, axis=-1) if np.ndim(reference) else reference
                np.testing.assert_array_equal(np.broadcast_to(reference, np.shape(value)), value)


def axis_aligned(path):
    return all(
        math.isclose(a[0], b[0], abs_tol=1e-9) or math.isclose(a[1], b[1], abs_tol=1e-9)
        for a, b in zip(path, path[1:], strict=False)
    )


def test_random_tasks_are_seeded_distinct_parking_spot_routes():
    spots = set(WORLD.stations)
    for count in (4, 12, 24):
        tasks = sample_tasks(WORLD, 7, count, (8, 24))
        assert tasks == sample_tasks(WORLD, 7, count, (8, 24))
        assert tasks != sample_tasks(WORLD, 8, count, (8, 24))
        starts = {tuple(t[0][:2]) for t in tasks}
        goals = {tuple(t[1][:2]) for t in tasks}
        assert len(starts) == len(goals) == count and starts | goals <= spots
        assert all(8 <= t[3] <= 24 for t in tasks)
        for initial, goal, waypoints, _, classes in tasks:
            assert axis_aligned([initial[:2], *waypoints, goal[:2]])
            assert len(classes) == len(waypoints) + 1 and set(classes) <= {"narrow", "wide"}
    with pytest.raises(ValueError, match="parking spots"):
        sample_tasks(WORLD, 0, len(WORLD.stations) + 1, (8, 24))


def test_adversarial_pairs_swap_head_on_through_one_narrow_aisle():
    ends = {end: aisle for aisle in WORLD.narrow_aisles for end in aisle}
    for count in (2, 8, 18, 24):
        tasks = adversarial_tasks(WORLD, 5, count, 24.0)
        assert tasks == adversarial_tasks(WORLD, 5, count, 24.0)
        starts = [tuple(t[0][:2]) for t in tasks]
        goals = [tuple(t[1][:2]) for t in tasks]
        assert len(set(starts)) == len(set(goals)) == count
        pairs = min(count // 2, len(WORLD.narrow_aisles))
        used = set()
        for k in range(0, 2 * pairs, 2):
            first, second = tasks[k], tasks[k + 1]
            # Both leave from a spot beside one end, cross the same aisle and park
            # beside the opposite end on the spot the partner did not leave from.
            path = WORLD.shortest_path(starts[k], goals[k])
            near, far = path[1], path[-2]
            assert ends[near] == ends[far] and near != far
            assert set(path) & set(WORLD.narrow_centers)
            assert {starts[k], goals[k + 1]} == set(WORLD.adjacent_spots(near))
            assert {starts[k + 1], goals[k]} == set(WORLD.adjacent_spots(far))
            assert first[4] == second[4] == ["wide", "narrow", "wide"]
            assert first[3] == pytest.approx(second[3])
            assert not used & {starts[k], starts[k + 1], goals[k], goals[k + 1]}
            used |= {starts[k], starts[k + 1], goals[k], goals[k + 1]}
        for task in tasks[2 * pairs :]:  # crossers start on spots no pair uses
            assert tuple(task[0][:2]) not in used and task[3] <= 24.0
            assert axis_aligned([task[0][:2], *task[2], task[1][:2]])
    with pytest.raises(ValueError, match="two robots"):
        adversarial_tasks(WORLD, 5, 1)
    states, goals, routes, classes = task_instance(
        {"type": "warehouse"}, {"family": "adversarial", "count": 8, "length_band": [8, 30]}, 5
    )
    assert [s[:2] for s in states] == [t[0][:2] for t in adversarial_tasks(WORLD, 5, 8, 30.0)]
    assert all(len(c) == len(r) + 1 for c, r in zip(classes, routes, strict=True))
    with pytest.raises(ValueError, match="warehouse"):
        task_instance({"type": "intersection"}, {"family": "random"}, 0)


def test_routes_keep_only_turning_points_and_classify_their_segments():
    path = [(0, 0), (0, 2), (0, 5), (3, 5), (6, 5), (6, 2)]
    assert corners(path) == [(0, 5), (6, 5)]
    assert corners([(0, 0), (1, 0)]) == []
    for task in sample_tasks(WORLD, 11, 12, (8, 24)):
        nodes = [task[0][:2], *task[2], task[1][:2]]
        assert all(
            abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 1e-9
            for a, b, c in zip(nodes, nodes[1:], nodes[2:], strict=False)
        )
        assert path_length(nodes) == pytest.approx(task[3])
    a, b = WORLD.narrow_aisles[4]  # straight through the centre aisle
    spot = WORLD.adjacent_spots(a)[0]
    path = WORLD.shortest_path(spot, WORLD.adjacent_spots(b)[1])
    assert segment_classes(WORLD, path) == ["wide", "narrow", "wide"]
    along_perimeter = WORLD.shortest_path(WORLD.stations[0], WORLD.stations[1])
    assert segment_classes(WORLD, along_perimeter) == ["wide"]


def test_route_lanes_run_right_of_the_centreline_and_ramp_at_route_ends():
    assert smoothstep(-1) == 0 and smoothstep(0.5) == 0.5 and smoothstep(2) == 1
    look, ramp = 1 / 3, 2.0
    start, end = (0.0, 0.0), (10.0, 0.0)
    ray = route_lane_direction(
        (5.0, 0.0), start, end, 0.38, look, ramp, ramp_in=True, ramp_out=True
    )
    np.testing.assert_allclose(ray, np.array([look, -0.38]) / math.hypot(look, 0.38))
    lateral = 0.38 * smoothstep(look / ramp)  # ramped in from the centreline
    ray = route_lane_direction(start, start, end, 0.38, look, ramp, ramp_in=True, ramp_out=False)
    np.testing.assert_allclose(ray, np.array([look, -lateral]) / math.hypot(look, lateral))
    ray = route_lane_direction(start, start, end, 0.38, look, ramp, ramp_in=False, ramp_out=False)
    np.testing.assert_allclose(ray, np.array([look, -0.38]) / math.hypot(look, 0.38))
    # Near the end of a final segment the lookahead point is the goal itself.
    ray = route_lane_direction(
        (9.9, -0.2), start, end, 0.38, look, ramp, ramp_in=False, ramp_out=True
    )
    np.testing.assert_allclose(ray, np.array([0.1, 0.2]) / math.hypot(0.1, 0.2))
    north = route_lane_direction(
        (0.0, 5.0), (0.0, 0.0), (0.0, 10.0), 0.38, look, ramp, ramp_in=False, ramp_out=False
    )
    assert north[0] > 0 and np.linalg.norm(north) == pytest.approx(1.0)  # right of north is east
    with pytest.raises(ValueError, match="positive length"):
        route_lane_direction(start, (1, 1), (1, 1), 0.38, look, ramp, ramp_in=True, ramp_out=True)


def test_lane_directions_pick_the_segment_offset_and_circulation_flag():
    states = [State(0.5, 0.0, 0.0), State(10.0, 5.0, math.pi / 2)]
    goals = np.array([[10.0, 10.0, math.pi / 2]] * 2)
    routes, classes = [[[10.0, 0.0]]] * 2, [["wide", "narrow"]] * 2
    starts = [np.zeros(2)] * 2
    rays, flags = fleet.lane_directions(states, goals, routes, classes, [0, 1], starts, LANES, 3.0)
    assert flags == [True, False]
    np.testing.assert_array_equal(
        rays[0],
        route_lane_direction(
            states[0].q[:2], starts[0], routes[0][0], 0.75, 1 / 3, 2.0, ramp_in=True, ramp_out=False
        ),
    )
    np.testing.assert_array_equal(
        rays[1],
        route_lane_direction(
            states[1].q[:2],
            routes[1][0],
            goals[1][:2],
            0.38,
            1 / 3,
            2.0,
            ramp_in=False,
            ramp_out=True,
        ),
    )
    _, flags = fleet.lane_directions(
        states, goals, routes, classes, [0, 1], starts, {**LANES, "wide_circulation": False}, 3.0
    )
    assert flags == [False, False]


def test_route_targets_advance_at_the_switch_line_and_end_at_the_goal():
    goals = np.array([[4.0, 4.0, math.pi / 2]])
    routes = [[[4.0, 0.0]]]
    start = [np.array([0.0, 0.0])]
    before = [State(3.4, 0.0, 0.0)]
    targets, index = fleet.route_targets(before, goals, routes, [0], start, 0.5)
    assert index == [0]
    np.testing.assert_allclose(targets[0], [4.0, 0.0, math.pi / 2])
    at_line = [State(3.5, 0.3, 0.0)]
    targets, index = fleet.route_targets(at_line, goals, routes, [0], start, 0.5)
    assert index == [1]
    np.testing.assert_array_equal(targets[0], goals[0])
    targets, index = fleet.route_targets(before, goals, routes, [1], start, 0.5)
    assert index == [1]  # indices never move backwards


def test_route_fields_are_validated():
    protocol = compact_protocol(lanes=LANES, early_stop="exact_fixed_point")
    config = trial_configuration(shared_instances(expand_protocol(protocol))[0][2], "full", METHOD_FIXTURES)
    fleet.setup(config)

    def rejected(change):
        bad = json.loads(json.dumps(config))
        change(bad["scenario"])
        with pytest.raises(ValueError):
            fleet.setup(bad)

    rejected(lambda s: s.update(routes=s["routes"][:-1]))
    rejected(lambda s: s.update(waypoint_switch_m=0.0))
    rejected(lambda s: s.update(route_lanes={**LANES, "ramp_m": 0.0}))
    rejected(lambda s: s.update(route_lanes={**LANES, "narrow_offset": True}))
    rejected(lambda s: s.update(route_lanes={**LANES, "wide_circulation": 1}))
    rejected(lambda s: s["route_lanes"].pop("wide_offset"))
    rejected(lambda s: s.update(route_classes=s["route_classes"][:-1]))
    rejected(lambda s: s["route_classes"][0].append("wide"))
    rejected(lambda s: s["route_classes"][0].__setitem__(0, "corridor"))
    rejected(lambda s: s.pop("route_classes"))
    rejected(lambda s: s.update(early_stop="approximate"))


def test_batch_backup_matches_scalar_backup_next_to_racks():
    common = load_config()["common"]
    rng = np.random.default_rng(43)
    for world in (WORLD, BAYS):
        controller = make_filter(common, world, 3)
        for _ in range(3):
            states = [
                State(
                    rng.uniform(-0.42, -0.38),
                    -1.2,
                    math.pi / 2 + rng.uniform(-0.05, 0.05),
                    0.3,
                    0.05,
                ),
                State(0.25, 1.1, -math.pi / 2, 0.25, rng.uniform(-0.1, 0.1)),
                State(4.8, -0.8, math.pi / 2, 0.2, 0.0),
            ]
            snapshot = controller.constraints(states, [MotionMode.YIELD_BRAKE] * 3, None)
            assert snapshot.parallel_counts[0] > 0  # rack faces are active
            fast = BackupAdmissionChecker(controller).assess(states)
            slow = BackupAdmissionChecker(controller, batch=False).assess(states)
            assert slow.metrics["assessment_backend"] == "scalar"
            assert fast.accepted == slow.accepted
            assert {(i.code, i.robot, i.label) for i in fast.issues} == {
                (i.code, i.robot, i.label) for i in slow.issues
            }
            for key, value in slow.arrays.items():
                if key in ("states", "controls", "modes"):
                    np.testing.assert_array_equal(fast.arrays[key], value)
                else:
                    np.testing.assert_allclose(fast.arrays[key], value, atol=3e-11)
    steps = [
        drive.step(s, np.zeros(2), 0.02, 10)
        for drive, s in zip(controller.drives, states, strict=True)
    ]
    pairs, walls = swept_clearance_bounds(steps, BAYS, controller.shapes)
    assert set(pairs) == {(0, 1), (0, 2), (1, 2)} and walls.shape == (3,)


def test_tiny_warehouse_study_replays_and_audits(tmp_path):
    protocol = compact_protocol(
        count=4,
        horizon=0.1,
        seeds=1,
        world={"type": "warehouse", "bay_length": 2.6},
        lanes=LANES,
        early_stop="exact_fixed_point",
    )
    records = run_study(tmp_path / "study", protocol, workers=2, progress=None)
    assert len(records) == 4
    base = expand_protocol(protocol)
    cases = shared_instances(base)
    assert cases[1][2]["scenario"]["initial_states"] != cases[0][2]["scenario"]["initial_states"]
    assert "route_classes" in cases[1][2]["scenario"]
    result = fleet.run_trial(trial_configuration(cases[1][2], "full", METHOD_FIXTURES))
    assert "route_index" in result.arrays and result.summary["control_steps"] == 5
    assert result.summary["early_stop"] is None
    report = audit_study(tmp_path / "study", replay="all", workers=2, progress=None)
    assert report["status"] == "pass" and report["replayed"] == 4


def test_compact_trace_keeps_the_trial_summary_and_audits(tmp_path):
    protocol = compact_protocol(
        count=4,
        horizon=0.2,
        seeds=1,
        world={"type": "warehouse", "bay_length": 2.6},
        lanes=LANES,
        early_stop="exact_fixed_point",
        trace="compact",
    )
    case = shared_instances(expand_protocol(protocol))[1][2]
    full_case = deepcopy(case)
    full_case["scenario"]["trace"] = "full"
    for method in ("full", "full_unguarded"):
        small = fleet.run_trial(trial_configuration(case, method, METHOD_FIXTURES))
        large = fleet.run_trial(trial_configuration(full_case, method, METHOD_FIXTURES))
        kept, reference = (
            fleet.comparable_summary(r.summary)
            for r in (small, large)
        )
        assert kept == reference
        steps = small.summary["control_steps"]
        assert steps == 10 and set(fleet.COMPACT_DROPPED).isdisjoint(small.arrays)
        np.testing.assert_array_equal(small.arrays["states"], large.arrays["states"])
        np.testing.assert_array_equal(small.arrays["controls"], large.arrays["controls"])
        for key in fleet.COMPACT_MINIMA:
            assert small.arrays[key].shape == (steps, 1)
            np.testing.assert_array_equal(
                small.arrays[key][:, 0], np.min(large.arrays[key].reshape(steps, -1), axis=1)
            )
        changed = np.abs(large.arrays["candidate_gamma"] - large.arrays["priorities"]) > 1e-12
        np.testing.assert_array_equal(
            small.arrays["candidate_changed_weight_count"], np.sum(changed, axis=1)
        )
    bad = deepcopy(case)
    bad["scenario"]["trace"] = "tiny"
    with pytest.raises(ValueError, match="trace mode"):
        fleet.setup(trial_configuration(bad, "full", METHOD_FIXTURES))
    run_study(tmp_path / "study", protocol, workers=2, progress=None)
    report = audit_study(tmp_path / "study", replay="all", workers=2, progress=None)
    assert report["status"] == "pass" and report["replayed"] == 4


def test_plain_route_method_drops_only_the_declared_lanes():
    protocol = compact_protocol(count=4, horizon=0.1, seeds=1, lanes=LANES)
    case = shared_instances(expand_protocol(protocol))[1][2]
    bare = deepcopy(case)
    del bare["scenario"]["route_lanes"]
    plain = fleet.run_trial(trial_configuration(case, "full_plain", METHOD_FIXTURES))
    laned = fleet.run_trial(trial_configuration(case, "full", METHOD_FIXTURES))
    reference = fleet.run_trial(trial_configuration(bare, "full", METHOD_FIXTURES))
    for key in ("references", "controls", "states"):
        np.testing.assert_array_equal(plain.arrays[key], reference.arrays[key])
    assert not np.array_equal(plain.arrays["references"], laned.arrays["references"])
    assert plain.configuration["method"] != reference.configuration["method"]
