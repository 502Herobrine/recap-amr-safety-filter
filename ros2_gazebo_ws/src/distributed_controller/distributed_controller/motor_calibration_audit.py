"""Independent CAL_ONLY audit of direct1ms plugin/collector evidence.

CSV k contains pre-update state nu_k and post-IIR force z_k, acting on
[k,k+1ms]. A pulse's last force is end-1ms, paired with the state at end;
the successor brake force at end is excluded. Means and sample maxima are
reported separately. No C01 result grants MAIN, HOLD, history or finite rights.
"""

from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from python_sim.benchmarks.world import CorridorWorld, rectangle_distance
from python_sim.core.smooth_sat_cbf import Rectangle

from .physical_audit import interval_lower_bound, pose_envelope
from .world_assets import world_xml

SCOPE = "C01_cal_only_physical_audit_v3"
STEP_NS = 1_000_000
PERIOD_NS = 20_000_000
CLEARANCE_M = 0.020
REST_LIMIT = 0.001
REST_WINDOW_NS = 100_000_000
WORLD = {"x_min": -4.0, "x_max": 4.0, "width": 1.38}
SHAPE = {"half_length": 0.5, "half_width": 0.3}
AUTHORITY_FIELDS = ("independent_gain_supported", "pointwise_supported", "finite_supported")
REQUIRED_ARTIFACTS = ("manifest.json", "original_calibration_config.json", "effective_calibration_config.json",
    "generated.world", "amr_0.urdf", "amr_1.urdf", "collector_result.json", "telemetry.jsonl",
    "amr_0_physics.csv", "amr_1_physics.csv", "amr_0_execution.jsonl", "amr_1_execution.jsonl")
GROUPS = ("identity", "recording", "startup", "online_guard", "swept", "force_iir", "source_apply", "pulse_hold", "actual_braking")
TEXT_COLUMNS = frozenset(("calibration_session_id", "calibration_profile_id", "main_metadata_binding_code"))


def numeric_columns_finite(row):
    """Check measurements while retaining the recorder's named text fields."""
    return all(math.isfinite(float(value)) for key, value in row.items() if key not in TEXT_COLUMNS)


def file_record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path)}


@dataclass
class Group:
    executed: bool = False
    failures: int = 0
    examples: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def require(self, condition, code, **context):
        if not condition:
            self.failures += 1
            if len(self.examples) < 16:
                self.examples.append({"code": code, **context})
        return bool(condition)

    def document(self):
        return {"executed": self.executed, "passed": self.executed and self.failures == 0, "failure_count": self.failures,
            "examples": self.examples, **self.metrics}


def number(row, key):
    value = row[key]
    if isinstance(value, bool):
        raise ValueError(f"Boolean numeric field {key}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite field {key}")
    return value


def integer(row, key):
    value = row[key]
    if isinstance(value, bool):
        raise ValueError(f"Boolean integer field {key}")
    if isinstance(value, int):
        return value
    if not isinstance(value, str) or str(int(value)) != value:
        raise ValueError(f"Noninteger field {key}")
    return int(value)


def bit(row, key):
    value = row[key]
    if type(value) is bool:
        return value
    if value in ("0", "1"):
        return value == "1"
    raise ValueError(f"Malformed Boolean field {key}")


def close(a, b):
    # Only duplicated algebra/serialization values use this tolerance. The
    #20mm line, zero-NET diagnostic and0.001 engineering rest line remain exact.
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def array_close(first, second):
    return len(first) == len(second) and all(close(a, b) for a, b in zip(first, second))


def angle_close(first, second):
    """Apply the original scalar tolerance to the nearest angular representative."""
    first, second = float(first), float(second)
    if not math.isfinite(first) or not math.isfinite(second):
        return False
    first, second = math.remainder(first, math.tau), math.remainder(second, math.tau)
    return close(first, first + math.remainder(second - first, math.tau))


def state_close(first, second):
    return (len(first) == len(second) == 5 and
        array_close([first[i] for i in (0, 1, 3, 4)], [second[i] for i in (0, 1, 3, 4)]) and
        angle_close(first[2], second[2]))


def recorded_yaw(row):
    """Rebuild the native Ignition Quaternion::Yaw from the original CSV quaternion.

    The native sample uses Quaternion::Euler(): normalize in w,x,y,z order,
    then atan2(2*(x*y+w*z), w*w+x*x-y*y-z*z). Its pitch singularity convention
    is yaw=0; the existing independent tilt/fault checks still apply. Missing,
    zero, nonfinite or nonunit quaternions are rejected, never replaced by yaw.
    """
    x, y, z, w = [number(row, key) for key in ("qx", "qy", "qz", "qw")]
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if abs(norm - 1.0) > 1e-8:
        raise ValueError("Nonunit recorded yaw quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    sarg = -2 * (x * z - w * y)
    if abs(sarg - 1.0) < 1e-15 or abs(sarg + 1.0) < 1e-15:
        return 0.0
    return math.atan2(2 * (x * y + w * z), w * w + x * x - y * y - z * z)


def load_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def load_jsonl(path):
    rows = []
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                raise ValueError("Blank/missing JSONL record")
            rows.append(json.loads(line))
    return rows


def load_csv(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate CSV columns")
        rows = list(reader)
    if len(rows) < 2 or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError("Incomplete direct physical records")
    for row in rows:
        row["plant_model_version"] = int(row["plant_model_version"])
    return rows


def fixed_configuration(config):
    limits = config["limits"]
    model = config["physical_model"]
    return (config["scope"] == "stage3_C01_calibration_only_v1" and config["calibration_only"] is True
        and config["world"] == WORLD and config["shape"] == SHAPE and config["execution_protocol"] == "synchronous"
        and limits == {"profile_simulation_horizon_s": 5.0, "precondition_timeout_s": 3.0,
            "hold_s": 0.02, "physics_step_s": 0.001, "watchdog_s": 0.12,
            "online_deadline_s": 0.02, "physical_clearance_line_m": 0.02, "outer_wall_timeout_s": 180.0}
        and model == {"motor_time_constant_s": 0.02, "execution_delay_s": 0.0,
            "raw_v_bounds": [-1.8, 1.8], "raw_omega_bounds": [-1.3, 1.3],
            "wheel_effort_limit_nm": [20.0, 20.0], "wheel_radius_m": 0.12,
            "wheel_separation_m": 0.48, "legacy_tracking_gains": [12.0, 16.0]}
        and config["observation"] == {"position_error_m": 0.0, "yaw_error_rad": 0.0,
            "observation_delay_s": 0.0, "execution_delay_s": 0.0}
        and config["original_main_task_identity"]["max_time"] == 90.0
        and config["original_main_task_identity"]["used_by_calibration"] is False
        and all(config[name] is False for name in AUTHORITY_FIELDS))


def projection_lower(states, pads):
    vertices = []
    for x, y, yaw in states:
        c, s = math.cos(yaw), math.sin(yaw)
        vertices.append([(x + c * a - s * b, y + s * a + c * b)
            for a, b in ((-0.5, -0.3), (0.5, -0.3), (0.5, 0.3), (-0.5, 0.3))])
    walls = [min(min(x + 4, 4 - x, y + 1.38 / 2, 1.38 / 2 - y) for x, y in v) - pad
        for v, pad in zip(vertices, pads)]
    lower = -math.inf
    for _, _, yaw in states:
        for nx, ny in ((math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))):
            ranges = [(min(nx * x + ny * y for x, y in v), max(nx * x + ny * y for x, y in v)) for v in vertices]
            lower = max(lower, max(ranges[1][0] - ranges[0][1], ranges[0][0] - ranges[1][1]) / math.hypot(nx, ny))
    return walls, lower - sum(pads)


def recorded_guard_padding(row):
    """Reproduce the scalar online algebra from the original quaternion.

    The independent swept certificate continues to use pose_envelope's full
    rigid reconstruction. This avoids comparing two different normalization
    paths at the zero-tilt square-root cancellation surface.
    """
    quaternion = [number(row, key) for key in ("qx", "qy", "qz", "qw")]
    norm = math.sqrt(sum(value * value for value in quaternion))
    if abs(norm - 1.0) > 1e-8:
        raise ValueError("Nonunit recorded guard quaternion")
    yaw = recorded_yaw(row)
    dot = abs((quaternion[2] * math.sin(yaw / 2) + quaternion[3] * math.cos(yaw / 2)) / norm)
    radius = math.sqrt(0.5 * 0.5 + 0.3 * 0.3 + 0.25 * 0.25)
    return 2 * radius * math.sqrt(max(0.0, 1 - min(1.0, dot * dot)))


def trace_arrays(rows):
    names = "x y z qx qy qz qw v omega vx vy vz wx wy wz".split()
    return {name: np.asarray([number(row, name) for row in rows]) for name in names}


def hold_indices(rows, source, end):
    lookup = {integer(row, "stamp_ns"): index for index, row in enumerate(rows)}
    if source not in lookup or end not in lookup:
        raise ValueError("Missing actual hold application or endpoint state")
    first, last = lookup[source], lookup[end]
    stamps = [integer(row, "stamp_ns") for row in rows[first:last + 1]]
    if end != source + PERIOD_NS or last - first != 20 or any(b - a != STEP_NS for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Incomplete original20ms hold")
    return first, last


def reconstruct_hold(rows, source, end, requested_net):
    first, last = hold_indices(rows, source, end)
    states = [[number(row, "v"), number(row, "omega")] for row in rows[first:last + 1]]
    increments = [[(b[i] - a[i]) / 0.001 for i in range(2)] for a, b in zip(states, states[1:])]
    mean = [(states[-1][i] - states[0][i]) / 0.02 for i in range(2)]
    maximum_error = [max(abs(a[i] - requested_net[i]) for a in increments) for i in range(2)]
    return {"first_index": first, "end_index": last, "force_rows": rows[first:last],
        "end_state_row": rows[last], "increment_rows": rows[first + 1:last + 1], "increments": increments,
        "mean_net": mean, "maximum_sample_net_error": maximum_error,
        "last_force_epoch_ns": integer(rows[last - 1], "stamp_ns"), "endpoint_epoch_ns": integer(rows[last], "stamp_ns")}


def row_state(row):
    return [number(row, "x"), number(row, "y"), recorded_yaw(row), number(row, "v"), number(row, "omega")]


def recording_birth_window(rows, finish):
    """Preserve the true first pre-force/pose anchor, then all1ms to finish.

    A robot may be spawned after collector activation. Its absent pre-birth
    interval is reported separately and cannot be synthesized as physics.
    Deleting an existing prefix leaves valid IIR/pose predecessor metadata and
    fails these checks; deleting a suffix cannot cover the actual finish.
    """
    first = rows[0]; birth = integer(first, "stamp_ns")
    last = integer(rows[-1], "stamp_ns")
    memory = (integer(first, "memory_phase") == 1 and not bit(first, "memory_valid") and
        integer(first, "memory_last_force_epoch_ns") == -1 and
        integer(first, "next_force_epoch_ns") == birth and integer(first, "next_force_dt_ns") == 0 and
        [number(first, key) for key in ("motor_memory_pre_l", "motor_memory_pre_r")] == [0.0, 0.0])
    pose = (integer(first, "startup_first_physics_ns") == birth and
        integer(first, "startup_motion_schema_version") == 2 and not bit(first, "startup_motion_valid") and
        integer(first, "startup_motion_previous_stamp_ns") == -1 and integer(first, "startup_motion_dt_ns") == 0 and
        not bit(first, "startup_admitted") and integer(first, "startup_admission_ns") == -1)
    stamps = [integer(row, "stamp_ns") for row in rows]
    contiguous = birth >= 0 and birth % STEP_NS == 0 and all(b - a == STEP_NS for a, b in zip(stamps, stamps[1:]))
    covers = finish >= birth and finish % STEP_NS == 0 and last >= finish and finish in stamps
    return {"birth_epoch_ns": birth, "recorded_end_ns": last, "required_finish_ns": finish,
        "first_memory_anchor_valid": memory, "first_pose_anchor_valid": pose,
        "contiguous1ms_from_birth": contiguous, "covered_to_finish": covers,
        "passed": memory and pose and contiguous and covers}


def source_sequence_window(sources, anchor, finish, admission):
    ordered = sorted(sources)
    valid = bool(ordered) and type(admission) is int and anchor >= 0 and finish >= anchor and all(
        source >= 0 and source % PERIOD_NS == 0 for source in ordered)
    complete = bool(valid and ordered[0] == admission and anchor <= ordered[0] <= anchor + 3_000_000_000 and
        ordered[-1] == finish and all(b - a == PERIOD_NS for a, b in zip(ordered, ordered[1:])))
    return {"first_source_epoch_ns": ordered[0] if ordered else None,
        "last_source_epoch_ns": ordered[-1] if ordered else None, "source_period_ns": PERIOD_NS,
        "admission_epoch_ns": admission,
        "expected_atomic_sources": (finish - ordered[0]) // PERIOD_NS + 1 if valid and finish >= ordered[0] else None,
        "contiguous_source_cover": complete}


def orphan_motion_reports(reports_by_robot, commands):
    """No phase1/2 can exist outside the original nonbrake command chain."""
    failures = []; counts = {1: 0, 2: 0}
    for robot, reports in enumerate(reports_by_robot):
        for report in reports:
            phase = integer(report, "phase")
            if phase not in (1, 2):
                continue
            counts[phase] += 1
            source = integer(report, "source_epoch_ns")
            command = commands.get((robot, source))
            bound = (command is not None and command.get("brake") is False and
                integer(report, "robot_id") == robot and report.get("execution_scope") == 1 and
                report.get("sequence") == command.get("sequence") and report.get("apply_ns") == source and
                report.get("planned_apply_ns") == source and report.get("hold_until_ns") == source + PERIOD_NS)
            if phase == 2:
                bound = bound and report.get("hold_end_ns") == source + PERIOD_NS
            if not bound:
                failures.append({"robot_id": robot, "phase": phase, "sequence": report.get("sequence"),
                    "source_epoch_ns": source})
    return failures, counts


def c01_motion_report_coverage(reports_by_robot, commands):
    failures, counts = orphan_motion_reports(reports_by_robot, commands)
    return failures, counts, not failures and counts == {1: 1, 2: 1}


def terminal_contract_checks(report, command, first_row, end_row, config, robot, source, end):
    """Check the original phase2 identity and authority, before summarizing it."""
    pre = [number(first_row, key) for key in ("motor_memory_pre_l", "motor_memory_pre_r")]
    faults = (all(report.get(key) is False for key in ("physical_fault", "measurement_gap", "physical_contact_fault",
        "motor_fault", "tilt_fault", "watchdog", "brake")) and
        all(report.get(key) == 0 for key in ("body_contacts", "peer_contacts", "wall_contacts", "physics_fault_code")) and
        type(report.get("ground_contacts")) is int and report["ground_contacts"] >= 2 and
        isinstance(report.get("wheel_saturated"), list) and len(report["wheel_saturated"]) == 2 and
        all(value is False for value in report["wheel_saturated"]))
    authority = (report.get("original_qualified") is False and report.get("history_epoch") == -1 and
        report.get("execution_scope") == 1 and all(report.get(key) is False for key in AUTHORITY_FIELDS))
    identity = (report.get("phase") == 2 and report.get("robot_id") == robot and
        report.get("sequence") == command["sequence"] and report.get("source_epoch_ns") == source and
        report.get("stamp_ns") == end and report.get("planned_apply_ns") == report.get("apply_ns") == source and
        report.get("hold_until_ns") == report.get("hold_end_ns") == end and
        report.get("reason") == "actual_complete_hold" and
        report.get("plant_model_version") == command["plant_model_version"] == config["plant_model_version"] == first_row["plant_model_version"] and
        report.get("plant_session_generation") == command["plant_session_generation"] == integer(first_row, "plant_session_generation") and
        report.get("calibration_session_id") == command["calibration_session_id"] == config["calibration_session_id"] == first_row["calibration_session_id"] and
        report.get("calibration_profile_id") == command["calibration_profile_id"] == config["profile"]["id"] == first_row["calibration_profile_id"] and
        array_close(report["raw_control"], command["raw_control"]) and array_close(report["requested_net"], command["net"]))
    memory = (report.get("source_apply_memory_bound") is True and report.get("apply_memory_phase") == 1 and
        command["source_memory_phase"] == 1 and command["source_memory_last_force_epoch_ns"] == source - STEP_NS and
        report.get("source_memory_last_force_epoch_ns") == report.get("apply_memory_last_force_epoch_ns") == source - STEP_NS and
        array_close(report["source_motor_memory_pre_nm"], pre) and array_close(report["apply_motor_memory_pre_nm"], pre) and
        array_close(command["source_motor_memory_pre_nm"], pre))
    states = state_close(report["apply_state"], row_state(first_row)) and state_close(report["end_state"], row_state(end_row))
    source_wall = integer(first_row, "source_steady_ns")
    timing = (report.get("source_steady_ns") == source_wall and report.get("publish_steady_ns") == command["publish_steady_ns"] and
        source_wall >= 0 and source_wall <= command["publish_steady_ns"] <= report["command_receipt_steady_ns"] <=
        report["apply_steady_ns"] <= report["hold_end_steady_ns"] and report["apply_steady_ns"] - source_wall <= PERIOD_NS)
    guard = (report.get("c01_guard_observed") is True and report.get("c01_guard_valid") is True and
        report.get("c01_guard_epoch_ns") == end and report.get("c01_abort") is False and
        report.get("c01_abort_code") == 0 and report.get("c01_abort_epoch_ns") == -1 and
        number(report, "c01_guard_pair_projection_lower_m") >= CLEARANCE_M and
        len(report["c01_guard_wall_lower_m"]) == 2 and all(float(value) >= CLEARANCE_M for value in report["c01_guard_wall_lower_m"]) and
        close(report["c01_guard_pair_projection_lower_m"], number(end_row, "c01_guard_pair_projection_lower_m")) and
        array_close(report["c01_guard_wall_lower_m"], [number(end_row, key) for key in ("c01_guard_wall0_lower_m", "c01_guard_wall1_lower_m")]) and
        array_close(report["c01_guard_tilt_padding_m"], [number(end_row, key) for key in ("c01_guard_tilt0_padding_m", "c01_guard_tilt1_padding_m")]))
    return {"terminal_identity_bound": identity, "terminal_memory_bound": memory,
        "terminal_states_bound": states, "terminal_faults_clear": faults,
        "terminal_authority_clear": authority, "terminal_timing_bound": timing, "terminal_guard_valid": guard}


def _identity(directory, manifest, config, collector, groups, configuration_check=fixed_configuration):
    group = groups["identity"]
    group.require(configuration_check(config), "configuration_not_fixed_calibration_profile")
    original = load_json(directory / "original_calibration_config.json")
    group.require(config == original, "effective_config_changed_other_fields")
    group.require(manifest["config"] == config, "manifest_config_mismatch")
    declaration = manifest["physical_declaration"]
    version = config["plant_model_version"]
    group.require(type(version) is int and 0 < version < 2**64 and
        version == declaration["plant_model_version"] == manifest["plant_model_version"], "physical_model_version_mismatch")
    group.require(manifest["calibration_only"] is True and manifest["main_controller_started"] is False,
        "unexpected_MAIN_controller")
    group.require(manifest["gazebo_seed"] == config["seed"] == config["gazebo_seed"] == config["profile"]["seed"], "seed_mismatch")
    group.require(manifest["gazebo_seed_transport"] == "gazebo_ros.gzserver.launch.py --seed", "seed_not_declared_direct_gzserver")
    group.require(manifest["c01_geometry_guard"]["schema_version"] == 1 and
        manifest["c01_geometry_guard"]["required_clearance_m"] == 0.020 and
        manifest["c01_geometry_guard"]["scope"] == "CAL_ONLY_every1ms_conservative_projection_abort", "guard_declaration_missing")
    group.require((directory / "generated.world").read_text() == world_xml(WORLD, "exp1"), "world_bytes_or_geometry_mismatch")
    for robot in range(2):
        path = directory / f"amr_{robot}.urdf"
        urdf = ET.fromstring(path.read_bytes())
        group.require([float(j.find("limit").attrib["effort"]) for j in urdf.findall("joint") if j.find("limit") is not None] == [20.0, 20.0],
            "URDF_effort_not20Nm", robot=robot)
        group.require([float(x) for x in urdf.find("link[@name='base_link']/collision/geometry/box").attrib["size"].split()] == [1.0, 0.6, 0.3],
            "URDF_rectangle_changed", robot=robot)
        plugin = urdf.find("gazebo/plugin")
        expected = {"calibration_only": "true", "robot_id": str(robot), "fleet_count": "2", "synchronous_control": "true",
            "motor_time_constant": "0.02", "execution_delay": "0.0", "wheel_radius": "0.12", "wheel_separation": "0.48",
            "command_timeout": "0.12", "plant_model_version": str(version), "calibration_session_id": config["calibration_session_id"],
            "calibration_profile_id": config["profile"]["id"]}
        if config.get("calibration_kind") == 2:
            expected.update(calibration_kind="2", calibration_transition=str(config["profile"]["transition_code"]))
        group.require(all(plugin.findtext(key) == value for key, value in expected.items()), "URDF_plugin_binding_mismatch", robot=robot)
    group.require(all(collector[key] is False for key in AUTHORITY_FIELDS) and collector["candidate"] is None and
        collector["original_control_contract_status"] == "not_granted_cal_only" and collector["original_history_committed"] is False,
        "collector_forged_control_authority")
    from .motor_calibration_physical_identity import validate_physical_identity
    physical = validate_physical_identity(directory, manifest, config)
    group.metrics["physical_identity"] = physical
    group.require(physical.get("passed") is True and physical.get("authority_granted") is False,
        "configured_physical_identity_failed", failures=physical.get("failures"))
    group.executed = True


def pose_increment(previous, current):
    def quaternion(row):
        values = [number(row, key) for key in ("qx", "qy", "qz", "qw")]
        norm = math.sqrt(sum(value * value for value in values))
        if abs(norm - 1.0) > 1e-8:
            raise ValueError("Nonunit startup pose quaternion")
        return [value / norm for value in values]
    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    q0, q1 = quaternion(previous), quaternion(current)
    delta = [number(current, key) - number(previous, key) for key in ("x", "y", "z")]
    first = cross(q0, delta); second = cross(q0, first)
    linear = [(delta[i] - 2 * q0[3] * first[i] + 2 * second[i]) / 0.001 for i in range(3)]
    product = cross(q0, q1)
    relative = [q0[3] * q1[i] - q1[3] * q0[i] - product[i] for i in range(3)]
    scalar = q0[3] * q1[3] + sum(q0[i] * q1[i] for i in range(3))
    if scalar < 0:
        scalar = -scalar; relative = [-value for value in relative]
    norm = math.hypot(*relative)
    factor = 2 * math.atan2(norm, scalar) / norm if norm else 0.0
    return linear + [factor * value / 0.001 for value in relative]


def _physics(rows_by_robot, config, groups, collector):
    recording, force = groups["recording"], groups["force_iir"]
    statistics = {"max_abs_slip_m_s": [0.0, 0.0], "max_abs_roll_pitch_rad": [0.0, 0.0],
        "actual_raw_saturation_samples": 0, "actual_wheel_saturation_samples": 0, "contacts": 0,
        "original_tilt_fault_samples": 0, "c01_abort_samples": 0}
    birth_windows = {}
    finish = integer(collector, "finished_sim_epoch_ns")
    activation = integer(collector, "activation_clock_epoch_ns")
    for robot, rows in enumerate(rows_by_robot):
        birth = recording_birth_window(rows, finish)
        birth["collector_activation_epoch_ns"] = activation
        birth["pre_birth_after_activation_ns"] = max(0, birth["birth_epoch_ns"] - activation)
        birth_windows[str(robot)] = birth
        recording.require(birth["passed"], "missing_original_birth_anchor_or_finished1ms_suffix", robot=robot, window=birth)
        stamps = [integer(row, "stamp_ns") for row in rows]
        recording.require(all(b - a == STEP_NS for a, b in zip(stamps, stamps[1:])), "noncontiguous1ms", robot=robot)
        recording.require(stamps[0] >= 0 and all(s % STEP_NS == 0 for s in stamps), "invalid_physics_epoch", robot=robot)
        recording.metrics[f"robot{robot}_samples"] = len(rows)
        recording.metrics[f"robot{robot}_start_ns"] = stamps[0]; recording.metrics[f"robot{robot}_end_ns"] = stamps[-1]
        mass = number(rows[0], "assembled_mass"); inertia = number(rows[0], "assembled_yaw_inertia")
        force.require(mass > 0 and inertia > 0, "nonpositive_assembled_parameters", robot=robot)
        for index, row in enumerate(rows):
            epoch = stamps[index]
            # Read every numeric column, while preserving literal identity strings.
            recording.require(numeric_columns_finite(row), "nonfinite_raw_row", robot=robot, epoch_ns=epoch)
            force.require(number(row, "assembled_mass") == mass and number(row, "assembled_yaw_inertia") == inertia,
                "assembled_parameters_changed", robot=robot, epoch_ns=epoch)
            force.require(number(row, "effort_limit_l") == number(row, "effort_limit_r") == 20.0,
                "effort_not20Nm", robot=robot, epoch_ns=epoch)
            force.require(-1.8 <= number(row, "raw_v") <= 1.8 and -1.3 <= number(row, "raw_w") <= 1.3 and
                all(abs(number(row, f"joint_torque_{side}")) <= 20.0 for side in ("l", "r")), "actual_input_domain_exceeded", robot=robot, epoch_ns=epoch)
            force.require(all(not bit(row, name) for name in AUTHORITY_FIELDS) and not bit(row, "original_qualified"),
                "raw_row_forged_original_authority", robot=robot, epoch_ns=epoch)
            v, w = number(row, "v"), number(row, "omega")
            fv, fw = -0.3 * math.tanh(0.25 * v / 0.3), -0.3 * math.tanh(0.2 * w / 0.3)
            raw_unclipped = [number(row, "a") + 12 * (number(row, "ref_v") - v) - fv,
                number(row, "alpha") + 16 * (number(row, "ref_w") - w) - fw]
            raw = [min(1.8, max(-1.8, raw_unclipped[0])), min(1.3, max(-1.3, raw_unclipped[1]))]
            desired = [0.12 * (mass * raw[0] / 2 - inertia * raw[1] / 0.48),
                0.12 * (mass * raw[0] / 2 + inertia * raw[1] / 0.48)]
            force.require(array_close(raw, [number(row, "raw_v"), number(row, "raw_w")]) and
                array_close(desired, [number(row, "requested_torque_l"), number(row, "requested_torque_r")]),
                "legacy_raw_or_torque_map_mismatch", robot=robot, epoch_ns=epoch)
            for axis, name in enumerate(("v", "w")):
                force.require(bit(row, f"raw_saturated_{name}") == (raw_unclipped[axis] != raw[axis]), "raw_saturation_flag_mismatch", robot=robot, epoch_ns=epoch)
            if index == 0:
                beta = -math.expm1(-0.001 / 0.02)
                for axis, side in enumerate(("l", "r")):
                    force.require(close(number(row, f"motor_torque_{side}"), beta * desired[axis]),
                        "first_post_IIR_force_not_from_original_zero_memory", robot=robot, epoch_ns=epoch)
            if index:
                previous = rows[index - 1]
                recording.require(integer(row, "startup_first_physics_ns") == stamps[0] and
                    integer(row, "startup_motion_previous_stamp_ns") == stamps[index - 1] and
                    integer(row, "startup_motion_dt_ns") == STEP_NS and bit(row, "startup_motion_valid") and
                    bit(row, "startup_quaternion_unit") and bit(row, "startup_raw_velocity_finite") and
                    array_close([number(row, "startup_motion_" + key) for key in ("vx", "vy", "vz", "wx", "wy", "wz")],
                        pose_increment(previous, row)), "startup_pose_predecessor_or_velocity_mismatch", robot=robot, epoch_ns=epoch)
                force.require(integer(row, "memory_phase") == 1 and bit(row, "memory_valid") and
                    integer(row, "memory_last_force_epoch_ns") == epoch - STEP_NS and
                    integer(row, "next_force_epoch_ns") == epoch and integer(row, "next_force_dt_ns") == STEP_NS,
                    "PRE_NEXT_IIR_phase_mismatch", robot=robot, epoch_ns=epoch)
                beta = -math.expm1(-0.001 / 0.02)
                for axis, side in enumerate(("l", "r")):
                    z_previous = number(previous, f"motor_torque_{side}")
                    z = z_previous + beta * (desired[axis] - z_previous)
                    force.require(close(number(row, f"motor_memory_pre_{side}"), z_previous) and
                        close(number(row, f"motor_torque_{side}"), z) and
                        close(number(row, f"last_desired_torque_{side}"), number(previous, f"requested_torque_{side}")) and
                        close(number(row, f"last_joint_torque_{side}"), number(previous, f"joint_torque_{side}")),
                        "memory_or_IIR_previous_force_mismatch", robot=robot, epoch_ns=epoch)
                    force.require(bit(row, f"wheel_saturated_{side}") ==
                        (abs(number(row, f"joint_torque_{side}") - number(row, f"motor_torque_{side}")) > 1e-12),
                        "wheel_saturation_flag_mismatch", robot=robot, epoch_ns=epoch)
                    # An unsaturated actual output must equal the internal memory.
                    force.require(bit(row, f"wheel_saturated_{side}") or
                        close(number(row, f"joint_torque_{side}"), number(row, f"motor_torque_{side}")),
                        "unexplained_joint_torque_output", robot=robot, epoch_ns=epoch)
            statistics["actual_raw_saturation_samples"] += any(bit(row, f"raw_saturated_{n}") for n in ("v", "w"))
            statistics["actual_wheel_saturation_samples"] += any(bit(row, f"wheel_saturated_{s}") for s in ("l", "r"))
            statistics["contacts"] += sum(integer(row, name) for name in ("body_contacts", "peer_contacts", "wall_contacts"))
            statistics["original_tilt_fault_samples"] += abs(number(row, "roll")) >= math.pi / 2 or abs(number(row, "pitch")) >= math.pi / 2
            statistics["c01_abort_samples"] += bit(row, "c01_abort")
            for i, side in enumerate(("l", "r")):
                slip = 0.12 * number(row, f"wheel_velocity_{side}") - (v + (-1 if side == "l" else 1) * w * 0.48 / 2)
                force.require(close(number(row, f"slip_{side}"), slip), "slip_field_mismatch", robot=robot, epoch_ns=epoch)
                statistics["max_abs_slip_m_s"][i] = max(statistics["max_abs_slip_m_s"][i], abs(slip))
                statistics["max_abs_roll_pitch_rad"][i] = max(statistics["max_abs_roll_pitch_rad"][i], abs(number(row, "roll" if i == 0 else "pitch")))
    recording.metrics.update(raw_statistics=statistics, birth_windows=birth_windows,
        required_finish_ns=finish, collector_activation_epoch_ns=activation,
        coverage_scope="each real original pre-force/pose birth anchor through collector finish; pre-spawn absence declared")
    recording.executed = force.executed = True
    return statistics


def _geometry(rows_by_robot, groups):
    shape, world = Rectangle(**SHAPE), CorridorWorld(**WORLD)
    poses, pads, travels = [], [], []
    for rows in rows_by_robot:
        pose, pad, travel = pose_envelope(trace_arrays(rows), shape)
        poses.append(pose); pads.append(pad); travels.append(travel)
    stamps = [[integer(row, "stamp_ns") for row in rows] for rows in rows_by_robot]
    maps = [{stamp: index for index, stamp in enumerate(s)} for s in stamps]
    common = sorted(set(maps[0]) & set(maps[1]))
    groups["recording"].require(len(common) >= 2 and all(b - a == STEP_NS for a, b in zip(common, common[1:])), "missing_common_fleet1ms")
    indices = [[maps[robot][s] for s in common] for robot in range(2)]
    groups["recording"].metrics.update(common_samples=len(common), common_start_ns=common[0], common_end_ns=common[-1], missing_common_epochs=0 if all(b - a == STEP_NS for a, b in zip(common, common[1:])) else 1)
    swept = groups["swept"]
    walls = {}
    for robot in range(2):
        endpoint = world.wall_clearances(poses[robot], shape) - pads[robot]
        lower = interval_lower_bound(endpoint, travels[robot])
        at = int(np.argmin(lower)); value = float(lower[at])
        walls[str(robot)] = {"lower_bound_m": value, "stamp_ns": stamps[robot][at], "intervals": len(lower), "required_clearance_m": 0.020}
        swept.require(value >= CLEARANCE_M, "continuous_wall_clearance_below20mm", robot=robot, lower_bound_m=value)
    selected = [poses[i][indices[i]] for i in range(2)]
    endpoint_pair = rectangle_distance(selected[0], selected[1], shape, shape) - pads[0][indices[0]] - pads[1][indices[1]]
    pair_travel = travels[0][np.asarray(indices[0][:-1])] + travels[1][np.asarray(indices[1][:-1])]
    lower_pair = interval_lower_bound(endpoint_pair, pair_travel)
    at = int(np.argmin(lower_pair)); value = float(lower_pair[at])
    swept.require(value >= CLEARANCE_M, "continuous_pair_clearance_below20mm", lower_bound_m=value)
    swept.metrics.update(walls=walls, pairs={"0,1": {"lower_bound_m": value, "stamp_ns": common[at], "intervals": len(lower_pair), "required_clearance_m": 0.020}},
        required_clearance_m=0.020, minimum_swept_clearance_lower_bound_m=min(value, *(w["lower_bound_m"] for w in walls.values())),
        method="true rectangle Euclidean endpoints minus full-link tilt padding and nearest-endpoint linear/SO3 motion remainder",
        continuous_scope="continuous rigid reconstruction of discrete1ms simulator poses; no acceleration pointwise model")
    online = groups["online_guard"]
    qualified_rows = 0; abort_rows = 0
    for at, epoch in enumerate(common):
        pair_rows = [rows_by_robot[i][indices[i][at]] for i in range(2)]
        states = [[number(row, "x"), number(row, "y"), recorded_yaw(row)] for row in pair_rows]
        padding = [recorded_guard_padding(row) for row in pair_rows]
        wall, pair = projection_lower(states, padding)
        for robot, row in enumerate(pair_rows):
            observed = bit(row, "c01_guard_common_sample"); valid = bit(row, "c01_guard_valid")
            abort_rows += bit(row, "c01_abort")
            online.require(integer(row, "c01_guard_schema_version") == 1, "cal_guard_schema_missing", epoch_ns=epoch)
            if observed and not bit(row, "c01_abort"):
                online.require(integer(row, "c01_guard_epoch_ns") == epoch and
                    close(number(row, "c01_guard_pair_projection_lower_m"), pair) and
                    array_close(wall, [number(row, "c01_guard_wall0_lower_m"), number(row, "c01_guard_wall1_lower_m")]) and
                    array_close(padding, [number(row, "c01_guard_tilt0_padding_m"), number(row, "c01_guard_tilt1_padding_m")]),
                    "online_projection_or_common_epoch_mismatch", robot=robot, epoch_ns=epoch)
            if integer(row, "execution_scope") == 1:
                qualified_rows += 1
                online.require(valid and observed and not bit(row, "c01_abort") and pair >= 0.020 and min(wall) >= 0.020,
                    "cal_execution_without_valid_guard", robot=robot, epoch_ns=epoch)
            if bit(row, "c01_abort"):
                online.require(bit(row, "brake") and not bit(row, "integrating"), "abort_did_not_hold_brake", robot=robot, epoch_ns=epoch)
    online.require(abort_rows == 0, "C01_abort_recorded", samples=abort_rows)
    online.metrics.update(cal_execution_rows=qualified_rows, abort_samples=abort_rows,
        method="full4axis SAT projection lower minus full-link SO3 tilt padding; conservative online rejection")
    swept.executed = online.executed = True


def timed_apply_candidates(reports, command, source):
    """Count the real timed CAL_ONLY apply, excluding later shutdown brakes."""
    phase = 4 if command["brake"] else 1
    reason = "explicit_emergency_brake" if command["brake"] else "actual_apply"
    return [r for r in reports if r.get("phase") == phase and r.get("reason") == reason and
        r.get("valid") is True and r.get("execution_scope") == 1 and
        r.get("source_epoch_ns") == r.get("apply_ns") == source]


def post_shutdown_context(rows, telemetry, reports, config, collector, robot):
    """Bind one explicit MAIN safety stop; a finish timestamp alone grants nothing.

    CAL applies, rejections and watchdogs retain their original audit rules.
    This context only describes unqualified sequence0 brakes after shutdown.
    It does not grant MAIN, exact HOLD, finite or asynchronous fault authority.
    """
    result = {"scope": "C01_post_shutdown_MAIN_safety_stop_v1", "passed": False, "checks": {}}
    checks = result["checks"]
    try:
        finish, shutdown = integer(collector, "finished_sim_epoch_ns"), integer(collector, "shutdown_sim_epoch_ns")
        finished_wall, shutdown_wall = integer(collector, "finished_steady_ns"), integer(collector, "shutdown_steady_ns")
        markers = [record for record in telemetry if record.get("kind") == "collector_lifecycle" and record.get("action") == "shutdown_safely"]
        checks["fixed_original_timing"] = (config["calibration_only"] is True and
            config["limits"]["online_deadline_s"] == .02 and config["limits"]["watchdog_s"] == .12 and
            config["limits"]["hold_s"] == .02 and config["limits"]["physical_clearance_line_m"] == .02 and
            config["limits"]["physics_step_s"] == .001 and config["limits"]["precondition_timeout_s"] == 3.0 and
            config["limits"]["profile_simulation_horizon_s"] == 5.0 and config["limits"]["outer_wall_timeout_s"] == 180.0)
        checks["finished_and_shutdown_lifecycle_bound"] = (len(markers) == 1 and
            markers[0]["stamp_ns"] == shutdown and markers[0]["receipt_steady_ns"] == shutdown_wall and
            0 <= finish <= shutdown and 0 <= finished_wall <= shutdown_wall and
            integer(collector, "activation_clock_epoch_ns") <= finish <= integer(collector, "activation_clock_epoch_ns") + 5_000_000_000 and
            integer(collector, "activation_steady_ns") <= finished_wall <= integer(collector, "activation_steady_ns") + 180_000_000_000 and
            collector["collector_complete"] is True and collector["reported_timed_hold_received"] is True and
            collector["fault_reason"] == "" and collector["writer_failed"] is False)

        def zero_pair(value):
            return (isinstance(value, (list, tuple)) and len(value) == 2 and
                all(type(entry) in (int, float) and entry == 0.0 for entry in value))

        def main_brake_identity(report):
            return (report["robot_id"] == robot and integer(report, "execution_scope") == 0 and
                integer(report, "sequence") == 0 and report["original_qualified"] is False and
                integer(report, "history_epoch") == -1 and report["brake"] is True and
                report["calibration_session_id"] == report["calibration_profile_id"] == "" and report["plant_model_version"] == 0 and
                report["source_apply_memory_bound"] is False and all(report[key] is False for key in AUTHORITY_FIELDS) and
                zero_pair(report["raw_control"]) and zero_pair(report["requested_net"]))

        applies = [(index, report) for index, report in enumerate(reports) if report.get("phase") == 4 and
            report.get("reason") == "explicit_emergency_brake" and report.get("valid") is True and main_brake_identity(report)]
        checks["one_MAIN_emergency_apply"] = len(applies) == 1
        if not checks["one_MAIN_emergency_apply"]:
            return result
        apply_index, main = applies[0]
        applied = integer(main, "apply_ns")
        checks["MAIN_apply_after_explicit_shutdown"] = (main["stamp_ns"] == applied >= shutdown and
            integer(main, "source_epoch_ns") >= shutdown and
            main["publish_steady_ns"] >= shutdown_wall and
            main["publish_steady_ns"] <= main["command_receipt_steady_ns"] <= main["apply_steady_ns"] and
            main["apply_steady_ns"] >= shutdown_wall and main["hold_until_ns"] == applied + PERIOD_NS and
            main["complete"] is False and main["measurement_available"] is False and main["watchdog"] is False)
        selected = [row for row in rows if integer(row, "stamp_ns") >= applied]
        by_epoch = {integer(row, "stamp_ns"): row for row in selected}
        checks["original_contiguous1ms_post_apply_records"] = (bool(selected) and
            integer(selected[0], "stamp_ns") == applied and len(by_epoch) == len(selected) and
            all(integer(second, "stamp_ns") - integer(first, "stamp_ns") == STEP_NS for first, second in zip(selected, selected[1:])))
        checks["post_apply_MAIN_identity_and_zero_command"] = bool(selected) and all(
            integer(row, "execution_scope") == 0 and integer(row, "sequence") == 0 and
            integer(row, "source_epoch_ns") == main["source_epoch_ns"] and integer(row, "applied_ns") == applied and
            not bit(row, "original_qualified") and not bit(row, "source_apply_memory_bound") and
            row["calibration_session_id"] == row["calibration_profile_id"] == "" and
            integer(row, "command_publish_steady_ns") == main["publish_steady_ns"] and
            integer(row, "command_receipt_steady_ns") == main["command_receipt_steady_ns"] and
            integer(row, "apply_steady_ns") == main["apply_steady_ns"] and
            all(number(row, key) == 0.0 for key in ("controller_raw_v", "controller_raw_w", "requested_net_a", "requested_net_alpha", "ref_v", "ref_w"))
            for row in selected)
        checks["physical_brake_and_original_engineering_rest"] = bool(selected) and all(
            bit(row, "brake") and not bit(row, "integrating") and bit(row, "startup_motion_valid") and
            bit(row, "left_ground_support") and bit(row, "right_ground_support") and
            all(abs(number(row, key)) <= REST_LIMIT for key in ("v", "omega", "rim_velocity_l", "rim_velocity_r",
                "startup_motion_vx", "startup_motion_vy", "startup_motion_vz", "startup_motion_wx", "startup_motion_wy", "startup_motion_wz"))
            for row in selected)
        checks["post_apply_physical_faults_and_guard_clear"] = bool(selected) and all(
            all(not bit(row, key) for key in ("raw_saturated_v", "raw_saturated_w", "wheel_saturated_l", "wheel_saturated_r", "c01_abort")) and
            all(integer(row, key) == 0 for key in ("body_contacts", "peer_contacts", "wall_contacts")) and
            integer(row, "ground_contacts") >= 2 and integer(row, "fault_code") in (0, 2, 3, 4) and
            bit(row, "c01_guard_common_sample") and bit(row, "c01_guard_valid") and
            integer(row, "c01_guard_epoch_ns") == integer(row, "stamp_ns") and
            min(number(row, key) for key in ("c01_guard_pair_projection_lower_m", "c01_guard_wall0_lower_m", "c01_guard_wall1_lower_m")) >= CLEARANCE_M and
            all(math.isfinite(number(row, key)) for key in ("requested_torque_l", "requested_torque_r", "motor_torque_l", "motor_torque_r", "joint_torque_l", "joint_torque_r"))
            for row in selected)
        checks["MAIN_apply_state_bound_to_direct_records"] = (applied in by_epoch and
            state_close(main["apply_state"], row_state(by_epoch[applied])) and state_close(main["end_state"], row_state(by_epoch[applied])))
        checks["MAIN_apply_physical_status_clear"] = (all(main[key] is False for key in
            ("physical_fault", "physical_contact_fault", "motor_fault", "tilt_fault", "measurement_gap", "c01_abort", "nonfinite_command")) and
            main["wheel_saturated"] == [False, False] and
            all(integer(main, key) == 0 for key in ("body_contacts", "peer_contacts", "wall_contacts", "c01_abort_code")) and
            integer(main, "ground_contacts") >= 2 and integer(main, "c01_abort_epoch_ns") == -1)
        watchdog_epochs = [integer(row, "stamp_ns") for row in selected if bit(row, "watchdog")]
        watchdog_reports = [(index + 1, report) for index, report in enumerate(reports) if
            report.get("phase") == 5 and main_brake_identity(report)]
        checks["unique_recorded_MAIN_watchdog"] = len(watchdog_reports) == (1 if watchdog_epochs else 0)
        result.update(finish_epoch_ns=finish, shutdown_epoch_ns=shutdown, shutdown_steady_ns=shutdown_wall,
            emergency_apply_record_number=apply_index + 1, emergency_apply=main, post_apply_rows=len(selected),
            recorded_end_ns=integer(selected[-1], "stamp_ns") if selected else None,
            first_watchdog_epoch_ns=watchdog_epochs[0] if watchdog_epochs else None,
            watchdog_record_number=watchdog_reports[0][0] if len(watchdog_reports) == 1 else None, _raw_by_epoch=by_epoch)
        result["passed"] = all(checks.values())
        return result
    except (KeyError, ValueError, TypeError, IndexError) as error:
        checks["input_schema_valid"] = False
        result["schema_failure"] = {"type": type(error).__name__, "detail": str(error)}
        return result


def classify_post_shutdown_report(report, context, record_number):
    """Return a bound MAIN stop category or None; CAL/late CAL never qualify."""
    if context.get("passed") is not True:
        return None
    try:
        main = context["emergency_apply"]
        identity = ("robot_id", "sequence", "execution_scope", "original_qualified", "history_epoch", "calibration_session_id",
            "calibration_profile_id", "plant_model_version", "source_epoch_ns", "source_steady_ns", "publish_steady_ns",
            "command_receipt_steady_ns", "apply_steady_ns", "apply_ns", "hold_until_ns", "source_apply_memory_bound", "raw_control", "requested_net")
        if any(report[key] != main[key] for key in identity) or report["brake"] is not True or any(report[key] is not False for key in AUTHORITY_FIELDS):
            return None
        if any(report[key] is not False for key in ("physical_fault", "physical_contact_fault", "motor_fault", "tilt_fault", "measurement_gap", "c01_abort", "nonfinite_command")):
            return None
        if (integer(report, "execution_scope") != 0 or integer(report, "sequence") != 0 or
                report["original_qualified"] is not False or report["source_apply_memory_bound"] is not False or
                report["wheel_saturated"] != [False, False] or integer(report, "ground_contacts") < 2 or
                any(integer(report, key) != 0 for key in ("body_contacts", "peer_contacts", "wall_contacts", "c01_abort_code")) or
                integer(report, "c01_abort_epoch_ns") != -1):
            return None
        epoch = integer(report, "stamp_ns")
        row = context["_raw_by_epoch"].get(epoch)
        if row is None or epoch < context["shutdown_epoch_ns"] or report["complete"] is not False or report["measurement_available"] is not False:
            return None
        if not state_close(report["end_state"], row_state(row)) or not state_close(report["apply_state"], main["apply_state"]):
            return None
        if report["c01_guard_observed"] is not True or report["c01_guard_valid"] is not True or report["c01_guard_epoch_ns"] != epoch:
            return None
        if (not close(report["c01_guard_pair_projection_lower_m"], number(row, "c01_guard_pair_projection_lower_m")) or
                not array_close(report["c01_guard_wall_lower_m"], [number(row, "c01_guard_wall0_lower_m"), number(row, "c01_guard_wall1_lower_m")])):
            return None
        if report["watchdog"] != bit(row, "watchdog"):
            return None
        if report["phase"] == 4 and report["reason"] == "explicit_emergency_brake":
            return "post_shutdown_MAIN_emergency_apply" if record_number == context["emergency_apply_record_number"] and report["valid"] is True else None
        if report["phase"] == 4 and report["reason"] == "fleet_deactivated" and report["valid"] is False and report["physics_fault_code"] == 3:
            return "post_shutdown_MAIN_deactivation_brake"
        if report["phase"] == 5 and report["reason"] == "physical_command_watchdog" and report["valid"] is False and report["watchdog"] is True and report["physics_fault_code"] == 4:
            previous = context["_raw_by_epoch"].get(epoch - STEP_NS)
            age = epoch - integer(report, "source_epoch_ns")
            wall_age = integer(row, "physics_steady_ns") - integer(report, "command_receipt_steady_ns")
            if (record_number == context["watchdog_record_number"] and epoch == context["first_watchdog_epoch_ns"] and previous is not None and not bit(previous, "watchdog") and
                    age == 120_000_000 + STEP_NS and 0 <= wall_age < 500_000_000):
                return "post_shutdown_MAIN_watchdog_120ms"
        return None
    except (KeyError, ValueError, TypeError, IndexError):
        return None


def _source_apply(rows_by_robot, telemetry, plugin_reports, config, collector, groups, expected_motion_count=1):
    group = groups["source_apply"]
    fleet = {}; received = {}; commands = {}
    for row in telemetry:
        kind = row.get("kind")
        if kind == "calibration_observation":
            epoch = integer(row, "stamp_ns")
            group.require(epoch not in fleet, "duplicate_atomic_observation", source_ns=epoch)
            fleet[epoch] = row
        elif kind == "plant_sample_received":
            sample = row["sample"]; key = (sample["robot_id"], sample["stamp_ns"])
            group.require(key not in received, "duplicate_received_source", key=list(key)); received[key] = row
        elif kind == "calibration_command":
            key = (row["robot_id"], row["source_epoch_ns"])
            group.require(key not in commands, "duplicate_cal_command", key=list(key)); commands[key] = row
    report_index = {}
    for robot, reports in enumerate(plugin_reports):
        for report in reports:
            key = (robot, report["sequence"], report["phase"])
            report_index.setdefault(key, []).append(report)
    group.require(len(commands) > 0 and len(commands) == 2 * len(fleet), "incomplete_fleet_commands")
    apply_count = 0; pulse_commands = []
    finish = integer(collector, "finished_sim_epoch_ns")
    admissions = []
    for rows in rows_by_robot:
        admitted = [row for row in rows if bit(row, "startup_admitted")]
        admissions.append(integer(admitted[0], "startup_admission_ns") if admitted else None)
    admission = admissions[0] if admissions[0] == admissions[1] else None
    sequence_window = source_sequence_window(fleet, integer(collector, "activation_clock_epoch_ns"), finish, admission)
    group.require(sequence_window["contiguous_source_cover"], "missing20ms_source_prefix_gap_or_finished_suffix", window=sequence_window)
    orphaned, motion_counts, motion_complete = c01_motion_report_coverage(plugin_reports, commands)
    group.require(not orphaned, "orphan_phase1_or_phase2_execution", reports=orphaned[:16], count=len(orphaned))
    if expected_motion_count != 1:
        motion_complete = not orphaned and motion_counts == {1: expected_motion_count, 2: expected_motion_count}
    group.require(motion_complete, "declared_phase1_and_phase2_coverage", phase1=motion_counts[1], phase2=motion_counts[2])
    for (robot, source), command in sorted(commands.items()):
        observation = fleet.get(source)
        if not group.require(observation is not None and (robot, source) in received, "missing_source_or_receipt", robot=robot, source_ns=source):
            continue
        plants = observation["plants"]
        group.require(len(plants) == 2 and [p["robot_id"] for p in plants] == [0, 1] and all(p["stamp_ns"] == source for p in plants), "nonatomic_source_identity", source_ns=source)
        sample = plants[robot]
        group.require(received[(robot, source)]["sample"] == sample, "received_atomic_sample_changed", robot=robot, source_ns=source)
        for key in ("session_generation", "session_barrier_steady_ns", "source_steady_ns", "plant_model_version"):
            group.require(plants[0][key] == plants[1][key], "nonatomic_source_binding", key=key, source_ns=source)
        group.require(sample["plant_model_version"] == config["plant_model_version"] and sample["calibration_session_id"] == config["calibration_session_id"] and
            sample["calibration_profile_id"] == config["profile"]["id"] and sample["execution_scope"] == 1 and
            sample["session_generation"] > 0 and 0 <= sample["sample_steady_ns"] <= sample["source_steady_ns"] and
            0 <= sample["session_barrier_steady_ns"] <= sample["source_steady_ns"] and
            sample["memory_phase"] == 1 and sample["memory_valid"] is True and sample["memory_last_force_epoch_ns"] == source - STEP_NS and
            sample["next_force_epoch_ns"] == source and sample["next_force_dt_ns"] == STEP_NS and all(sample[k] is False for k in AUTHORITY_FIELDS),
            "source_phase_model_scope_mismatch", robot=robot, source_ns=source)
        group.require(sample["c01_guard_observed"] is True and sample["c01_guard_valid"] is True and
            sample["c01_guard_epoch_ns"] == source and sample["c01_abort"] is False and
            sample["c01_abort_code"] == 0 and sample["c01_abort_epoch_ns"] == -1 and
            sample["c01_guard_pair_projection_lower_m"] >= 0.020 and min(sample["c01_guard_wall_lower_m"]) >= 0.020,
            "typed_source_guard_not_valid", robot=robot, source_ns=source)
        group.require(command["qualified"] is False and command["history_epoch"] == -1 and command["execution_scope"] == 1 and
            command["sequence"] == source // PERIOD_NS + 1 and command["not_before_ns"] == command["not_after_ns"] == source and
            command["hold_until_ns"] == source + PERIOD_NS and command["stamp_ns"] == source,
            "cal_command_forged_or_shifted_contract", robot=robot, source_ns=source)
        group.require(command["plant_model_version"] == sample["plant_model_version"] and
            command["plant_session_generation"] == sample["session_generation"] and
            command["source_plant_epoch_ns"] == source and command["source_memory_phase"] == 1 and
            command["source_memory_last_force_epoch_ns"] == source - STEP_NS and
            array_close(command["source_motor_memory_pre_nm"], sample["motor_memory_pre_nm"]) and
            command["calibration_session_id"] == config["calibration_session_id"] and
            command["calibration_profile_id"] == config["profile"]["id"],
            "command_source_memory_identity_mismatch", robot=robot, source_ns=source)
        source_wall = sample["source_steady_ns"]; receipt_wall = observation["receipt_steady_ns"]
        first_receipt = received[(robot, source)]["receipt_steady_ns"]
        group.require(source_wall <= first_receipt <= receipt_wall <= command["publish_steady_ns"] <= command["publish_return_steady_ns"] and
            command["publish_return_steady_ns"] - source_wall <= PERIOD_NS, "source_receipt_publish_deadline", robot=robot, source_ns=source)
        expected_phase = 4 if command["brake"] else 1
        candidates = timed_apply_candidates(report_index.get((robot, command["sequence"], expected_phase), []), command, source)
        if not group.require(len(candidates) == 1, "missing_or_duplicate_actual_apply", robot=robot, source_ns=source):
            continue
        report = candidates[0]; apply_count += 1
        group.require(report["valid"] is True and report["original_qualified"] is False and report["history_epoch"] == -1 and
            report["source_epoch_ns"] == report["apply_ns"] == source and report["hold_until_ns"] == source + PERIOD_NS and
            report["source_steady_ns"] == source_wall and report["publish_steady_ns"] == command["publish_steady_ns"] and
            command["publish_steady_ns"] <= report["command_receipt_steady_ns"] <= report["apply_steady_ns"] and
            report["apply_steady_ns"] - source_wall <= PERIOD_NS,
            "actual_apply_or_deadline_mismatch", robot=robot, source_ns=source)
        group.require(report["source_apply_memory_bound"] is True and report["apply_memory_phase"] == 1 and
            report["source_memory_last_force_epoch_ns"] == report["apply_memory_last_force_epoch_ns"] == source - STEP_NS and
            array_close(report["source_motor_memory_pre_nm"], sample["motor_memory_pre_nm"]) and
            array_close(report["apply_motor_memory_pre_nm"], sample["motor_memory_pre_nm"]) and
            array_close(report["apply_state"], sample["state"]) and report["plant_model_version"] == config["plant_model_version"] and
            report["calibration_session_id"] == config["calibration_session_id"] and report["calibration_profile_id"] == config["profile"]["id"] and
            all(report[k] is False for k in AUTHORITY_FIELDS), "actual_memory_state_or_model_mismatch", robot=robot, source_ns=source)
        group.require(report["c01_guard_observed"] is True and report["c01_guard_valid"] is True and
            report["c01_guard_epoch_ns"] == source and report["c01_abort"] is False and
            report["c01_abort_code"] == 0 and report["c01_abort_epoch_ns"] == -1 and
            array_close(report["raw_control"], command["raw_control"]) and array_close(report["requested_net"], command["net"]),
            "actual_apply_guard_or_request_mismatch", robot=robot, source_ns=source)
        raw = [r for r in rows_by_robot[robot] if integer(r, "stamp_ns") == source]
        group.require(len(raw) == 1 and array_close(sample["state"][:2], [number(raw[0], "x"), number(raw[0], "y")]) and
            array_close(sample["state"][3:], [number(raw[0], "v"), number(raw[0], "omega")]) and
            angle_close(sample["state"][2], recorded_yaw(raw[0])) and
            array_close(sample["motor_memory_pre_nm"], [number(raw[0], "motor_memory_pre_l"), number(raw[0], "motor_memory_pre_r")]) and
            integer(raw[0], "execution_scope") == 1 and integer(raw[0], "source_epoch_ns") == source and
            integer(raw[0], "plant_session_generation") == sample["session_generation"] and
            raw[0]["plant_model_version"] == config["plant_model_version"] and
            raw[0]["calibration_session_id"] == config["calibration_session_id"] and
            raw[0]["calibration_profile_id"] == config["profile"]["id"],
            "source_not_bound_to_direct_CSV", robot=robot, source_ns=source)
        if not command["brake"]:
            pulse_commands.append((robot, source, command))
    tail_events = 0; rejected_events = 0; watchdog_events = 0; post_shutdown_events = []; shutdown_contexts = {}
    for robot, reports in enumerate(plugin_reports):
        context = post_shutdown_context(rows_by_robot[robot], telemetry, reports, config, collector, robot)
        shutdown_contexts[str(robot)] = {key: value for key, value in context.items() if not key.startswith("_")}
        for record_number, report in enumerate(reports, 1):
            category = classify_post_shutdown_report(report, context, record_number)
            if category is not None:
                tail_events += report["phase"] == 4
                watchdog_events += report["phase"] == 5
                post_shutdown_events.append({"classification": category, "robot": robot,
                    "plugin_record_number": record_number, "original_event": report})
            unbound_MAIN_stop = report.get("execution_scope") == 0 and report["phase"] in (4, 5) and category is None
            invalid = category is None and (report["phase"] in (3, 5) or (report["phase"] == 4 and report["valid"] is not True) or unbound_MAIN_stop)
            rejected_events += invalid
            group.require(not invalid, "rejection_watchdog_or_invalid_brake_event", robot=robot, phase=report["phase"], epoch_ns=report["stamp_ns"], reason=report["reason"])
    group.metrics.update(cal_commands=len(commands), actual_applies=apply_count, atomic_sources=len(fleet),
        original_qualified_commands=0, original_history_commits=0, classified_shutdown_tail_events=tail_events,
        post_shutdown_watchdog_events=watchdog_events, post_shutdown_events=post_shutdown_events,
        post_shutdown_classification_scope="C01_post_shutdown_MAIN_safety_stop_v1", post_shutdown_contexts=shutdown_contexts,
        rejected_watchdog_or_invalid_brake_events=rejected_events, orphan_phase1_phase2_reports=len(orphaned),
        phase1_motion_reports=motion_counts[1], phase2_complete_reports=motion_counts[2], **sequence_window)
    group.executed = True
    return pulse_commands, report_index


def _pulse(rows_by_robot, pulse_commands, report_index, config, groups, declared_net=None):
    group = groups["pulse_hold"]
    if not group.require(len(pulse_commands) == 1, "C01_requires_one_cold_pulse", actual=len(pulse_commands)):
        group.executed = True
        return None
    robot, source, command = pulse_commands[0]
    profile = config["profile"]; requested = [0.0, 0.0]; requested[profile["axis"]] = profile["signed_pulse"]
    if declared_net is not None:
        requested = declared_net
    group.require(robot == profile["active_robot_id"] and command["net"] == requested and
        (declared_net is not None or (profile["hold_count"] == 1 and profile["preconditioning_holds"] == 0)), "pulse_profile_mismatch")
    report_rows = report_index.get((robot, command["sequence"], 2), [])
    if not group.require(len(report_rows) == 1, "missing_unique_complete_pulse_hold"):
        group.executed = True
        return None
    report = report_rows[0]; end = source + PERIOD_NS
    reconstructed = reconstruct_hold(rows_by_robot[robot], source, end, requested)
    contract = terminal_contract_checks(report, command, rows_by_robot[robot][reconstructed["first_index"]],
        reconstructed["end_state_row"], config, robot, source, end)
    for name, passed in contract.items():
        group.require(passed, name + "_failed", robot=robot, source_epoch_ns=source)
    group.require(report["measurement_available"] is True and report["complete"] is True and report["valid"] is True and
        report["apply_ns"] == source and report["hold_end_ns"] == report["hold_until_ns"] == end and
        report["brake"] is False and report["watchdog"] is False and report["original_qualified"] is False and report["history_epoch"] == -1,
        "pulse_hold_not_complete_or_forged")
    group.require(report["c01_guard_observed"] is True and report["c01_guard_valid"] is True and
        report["c01_guard_epoch_ns"] == end and report["c01_abort"] is False and
        report["c01_guard_pair_projection_lower_m"] >= 0.020 and min(report["c01_guard_wall_lower_m"]) >= 0.020,
        "complete_hold_guard_not_valid")
    for row in reconstructed["force_rows"]:
        group.require(integer(row, "source_epoch_ns") == source and integer(row, "applied_ns") == source and bit(row, "integrating") and not bit(row, "brake") and
            array_close([number(row, "requested_net_a"), number(row, "requested_net_alpha")], requested),
            "pulse_force_row_binding", epoch_ns=integer(row, "stamp_ns"))
    for row, acceleration in zip(reconstructed["increment_rows"], reconstructed["increments"]):
        group.require(integer(row, "measured_interval_source_ns") == source and
            array_close([number(row, "measured_requested_a"), number(row, "measured_requested_alpha")], requested) and
            array_close([number(row, "measured_a"), number(row, "measured_alpha")], acceleration),
            "pulse_measurement_interval_binding", epoch_ns=integer(row, "stamp_ns"))
    group.require(array_close(report["measured_net_mean"], reconstructed["mean_net"]) and
        array_close(report["maximum_net_error"], reconstructed["maximum_sample_net_error"]), "separate_report_mean_max_mismatch")
    measured_slip = [max(abs(number(row, "slip_" + side)) for row in reconstructed["increment_rows"]) for side in ("l", "r")]
    group.require(array_close(report["maximum_abs_slip"], measured_slip), "complete_hold_slip_maximum_not_bound_to_increments")
    group.metrics.update(robot_id=robot, source_epoch_ns=source, apply_epoch_ns=source, hold_end_epoch_ns=end,
        force_rows=len(reconstructed["force_rows"]), measured_intervals=len(reconstructed["increments"]),
        last_force_epoch_ns=reconstructed["last_force_epoch_ns"], endpoint_epoch_ns=end,
        phase_rule="force[k,end) with state increments(k,end]; successor force at end excluded", **contract)
    group.executed = True
    return {"requested_net": requested, "measured_mean_net": reconstructed["mean_net"],
        "maximum_sample_net_error": reconstructed["maximum_sample_net_error"],
        "endpoint_mean_error": [abs(a - b) for a, b in zip(reconstructed["mean_net"], requested)],
        "measured_scope": "20 separate1ms mean accelerations; no within-step pointwise bound", "main_contract_status": "not_granted_cal_only"}


def _startup_and_braking(rows_by_robot, telemetry, collector, pulse_commands, groups, brake_start_override=None):
    startup, braking = groups["startup"], groups["actual_braking"]
    activation = [r for r in telemetry if r.get("kind") == "collector_lifecycle" and r.get("action") == "on_activate_precondition_clock_anchor"]
    startup.require(len(activation) == 1, "activation_clock_anchor_missing")
    anchor = integer(collector, "activation_clock_epoch_ns"); wall = integer(collector, "activation_steady_ns")
    startup.require(anchor >= 0 and wall >= 0 and collector["precondition_anchor_source"] == "on_activate_ROS_clock_independent_of_GT" and
        collector["precondition_timeout_ns"] == 3_000_000_000 and collector["outer_wall_timeout_ns"] == 180_000_000_000,
        "startup_budget_or_GT_dependent_anchor")
    if activation:
        startup.require(activation[0]["stamp_ns"] == anchor and activation[0]["receipt_steady_ns"] == wall, "activation_anchor_changed")
    finish = integer(collector, "finished_sim_epoch_ns")
    startup.require(anchor <= finish <= anchor + 5_000_000_000 and
        wall <= integer(collector, "finished_steady_ns") <= wall + 180_000_000_000, "profile_or_outer_wall_budget_exceeded")
    if pulse_commands:
        _, source, _ = pulse_commands[0]
        startup.require(anchor <= source <= anchor + 3_000_000_000, "pulse_after_original3s_precondition")
        startup.require(groups["source_apply"].metrics.get("first_source_epoch_ns") == source,
            "cold_pulse_not_first_admitted_common_source")
        brake_start = source + PERIOD_NS
    else:
        brake_start = integer(collector, "fault_started_sim_epoch_ns")
    if brake_start_override is not None:
        brake_start = brake_start_override
    windows = {}; admissions = {}
    for robot, rows in enumerate(rows_by_robot):
        admitted = [r for r in rows if bit(r, "startup_admitted")]
        startup.require(len(admitted) > 0, "no_original_schema2_admission", robot=robot)
        if admitted:
            first = admitted[0]
            startup.require(integer(first, "startup_motion_schema_version") == 2 and bit(first, "startup_rest") and
                bit(first, "left_ground_support") and bit(first, "right_ground_support") and
                integer(first, "startup_stable_at_admission_ns") >= REST_WINDOW_NS,
                "startup_schema2_conditions_missing", robot=robot)
            admission = integer(first, "stamp_ns")
            since = None; stable = 0
            for row in rows:
                epoch = integer(row, "stamp_ns")
                if epoch > admission:
                    break
                motion_rest = (bit(row, "startup_motion_valid") and bit(row, "startup_quaternion_unit") and
                    bit(row, "startup_raw_velocity_finite") and abs(number(row, "v")) <= REST_LIMIT and
                    abs(number(row, "omega")) <= REST_LIMIT and all(abs(number(row, key)) <= REST_LIMIT for key in
                        ("rim_velocity_l", "rim_velocity_r", "startup_motion_vx", "startup_motion_vy", "startup_motion_vz",
                         "startup_motion_wx", "startup_motion_wy", "startup_motion_wz")))
                startup.require(bit(row, "startup_rest") == motion_rest, "startup_rest_field_not_reconstructed", robot=robot, epoch_ns=epoch)
                conditions = (motion_rest and bit(row, "left_ground_support") and bit(row, "right_ground_support") and
                    all(integer(row, name) == 0 for name in ("body_contacts", "peer_contacts", "wall_contacts")))
                if not conditions:
                    since = None; stable = 0
                elif since is None:
                    since = epoch; stable = 0
                else:
                    stable = epoch - since
                startup.require(integer(row, "startup_stable_ns") == stable, "startup_stable_interval_not_reconstructed", robot=robot, epoch_ns=epoch)
            predecessor = since - STEP_NS if since is not None else None
            startup.require(stable >= REST_WINDOW_NS and predecessor is not None and
                any(integer(row, "stamp_ns") == predecessor for row in rows) and
                integer(first, "startup_admission_ns") == admission and
                integer(first, "startup_stable_at_admission_ns") == stable,
                "missing_full_schema2_rest100ms_plus_pose_anchor", robot=robot)
            if pulse_commands:
                startup.require(admission == pulse_commands[0][1], "source_prefix_missing_after_original_admission", robot=robot)
            admissions[str(robot)] = {"admission_epoch_ns": admission, "rest_since_ns": since,
                "rest_window_ns": stable, "required_rest_window_ns": REST_WINDOW_NS,
                "pose_anchor_epoch_ns": predecessor}
        selected = [r for r in rows if brake_start <= integer(r, "stamp_ns") <= finish]
        braking.require(bool(selected) and integer(selected[0], "stamp_ns") == brake_start and
            integer(selected[-1], "stamp_ns") == finish and
            all(integer(b, "stamp_ns") - integer(a, "stamp_ns") == STEP_NS for a, b in zip(selected, selected[1:])),
            "braking1ms_suffix_does_not_reach_actual_finish", robot=robot)
        # Rest is a measured engineering0.001 window only. Do not map it onto
        #the original exact-HOLD, finite dynamics or history continuation.
        since = None; longest = 0; end = None
        for row in selected:
            epoch = integer(row, "stamp_ns")
            rest = (bit(row, "brake") and not bit(row, "integrating") and bit(row, "startup_motion_valid") and
                bit(row, "left_ground_support") and bit(row, "right_ground_support") and
                abs(number(row, "v")) <= REST_LIMIT and abs(number(row, "omega")) <= REST_LIMIT and
                all(abs(number(row, name)) <= REST_LIMIT for name in ("rim_velocity_l", "rim_velocity_r",
                    "startup_motion_vx", "startup_motion_vy", "startup_motion_vz", "startup_motion_wx", "startup_motion_wy", "startup_motion_wz")))
            if not rest:
                since = None
            elif since is None:
                since = epoch
            elif epoch - since > longest:
                longest, end = epoch - since, epoch
        braking.require(longest >= REST_WINDOW_NS, "no_complete1ms_engineering_rest100ms", robot=robot, longest_window_ns=longest)
        braking.require(all(bit(r, "brake") and not bit(r, "integrating") for r in selected), "motion_released_during_braking", robot=robot)
        windows[str(robot)] = {"longest_window_ns": longest, "window_end_ns": end, "required_window_ns": REST_WINDOW_NS, "rest_limit": 0.001}
    startup.metrics.update(activation_clock_epoch_ns=anchor, admissions=admissions, precondition_timeout_ns=3_000_000_000,
        outer_wall_timeout_ns=180_000_000_000, horizon_anchor="on_activate_ROS_clock", profile_horizon_ns=5_000_000_000)
    braking.metrics.update(windows=windows, brake_start_ns=brake_start, finish_epoch_ns=finish,
        scope="actual1ms engineering stop observation; exactHOLD/finite/history notgranted")
    startup.executed = braking.executed = True


def audit_c01(directory):
    directory = Path(directory).resolve(strict=True)
    groups = {name: Group() for name in GROUPS}; artifacts = {}
    config = collector = {}; diagnostic = None; statistics = {}
    try:
        for name in REQUIRED_ARTIFACTS:
            artifacts[name] = file_record(directory / name)
        manifest = load_json(directory / "manifest.json"); config = load_json(directory / "effective_calibration_config.json")
        collector = load_json(directory / "collector_result.json")
        _identity(directory, manifest, config, collector, groups)
        rows = [load_csv(directory / f"amr_{i}_physics.csv") for i in range(2)]
        telemetry = load_jsonl(directory / "telemetry.jsonl")
        reports = [load_jsonl(directory / f"amr_{i}_execution.jsonl") for i in range(2)]
        statistics = _physics(rows, config, groups, collector); _geometry(rows, groups)
        pulses, index = _source_apply(rows, telemetry, reports, config, collector, groups)
        diagnostic = _pulse(rows, pulses, index, config, groups)
        _startup_and_braking(rows, telemetry, collector, pulses, groups)
        groups["online_guard"].require(all(statistics[name] == 0 for name in
            ("actual_raw_saturation_samples", "actual_wheel_saturation_samples", "contacts", "original_tilt_fault_samples", "c01_abort_samples")),
            "recorded_physical_or_saturation_abort", statistics=statistics)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError) as error:
        groups["recording"].require(False, "audit_input_or_schema_failure", error_type=type(error).__name__, detail=str(error))
    documents = {name: group.document() for name, group in groups.items()}
    throughpass = all(document["passed"] for document in documents.values()) and diagnostic is not None
    excitation = throughpass and collector.get("collector_complete") is True and collector.get("C01_abort_seen") is False
    profile = config.get("profile", {})
    return {"schema_version": 3, "scope": SCOPE, "profile_id": profile.get("id"), "phase": profile.get("phase"),
        "seed": profile.get("seed"), "active_robot_id": profile.get("active_robot_id"),
        "calibration_session_id": config.get("calibration_session_id"), "plant_model_version": config.get("plant_model_version"),
        "required_clearance_m": 0.020, "physics_step_ns": STEP_NS, "groups": documents,
        "throughpass": throughpass, "C01_physical_excitation_valid": excitation,
        "original_NET_diagnostic": diagnostic, "actual_braking_audit_passed": documents["actual_braking"]["passed"],
        "raw_physical_statistics": statistics, "artifacts": artifacts,
        "original_control_contract_status": "not_granted_cal_only",
        "original_qualified": False, "original_history_committed": False, "exact_HOLD_granted": False,
        "candidate": None, "independent_gain_supported": False, "pointwise_supported": False, "finite_supported": False,
        "main_task_passed": False, "C02_C05_implemented": False, "C06_full_matrix_confirmed": False}



# The configuration compiler loads the separate stdlib-only evidence reader.
