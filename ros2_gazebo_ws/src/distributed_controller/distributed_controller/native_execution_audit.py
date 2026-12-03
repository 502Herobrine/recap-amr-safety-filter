"""Audit native candidates against direct physics and actual hold acknowledgements.

The C++ controller's diagnostics are candidate evidence. Only the plugin's
unquantized apply/end states and complete 1 ms records can establish execution.
This audit leaves original evidence files intact and writes a separate report.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from python_sim.core.smooth_sat_cbf import Rectangle
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, DriveParameters, State

from .native_certificate_audit import NativeFullCertificateAudit, model_binding
from .physical_audit import columns, load_physics, pose_envelope
from .timing import controller_timing_summary, numeric_duration

PERIOD_NS = 20_000_000
HOLD_S = 0.02
IMPLEMENTATION = "amr_control_core_cpp17_double"
STARTUP_STEP_NS = 1_000_000
STARTUP_STABLE_NS = 100_000_000
STARTUP_REST_LIMIT = 0.001
STARTUP_QUATERNION_UNIT_TOLERANCE = 1e-8
STARTUP_MOTION_COLUMNS = tuple(f"startup_motion_{axis}" for axis in ("vx", "vy", "vz", "wx", "wy", "wz"))
STARTUP_RAW_RELATIVE_COLUMNS = tuple(f"raw_relative_{axis}" for axis in ("vx", "vy", "vz", "wx", "wy", "wz"))
STARTUP_VALIDATION_GATES = frozenset({
    "native:startup_rest_and_common_admission", "native:task_clock_from_original_admission",
})
NATIVE_VALIDATION_GATES = frozenset({
    "native:raw_artifacts_complete", "native:cycle_and_event_accounting",
    "native:peer_epoch_and_responsibility_consistent", "native:published_original_domain",
    "native:actual_apply_hold_contract", "native:history_from_complete_actual_holds",
    "native:physical_fault_records", "native:same_host_timing_covered",
    "native:full_online_p99_within_20ms", "native:full_pair_certificate_and_prefix_reconstructed",
})


def is_native_manifest(manifest):
    return manifest.get("controller_implementation") == IMPLEMENTATION


def audit_recording_readiness(directory, manifest, control_rows, declarations, *, publications=None):
    """Bind the physical recorder's matched readers to original candidates.

    Runs predating this handshake keep their original audit schema. A new
    declaration must match the configuration version, recorder session and
    matched-reader snapshots taken before qualification.
    """
    publications = {} if publications is None else publications
    contract = manifest.get("recorder_contract")
    if contract is None:
        if declarations or any(any(any(key == "require_recorder" or key.startswith("recorder_")
                                       or key in ("net_command_reader_count", "emergency_stop_reader_count")
                                       for key in row) for row in rows) for rows in control_rows):
            return {"passed": False, "failures": [{"reason": "original_recorder_contract_missing"}], "checks": []}
        return None
    directory = Path(directory)
    failures, checks, causal_checks = [], [], []
    config = manifest["config"]
    count = len(config["scenario"]["initial_states"])
    age = config.get("runtime", {}).get("max_observation_age_s", 0.1)
    api = "rcl_subscription_get_publisher_count"
    if not (isinstance(contract, dict) and type(contract.get("schema_version")) is int
            and contract["schema_version"] == 2
            and contract.get("required") is True
            and contract.get("topic") == "/fleet/recording_readiness"
            and contract.get("publisher_match_api") == api
            and type(contract.get("minimum_command_readers")) is int
            and contract["minimum_command_readers"] == 2
            and not isinstance(age, bool) and isinstance(age, (int, float))
            and math.isfinite(age) and age > 0
            and not isinstance(contract.get("maximum_declaration_age_s"), bool)
            and isinstance(contract.get("maximum_declaration_age_s"), (int, float))
            and contract.get("maximum_declaration_age_s") == age):
        return {"passed": False, "failures": [{"reason": "invalid_original_recorder_contract"}], "checks": []}

    version = contract.get("configuration_version")
    output = contract.get("output_directory")
    if not (type(version) is int and 0 <= version < 2**64
            and version == config.get("common", {}).get("configuration_version", 0)
            and isinstance(output, str) and Path(output).is_absolute()
            and str(Path(output).resolve()) == output):
        failures.append({"reason": "recorder_configuration_or_run_identity_mismatch"})

    required_topics = ["/fleet/observation", "/fleet/events"]
    for robot in range(count):
        required_topics += [f"/amr_{robot}/{topic}" for topic in (
            "net_command", "emergency_stop", "execution_report", "controller_metrics",
            "execution_metrics", "ground_truth",
        )]
    limit_ns = round(age * 1e9)

    def valid_identity(identity):
        if not isinstance(identity, dict):
            return False
        recorder_id, matches = identity.get("recorder_id"), identity.get("publisher_matches")
        return (
            type(identity.get("schema_version")) is int and identity["schema_version"] == 2
            and identity.get("kind") == "recording_readiness" and identity.get("ready") is True
            and identity.get("publisher_match_api") == api
            and isinstance(recorder_id, str) and len(recorder_id) == 32
            and all(char in "0123456789abcdef" for char in recorder_id)
            and type(identity.get("configuration_version")) is int
            and identity["configuration_version"] == version
            and identity.get("output_directory") == output
            and type(identity.get("steady_ns")) is int and identity["steady_ns"] >= 0
            and isinstance(matches, dict) and set(matches) == set(required_topics)
            and all(type(matches[topic]) is int and matches[topic] >= 1 for topic in required_topics)
        )

    def recorded(identity):
        return valid_identity(identity) and any(
            valid_identity(record) and all(record.get(key) == value for key, value in identity.items())
            for record in declarations
        )

    def ordered(times):
        return all(type(value) is int and value >= 0 for value in times) and all(
            first <= second for first, second in zip(times, times[1:])
        )

    if len(control_rows) != count:
        failures.append({"reason": "recorder_control_robot_inventory_mismatch"})
    recorder_ids = set()
    checked_publications = set()
    for robot, rows in enumerate(control_rows):
        if not rows:
            failures.append({"robot_id": robot, "reason": "no_candidate_with_recorder_binding"})
            continue
        sessions = set()
        admission_bindings = {}
        generation_to_barrier, barrier_to_generation = {}, {}
        previous_generation, previous_barrier = -1, -1
        previous_frame_boundary = -1
        for index, row in enumerate(rows):
            errors = []
            session = (row.get("session_generation"), row.get("session_barrier_steady_ns"))
            if not all(type(value) is int for value in session):
                session = ("invalid", index)
            first = session not in sessions
            sessions.add(session)
            publication_key = (robot, row.get("source_epoch_ns"))
            publication = publications.get(publication_key)
            preceding_boundary = previous_frame_boundary
            frame_times = (row.get("receipt_steady_ns"), row.get("publish_steady_ns"))
            if not ordered(frame_times):
                errors.append("recorded_control_causal_timestamps_missing_invalid_or_reversed")
            if publication is not None and not ordered((frame_times[0], publication.get("publish_steady_ns"),
                                                       frame_times[1])):
                errors.append("normal_publication_outside_original_control_frame")
            for value in (row.get("receipt_steady_ns"), row.get("publish_steady_ns"),
                          publication.get("publish_steady_ns") if publication is not None else None):
                if type(value) is int and value >= 0:
                    previous_frame_boundary = max(previous_frame_boundary, value)
            generation, barrier = row.get("session_generation"), row.get("session_barrier_steady_ns")
            if type(generation) is int and generation > 0 and type(barrier) is int and barrier >= 0:
                same_session = generation == previous_generation and barrier == previous_barrier
                new_session = generation > previous_generation and barrier > previous_barrier
                if (not (same_session or new_session)
                        or generation_to_barrier.get(generation, barrier) != barrier
                        or barrier_to_generation.get(barrier, generation) != generation):
                    errors.append("recorder_session_generation_and_barrier_not_monotone_or_one_to_one")
                if new_session and barrier < preceding_boundary:
                    errors.append("recorder_new_session_barrier_precedes_previous_recorded_control")
                generation_to_barrier.setdefault(generation, barrier)
                barrier_to_generation.setdefault(barrier, generation)
                previous_generation, previous_barrier = generation, barrier
            else:
                errors.append("recorded_control_session_generation_or_barrier_invalid")
            causal_checks.append({"robot_id": robot, "source_epoch_ns": row.get("source_epoch_ns"),
                                  "passed": not errors, "failures": list(errors)})
            if not first and row.get("command_brake") is True and publication is None:
                failures.extend({"robot_id": robot, "source_epoch_ns": row.get("source_epoch_ns"),
                                 "reason": reason} for reason in errors)
                continue
            identity = row.get("recorder_identity")
            if not isinstance(identity, dict):
                identity = {}
            expected = (
                type(row.get("robot_id")) is int and row["robot_id"] == robot and robot < count
                and type(row.get("session_generation")) is int and row["session_generation"] > 0
                and row.get("require_recorder") is True and row.get("recorder_binding_valid") is True
                and row.get("recorder_readiness_lost") is False
                and type(row.get("net_command_reader_count")) is int and row["net_command_reader_count"] >= 2
                and type(row.get("emergency_stop_reader_count")) is int and row["emergency_stop_reader_count"] >= 2
                and type(row.get("recorder_publisher_count")) is int and row["recorder_publisher_count"] == 1
                and valid_identity(identity)
            )
            if not expected:
                errors.append("candidate_recorder_identity_or_reader_match_invalid")
            # A normal command can be followed by deadline braking in the
            # same callback. The final frame then carries the brake time;
            # use the original recorded normal publication as the bound.
            publish = row.get("publish_steady_ns")
            if publication is not None:
                checked_publications.add(publication_key)
                publish = publication.get("publish_steady_ns")
                if not (type(publication.get("robot_id")) is int and publication["robot_id"] == robot
                        and publication.get("source_epoch_ns") == row.get("source_epoch_ns")
                        and publication.get("receipt_steady_ns") == row.get("receipt_steady_ns")
                        and publication.get("brake") is False):
                    errors.append("recorded_normal_publication_not_bound_to_recorder_candidate")
            times = [row.get("session_barrier_steady_ns"), identity.get("steady_ns"),
                     row.get("recorder_received_steady_ns"), row.get("recorder_snapshot_steady_ns"),
                     publish]
            receipt = row.get("receipt_steady_ns")
            if not (ordered(times) and type(receipt) is int and 0 <= receipt <= times[3]
                    and times[3] - times[1] <= limit_ns):
                errors.append("recorder_declaration_outside_original_session_or_age")
            if not recorded(identity):
                errors.append("original_recorded_readiness_declaration_missing")
            admission = row.get("recorder_admission_identity")
            if not isinstance(admission, dict):
                admission = {}
            admission_times = [row.get("session_barrier_steady_ns"), admission.get("steady_ns"),
                               row.get("recorder_admission_received_steady_ns"),
                               row.get("recorder_admission_snapshot_steady_ns"), receipt]
            if not (valid_identity(admission) and recorded(admission)
                    and admission.get("recorder_id") == identity.get("recorder_id")
                    and row.get("recorder_admission_binding_valid") is True
                    and type(row.get("recorder_admission_net_command_reader_count")) is int
                    and row["recorder_admission_net_command_reader_count"] >= 2
                    and type(row.get("recorder_admission_emergency_stop_reader_count")) is int
                    and row["recorder_admission_emergency_stop_reader_count"] >= 2
                    and type(row.get("recorder_admission_publisher_count")) is int
                    and row["recorder_admission_publisher_count"] == 1
                    and ordered(admission_times)
                    and admission_times[3] - admission_times[1] <= limit_ns):
                errors.append("original_recorder_admission_not_bound_before_observation_receipt")
            binding = [admission, *admission_times[2:4],
                       row.get("recorder_admission_net_command_reader_count"),
                       row.get("recorder_admission_emergency_stop_reader_count"),
                       row.get("recorder_admission_publisher_count")]
            if session in admission_bindings and binding != admission_bindings[session]:
                errors.append("recorder_admission_snapshot_changed_inside_session")
            admission_bindings.setdefault(session, binding)
            if valid_identity(identity):
                recorder_ids.add(identity["recorder_id"])
            check = {"robot_id": robot, "source_epoch_ns": row.get("source_epoch_ns"),
                     "first_candidate": index == 0, "first_candidate_of_session": first,
                     "normal_publication_recorded": publication is not None,
                     "passed": not errors, "failures": errors}
            checks.append(check)
            failures.extend({"robot_id": robot, "source_epoch_ns": row.get("source_epoch_ns"),
                             "reason": reason} for reason in errors)
    if len(recorder_ids) != 1:
        failures.append({"reason": "fleet_recorder_identity_not_common", "recorder_ids": sorted(recorder_ids)})
    for robot, source in sorted(set(publications) - checked_publications):
        failures.append({"robot_id": robot, "source_epoch_ns": source,
                         "reason": "recorded_normal_publication_without_recorder_candidate"})
    return {"passed": bool(checks) and not failures, "failures": failures, "checks": checks,
            "causal_boundary_checks": causal_checks,
            "scope": "Original matched recorder at actual admission and before every issued normal candidate, including first recorded candidate of each session; every recorded control frame including fault brakes supplies valid causal boundaries"}


def startup_contract_manifest(schema_version=1):
    """Explicit fixed schemas; the default preserves original schema 1 callers."""
    original = {
        "schema_version": 1,
        "ground_support": "both_left_and_right_wheels",
        "csv_velocity_frame": "world",
        "base_velocity_frame": "base_link_relative",
        "pose_quaternion": "world_orientation_of_base_link_xyzw",
        "linear_component_limit_mps": STARTUP_REST_LIMIT,
        "angular_component_limit_radps": STARTUP_REST_LIMIT,
        "rim_speed_limit_mps": STARTUP_REST_LIMIT,
        "physical_step_ns": STARTUP_STEP_NS,
        "stable_duration_ns": STARTUP_STABLE_NS,
        "stable_record_count": 101,
        "admission_source_bindings": [
            "first_common_observation", "first_candidate_per_robot",
            "first_normal_publication_per_robot", "first_actual_apply_source_per_robot",
        ],
        "task_clock_origin": "common_startup_admission_ns",
        "task_horizon_field": "configuration_source.scenario.max_time",
    }
    if schema_version == 1:
        return original
    if schema_version != 2:
        raise ValueError("Unknown startup contract schema")
    return {
        **original,
        "schema_version": 2,
        "startup_motion_model": "previous_body_se3_pose_increment_v1",
        "motion_velocity_frame": "base_link_at_previous_physics_epoch",
        "motion_translation": "R_previous_transpose_times_position_increment_over_dt",
        "motion_rotation": "principal_so3_log_of_q_previous_inverse_times_q_current_over_dt",
        "motion_arithmetic": "binary64_sequential_unit_norm_cross_products_scaled_hypot3_scalar_atan2",
        "quaternion_unit_tolerance": STARTUP_QUATERNION_UNIT_TOLERANCE,
        "quaternion_unit_comparison": "abs(norm(q)-1)_before_normalization",
        "raw_velocity_finite": "all_world_and_relative_linear_and_angular_components",
        "source_state_rest_channels": ["raw_relative_vx", "raw_relative_wz"],
        "source_state_linear_limit_mps": STARTUP_REST_LIMIT,
        "source_state_angular_limit_radps": STARTUP_REST_LIMIT,
        "stable_anchor_record_count": 1,
        "stable_pose_record_count": 102,
        "first_or_invalid_motion_record_is_eligible": False,
        "motion_schema_csv_field": "startup_motion_schema_version",
    }


def _relative_vectors(quaternion, world_vectors):
    """Apply R(q)^T, matching Gazebo's relative velocity component convention."""
    x, y, z, w = quaternion.T
    rotation = np.empty((len(quaternion), 3, 3))
    rotation[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rotation[:, 0, 1] = 2 * (x * y - w * z)
    rotation[:, 0, 2] = 2 * (x * z + w * y)
    rotation[:, 1, 0] = 2 * (x * y + w * z)
    rotation[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rotation[:, 1, 2] = 2 * (y * z - w * x)
    rotation[:, 2, 0] = 2 * (x * z - w * y)
    rotation[:, 2, 1] = 2 * (y * z + w * x)
    rotation[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return np.einsum("nij,ni->nj", rotation, world_vectors)


def audit_startup_clock(manifest, traces, candidate_epochs, observations, publications,
                        applications, completion_epochs):
    declaration = manifest.get("startup_contract")
    if isinstance(declaration, dict) and declaration.get("schema_version") == 2:
        return _audit_startup_clock_schema2(manifest, traces, candidate_epochs, observations,
                                            publications, applications, completion_epochs)
    return _audit_startup_clock_schema1(manifest, traces, candidate_epochs, observations,
                                        publications, applications, completion_epochs)


def _audit_startup_clock_schema1(manifest, traces, candidate_epochs, observations, publications,
                                 applications, completion_epochs):
    """Reconstruct startup and the original task clock without completion credit.

    Undeclared historical runs are independently not applicable. A declaration
    is checked before any CSV-column fallback, so deleting new columns cannot
    turn a new run into a legacy run. Rest bounds use the original exact <=
    comparisons; norms are diagnostics, since the C++ predicate is componentwise.
    """
    if "startup_contract" not in manifest:
        return {"applicable": False, "status": "not_applicable",
                "reason": "startup_contract_not_declared", "gates": {},
                "startup": {"status": "not_applicable", "passed": None},
                "task_clock": {"status": "not_applicable", "passed": None}}
    count = len(manifest["config"]["scenario"]["initial_states"])
    startup_failures, clock_failures, robot_results = [], [], {}
    fixed = startup_contract_manifest()
    if json.dumps(manifest["startup_contract"], sort_keys=True) != json.dumps(fixed, sort_keys=True):
        startup_failures.append({"reason": "startup_contract_does_not_match_fixed_schema_1"})
    runtime = manifest["config"].get("runtime", {})
    if (not is_native_manifest(manifest) or runtime.get("implementation") != "cpp"
            or runtime.get("execution_protocol") != "synchronous"
            or manifest.get("execution_protocol") != "synchronous"):
        startup_failures.append({"reason": "startup_contract_requires_native_synchronous_execution"})
    required = set((
        "stamp_ns qx qy qz qw v omega vx vy vz wx wy wz rim_velocity_l rim_velocity_r "
        "left_ground_support right_ground_support ground_contacts body_contacts peer_contacts wall_contacts "
        "roll pitch synchronous_control integrating source_epoch_ns applied_ns startup_rest startup_stable_ns "
        "startup_admitted startup_admission_ns startup_stable_at_admission_ns startup_first_physics_ns "
        "startup_elapsed_ns task_elapsed_ns"
    ).split())
    admissions = []
    for robot in range(count):
        errors = []
        result = {"failures": errors}
        robot_results[str(robot)] = result
        trace = traces[robot] if robot < len(traces) else None
        if trace is None:
            errors.append("missing_complete_original_startup_physics")
            continue
        missing = sorted(required - set(trace.dtype.names or ()))
        if missing:
            errors.append("missing_declared_startup_columns")
            result["missing_columns"] = missing
            continue
        if (len(trace) < 2 or not all(np.isfinite(trace[key]).all() for key in trace.dtype.names)
                or np.any(trace["stamp_ns"] < 0)
                or np.any(trace["stamp_ns"] != np.floor(trace["stamp_ns"]))
                or np.any(np.diff(trace["stamp_ns"]) != STARTUP_STEP_NS)):
            errors.append("nonfinite_or_incomplete_1ms_startup_physics")
            continue
        marked = np.flatnonzero(trace["startup_admission_ns"] >= 0)
        if not len(marked):
            errors.append("missing_startup_admission")
            continue
        index = int(marked[0])
        admission = int(trace["startup_admission_ns"][index])
        admissions.append(admission)
        stamps = trace["stamp_ns"]
        result.update(admission_ns=admission, first_physics_ns=int(stamps[0]),
                      startup_elapsed_ns=admission - int(stamps[0]))
        before, after = stamps < admission, stamps >= admission
        if (stamps[index] != admission or admission % PERIOD_NS != 0
                or np.any(trace["startup_admission_ns"][before] != -1)
                or np.any(trace["startup_admission_ns"][after] != admission)
                or np.any(trace["startup_admitted"][before] != 0)
                or np.any(trace["startup_admitted"][after] != 1)
                or np.any(trace["startup_first_physics_ns"] != stamps[0])
                or np.any(trace["startup_elapsed_ns"] != np.minimum(stamps, admission) - stamps[0])):
            errors.append("startup_admission_or_elapsed_markers_do_not_match_original_epochs")
            clock_failures.append(f"robot_{robot}_startup_markers_do_not_prove_original_clock_origin")
        if np.any(trace["task_elapsed_ns"] != np.where(after, stamps - admission, -1)):
            errors.append("task_elapsed_marker_is_not_original_admission_clock")
            clock_failures.append(f"robot_{robot}_task_elapsed_marker_is_not_original_admission_clock")
        if np.any(trace["synchronous_control"] != 1):
            errors.append("startup_csv_is_not_synchronous")
        if np.any(trace["integrating"][before] != 0):
            errors.append("actual_motion_before_startup_admission")
        first_candidate = min(candidate_epochs[robot], default=None) if robot < len(candidate_epochs) else None
        own_publications = {source: row for (owner, source), row in publications.items() if owner == robot}
        first_publication = min(own_publications, default=None)
        own_applications = applications[robot] if robot < len(applications) else {}
        first_application = min(own_applications, default=None)
        result.update(first_candidate_source_ns=first_candidate, first_normal_publication_source_ns=first_publication,
                      first_actual_apply_source_ns=first_application)
        for actual, reason in ((first_candidate, "first_native_candidate_not_bound_to_startup_admission"),
                               (first_publication, "first_normal_publication_not_bound_to_startup_admission"),
                               (first_application, "first_actual_apply_source_not_bound_to_startup_admission")):
            if actual != admission:
                errors.append(reason)
        publication = own_publications.get(admission)
        if publication and (publication.get("topic") != "net_command"
                            or publication.get("frame_id") != f"amr_{robot}/base_link"):
            errors.append("first_normal_publication_coordinate_frame_or_topic_invalid")
        application = own_applications.get(admission)
        if application:
            apply_ns = application.get("apply_ns", -1)
            result["first_actual_apply_ns"] = apply_ns
            rows = trace[stamps == apply_ns]
            if (apply_ns < admission or len(rows) != 1 or rows["source_epoch_ns"][0] != admission
                    or rows["applied_ns"][0] != apply_ns):
                errors.append("first_actual_apply_not_bound_to_original_physics_epoch")
        prefix = trace[:index + 1]
        quaternion = columns(prefix, "qx qy qz qw")
        norm = np.linalg.norm(quaternion, axis=1)
        if np.max(abs(norm - 1)) > 1e-8:
            errors.append("startup_coordinate_transform_has_nonunit_quaternion")
            continue
        quaternion /= norm[:, None]
        world_linear, world_angular = columns(prefix, "vx vy vz"), columns(prefix, "wx wy wz")
        linear, angular = _relative_vectors(quaternion, world_linear), _relative_vectors(quaternion, world_angular)
        if (np.max(abs(linear[:, 0] - prefix["v"])) > _roundoff(linear, prefix["v"])
                or np.max(abs(angular[:, 2] - prefix["omega"])) > _roundoff(angular, prefix["omega"])):
            errors.append("startup_world_to_relative_velocity_frame_inconsistent")
        rims = columns(prefix, "rim_velocity_l rim_velocity_r")
        rest = np.all(abs(np.column_stack([linear, angular, rims])) <= STARTUP_REST_LIMIT, axis=1)
        if np.any(prefix["startup_rest"] != rest.astype(int)):
            errors.append("startup_rest_marker_differs_from_original_six_dimensional_and_rim_predicate")
        for key in ("left_ground_support", "right_ground_support"):
            if not np.isin(prefix[key], [0, 1]).all():
                errors.append("startup_wheel_support_marker_is_not_boolean")
        counts = columns(prefix, "ground_contacts body_contacts peer_contacts wall_contacts")
        if np.any(counts < 0) or np.any(counts != np.floor(counts)):
            errors.append("startup_contact_counts_are_invalid")
        supported = ((prefix["left_ground_support"] == 1) & (prefix["right_ground_support"] == 1)
                     & (prefix["ground_contacts"] >= 2))
        fault_free = ((prefix["body_contacts"] == 0) & (prefix["peer_contacts"] == 0)
                      & (prefix["wall_contacts"] == 0) & (abs(prefix["roll"]) < math.pi / 2)
                      & (abs(prefix["pitch"]) < math.pi / 2))
        eligible = rest & supported & fault_free
        stable_since, stable = None, np.zeros(len(prefix), dtype=np.int64)
        for tick, okay in enumerate(eligible):
            if not okay:
                stable_since = None
            else:
                if stable_since is None:
                    stable_since = int(prefix["stamp_ns"][tick])
                stable[tick] = int(prefix["stamp_ns"][tick]) - stable_since
        if np.any(prefix["startup_stable_ns"] != stable):
            errors.append("startup_stable_marker_differs_from_reconstructed_physical_interval")
        if (np.any(trace["startup_stable_at_admission_ns"][before] != -1)
                or np.any(trace["startup_stable_at_admission_ns"][after] != stable[-1])):
            errors.append("startup_stable_at_admission_marker_is_not_original_interval")
        window = prefix[prefix["stamp_ns"] >= admission - STARTUP_STABLE_NS]
        result.update(reconstructed_stable_ns=int(stable[-1]), admission_window_records=len(window),
                      admission_window_first_ns=int(window["stamp_ns"][0]) if len(window) else None,
                      admission_window_last_ns=int(window["stamp_ns"][-1]) if len(window) else None)
        if len(window) != 101 or stable[-1] < STARTUP_STABLE_NS or not eligible[-101:].all():
            errors.append("startup_requires_101_supported_rest_records_spanning_original_100ms")
        if not len(window):
            continue
        window_linear, window_angular, window_rims = linear[-len(window):], angular[-len(window):], rims[-len(window):]
        result["admission_window_velocity"] = {
            "relative_linear_component_abs_max_mps": np.max(abs(window_linear), axis=0).tolist(),
            "relative_angular_component_abs_max_radps": np.max(abs(window_angular), axis=0).tolist(),
            "rim_speed_abs_max_mps": np.max(abs(window_rims), axis=0).tolist(),
            "linear_norm_max_mps": float(np.max(np.linalg.norm(window_linear, axis=1))),
            "angular_norm_max_radps": float(np.max(np.linalg.norm(window_angular, axis=1))),
            "linear_world_relative_norm_difference_max_mps": float(np.max(abs(
                np.linalg.norm(window_linear, axis=1) - np.linalg.norm(world_linear[-len(window):], axis=1)))),
            "angular_world_relative_norm_difference_max_radps": float(np.max(abs(
                np.linalg.norm(window_angular, axis=1) - np.linalg.norm(world_angular[-len(window):], axis=1)))),
        }
    for robot, result in robot_results.items():
        result["passed"] = not result["failures"]
        startup_failures.extend({"robot_id": int(robot), "reason": reason} for reason in result["failures"])
    common = admissions[0] if len(admissions) == count and len(set(admissions)) == 1 else None
    if common is None:
        startup_failures.append({"reason": "startup_admission_is_not_common_to_complete_fleet"})
        clock_failures.append("task_clock_has_no_common_original_admission")
    first_observation = min(observations, default=None)
    if first_observation != common or common is None:
        startup_failures.append({"reason": "first_common_observation_not_bound_to_startup_admission"})
        clock_failures.append("first_common_observation_does_not_prove_original_clock_origin")
    elif observations[common].get("frame_id") != "world":
        startup_failures.append({"reason": "first_common_observation_coordinate_frame_invalid"})
    source_scene = manifest.get("configuration_source", {}).get("scenario", {})
    maximum = source_scene.get("max_time")
    if (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or maximum <= 0
            or manifest["config"]["scenario"].get("max_time") != maximum):
        maximum = None
        clock_failures.append("task_horizon_not_bound_to_original_positive_max_time")
    first_completions = {str(robot): min(completion_epochs[robot], default=None)
                         if robot < len(completion_epochs) else None for robot in range(count)}
    completed = all(source is not None for source in first_completions.values())
    completion = max(first_completions.values()) if completed else None
    last_physics = min(int(trace["stamp_ns"][-1]) for trace in traces) if (
        len(traces) == count and all(trace is not None and len(trace)
            and "stamp_ns" in (trace.dtype.names or ()) and np.isfinite(trace["stamp_ns"][-1])
            for trace in traces)) else None
    deadline = common + round(maximum * 1e9) if common is not None and maximum is not None else None
    if common is not None and any(source is not None and source < common for source in first_completions.values()):
        clock_failures.append("native_completion_precedes_original_admission")
    for robot in range(count):
        source = first_completions[str(robot)]
        if source is not None and (source not in observations
                or robot >= len(candidate_epochs) or source not in candidate_epochs[robot]):
            clock_failures.append(f"robot_{robot}_completion_has_no_original_common_observation_and_candidate")
    if completion is not None and (last_physics is None or completion > last_physics):
        clock_failures.append("native_completion_not_covered_by_complete_original_fleet_physics")
    if completion is not None and deadline is not None and completion > deadline:
        clock_failures.append("native_fleet_completion_after_original_task_deadline")
    if not completed and last_physics is not None and deadline is not None and last_physics > deadline:
        clock_failures.append("original_task_deadline_reached_without_fleet_completion")
    startup_passed, clock_passed = not startup_failures, not clock_failures
    return {"applicable": True, "status": "audited", "fixed_schema_1": fixed,
        "gates": {"native:startup_rest_and_common_admission": startup_passed,
                  "native:task_clock_from_original_admission": clock_passed},
        "startup": {"status": "passed" if startup_passed else "failed", "passed": startup_passed,
                    "common_admission_ns": common, "first_common_observation_ns": first_observation,
                    "robots": robot_results, "failures": startup_failures},
        "task_clock": {"status": "completed" if completed else "incomplete", "passed": clock_passed,
            "origin_ns": common, "original_max_time_s": maximum, "deadline_ns": deadline,
            "first_completion_source_ns_by_robot": first_completions, "fleet_completion_source_ns": completion,
            "last_complete_fleet_physics_ns": last_physics,
            "completion_elapsed_s": (completion - common) * 1e-9 if completion is not None and common is not None else None,
            "recorded_elapsed_s": (last_physics - common) * 1e-9 if last_physics is not None and common is not None else None,
            "failures": clock_failures}}


def _startup_pose_motion(trace):
    """Reconstruct every 1 ms increment with the declared binary64 sequence."""
    stamps = trace["stamp_ns"].astype(np.int64)
    positions, quaternion = columns(trace, "x y z"), columns(trace, "qx qy qz qw")
    squared = np.zeros(len(trace))
    for axis in range(4):
        squared += quaternion[:, axis] * quaternion[:, axis]
    norm = np.sqrt(squared)
    unit = np.isfinite(norm) & (abs(norm - 1) <= STARTUP_QUATERNION_UNIT_TOLERANCE)
    finite_pose = np.isfinite(positions).all(axis=1) & np.isfinite(quaternion).all(axis=1)
    normalized = np.divide(quaternion, norm[:, None], out=np.zeros_like(quaternion),
                           where=unit[:, None])
    previous = np.r_[-1, stamps[:-1]]
    dt = np.r_[0, np.diff(stamps)]
    valid = np.zeros(len(trace), dtype=bool)
    valid[1:] = ((dt[1:] == STARTUP_STEP_NS) & (stamps[:-1] >= 0) & (stamps[1:] >= 0)
                 & finite_pose[:-1] & finite_pose[1:] & unit[:-1] & unit[1:])
    motion = np.zeros((len(trace), 6))
    if len(trace) > 1:
        previous_q, current_q = normalized[:-1], normalized[1:]
        delta = np.diff(positions, axis=0)
        first = _startup_cross(previous_q, delta)
        second = _startup_cross(previous_q, first)
        linear = (delta - 2*previous_q[:, 3, None]*first + 2*second) / (STARTUP_STEP_NS * 1e-9)
        product = _startup_cross(previous_q, current_q)
        vector = (previous_q[:, 3, None]*current_q[:, :3]
                  - current_q[:, 3, None]*previous_q[:, :3]) - product
        scalar = previous_q[:, 3]*current_q[:, 3]
        for axis in range(3):
            scalar += previous_q[:, axis]*current_q[:, axis]
        sign = np.where(scalar < 0, -1.0, 1.0)
        vector *= sign[:, None]
        scalar *= sign
        # The scaled norm matches the C++17 GNU std::hypot(x,y,z) sequence.
        # Scalar atan2 uses the platform libm, avoiding a separate vector path.
        largest = np.max(abs(vector), axis=1)
        ratios = np.divide(abs(vector), largest[:, None], out=np.zeros_like(vector),
                            where=largest[:, None] > 0)
        sums = ratios[:, 0]*ratios[:, 0] + ratios[:, 1]*ratios[:, 1]
        sums += ratios[:, 2]*ratios[:, 2]
        length = largest*np.sqrt(sums)
        angle = 2*np.fromiter((math.atan2(float(n), float(s)) for n, s in zip(length, scalar)),
                              dtype=float, count=len(length))
        scale = np.divide(angle, length, out=np.zeros_like(length), where=length > 0)
        angular = vector * scale[:, None] / (STARTUP_STEP_NS * 1e-9)
        motion[1:] = np.column_stack((linear, angular))
        valid &= np.isfinite(motion).all(axis=1)
        motion[~valid] = 0
    return {"previous_ns": previous, "dt_ns": dt, "valid": valid,
            "unit": unit, "motion": motion, "quaternion": normalized}


def _startup_cross(left, right):
    return np.column_stack((left[:, 1]*right[:, 2]-left[:, 2]*right[:, 1],
                            left[:, 2]*right[:, 0]-left[:, 0]*right[:, 2],
                            left[:, 0]*right[:, 1]-left[:, 1]*right[:, 0]))


def _audit_startup_clock_schema2(manifest, traces, candidate_epochs, observations,
                                 publications, applications, completion_epochs):
    """Audit declared pose increments; the original schema 1 audit stays separate."""
    count = len(manifest["config"]["scenario"]["initial_states"])
    startup_failures, clock_failures, robot_results = [], [], {}
    fixed = startup_contract_manifest(schema_version=2)
    if json.dumps(manifest["startup_contract"], sort_keys=True) != json.dumps(fixed, sort_keys=True):
        startup_failures.append({"reason": "startup_contract_does_not_match_fixed_schema_2"})
    runtime = manifest["config"].get("runtime", {})
    if (not is_native_manifest(manifest) or runtime.get("implementation") != "cpp"
            or runtime.get("execution_protocol") != "synchronous"
            or manifest.get("execution_protocol") != "synchronous"):
        startup_failures.append({"reason": "startup_contract_requires_native_synchronous_execution"})
    required = set((
        "stamp_ns x y z qx qy qz qw v omega vx vy vz wx wy wz rim_velocity_l rim_velocity_r "
        "left_ground_support right_ground_support ground_contacts body_contacts peer_contacts wall_contacts "
        "roll pitch synchronous_control integrating source_epoch_ns applied_ns startup_rest startup_stable_ns "
        "startup_admitted startup_admission_ns startup_stable_at_admission_ns startup_first_physics_ns "
        "startup_elapsed_ns task_elapsed_ns startup_motion_schema_version startup_motion_valid "
        "startup_motion_previous_stamp_ns startup_motion_dt_ns startup_raw_velocity_finite startup_quaternion_unit"
    ).split()) | set(STARTUP_MOTION_COLUMNS) | set(STARTUP_RAW_RELATIVE_COLUMNS)
    admissions = []
    for robot in range(count):
        errors = []
        result = {"failures": errors}
        robot_results[str(robot)] = result
        trace = traces[robot] if robot < len(traces) else None
        if trace is None:
            errors.append("missing_complete_original_startup_physics")
            continue
        missing = sorted(required - set(trace.dtype.names or ()))
        if missing:
            errors.append("missing_declared_startup_schema2_columns")
            result["missing_columns"] = missing
            continue
        # This check covers the entire original CSV, including after admission.
        if (len(trace) < 2 or not all(np.isfinite(trace[key]).all() for key in trace.dtype.names)
                or np.any(trace["stamp_ns"] < 0)
                or np.any(trace["stamp_ns"] != np.floor(trace["stamp_ns"]))
                or np.any(np.diff(trace["stamp_ns"]) != STARTUP_STEP_NS)):
            errors.append("nonfinite_or_incomplete_1ms_startup_physics")
            continue
        reconstructed = _startup_pose_motion(trace)
        motion, valid, unit = reconstructed["motion"], reconstructed["valid"], reconstructed["unit"]
        if not unit.all():
            errors.append("startup_coordinate_transform_has_nonunit_quaternion")
            continue
        for field, expected, reason in (
            ("startup_motion_schema_version", np.full(len(trace), 2), "startup_motion_schema_version_not_original_2"),
            ("startup_motion_previous_stamp_ns", reconstructed["previous_ns"], "startup_motion_previous_epoch_not_original_predecessor"),
            ("startup_motion_dt_ns", reconstructed["dt_ns"], "startup_motion_dt_not_original_epoch_difference"),
            ("startup_motion_valid", valid.astype(int), "startup_motion_valid_marker_not_original_pose_increment_validity"),
            ("startup_quaternion_unit", unit.astype(int), "startup_quaternion_unit_marker_not_original_norm_comparison"),
        ):
            if np.any(trace[field] != expected):
                errors.append(reason)
        logged_motion = columns(trace, " ".join(STARTUP_MOTION_COLUMNS))
        if np.max(abs(logged_motion - motion)) > _roundoff(logged_motion, motion):
            errors.append("startup_motion_components_not_original_complete_se3_increment")
        quaternion = reconstructed["quaternion"]
        world_linear, world_angular = columns(trace, "vx vy vz"), columns(trace, "wx wy wz")
        relative_linear = _relative_vectors(quaternion, world_linear)
        relative_angular = _relative_vectors(quaternion, world_angular)
        raw_relative = columns(trace, " ".join(STARTUP_RAW_RELATIVE_COLUMNS))
        expected_relative = np.column_stack((relative_linear, relative_angular))
        if np.max(abs(raw_relative - expected_relative)) > _roundoff(raw_relative, expected_relative):
            errors.append("startup_raw_relative_components_not_original_world_frame_transform")
        if (np.max(abs(raw_relative[:, 0] - trace["v"])) > _roundoff(raw_relative[:, 0], trace["v"])
                or np.max(abs(raw_relative[:, 5] - trace["omega"])) > _roundoff(raw_relative[:, 5], trace["omega"])):
            errors.append("startup_source_v_omega_not_original_raw_relative_components")
        raw_finite = np.isfinite(np.column_stack((world_linear, world_angular, raw_relative))).all(axis=1)
        if np.any(trace["startup_raw_velocity_finite"] != raw_finite.astype(int)):
            errors.append("startup_raw_velocity_finite_marker_not_all_original_components")
        rims = columns(trace, "rim_velocity_l rim_velocity_r")
        source_rest = (abs(raw_relative[:, 0]) <= STARTUP_REST_LIMIT) & (abs(raw_relative[:, 5]) <= STARTUP_REST_LIMIT)
        rest = valid & unit & raw_finite & source_rest & np.all(abs(np.column_stack((motion, rims))) <= STARTUP_REST_LIMIT, axis=1)
        if np.any(trace["startup_rest"] != rest.astype(int)):
            errors.append("startup_rest_marker_not_original_se3_source_state_and_rim_predicate")
        result["original_pose_records"] = len(trace)
        result["reconstructed_valid_motion_records"] = int(np.count_nonzero(valid))
        marked = np.flatnonzero(trace["startup_admission_ns"] >= 0)
        if not len(marked):
            errors.append("missing_startup_admission")
            continue
        index = int(marked[0])
        admission = int(trace["startup_admission_ns"][index])
        admissions.append(admission)
        stamps = trace["stamp_ns"]
        result.update(admission_ns=admission, first_physics_ns=int(stamps[0]),
                      startup_elapsed_ns=admission - int(stamps[0]))
        before, after = stamps < admission, stamps >= admission
        if (stamps[index] != admission or admission % PERIOD_NS != 0
                or np.any(trace["startup_admission_ns"][before] != -1)
                or np.any(trace["startup_admission_ns"][after] != admission)
                or np.any(trace["startup_admitted"][before] != 0)
                or np.any(trace["startup_admitted"][after] != 1)
                or np.any(trace["startup_first_physics_ns"] != stamps[0])
                or np.any(trace["startup_elapsed_ns"] != np.minimum(stamps, admission) - stamps[0])):
            errors.append("startup_admission_or_elapsed_markers_do_not_match_original_epochs")
            clock_failures.append(f"robot_{robot}_startup_markers_do_not_prove_original_clock_origin")
        if np.any(trace["task_elapsed_ns"] != np.where(after, stamps - admission, -1)):
            errors.append("task_elapsed_marker_is_not_original_admission_clock")
            clock_failures.append(f"robot_{robot}_task_elapsed_marker_is_not_original_admission_clock")
        if np.any(trace["synchronous_control"] != 1):
            errors.append("startup_csv_is_not_synchronous")
        if np.any(trace["integrating"][before] != 0):
            errors.append("actual_motion_before_startup_admission")
        first_candidate = min(candidate_epochs[robot], default=None) if robot < len(candidate_epochs) else None
        own_publications = {source: row for (owner, source), row in publications.items() if owner == robot}
        first_publication = min(own_publications, default=None)
        own_applications = applications[robot] if robot < len(applications) else {}
        first_application = min(own_applications, default=None)
        result.update(first_candidate_source_ns=first_candidate, first_normal_publication_source_ns=first_publication,
                      first_actual_apply_source_ns=first_application)
        for actual, reason in ((first_candidate, "first_native_candidate_not_bound_to_startup_admission"),
                               (first_publication, "first_normal_publication_not_bound_to_startup_admission"),
                               (first_application, "first_actual_apply_source_not_bound_to_startup_admission")):
            if actual != admission:
                errors.append(reason)
        publication = own_publications.get(admission)
        if publication and (publication.get("topic") != "net_command"
                            or publication.get("frame_id") != f"amr_{robot}/base_link"):
            errors.append("first_normal_publication_coordinate_frame_or_topic_invalid")
        application = own_applications.get(admission)
        if application:
            apply_ns = application.get("apply_ns", -1)
            result["first_actual_apply_ns"] = apply_ns
            rows = trace[stamps == apply_ns]
            if (apply_ns < admission or len(rows) != 1 or rows["source_epoch_ns"][0] != admission
                    or rows["applied_ns"][0] != apply_ns):
                errors.append("first_actual_apply_not_bound_to_original_physics_epoch")
        prefix = trace[:index + 1]
        for key in ("left_ground_support", "right_ground_support"):
            if not np.isin(prefix[key], [0, 1]).all():
                errors.append("startup_wheel_support_marker_is_not_boolean")
        counts = columns(prefix, "ground_contacts body_contacts peer_contacts wall_contacts")
        if np.any(counts < 0) or np.any(counts != np.floor(counts)):
            errors.append("startup_contact_counts_are_invalid")
        supported = ((prefix["left_ground_support"] == 1) & (prefix["right_ground_support"] == 1)
                     & (prefix["ground_contacts"] >= 2))
        fault_free = ((prefix["body_contacts"] == 0) & (prefix["peer_contacts"] == 0)
                      & (prefix["wall_contacts"] == 0) & (abs(prefix["roll"]) < math.pi / 2)
                      & (abs(prefix["pitch"]) < math.pi / 2))
        eligible = rest[:index + 1] & supported & fault_free
        stable_since, stable = None, np.zeros(len(prefix), dtype=np.int64)
        for tick, okay in enumerate(eligible):
            if not okay:
                stable_since = None
            else:
                if stable_since is None:
                    stable_since = int(prefix["stamp_ns"][tick])
                stable[tick] = int(prefix["stamp_ns"][tick]) - stable_since
        if np.any(prefix["startup_stable_ns"] != stable):
            errors.append("startup_stable_marker_differs_from_reconstructed_physical_interval")
        if (np.any(trace["startup_stable_at_admission_ns"][before] != -1)
                or np.any(trace["startup_stable_at_admission_ns"][after] != stable[-1])):
            errors.append("startup_stable_at_admission_marker_is_not_original_interval")
        window_mask = prefix["stamp_ns"] >= admission - STARTUP_STABLE_NS
        window = prefix[window_mask]
        anchor_rows = prefix[prefix["stamp_ns"] == admission - STARTUP_STABLE_NS - STARTUP_STEP_NS]
        result.update(reconstructed_stable_ns=int(stable[-1]), admission_window_records=len(window),
                      admission_window_anchor_records=len(anchor_rows),
                      admission_window_first_ns=int(window["stamp_ns"][0]) if len(window) else None,
                      admission_window_last_ns=int(window["stamp_ns"][-1]) if len(window) else None,
                      admission_window_anchor_ns=int(anchor_rows["stamp_ns"][0]) if len(anchor_rows) else None)
        if (len(window) != 101 or len(anchor_rows) != 1 or stable[-1] < STARTUP_STABLE_NS
                or not eligible[-101:].all()):
            errors.append("startup_requires_101_supported_se3_increments_and_original_pose_anchor_spanning_100ms")
        if len(window):
            window_motion = motion[:index + 1][window_mask]
            window_raw = raw_relative[:index + 1][window_mask]
            result["admission_window_velocity"] = {
                "pose_linear_component_abs_max_mps": np.max(abs(window_motion[:, :3]), axis=0).tolist(),
                "pose_angular_component_abs_max_radps": np.max(abs(window_motion[:, 3:]), axis=0).tolist(),
                "raw_relative_linear_component_abs_max_mps": np.max(abs(window_raw[:, :3]), axis=0).tolist(),
                "raw_relative_angular_component_abs_max_radps": np.max(abs(window_raw[:, 3:]), axis=0).tolist(),
                "source_state_component_abs_max": np.max(abs(window_raw[:, [0, 5]]), axis=0).tolist(),
                "rim_speed_abs_max_mps": np.max(abs(rims[:index + 1][window_mask]), axis=0).tolist(),
                "linear_norm_max_mps": float(np.max(np.linalg.norm(window_motion[:, :3], axis=1))),
                "angular_norm_max_radps": float(np.max(np.linalg.norm(window_motion[:, 3:], axis=1))),
            }
    for robot, result in robot_results.items():
        result["passed"] = not result["failures"]
        startup_failures.extend({"robot_id": int(robot), "reason": reason} for reason in result["failures"])
    common = admissions[0] if len(admissions) == count and len(set(admissions)) == 1 else None
    if common is None:
        startup_failures.append({"reason": "startup_admission_is_not_common_to_complete_fleet"})
        clock_failures.append("task_clock_has_no_common_original_admission")
    first_observation = min(observations, default=None)
    if first_observation != common or common is None:
        startup_failures.append({"reason": "first_common_observation_not_bound_to_startup_admission"})
        clock_failures.append("first_common_observation_does_not_prove_original_clock_origin")
    elif observations[common].get("frame_id") != "world":
        startup_failures.append({"reason": "first_common_observation_coordinate_frame_invalid"})
    source_scene = manifest.get("configuration_source", {}).get("scenario", {})
    maximum = source_scene.get("max_time")
    if (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or maximum <= 0
            or manifest["config"]["scenario"].get("max_time") != maximum):
        maximum = None
        clock_failures.append("task_horizon_not_bound_to_original_positive_max_time")
    first_completions = {str(robot): min(completion_epochs[robot], default=None)
                         if robot < len(completion_epochs) else None for robot in range(count)}
    completed = all(source is not None for source in first_completions.values())
    completion = max(first_completions.values()) if completed else None
    last_physics = min(int(trace["stamp_ns"][-1]) for trace in traces) if (
        len(traces) == count and all(trace is not None and len(trace)
            and "stamp_ns" in (trace.dtype.names or ()) and np.isfinite(trace["stamp_ns"][-1])
            for trace in traces)) else None
    deadline = common + round(maximum * 1e9) if common is not None and maximum is not None else None
    if common is not None and any(source is not None and source < common for source in first_completions.values()):
        clock_failures.append("native_completion_precedes_original_admission")
    for robot in range(count):
        source = first_completions[str(robot)]
        if source is not None and (source not in observations
                or robot >= len(candidate_epochs) or source not in candidate_epochs[robot]):
            clock_failures.append(f"robot_{robot}_completion_has_no_original_common_observation_and_candidate")
    if completion is not None and (last_physics is None or completion > last_physics):
        clock_failures.append("native_completion_not_covered_by_complete_original_fleet_physics")
    if completion is not None and deadline is not None and completion > deadline:
        clock_failures.append("native_fleet_completion_after_original_task_deadline")
    if not completed and last_physics is not None and deadline is not None and last_physics > deadline:
        clock_failures.append("original_task_deadline_reached_without_fleet_completion")
    startup_passed, clock_passed = not startup_failures, not clock_failures
    return {"applicable": True, "status": "audited", "fixed_schema_2": fixed,
        "gates": {"native:startup_rest_and_common_admission": startup_passed,
                  "native:task_clock_from_original_admission": clock_passed},
        "startup": {"status": "passed" if startup_passed else "failed", "passed": startup_passed,
                    "common_admission_ns": common, "first_common_observation_ns": first_observation,
                    "robots": robot_results, "failures": startup_failures},
        "task_clock": {"status": "completed" if completed else "incomplete", "passed": clock_passed,
            "origin_ns": common, "original_max_time_s": maximum, "deadline_ns": deadline,
            "first_completion_source_ns_by_robot": first_completions, "fleet_completion_source_ns": completion,
            "last_complete_fleet_physics_ns": last_physics,
            "completion_elapsed_s": (completion - common) * 1e-9 if completion is not None and common is not None else None,
            "recorded_elapsed_s": (last_physics - common) * 1e-9 if last_physics is not None and common is not None else None,
            "failures": clock_failures}}


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def _rows(path, failures):
    path = Path(path)
    if not path.is_file():
        failures.append({"artifact": path.name, "reason": "missing_original_artifact"})
        return
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line, parse_constant=_reject_constant)
            except (ValueError, TypeError) as error:
                failures.append({"artifact": path.name, "line": line_number, "reason": str(error)})


def _percentiles(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "p99", "max"),
                    np.percentile(values, [50, 95, 99, 100]).tolist(), strict=True))


def timing_summary(rows, *, classify_sessions=True):
    """Keep all cold, warm and failed cycles in the original timing denominator."""
    rows = tuple(rows)
    result = {}
    for label, subset in (("all", rows), ("cold", [r for r in rows if r.get("cold_start")]),
                          ("warm", [r for r in rows if not r.get("cold_start")])):
        measured = controller_timing_summary(subset, expected_dmpc_control_hold_s=HOLD_S)
        full = [value for row in subset
                if (value := numeric_duration(row.get("full_online_chain_s"))) is not None
                and math.isfinite(value * 1000)]
        over = sum(value > HOLD_S for value in full)
        result[label] = {
            "cycles": len(subset), "complete_timing_samples": len(full),
            "missing_full_online_timing_samples": len(subset) - len(full),
            "timing_samples_valid": measured["valid"],
            "sample_counts": measured["sample_counts"],
            "dmpc_control_hold_summary": measured["dmpc_control_hold_summary"],
            "over_20ms": over,
            "over_20ms_fraction": over / len(subset) if full and len(full) == len(subset) else None,
            "over_20ms_fraction_of_measured_samples": over / len(full) if full else None,
            **measured["phases"],
        }
    result["timing_samples_valid"] = result["all"]["timing_samples_valid"]
    result["dmpc_control_hold_s"] = result["all"]["dmpc_control_hold_summary"]["values_s"]
    if classify_sessions:
        sessions = {}
        for row in rows:
            if (type(row.get("session_generation")) is int and row["session_generation"] > 0
                    and type(row.get("session_barrier_steady_ns")) is int and row["session_barrier_steady_ns"] >= 0):
                identity = f"{row['session_generation']}:{row['session_barrier_steady_ns']}"
                subset = sessions.setdefault(identity, [])
                subset.append({**row, "cold_start": len(subset) < 10})
        result["sessions"] = {identity: {"cold_definition": "first_ten_recorded_cycles_of_this_session",
            **timing_summary(subset, classify_sessions=False)} for identity, subset in sessions.items()}
    return result


def _roundoff(*vectors):
    return 128 * np.finfo(float).eps * max(1.0, *(float(np.max(np.abs(v))) for v in vectors))


def _same_state(first, second, tolerance):
    error = np.asarray(first) - np.asarray(second)
    error[2] = math.remainder(float(error[2]), 2 * math.pi)
    return bool(np.max(np.abs(error)) <= tolerance)


def audit_application_phase(application, terminal, candidate, robot, config, publication=None):
    """Bind phase-1 evidence to the original motion, plan and phase-2 hold."""
    source = candidate["source_epoch_ns"]
    apply = source + round((config.get("runtime", {}).get("dispatch_delay_s", 0.0) +
                            config["plant"].get("execution_delay", 0.0)) * 1e9)
    if not (publication and publication.get("robot_id") == robot and
            publication.get("source_epoch_ns") == source and publication.get("sequence") == source // PERIOD_NS + 1 and
            publication.get("qualified") is True and not publication.get("brake") and
            publication.get("not_before_ns") == publication.get("not_after_ns") == apply and
            publication.get("hold_until_ns") == apply + PERIOD_NS and
            publication.get("raw_control") == candidate["raw"] and publication.get("net") == candidate["net"] and
            publication.get("receipt_steady_ns") == candidate["receipt_steady_ns"] and
            candidate["receipt_steady_ns"] <= publication.get("publish_steady_ns", -1) <= candidate["publish_steady_ns"] and
            application.get("phase") == 1 and application.get("robot_id") == robot and
            application.get("source_epoch_ns") == source and application.get("sequence") == source // PERIOD_NS + 1 and
            application.get("valid") is True and application.get("complete") is False and
            not application.get("brake") and not application.get("watchdog") and not application.get("physical_fault") and
            application.get("planned_apply_ns") == apply and application.get("apply_ns") == apply and
            application.get("hold_until_ns") == apply + PERIOD_NS and
            source <= application.get("receipt_ns", -1) <= apply and
            application.get("raw_control") == candidate["raw"] and application.get("requested_net") == candidate["net"] and
            application.get("receipt_ns") == publication.get("receipt_ns") and
            application.get("publish_ns") == publication.get("publish_ns") and
            application.get("publish_steady_ns") == publication.get("publish_steady_ns") and
            all(application.get(field) == terminal.get(field) for field in (
                "source_epoch_ns", "sequence", "receipt_ns", "planned_apply_ns", "apply_ns", "hold_until_ns",
                "raw_control", "requested_net", "source_steady_ns", "publish_steady_ns",
                "command_receipt_steady_ns", "apply_steady_ns"))):
        return ["actual_application_phase_not_bound_to_original_command_plan_and_terminal_hold"]
    if any(packet.get("diagnostic_execution") and packet.get("diagnostic_original20ms_gate_passed") is not True
           for packet in (application, terminal)):
        return ["diagnostic_actual_hold_failed_original_source20ms_gate"]
    return []


def audit_actual_hold(report, candidate, observation, trace, drive, config):
    """Check command transport and retain measured drive residuals."""
    failures = []
    source = int(candidate["source_epoch_ns"])
    runtime = config.get("runtime", {})
    apply = source + round((runtime.get("dispatch_delay_s", 0.0) +
                            config["plant"].get("execution_delay", 0.0)) * 1e9)
    end = apply + PERIOD_NS
    raw, net = np.asarray(candidate["raw"]), np.asarray(candidate["net"])
    if not (report.get("source_epoch_ns") == source and report.get("sequence") == source // PERIOD_NS + 1
            and report.get("phase") == 2 and report.get("valid") is True and report.get("complete") is True
            and not report.get("brake") and not report.get("watchdog")
            and report.get("apply_ns") == apply and report.get("hold_end_ns") == end
            and report.get("hold_until_ns") == end
            and source <= report.get("receipt_ns", -1) <= apply
            and report.get("raw_control") == raw.tolist() and report.get("requested_net") == net.tolist()):
        failures.append("actual_source_apply_hold_or_original_command_mismatch")
    if not report.get("measurement_available") or report.get("measurement_gap"):
        failures.append("actual_apply_and_hold_end_states_unavailable")
    if report.get("physical_fault"):
        failures.append("actual_physical_fault")
    barrier = candidate.get("session_barrier_steady_ns", -1)
    if not (barrier >= 0 and candidate.get("session_generation", 0) > 0 and
            report.get("source_steady_ns", -1) >= barrier and
            report.get("publish_steady_ns", -1) >= report.get("source_steady_ns", -1)):
        failures.append("actual_command_source_or_publication_outside_active_session")
    begin_index, end_index = np.searchsorted(trace["stamp_ns"], [apply, end])
    if (begin_index >= len(trace) or end_index >= len(trace) or trace["stamp_ns"][begin_index] != apply or
            trace["stamp_ns"][end_index] != end or end_index - begin_index != 20):
        return failures + ["missing_complete_1ms_actual_hold"], None
    segment = trace[begin_index:end_index + 1]
    if any(name in trace.dtype.names and np.any(segment[name][1:] > 0)
           for name in ("body_contacts", "peer_contacts", "wall_contacts")):
        failures.append("actual_illegal_contact_in_held_physics")
    if any(name in trace.dtype.names and np.any(abs(segment[name][1:]) >= math.pi / 2)
           for name in ("roll", "pitch")):
        failures.append("actual_overturn_in_held_physics")
    shape = Rectangle(**config["common"]["shape"])
    poses = pose_envelope(segment, shape)[0]
    start = np.r_[poses[0], segment["v"][0], segment["omega"][0]]
    finish = np.r_[poses[-1], segment["v"][-1], segment["omega"][-1]]
    observed = np.asarray(observation, dtype=float)
    rounding = _roundoff(start, finish, observed)
    recorded_start, recorded_end = report.get("apply_state", []), report.get("end_state", [])
    if not (len(recorded_start) == 5 and len(recorded_end) == 5 and
            np.isfinite(recorded_start).all() and np.isfinite(recorded_end).all() and
            _same_state(recorded_start, start, rounding) and _same_state(recorded_end, finish, rounding)):
        failures.append("typed_apply_end_measurements_differ_from_direct_physics")
    physical_error = np.max(abs(np.diff(columns(segment, "v omega"), axis=0) / 0.001 - net), axis=0)
    declared_error = np.array([runtime.get("execution_net_error_v", drive.parameters.residual_v_bound),
                               runtime.get("execution_net_error_w", drive.parameters.residual_omega_bound)])
    declared_error = np.minimum(declared_error, drive.parameters.residual_bounds)
    if "measured_interval_source_ns" not in trace.dtype.names or not np.all(
            segment["measured_interval_source_ns"][1:] == source):
        failures.append("1ms_measured_NET_intervals_not_bound_to_original_source")
    expected_net = drive.net_acceleration(State(*observed), raw)
    if np.any(abs(expected_net - net) > _roundoff(expected_net, net)):
        failures.append("original_observation_raw_to_NET_mismatch")
    return failures, {"maximum_NET_error": physical_error.tolist(), "declared_NET_error": declared_error.tolist(),
                      "source_to_apply_s": (apply - source) * 1e-9, "actual_hold_s": HOLD_S}


def audit_peer_epochs(snapshots, candidate_kinds, full_candidates, publications, applications, terminals):
    """Compare every shared candidate and require full peers for issued motion.

    Original non-brake publications and phase-1/2 plant evidence impose the
    motion obligation independently of a diagnostic's brake/error flag. The
    original domain and complete application/hold guards qualify that evidence
    elsewhere in the audit. Only extra unissued brake/error candidates may
    differ in coverage without becoming a responsibility mismatch.
    """
    count = len(snapshots)
    epochs = [set(snapshot) for snapshot in snapshots]
    common = set.intersection(*epochs) if epochs else set()
    union = set.union(*epochs) if epochs else set()
    coverage_equal = bool(epochs) and all(epoch == epochs[0] for epoch in epochs[1:])
    issued = set().union(*publications, *applications, *terminals)
    mismatches, missing_issued, uncovered, coverage = [], [], [], {}
    for source in sorted(common):
        records = [snapshot[source] for snapshot in snapshots]
        different = [robot for robot, record in enumerate(records) if record != records[0]]
        if different:
            mismatches.append({"source_epoch_ns": source, "reference_robot_id": 0,
                               "different_robot_ids": different})
    for source in sorted(issued):
        missing = [robot for robot in range(count)
                   if source not in snapshots[robot] or source not in full_candidates[robot]]
        if missing:
            missing_issued.append({"source_epoch_ns": source, "missing_robot_ids": missing})
    for robot, available in enumerate(epochs):
        extras = available - common
        braking, errors, nonexempt = [], [], []
        for source in sorted(extras):
            kind = candidate_kinds[robot][source]
            if source not in issued and kind["command_brake"] is True:
                braking.append(source)
            elif source not in issued and kind["error"]:
                errors.append(source)
            else:
                nonexempt.append(source)
                uncovered.append({"robot_id": robot, "source_epoch_ns": source,
                                  "reason": "missing_peer_for_issued_or_nonbraking_candidate"})
        coverage[str(robot)] = {
            "candidate_epoch_count": len(available),
            "missing_candidate_epochs_ns": sorted(union - available),
            "extra_unissued_brake_epochs_ns": braking,
            "extra_unissued_error_epochs_ns": errors,
            "extra_nonexempt_epochs_ns": nonexempt,
        }
    return {
        "scope": "All common recorded candidate values; full peer candidates for every original normal publication or actual phase-1/2 source; unissued brake/error coverage retained separately",
        "passed": bool(snapshots) and not (mismatches or missing_issued or uncovered),
        "peer_all_candidate_epoch_coverage_equal": coverage_equal,
        "compared_common_candidate_epochs_ns": sorted(common),
        "common_candidate_semantics_equal": not mismatches,
        "common_semantic_mismatches": mismatches,
        "normal_publication_epochs_ns": {str(robot): sorted(values) for robot, values in enumerate(publications)},
        "actual_application_epochs_ns": {str(robot): sorted(values) for robot, values in enumerate(applications)},
        "actual_terminal_epochs_ns": {str(robot): sorted(values) for robot, values in enumerate(terminals)},
        "issued_epoch_missing_full_peers": missing_issued,
        "coverage_difference": coverage,
        "nonexempt_coverage_failures": uncovered,
    }


def actual_applied_requests(reports):
    """Slew memory comes from actual NET applications, independently of PRE proof."""
    return {report["source_epoch_ns"]: report["requested_net"] for report in reports
            if (not report.get("brake") and not report.get("watchdog") and
                (report.get("phase") == 1 or report.get("phase") == 2 and report.get("complete")) and
                report.get("apply_ns") == report.get("source_epoch_ns") and
                report.get("apply_reference_reset_observed"))}


def audit_native_execution(directory, *, write=True):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if not is_native_manifest(manifest):
        raise ValueError("The native execution audit requires a native implementation manifest")
    config = manifest["config"]
    count = len(config["scenario"]["initial_states"])
    failures, record_files = [], set()
    gates = {key: True for key in NATIVE_VALIDATION_GATES}
    gates["native:raw_artifacts_complete"] = (
        manifest.get("task_guidance_implementation") == IMPLEMENTATION
        and manifest.get("exact_F1_plant_authority") is False
    )
    observations, commands, recording_declarations = {}, {}, []
    for row in _rows(directory / "telemetry.jsonl", failures):
        if row.get("kind") == "observation":
            source = row["stamp_ns"]
            if source in observations:
                failures.append({"source_epoch_ns": source, "reason": "duplicate_shared_observation"})
            observations[source] = row
        elif row.get("kind") == "command" and not row.get("brake"):
            key = (row["robot_id"], row["source_epoch_ns"])
            if key in commands:
                failures.append({"source_epoch_ns": key[1], "robot_id": key[0], "reason": "duplicate_motion_publication"})
            commands[key] = row
        elif row.get("kind") == "recording_readiness":
            recording_declarations.append(row)
    candidates, snapshots, history, timing, execution, all_terminals = [], [], [], {}, {}, []
    startup_traces, startup_applications, startup_completions, recording_candidates = [], [], [], []
    candidate_kinds, publication_epochs, application_epochs, terminal_epochs = [], [], [], []
    method = config.get("method", {})
    full_pair_contract = (method.get("name", "").startswith(("full_local_static", "full_pair_continuation"))
                          or method.get("pair_braking_continuation") is True)
    certificate_context = NativeFullCertificateAudit(config) if full_pair_contract else None
    applied_requests = [actual_applied_requests(_rows(directory / f"amr_{robot}_execution.jsonl", []))
                        for robot in range(count)]
    first_source = min(observations) if observations else None
    tolerance = config["common"].get("qp", {}).get("feasibility_tolerance", 1e-9)
    for robot in range(count):
        local, source_records, kinds, metrics = {}, {}, {}, []
        local_events = {}
        event_types, event_reasons = Counter(), Counter()
        node_path = directory / f"amr_{robot}_native_control.jsonl"
        event_path = directory / f"amr_{robot}_native_execution.jsonl"
        report_path = directory / f"amr_{robot}_execution.jsonl"
        status_path = directory / f"amr_{robot}_controller_status.json"
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        configuration_version, binding_failure = model_binding(status, config, manifest.get("configuration_source"))
        if binding_failure:
            gates["native:raw_artifacts_complete"] = False
            failures.append({"robot_id": robot, "reason": binding_failure})
        certificate_checks = []
        for row in _rows(node_path, failures):
            gates["native:raw_artifacts_complete"] &= row.get("backend") == IMPLEMENTATION
            source = row["source_epoch_ns"]
            if source in kinds:
                failures.append({"robot_id": robot, "source_epoch_ns": source, "reason": "duplicate_native_control_epoch"})
                gates["native:cycle_and_event_accounting"] = False
            kinds[source] = {"command_brake": row.get("command_brake") is True,
                             "error": bool(row.get("error"))}
            semantic = {key: row.get(key) for key in ("robots", "pairs", "qualified", "history_input_epoch",
                        "history_pending_epoch", "effective_modes", "effective_references", "effective_priorities",
                        "source_states", "configuration_version", "history_input_entries", "history_pending_entries",
                        "history_status", "history_context_accepted")}
            source_records[source] = semantic
            published_motion = (robot, source) in commands
            robots = row.get("robots", [])
            if len(robots) == count:
                gates["native:raw_artifacts_complete"] &= row.get("task_policy_implementation") == IMPLEMENTATION
                own = robots[robot]
                control = np.asarray(own["raw_control"])
                lower, upper = np.asarray(own["input_box_lower"]), np.asarray(own["input_box_upper"])
                box_pass = bool(np.isfinite(control).all() and np.all(control >= lower - tolerance)
                                and np.all(control <= upper + tolerance))
                rows = own.get("rows", [])
                residuals = [float(np.dot(r["normal"], control) + r["offset"]) for r in rows]
                domain_pass = bool(box_pass and own.get("algebraic_feasible") and own.get("execution_qualified")
                                   and own.get("tier") == 1 and own.get("maximum_slack") == 0
                                   and all(v >= -tolerance for v in residuals))
                if certificate_context is not None:
                    observation = observations.get(source)
                    common_states = (np.reshape(observation["states"], (count, 5)).tolist()
                                     if observation else None)
                    previous_source = source - PERIOD_NS
                    previous_applied = ([[0.0, 0.0]] * count if source == first_source else
                        [requests[previous_source] for requests in applied_requests]
                        if all(previous_source in requests for requests in applied_requests) else None)
                    certificate_check = certificate_context.audit(row, shared_states=common_states,
                        configuration_version=configuration_version, previous_applied=previous_applied)
                    certificate_checks.append({"source_epoch_ns": source, "command_brake": row.get("command_brake", True),
                                               **certificate_check})
                    domain_pass &= bool(own.get("coverage_complete") and certificate_check["passed"])
                    if (published_motion or not row.get("command_brake")) and not certificate_check["passed"]:
                        gates["native:full_pair_certificate_and_prefix_reconstructed"] = False
                        failures.append({"robot_id": robot, "source_epoch_ns": source,
                                         "reason": certificate_check["failures"]})
                if (published_motion or not row.get("command_brake")) and not domain_pass:
                    gates["native:published_original_domain"] = False
                    failures.append({"robot_id": robot, "source_epoch_ns": source, "reason": "published_control_outside_original_full_rows_or_input_box"})
                local[source] = {"source_epoch_ns": source, "raw": own["raw_control"], "net": own["net_control"],
                                 "history_input_epoch": row.get("pair_continuation_history_input_epoch", -1),
                                 "history_status": row.get("history_status"),
                                 "history_context_accepted": row.get("history_context_accepted"),
                                 "history_input_entries": row.get("history_input_entries", []),
                                 "history_pending_epoch": row.get("history_pending_epoch", -1),
                                 "history_pending_entries": row.get("history_pending_entries", []),
                                 "configuration_version": row.get("configuration_version"),
                                 "session_generation": row.get("session_generation", 0),
                                 "session_barrier_steady_ns": row.get("session_barrier_steady_ns", -1),
                                 "receipt_steady_ns": row.get("receipt_steady_ns", -1),
                                 "publish_steady_ns": row.get("publish_steady_ns", -1),
                                 "receipt_to_command_s": row.get("receipt_to_command_s"),
                                 "command_brake": row.get("command_brake", True), "domain_pass": domain_pass}
            metrics.append({key: value for key, value in row.items() if key not in ("robots", "pairs")})
        for row in _rows(event_path, failures):
            event_types[row.get("history_event", "missing_event_type")] += 1
            if row.get("history_failure_reason"):
                event_reasons[row["history_failure_reason"]] += 1
            key = row["source_epoch_ns"]
            if row.get("history_event") == "actual_complete_fleet_hold":
                if key in local_events:
                    gates["native:cycle_and_event_accounting"] = False
                local_events[key] = row
        event_count = sum(1 for _ in _rows(event_path, []))
        control_accounting = bool(metrics and [r.get("cycle_index") for r in metrics] == list(range(1, len(metrics) + 1))
            and status.get("cycles") == len(metrics) and status.get("unpublished_metrics") == 0
            and status.get("missing_control_frames", 0) == 0)
        accounting = bool(control_accounting and status.get("missing_execution_events") == 0
            and status.get("unpublished_execution_events") == 0 and status.get("published_execution_events") == event_count)
        gates["native:cycle_and_event_accounting"] &= accounting
        timing[str(robot)] = timing_summary(metrics)
        timing[str(robot)]["normal_publication_cycles"] = timing_summary([
            row for row in metrics if (robot, row["source_epoch_ns"]) in commands
        ])
        timing[str(robot)]["brake_only_cycles"] = timing_summary([
            row for row in metrics if (robot, row["source_epoch_ns"]) not in commands
            and row.get("command_brake") is True
        ])
        timing[str(robot)]["unpublished_or_unknown_cycles"] = timing_summary([
            row for row in metrics if (robot, row["source_epoch_ns"]) not in commands
            and row.get("command_brake") is not True
        ])
        recording_candidates.append(metrics)
        full = timing[str(robot)]["all"]
        full["native_control_record_coverage_complete"] = control_accounting
        full["node_declared_control_cycles"] = status.get("cycles")
        if not control_accounting:
            full["over_20ms_fraction"] = None
        gates["native:full_online_p99_within_20ms"] &= bool(control_accounting and full["timing_samples_valid"]
            and full["complete_timing_samples"] == len(metrics)
            and full["full_online_chain_ms"] and full["full_online_chain_ms"]["p99"] <= 20)
        if not full["timing_samples_valid"]:
            failures.append({"robot_id": robot, "reason": "native_complete_timing_samples_invalid",
                "invalid_fields": {field: counts["invalid_samples"] for field, counts in full["sample_counts"].items()
                                   if counts["invalid_samples"]},
                "invalid_dmpc_control_holds": full["dmpc_control_hold_summary"]["invalid_samples"]})
        candidates.append(local); snapshots.append(source_records); history.append(local_events)
        candidate_kinds.append(kinds)
        terminals, applied, phases = {}, {}, Counter()
        for row in _rows(report_path, failures):
            phases[str(row.get("phase"))] += 1
            if row.get("robot_id") != robot:
                gates["native:actual_apply_hold_contract"] = False
            if row.get("phase") in (1, 2):
                target = applied if row["phase"] == 1 else terminals
                source = row["source_epoch_ns"]
                if source in target:
                    gates["native:actual_apply_hold_contract"] = False
                target[source] = row
        try:
            trace = load_physics(directory / f"amr_{robot}_physics.csv")
        except (ValueError, OSError) as error:
            trace = None
            gates["native:physical_fault_records"] = False
            failures.append({"robot_id": robot, "reason": str(error)})
        startup_traces.append(trace)
        startup_applications.append(applied)
        startup_completions.append({row["source_epoch_ns"] for row in metrics if row.get("mission_complete")})
        drive_values = dict(config["common"].get("drive", {}))
        overrides = config["scenario"].get("drive_overrides", [None] * count)[robot]
        drive_values.update(overrides or {})
        drive = DifferentialDrive(DriveParameters(**drive_values))
        holds, wall_timings, source_spans = [], [], []
        for source, application in applied.items():
            errors = []
            candidate = local.get(source)
            observation = observations.get(source)
            terminal = terminals.get(source)
            if candidate is None or observation is None or terminal is None or trace is None:
                errors.append("missing_candidate_observation_or_terminal_actual_hold")
            else:
                observed = np.reshape(observation["states"], (count, 5))[robot]
                errors, result = audit_actual_hold(terminal, candidate, observed, trace, drive, config)
                publication = commands.get((robot, source))
                errors.extend(audit_application_phase(application, terminal, candidate, robot, config, publication))
                if (publication is None or publication.get("raw_control") != candidate["raw"] or
                        publication.get("net") != candidate["net"] or not publication.get("qualified")):
                    errors.append("original_qualified_motion_publication_missing_or_mismatched")
                event = local_events.get(source)
                if not event or event.get("history_committed") is not True:
                    errors.append("actual_complete_hold_not_committed_by_original_execution_qualification")
                    gates["native:history_from_complete_actual_holds"] = False
                elif full_pair_contract and not (candidate["domain_pass"] and
                        event.get("pair_history_committed") is True and
                        event.get("history_target_epoch_ns") == candidate["history_pending_epoch"] == source + PERIOD_NS and
                        event.get("history_configuration_version") == candidate["configuration_version"] == configuration_version and
                        event.get("history_axes") == candidate["history_pending_entries"] and
                        event.get("session_generation") == candidate["session_generation"] and
                        event.get("session_barrier_steady_ns") == candidate["session_barrier_steady_ns"]):
                    errors.append("actual_history_not_bound_to_original_model_target_and_complete_pair_axes")
                    gates["native:history_from_complete_actual_holds"] = False
                wall = [application.get("source_steady_ns", -1), candidate["receipt_steady_ns"],
                        application.get("publish_steady_ns", -1), application.get("command_receipt_steady_ns", -1),
                        application.get("apply_steady_ns", -1), terminal.get("hold_end_steady_ns", -1)]
                publish_return = candidate["publish_steady_ns"]
                if not (all(type(value) is int and value >= 0 for value in wall)
                        and all(a <= b for a, b in zip(wall, wall[1:]))
                        and type(publish_return) is int and publish_return >= wall[2]):
                    gates["native:same_host_timing_covered"] = False
                    errors.append("source_receipt_publish_apply_hold_wall_order_invalid")
                else:
                    wall_timings.append([(wall[k + 1] - wall[k]) * 1e-6 for k in range(5)])
                    online_work = numeric_duration(candidate.get("receipt_to_command_s"))
                    if online_work is None or not math.isfinite(online_work * 1000):
                        gates["native:same_host_timing_covered"] = False
                        errors.append("native_receipt_to_online_end_timing_unavailable")
                    else:
                        source_spans.append([(wall[2] - wall[0]) * 1e-6,
                            (candidate["publish_steady_ns"] - wall[0]) * 1e-6,
                            (candidate["receipt_steady_ns"] - wall[0]) * 1e-6 + online_work * 1000,
                            (wall[4] - wall[0]) * 1e-6, (wall[5] - wall[0]) * 1e-6])
                    if (config.get("runtime", {}).get("execution_protocol") == "synchronous"
                            and wall[4] - wall[0] > PERIOD_NS):
                        errors.append("synchronous_20ms_actual_apply_deadline_exceeded")
                holds.append({"source_epoch_ns": source, "passed": not errors, "failures": errors, "measurements": result})
            if errors:
                gates["native:actual_apply_hold_contract"] = False
                failures.append({"robot_id": robot, "source_epoch_ns": source, "reason": errors})
        expected_sources = {source for r, source in commands if r == robot}
        publication_epochs.append(expected_sources)
        application_epochs.append(set(applied))
        terminal_epochs.append(set(terminals))
        if expected_sources != set(applied) or not applied:
            gates["native:actual_apply_hold_contract"] = False
            failures.append({"robot_id": robot, "reason": "published_motion_and_actual_apply_sources_differ",
                             "published_only": sorted(expected_sources - set(applied)), "applied_only": sorted(set(applied) - expected_sources)})
        if not wall_timings or len(wall_timings) != len(applied) or len(source_spans) != len(applied):
            gates["native:same_host_timing_covered"] = False
            failures.append({"robot_id": robot, "reason": "same_host_timing_samples_do_not_cover_all_actual_applications",
                "actual_apply_commands": len(applied), "complete_wall_interval_samples": len(wall_timings),
                "complete_source_span_samples": len(source_spans)})
        for source, event in local_events.items():
            if event.get("history_committed") and (source not in terminals or not terminals[source].get("complete")
                    or not any(h["source_epoch_ns"] == source and h["passed"] for h in holds)):
                gates["native:history_from_complete_actual_holds"] = False
        for source, candidate in local.items():
            previous = source - PERIOD_NS
            if candidate["history_input_epoch"] >= 0:
                prior = local_events.get(previous)
                if not (candidate["history_input_epoch"] == source and prior and prior.get("history_committed")
                        and terminals.get(previous, {}).get("hold_end_ns", source + 1) <= source):
                    gates["native:history_from_complete_actual_holds"] = False
                    failures.append({"robot_id": robot, "source_epoch_ns": source, "reason": "history_not_bound_to_prior_complete_actual_endpoint_epoch"})
                elif full_pair_contract and not (prior.get("pair_history_committed") is True and
                        prior.get("history_target_epoch_ns") == source and
                        prior.get("history_configuration_version") == candidate["configuration_version"] == configuration_version and
                        prior.get("history_axes") == candidate["history_input_entries"] and
                        prior.get("session_generation") == candidate["session_generation"] and
                        prior.get("session_barrier_steady_ns") == candidate["session_barrier_steady_ns"] and
                        candidate["history_status"] == "accepted_previous_epoch" and
                        candidate["history_context_accepted"] is True):
                    gates["native:history_from_complete_actual_holds"] = False
                    failures.append({"robot_id": robot, "source_epoch_ns": source,
                                     "reason": "continuation_input_not_exact_prior_committed_model_target_and_axes"})
            elif full_pair_contract and not candidate["command_brake"] and (
                    candidate["history_input_entries"] or candidate["history_status"] != "initial"
                    or candidate["history_context_accepted"] is not True):
                gates["native:history_from_complete_actual_holds"] = False
                failures.append({"robot_id": robot, "source_epoch_ns": source,
                                 "reason": "unbound_history_used_by_native_motion_candidate"})
        physical = {}
        if trace is not None:
            required = {"body_contacts", "peer_contacts", "wall_contacts", "roll", "pitch", "fault_code",
                        "wheel_saturated_l", "wheel_saturated_r", "slip_l", "slip_r"}
            gates["native:physical_fault_records"] &= required.issubset(trace.dtype.names)
            for key in required.intersection(trace.dtype.names):
                physical[key + "_maximum"] = float(np.max(abs(trace[key])))
        execution[str(robot)] = {"apply_commands": len(applied), "actual_holds": len(terminals),
            "passed_holds": sum(h["passed"] for h in holds), "phase_counts": dict(phases), "holds": holds,
            "history_committed": sum(r.get("history_committed", False) for r in local_events.values()),
            "history_rejected": sum(not r.get("history_committed", False) for r in local_events.values()),
            "execution_event_types": dict(event_types), "execution_failure_reasons": dict(event_reasons),
            "control_cycles": len(metrics),
            "completion_source_epoch_ns": next((r["source_epoch_ns"] for r in metrics
                                                  if r.get("mission_complete")), None),
            "tier2_cycles": sum(r.get("tier") == 2 for r in metrics),
            "maximum_safety_slack": max((r["slack"] for r in metrics
                                           if isinstance(r.get("slack"), (int, float))), default=None),
            "command_brake_cycles": sum(r.get("command_brake", False) for r in metrics),
            "controller_fault_reasons": dict(Counter(r.get("fault_reason", "unspecified") for r in metrics)),
            "wall_intervals_ms": {name: _percentiles([row[k] for row in wall_timings]) for k, name in enumerate(
                ("source_to_node_receipt", "node_receipt_to_publish", "publish_to_plugin_receipt", "receipt_to_apply", "apply_to_hold_end"))},
            "source_end_to_end_ms": {name: {"complete_same_host_samples": len(source_spans),
                "actual_apply_commands": len(applied), "missing_same_host_samples": len(applied) - len(source_spans),
                "percentiles": _percentiles([row[k] for row in source_spans]),
                "over_20ms": sum(row[k] > 20 for row in source_spans),
                "over_20ms_fraction": (sum(row[k] > 20 for row in source_spans) / len(applied)
                                       if source_spans and len(source_spans) == len(applied) else None),
                "over_20ms_fraction_of_measured_samples": (sum(row[k] > 20 for row in source_spans) / len(source_spans)
                                                           if source_spans else None),
                "scope": ("original_plugin_source_to_node_receipt_plus_measured_receipt_to_callback_end; upstream_work_is_not_added"
                          if name == "source_to_online_end" else
                          "direct_original_plugin_source_steady_to_actual_" + name.removeprefix("source_to_")),
                "twenty_ms_is_apply_deadline": name == "source_to_apply" and
                    config.get("runtime", {}).get("execution_protocol") == "synchronous"}
                for k, name in enumerate(("source_to_publish_start", "source_to_publish_return", "source_to_online_end",
                                          "source_to_apply", "source_to_hold_end"))},
            "physical": physical}
        execution[str(robot)]["full_pair_certificate_audit"] = {
            "applicable": full_pair_contract, "candidate_cycles": len(certificate_checks),
            "passed_candidate_cycles": sum(check["passed"] for check in certificate_checks),
            "motion_cycles": sum(not check["command_brake"] for check in certificate_checks),
            "passed_motion_cycles": sum(check["passed"] and not check["command_brake"] for check in certificate_checks),
            "checks": certificate_checks,
        }
        all_terminals.append(terminals)
        for path in (node_path, event_path, report_path, status_path, directory / f"amr_{robot}_physics.csv"):
            if path.is_file():
                record_files.add(path.name)
    peer = audit_peer_epochs(snapshots, candidate_kinds, [set(local) for local in candidates],
                             publication_epochs, application_epochs, terminal_epochs)
    gates["native:peer_epoch_and_responsibility_consistent"] = peer["passed"]
    if not peer["passed"]:
        failures.append({"reason": "peer_candidate_semantics_or_issued_epoch_coverage_inconsistent",
                         "common_semantic_mismatches": peer["common_semantic_mismatches"],
                         "issued_epoch_missing_full_peers": peer["issued_epoch_missing_full_peers"],
                         "nonexempt_coverage_failures": peer["nonexempt_coverage_failures"]})
    for source in set().union(*(set(events) for events in history)):
        flags = [events.get(source, {}).get("history_committed") for events in history]
        if any(flag is True for flag in flags) and flags != [True] * count:
            gates["native:history_from_complete_actual_holds"] = False
        if full_pair_contract and flags == [True] * count:
            entries = [events[source].get("history_axes") for events in history]
            bindings = [(events[source].get("pair_history_committed"), events[source].get("history_target_epoch_ns"),
                         events[source].get("history_configuration_version")) for events in history]
            endpoints = [terminals.get(source) for terminals in all_terminals]
            if (any(axes != entries[0] for axes in entries[1:]) or any(binding != bindings[0] for binding in bindings[1:])
                    or not all(endpoint and endpoint.get("complete") for endpoint in endpoints)):
                gates["native:history_from_complete_actual_holds"] = False
                failures.append({"source_epoch_ns": source, "reason": "fleet_history_model_target_axes_or_actual_endpoint_inconsistent"})
    for name in ("manifest.json", "telemetry.jsonl"):
        path = directory / name
        if path.is_file():
            record_files.add(name)
    expected_artifacts = 5 * count + 2
    gates["native:raw_artifacts_complete"] &= len(record_files) == expected_artifacts and not any("artifact" in failure for failure in failures)
    startup_clock = audit_startup_clock(manifest, startup_traces, [set(kinds) for kinds in candidate_kinds],
                                      observations, commands, startup_applications, startup_completions)
    gates.update(startup_clock["gates"])
    recording = audit_recording_readiness(directory, manifest, recording_candidates, recording_declarations,
                                         publications=commands)
    if recording is not None:
        gates["native:raw_artifacts_complete"] &= recording["passed"]
        if startup_clock["applicable"]:
            gates["native:startup_rest_and_common_admission"] &= recording["passed"]
        failures.extend({"recording_audit": True, **failure} for failure in recording["failures"])
    if startup_clock["applicable"]:
        failures.extend({"startup_audit": True, **failure} for failure in startup_clock["startup"]["failures"])
        failures.extend({"task_clock_audit": True, "reason": failure} for failure in startup_clock["task_clock"]["failures"])
    report = {"schema_version": 1, "implementation": IMPLEMENTATION, "robot_count": count,
              "gates": gates, "passed": all(gates.values()), "timing": timing, "execution": execution,
              "failures": failures, "record_files": sorted(record_files),
              "peer_all_candidate_epoch_coverage_equal": peer["peer_all_candidate_epoch_coverage_equal"],
              "peer_epoch_diagnostics": peer,
              "startup_and_task_clock": startup_clock,
              "timing_scope": "All native decode/C++ guidance/geometry/constraints/responsibility/QP/qualification/publish cycles, including failures; upstream source work counted once; recorded normal publications, explicit brake-only and unpublished/unknown cycles split, actual OCP replans only",
              "roundoff": "128 binary64 epsilon times the original state/quantity scale; original QP feasibility tolerance unchanged",
              "online_deadline_s": HOLD_S, "physical_hold_s": HOLD_S,
              "full_pair_audit_applicable": full_pair_contract,
              "pair_certificate_acceptance": {"minimum_cycle_gap_m": -1e-12,
                  "minimum_endpoint_h_m": -1e-12, "minimum_endpoint_allocation_residual_mps2": -2e-12 / HOLD_S**2,
                  "redundancy_guard": "Original prefix only; 32 binary64 epsilon times original support scale",
                  "shared_witness_residual": "Original 2e-13 times the raw affine row scale",
                  "coefficient_comparison": "128 binary64 epsilon times quantity scale; guard uses its own nonzero scale"},
              "independent_physical_clearance_required_m": 0.02}
    if recording is not None:
        report["recording_readiness_audit"] = recording
    if write:
        (directory / "native_execution_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
