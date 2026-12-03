"""Metadata-only recorder allowlists; direct PlantSample geometry is excluded."""


def _scalar_fields(message, fields):
    return {key: getattr(message, key, default) for key, default in fields}


def _pairs(message, fields):
    return {key: list(getattr(message, key, (0.0, 0.0))) for key in fields}


def planner_record(message):
    """Transport provenance only; a recorded token supplies no plan or grant."""
    return _scalar_fields(message, (
        ("planner_command", False), ("planner_identity_schema_version", 0), ("planner_fleet_count", 0),
        ("planner_configuration_version", 0), ("planner_owner_session_generation", 0), ("planner_owner_session_barrier_steady_ns", -1),
        ("planner_job", 0), ("planner_phase_origin_ns", -1), ("planner_planning_source_ns", -1),
        ("planner_target_activation_ns", -1), ("planner_valid_until_ns", -1), ("planner_source_steady_ns", -1),
        ("planner_enqueued_steady_ns", -1), ("planner_worker_begin_steady_ns", -1), ("planner_worker_end_steady_ns", -1),
        ("planner_result_ready_steady_ns", -1), ("planner_deadline_steady_ns", -1), ("planner_jointly_ready", False),
        ("diagnostic_execution", False),
    ))


def plant_metadata_record(message):
    stamp = message.header.stamp
    return {
        "stamp_ns": stamp.sec * 1_000_000_000 + stamp.nanosec,
        "frame_id": message.header.frame_id,
        **_scalar_fields(message, (
            ("robot_id", 0), ("fleet_count", 0), ("execution_scope", 0),
            ("actuator_metadata_schema_version", 0), ("plant_model_version", 0),
            ("session_generation", 0), ("sample_steady_ns", -1), ("source_steady_ns", -1),
            ("session_barrier_steady_ns", -1), ("memory_phase", 0), ("memory_valid", False),
            ("memory_last_force_epoch_ns", -1), ("next_force_epoch_ns", -1), ("next_force_dt_ns", 0),
            ("reference_pre_valid", False), ("reference_pre_phase", 0), ("reference_pre_epoch_ns", -1),
            ("last_command_sequence", 0), ("last_command_source_epoch_ns", -1),
            ("motor_time_constant_s", 0.0), ("next_iir_beta", 0.0), ("assembled_mass_kg", 0.0),
            ("assembled_yaw_inertia_kg_m2", 0.0), ("wheel_radius_m", 0.0), ("wheel_separation_m", 0.0),
            ("calibration_session_id", ""), ("calibration_profile_id", ""),
            ("independent_gain_supported", False), ("pointwise_supported", False), ("finite_supported", False),
            ("physical_fault", False), ("measurement_gap", False),
        )),
        **_pairs(message, (
            "motor_memory_pre_nm", "servo_reference_pre", "last_desired_torque_nm", "last_joint_torque_nm",
            "last_raw_request", "last_unclipped_raw_request", "last_raw_saturated", "last_wheel_saturated",
            "wheel_effort_limit_nm",
        )),
    }


def command_metadata_record(message):
    return {
        **planner_record(message),
        **_scalar_fields(message, (
            ("execution_scope", 0), ("plant_model_version", 0), ("plant_session_generation", 0),
            ("source_plant_epoch_ns", -1), ("source_memory_last_force_epoch_ns", -1), ("source_memory_phase", 0),
            ("source_actuator_metadata_present", False), ("source_actuator_metadata_schema_version", 0),
            ("source_session_barrier_steady_ns", -1), ("source_reference_pre_valid", False),
            ("source_reference_pre_phase", 0), ("source_reference_pre_epoch_ns", -1),
            ("source_last_command_sequence", 0), ("source_last_command_source_epoch_ns", -1),
            ("calibration_session_id", ""), ("calibration_profile_id", ""),
        )),
        **_pairs(message, ("source_motor_memory_pre_nm", "source_servo_reference_pre")),
    }


def report_metadata_record(message):
    return {
        **planner_record(message),
        **_scalar_fields(message, (
            ("planner_gate_checked", False), ("planner_gate_accepted", False), ("planner_gate_epoch_ns", -1), ("planner_gate_code", 0),
            ("diagnostic_same_epoch_apply", False), ("diagnostic_original20ms_gate_passed", False),
            ("diagnostic_source20ms_missed", False), ("diagnostic_gate_wall_wait_s", 0.0), ("diagnostic_gate_code", 0),
        )),
        **_scalar_fields(message, (
            ("execution_scope", 0), ("original_qualified", False), ("plant_model_version", 0),
            ("plant_session_generation", 0), ("calibration_session_id", ""), ("calibration_profile_id", ""),
            ("source_actuator_metadata_present", False), ("source_actuator_metadata_bound", False),
            ("source_memory_phase", 0), ("source_memory_last_force_epoch_ns", -1),
            ("source_reference_pre_valid", False), ("source_reference_pre_phase", 0), ("source_reference_pre_epoch_ns", -1),
            ("apply_memory_valid", False), ("apply_memory_phase", 0), ("apply_memory_last_force_epoch_ns", -1),
            ("apply_reference_pre_valid", False), ("apply_reference_pre_phase", 0), ("apply_reference_pre_epoch_ns", -1),
            ("source_apply_memory_bound", False), ("source_apply_reference_pre_equal", False),
            ("apply_reference_reset_observed", False), ("actuator_model_version_present", False),
            ("independent_gain_supported", False), ("pointwise_supported", False), ("finite_supported", False),
        )),
        **_pairs(message, (
            "source_motor_memory_pre_nm", "source_servo_reference_pre", "apply_motor_memory_pre_nm",
            "apply_servo_reference_pre", "apply_servo_reference_initial",
        )),
    }
