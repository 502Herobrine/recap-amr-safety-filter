"""Fixed C01 profile compiler; no ROS, simulation, fitting or authority grant."""

from __future__ import annotations

import importlib.util
import json
import math
import uuid
from copy import deepcopy
from pathlib import Path

FIT_SEEDS = (3111, 3112, 3113)
CONFIRM_SEEDS = (4111, 4112, 4113)
AMPLITUDES = ((0.02, 0.05, 0.08), (0.01, 0.03, 0.05))
SCOPE = "stage3_C01_calibration_only_v1"


def file_record(path):
    return {"path": str(Path(path).resolve(strict=True))}


def read_plan(path):
    binding = file_record(path)
    plan = json.loads(Path(path).read_text())
    common = plan["probe_common"]
    preserved = plan["preserved_parameters"]
    confirmation_seeds = tuple(common["confirmation_seeds"])
    if (tuple(common["fit_seeds"]) != FIT_SEEDS or not valid_confirmation_seeds(confirmation_seeds)
            or preserved["motor_time_constant_s"] != 0.02 or preserved["wheel_effort_limit_Nm"] != [20, 20]
            or preserved["raw_v_bounds"] != [-1.8, 1.8] or preserved["raw_omega_bounds"] != [-1.3, 1.3]
            or preserved["watchdog_s"] != 0.12 or preserved["online_deadline_s"] != 0.02
            or preserved["world_width_m"] != 1.38 or preserved["world_x_limits_m"] != [-4, 4]
            or common["profile_simulation_horizon_s"] != 5 or common["precondition_timeout_s"] != 3):
        raise ValueError("Unsupported physical/calibration protocol")
    return plan, binding


def valid_confirmation_seeds(seeds):
    return (len(seeds) == 3 and all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds)
            and len(set(seeds)) == 3 and not set(seeds).intersection(FIT_SEEDS))


def all_profiles(*, confirmation_seeds=CONFIRM_SEEDS):
    if not valid_confirmation_seeds(confirmation_seeds):
        raise ValueError("Confirmation requires three distinct declared seeds separate from fit")
    profiles = []
    for phase, seeds in (("fit", FIT_SEEDS), ("confirm", confirmation_seeds)):
        for seed in seeds:
            for robot in (0, 1):
                for axis, amplitudes in enumerate(AMPLITUDES):
                    for amplitude in amplitudes:
                        for sign in (-1, 1):
                            name = "v" if axis == 0 else "w"
                            direction = "neg" if sign < 0 else "pos"
                            profile_id = f"C01_{name}_{round(amplitude * 1000):03d}_{direction}_r{robot}_s{seed}_{phase}"
                            profiles.append({"id": profile_id, "phase": phase, "seed": seed,
                                "active_robot_id": robot, "axis": axis, "signed_pulse": sign * amplitude,
                                "preconditioning_holds": 0, "hold_count": 1})
    return profiles


def read_confirmation_model(path):
    if path is None:
        raise ValueError("C01 confirmation requires a frozen C01 phase model and separate fit evidence")
    binding = file_record(path)
    model = json.loads(Path(path).read_text())
    required_profiles = {p["id"]: p for p in all_profiles() if p["phase"] == "fit"}
    required = set(required_profiles)
    evidence = model.get("fit_evidence", [])
    if (model.get("scope") != "C01_phase_identity_freeze_v1"
            or type(model.get("plant_model_version")) is not int
            or not 0 < model["plant_model_version"] < 2**64
            or {e.get("profile_id") for e in evidence} != required or len(evidence) != 72
            or any(e.get("C01_physical_excitation_valid") is not True for e in evidence)
            or any(model.get(k) is not False for k in ("independent_gain_supported", "pointwise_supported", "finite_supported"))):
        raise ValueError("C01 phase confirmation requires all72 separately audited fit profiles; it grants no plant/pointwise model")
    # This module is also loaded directly by the repository CLI, so use an
    # explicit sibling path. The reader imports stdlib only; no ROS/NumPy.
    reader_path = Path(__file__).with_name("motor_calibration_evidence.py")
    spec = importlib.util.spec_from_file_location("C01_frozen_evidence_reader", reader_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    for entry in evidence:
        reader.read_confirmable_audit(entry["audit_path"], profile_id=entry["profile_id"],
            model_version=model["plant_model_version"], expected_profile=required_profiles[entry["profile_id"]])
    return model, binding


def prepare_profiles(plan_path, main_task_path, output, *, phase="fit", profile_id=None, frozen_model=None, model_version=1):
    if type(model_version) is not int or not 0 < model_version < 2**64:
        raise ValueError("plant_model_version must be a nonzero unsigned 64-bit integer")
    plan, plan_binding = read_plan(plan_path)
    main_binding = file_record(main_task_path)
    main = json.loads(Path(main_task_path).read_text())
    if (main["scenario"]["world"] != {"x_min": -4.0, "x_max": 4.0, "width": 1.38}
            or main["scenario"]["max_time"] != 90.0
            or main["common"]["shape"] != {"half_length": 0.5, "half_width": 0.3}
            or main["plant"] != {"motor_time_constant": 0.02, "execution_delay": 0.0}):
        raise ValueError("The main task physical geometry/URDF conditions changed")
    if phase not in {"fit", "confirm"}:
        raise ValueError("Only C01 fit or C01 phase confirmation is implemented")
    confirmation = confirmation_binding = None
    if phase == "confirm":
        confirmation, confirmation_binding = read_confirmation_model(frozen_model)
    matrix = all_profiles(confirmation_seeds=tuple(plan["probe_common"]["confirmation_seeds"]))
    selected = [p for p in matrix if p["phase"] == phase and (profile_id is None or p["id"] == profile_id)]
    if not selected:
        raise ValueError("Profile id is absent from the fixed C01 matrix")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for profile in selected:
        config = {"schema_version": 2, "scope": SCOPE, "calibration_only": True,
            "plant_model_version": model_version,
            "profile": deepcopy(profile), "batch_phase": phase, "seed": profile["seed"],
            "gazebo_seed": profile["seed"], "execution_protocol": "synchronous",
            "calibration_session_id": uuid.uuid4().hex,
            "world": deepcopy(main["scenario"]["world"]), "shape": deepcopy(main["common"]["shape"]),
            "placement": [[-3.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.0, math.pi, 0.0, 0.0]],
            "limits": {"profile_simulation_horizon_s": 5.0, "precondition_timeout_s": 3.0,
                "hold_s": 0.02, "physics_step_s": 0.001, "watchdog_s": 0.12,
                "online_deadline_s": 0.02, "physical_clearance_line_m": 0.02,
                "outer_wall_timeout_s": 180.0},
            "physical_model": {"motor_time_constant_s": 0.02, "execution_delay_s": 0.0,
                "raw_v_bounds": [-1.8, 1.8], "raw_omega_bounds": [-1.3, 1.3],
                "wheel_effort_limit_nm": [20.0, 20.0], "wheel_radius_m": 0.12, "wheel_separation_m": 0.48,
                "legacy_tracking_gains": [12.0, 16.0]},
            "observation": {"position_error_m": 0.0, "yaw_error_rad": 0.0,
                "observation_delay_s": 0.0, "execution_delay_s": 0.0},
            "probe_plan_binding": plan_binding, "main_task_binding": main_binding,
            "original_main_task_identity": {"name": "exp1", "initial_states": main["scenario"]["initial_states"],
                "goals": main["scenario"]["goals"], "max_time": 90.0, "used_by_calibration": False},
            "confirmation_binding": confirmation_binding,
            "fit_model_version": None if confirmation is None else confirmation["plant_model_version"],
            "original_control_contract_status": "not_granted_cal_only",
            "independent_gain_supported": False, "pointwise_supported": False, "finite_supported": False,
            "C02_C05_implemented": False, "C06_full_matrix_confirmed": False,
            "main_task_acceptance": False, "candidate_installed": False}
        directory = output / profile["id"]
        directory.mkdir()
        path = directory / "config.json"
        path.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
        entries.append({"profile": profile, "configuration": file_record(path)})
    manifest = {"schema_version": 1, "scope": "C01_prepared_configuration_only",
        "all_profiles": matrix, "fixed_fit_holds": 72, "fixed_confirmation_holds": 72,
        "prepared_phase": phase, "prepared_profiles": len(entries), "entries": entries,
        "probe_plan_binding": plan_binding, "main_task_binding": main_binding,
        "confirmation_binding": confirmation_binding, "C02_C05_implemented": False,
        "C06_full_matrix_confirmed": False, "build_executed": False, "tests_executed": False,
        "live_executed": False, "measurements_executed": False}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest
