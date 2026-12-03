"""Fixed C02 warm/transition protocol, separate from C01 phase confirmation."""

from copy import deepcopy
import json
import math
from pathlib import Path
import uuid

SCOPE = "stage3_C02_calibration_only_v1"
FIT_SEEDS = (6211, 6212, 6213)
TRANSITIONS = ("same", "reversal", "zero", "brake")


def profiles():
    return [{"id": f"C02_{'v' if axis == 0 else 'w'}_{'neg' if sign < 0 else 'pos'}_{transition}_r{robot}_s{seed}_fit",
             "phase": "fit", "seed": seed, "active_robot_id": robot, "axis": axis,
             "signed_pulse": sign * (.05 if axis == 0 else .03), "preconditioning_holds": 10,
             "hold_count": 1, "transition": transition, "transition_code": code}
            for seed in FIT_SEEDS for robot in (0, 1) for axis in (0, 1) for sign in (-1, 1)
            for code, transition in enumerate(TRANSITIONS)]


def schedule(profile):
    if profile not in profiles():
        raise ValueError("C02 profile differs from the declared matrix")
    warm = [profile["signed_pulse"] if profile["axis"] == 0 else 0.0,
            profile["signed_pulse"] if profile["axis"] == 1 else 0.0]
    final = warm if profile["transition"] == "same" else [-x for x in warm] if profile["transition"] == "reversal" else [0.0, 0.0]
    return [{"net": list(warm), "brake": False} for _ in range(10)] + [
        {"net": list(final), "brake": profile["transition"] == "brake"}]


def validate_config(config):
    from .motor_calibration_audit import fixed_configuration

    base = {**config, "scope": "stage3_C01_calibration_only_v1"}
    profile = config["profile"]
    if (config.get("scope") != SCOPE or not fixed_configuration(base) or profile not in profiles()
            or config["seed"] != profile["seed"] or config["gazebo_seed"] != profile["seed"]
            or config.get("calibration_kind") != 2 or config.get("batch_phase") != "fit"
            or config.get("transition_schedule") != schedule(profile)
            or config["placement"] != [[-3.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.0, math.pi, 0.0, 0.0]]
            or type(config.get("plant_model_version")) is not int or not 0 < config["plant_model_version"] < 2**64
            or not isinstance(config.get("calibration_session_id"), str) or len(config["calibration_session_id"]) != 32):
        raise ValueError("C02 requires its fixed independent warm protocol and physical conditions")
    return config


def prepare(base_path, output, selected_ids=()):
    from .motor_calibration_audit import fixed_configuration

    base_path = Path(base_path).resolve(strict=True)
    base = json.loads(base_path.read_text())
    if not fixed_configuration(base):
        raise ValueError("C02 requires a preserved C01 physical configuration as its base")
    matrix = profiles()
    selected = [row for row in matrix if not selected_ids or row["id"] in selected_ids]
    if not selected or len(set(selected_ids)) != len(selected_ids) or (selected_ids and len(selected) != len(selected_ids)):
        raise ValueError("Profile ids must be distinct members of the fixed C02 matrix")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for profile in selected:
        config = deepcopy(base)
        config.update(scope=SCOPE, profile=profile, calibration_kind=2, transition_schedule=schedule(profile),
                      batch_phase="fit", seed=profile["seed"], gazebo_seed=profile["seed"],
                      calibration_session_id=uuid.uuid4().hex, confirmation_binding=None, fit_model_version=None,
                      C02_implemented=True, C03_C05_implemented=False,
                      C02_protocol={"scope": "C02_warm_transition_characterization_v1", "fit_seeds": list(FIT_SEEDS),
                                    "prospective_confirmation_seeds": [7211, 7212, 7213], "refit_in_confirmation": False,
                                    "physical_base": str(base_path)})
        validate_config(config)
        directory = output / profile["id"]
        directory.mkdir()
        path = directory / "config.json"
        path.write_text(json.dumps(config, indent=2) + "\n")
        entries.append({"profile": profile, "configuration": {"path": str(path)}})
    manifest = {"schema_version": 1, "scope": "C02_prepared_profiles", "prepared_phase": "fit",
                "full_fit_profiles": len(matrix), "prepared_profiles": len(entries), "entries": entries,
                "all_profiles": matrix, "physical_base": str(base_path), "main_task_acceptance": False}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
