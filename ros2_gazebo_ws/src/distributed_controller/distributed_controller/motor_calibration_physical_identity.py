"""Compare the generated plant with its configured physical description.

Configuration, model version and physical parameters bind this check. No
binary/source hash, process-memory inventory or copied source snapshot is used.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

IGNORED_PLUGIN_METADATA = frozenset((
    "calibration_only", "plant_model_version", "calibration_session_id",
    "calibration_profile_id", "calibration_active_robot", "calibration_axis",
    "calibration_pulse", "calibration_kind", "calibration_transition", "trace_directory",
))
def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical_physical_tree(urdf_bytes):
    """Keep the whole original tree; remove only named net_drive metadata."""
    tree = ET.fromstring(urdf_bytes)
    _require(tree.tag == "robot", "identity_URDF_root_not_robot")
    plugins = tree.findall("gazebo/plugin[@name='net_drive']")
    _require(len(plugins) == 1, "identity_net_drive_plugin_not_unique")
    for child in list(plugins[0]):
        if child.tag in IGNORED_PLUGIN_METADATA:
            plugins[0].remove(child)

    def canonical(node):
        return [node.tag, sorted(node.attrib.items()), " ".join((node.text or "").split()),
                [canonical(child) for child in node]]

    return canonical(tree)



def validate_physical_identity(run_dir, manifest, config):
    result = {"passed": False, "failure_count": 0, "failures": [], "authority_granted": False,
              "plant_model_version": config.get("plant_model_version")}
    try:
        import xacro

        directory = Path(run_dir)
        declaration = manifest["physical_declaration"]
        version = config["plant_model_version"]
        _require(type(version) is int and 0 < version < 2**64, "physical_model_version_invalid")
        _require(version == declaration["plant_model_version"] == manifest["plant_model_version"], "physical_model_version_mismatch")
        _require(declaration["physical_model"] == config["physical_model"] and declaration["shape"] == config["shape"], "physical_parameters_mismatch")
        description = Path(declaration["description_source"])
        _require(description.is_file(), "physical_description_missing")
        for robot in range(2):
            mappings = {"robot_name": f"amr_{robot}", "robot_id": str(robot), "fleet_count": "2",
                "synchronous_control": "true", "motor_time_constant": "0.02", "execution_delay": "0.0",
                "trace_directory": str(directory), "calibration_only": "true", "plant_model_version": str(version),
                "calibration_session_id": config["calibration_session_id"], "calibration_profile_id": config["profile"]["id"],
                "calibration_active_robot": str(config["profile"]["active_robot_id"]),
                "calibration_axis": str(config["profile"]["axis"]), "calibration_pulse": str(config["profile"]["signed_pulse"]),
                "calibration_kind": str(config.get("calibration_kind", 1)),
                "calibration_transition": str(config["profile"].get("transition_code", 0))}
            expected = xacro.process_file(str(description), mappings=mappings).toxml().encode()
            actual = (directory / f"amr_{robot}.urdf").read_bytes()
            plugin = ET.fromstring(actual).find("gazebo/plugin[@name='net_drive']")
            _require(plugin is not None and plugin.findtext("plant_model_version") == str(version), "actual_model_version_mismatch")
            _require(canonical_physical_tree(actual) == canonical_physical_tree(expected), "configured_physical_tree_mismatch")
        result["passed"] = True
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError, ImportError) as error:
        result["failures"].append(str(error))
        result["failure_count"] = 1
    return result
