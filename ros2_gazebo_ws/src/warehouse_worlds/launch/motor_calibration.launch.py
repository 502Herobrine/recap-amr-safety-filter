"""Independent fixed-world C01; two plugins, one native collector, no main node."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from distributed_controller.motor_calibration_profiles import SCOPE
from distributed_controller.world_assets import world_xml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    config_source = Path(LaunchConfiguration("config_file").perform(context)).resolve(strict=True)
    source_bytes = config_source.read_bytes()
    config = json.loads(source_bytes)
    c02 = config.get("scope") == "stage3_C02_calibration_only_v1"
    if c02:
        from distributed_controller.motor_warm_profiles import validate_config
        validate_config(config)
    if ((config.get("scope") != SCOPE and not c02) or config.get("calibration_only") is not True
            or config["world"] != {"x_min": -4.0, "x_max": 4.0, "width": 1.38}
            or config["shape"] != {"half_length": 0.5, "half_width": 0.3}
            or config["limits"]["profile_simulation_horizon_s"] != 5.0
            or config["limits"]["precondition_timeout_s"] != 3.0
            or config["limits"]["outer_wall_timeout_s"] != 180.0
            or config["limits"]["online_deadline_s"] != 0.02 or config["limits"]["watchdog_s"] != 0.12
            or config["limits"]["physics_step_s"] != 0.001 or config["limits"]["physical_clearance_line_m"] != 0.020
            or config["execution_protocol"] != "synchronous"):
        raise ValueError("Only the predeclared C01 calibration geometry/protocol is implemented")
    if config["batch_phase"] == "confirm" and not config["confirmation_binding"]:
        raise ValueError("Confirmation requires a frozen fit model")
    output = Path(LaunchConfiguration("output_dir").perform(context)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "original_calibration_config.json").write_bytes(source_bytes)
    description = Path(get_package_share_directory("amr_description")) / "urdf/amr.urdf.xacro"
    plugin = Path(get_package_prefix("amr_description")) / "lib/libamr_net_drive.so"
    native = Path(get_package_prefix("distributed_controller")) / "lib/distributed_controller/motor_calibration_native"
    if not plugin.is_file() or not native.is_file():
        raise ValueError("Build the reviewed native calibration candidate before execution")
    generated_world = world_xml(config["world"], "exp1")
    world_path = output / "generated.world"
    world_path.write_text(generated_world)
    version = config["plant_model_version"]
    if type(version) is not int or not 0 < version < 2**64:
        raise ValueError("plant_model_version must be a nonzero unsigned 64-bit integer")
    if config["fit_model_version"] is not None and config["fit_model_version"] != version:
        raise ValueError("Confirmation requires the fit model version")
    declaration = {"scope": "legacy_tracking_iir_C01_physical_model_v2",
        "plant_model_version": version, "description_source": str(description),
        "physical_model": config["physical_model"], "shape": config["shape"],
        "physics_step_s": 0.001, "independent_gain_supported": False,
        "pointwise_supported": False, "finite_supported": False}
    effective = output / "effective_calibration_config.json"
    effective.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    simulation = {"use_sim_time": True}
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("gazebo_ros")) / "launch/gazebo.launch.py")),
        launch_arguments={"world": str(world_path), "gui": LaunchConfiguration("gui"), "pause": "false",
            "seed": str(config["gazebo_seed"]), "server_required": "true", "gui_required": "true",
            "verbose": "false", "params_file": str(Path(get_package_share_directory("warehouse_worlds")) / "config/gazebo.yaml")}.items())
    actions = [gazebo]
    descriptions = {}
    for robot, state in enumerate(config["placement"]):
        name = f"amr_{robot}"
        urdf = xacro.process_file(str(description), mappings={"robot_name": name, "robot_id": str(robot),
            "fleet_count": "2", "synchronous_control": "true", "motor_time_constant": "0.02", "execution_delay": "0.0",
            "trace_directory": str(output), "calibration_only": "true", "plant_model_version": str(version),
            "calibration_session_id": config["calibration_session_id"], "calibration_profile_id": config["profile"]["id"],
            "calibration_active_robot": str(config["profile"]["active_robot_id"]),
            "calibration_axis": str(config["profile"]["axis"]), "calibration_pulse": str(config["profile"]["signed_pulse"]),
            "calibration_kind": "2" if c02 else "1", "calibration_transition": str(config["profile"].get("transition_code", 0))}).toxml()
        # URDF physical dimensions/effort remain the original. No SetVelocity.
        tree = ET.fromstring(urdf)
        if [float(j.find("limit").attrib["effort"]) for j in tree.findall("joint") if j.find("limit") is not None] != [20.0, 20.0]:
            raise ValueError("Wheel effort differs from20Nm")
        urdf_path = output / f"{name}.urdf"; urdf_path.write_text(urdf); descriptions[name] = str(urdf_path)
        actions.append(Node(package="gazebo_ros", executable="spawn_entity.py", name=f"spawn_{name}",
            arguments=["-entity", name, "-file", str(urdf_path), f"-x={state[0]}", f"-y={state[1]}",
                       "-z", "0.251", f"-Y={state[2]}", "-timeout", "60"], output="screen"))
    collector = Node(package="distributed_controller", executable="motor_calibration_native",
        parameters=[simulation, {"config": str(effective), "output_dir": str(output)}], output="screen")
    actions.append(collector)
    actions.append(RegisterEventHandler(OnProcessExit(target_action=collector,
        on_exit=[EmitEvent(event=Shutdown(reason="Independent C01 collector terminated"))])))
    (output / "manifest.json").write_text(json.dumps({"schema_version": 1, "scope": config["scope"],
        "controller_implementation": "C01_calibration_cpp17_double", "calibration_only": True,
        "configuration_source": str(config_source), "config": config,
        "physical_declaration": declaration, "plant_model_version": version, "robot_descriptions": descriptions,
        "plugin_path": str(plugin), "calibration_binary_path": str(native), "gazebo_seed": config["gazebo_seed"],
        "gazebo_seed_transport": "gazebo_ros.gzserver.launch.py --seed", "calibration_session_id": config["calibration_session_id"],
        "raw_recorder": "native collector initialized SPSC writer plus direct plugin1ms CSV/execution JSONL",
        "c01_geometry_guard": {"schema_version": 1, "required_clearance_m": 0.020,
            "scope": "CAL_ONLY_every1ms_conservative_projection_abort", "world_width_m": 1.38,
            "world_x_limits_m": [-4.0, 4.0], "shape_half_length_width_m": [0.5, 0.3],
            "tilt_scope": "original tilt_fault plus full-link SO3 padding for finite small tilt",
            "fault_response": "both original bounded brakes and persistent C01_abort"},
        "collector_budgets": {"precondition_timeout_ns": 3_000_000_000,
            "precondition_anchor": "on_activate_ROS_clock_independent_of_GT", "profile_horizon_ns": 5_000_000_000,
            "outer_wall_timeout_ns": 180_000_000_000, "fault_observer": "bounded brake through measured rest or original horizon"},
        "main_controller_started": False, "original_main_task_acceptance": False,
        "C02_C05_implemented": False, "C06_full_matrix_confirmed": False,
        "C02_implemented": c02,
        "independent_gain_supported": False, "pointwise_supported": False, "finite_supported": False},
        indent=2, allow_nan=False) + "\n")
    return actions


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("config_file"), DeclareLaunchArgument("output_dir"),
        DeclareLaunchArgument("gui", default_value="false"), OpaqueFunction(function=setup)])
