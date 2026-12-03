"""Explicit real native fleet diagnostic; fixed original clean Exp1 task."""

import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from distributed_controller.stage3_diagnostic import SCOPE, validate_diagnostic_config
from distributed_controller.world_assets import world_xml
import xacro
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node




def exclusive_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def setup(context):
    config_source = Path(LaunchConfiguration("config_file").perform(context)).resolve(strict=True)
    config = validate_diagnostic_config(json.loads(config_source.read_text()))
    model_version = config["plant"].get("plant_model_version", 0)
    seed = int(LaunchConfiguration("seed").perform(context))
    if seed != config.get("experiment", {}).get("seed", 3111):
        raise ValueError("This fixed first diagnostic uses the predeclared shared Gazebo/observation seed3111")
    output = Path(LaunchConfiguration("output_dir").perform(context)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("manifest.json", "telemetry.jsonl", "diagnostic_launch_manifest.json")) or \
            any(output.glob("amr_*_physics.csv")):
        raise ValueError("Use a fresh diagnostic physical run directory")
    config_path = output / "native_task_config.json"
    exclusive_json(config_path, config)
    rate = config["runtime"].get("physics_update_rate_hz", 1000)
    if rate not in (0, 1000) or rate == 0 and config["runtime"].get("clock_mode") != "lockstep":
        raise ValueError("Use the original realtime rate or unbounded lockstep with the same1ms step")
    world_path = output / "generated.world"
    with world_path.open("x") as stream:
        stream.write(world_xml(config["scenario"]["world"], "exp1", config["runtime"].get("physics_update_rate_hz", 1000)))
    tree = ET.parse(world_path)
    if float(tree.findtext(".//physics/max_step_size", "nan")) != .001:
        raise ValueError("The real diagnostic must use the original1ms physics step")
    description = Path(get_package_share_directory("amr_description")) / "urdf/amr.urdf.xacro"
    plugin = Path(get_package_prefix("amr_description")) / "lib/libamr_net_drive.so"
    native = Path(get_package_prefix("distributed_controller")) / "lib/distributed_controller/safety_filter_fleet_native"
    if not plugin.is_file() or not native.is_file():
        raise ValueError("Build the reviewed actual diagnostic fleet node and plugin before launching")
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("gazebo_ros")) / "launch/gazebo.launch.py")),
        launch_arguments={"world": str(world_path), "gui": "false",
            "pause": "true" if config["runtime"].get("clock_mode") == "lockstep" else "false", "server_required": "true",
            "gui_required": "false", "verbose": "false", "seed": str(seed),
            "params_file": str(Path(get_package_share_directory("warehouse_worlds")) / "config/gazebo.yaml")}.items())
    actions = [gazebo]
    descriptions = []
    spawners = []
    for robot, state in enumerate(config["scenario"]["initial_states"]):
        name = "amr_" + str(robot)
        urdf = xacro.process_file(str(description), mappings={"robot_name": name, "robot_id": str(robot), "fleet_count": "2",
            "synchronous_control": "true", "diagnostic_execution": "true", "clock_mode": config["runtime"].get("clock_mode", "source_deadline"), "motor_time_constant": str(config["plant"]["motor_time_constant"]),
            "execution_delay": "0.0", "plant_model_version": str(model_version), "trace_directory": str(output)}).toxml()
        parsed = ET.fromstring(urdf)
        plugins = [entry for entry in parsed.iter("plugin") if "amr_net_drive" in entry.get("filename", "")]
        if len(plugins) != 1 or plugins[0].findtext("diagnostic_execution") != "true" or \
                plugins[0].findtext("synchronous_control") != "true" or plugins[0].findtext("calibration_only") == "true":
            raise ValueError("The generated actual plugin must explicitly select MAIN synchronous diagnostic execution")
        if plugins[0].findtext("plant_model_version") != str(model_version):
            raise ValueError("The generated plugin model version differs from the configured model")
        efforts = [float(joint.find("limit").get("effort")) for joint in parsed.findall("joint") if joint.find("limit") is not None]
        if efforts != [20.0, 20.0] or float(plugins[0].findtext("wheel_radius")) != .12 or \
                float(plugins[0].findtext("wheel_separation")) != .48 or float(plugins[0].findtext("command_timeout")) != .12:
            raise ValueError("Diagnostic entry cannot change the physical effort, wheel dimensions or watchdog")
        path = output / (name + ".urdf")
        with path.open("x") as stream:
            stream.write(urdf)
        descriptions.append(path.name)
        spawners.append(Node(package="gazebo_ros", executable="spawn_entity.py", name="spawn_" + name,
            arguments=["-entity", name, "-file", str(path), "-x=" + str(state[0]), "-y=" + str(state[1]),
                "-z", "0.251", "-Y=" + str(state[2]), "-timeout", "60"], output="screen"))
    if config["runtime"].get("clock_mode") == "lockstep":
        actions.append(RegisterEventHandler(OnProcessExit(target_action=spawners[0],
            on_exit=lambda event, _context: [spawners[1]] if event.returncode == 0 else
                [EmitEvent(event=Shutdown(reason="First model insertion failed"))])))
        actions.append(spawners[0])
    else:
        actions.extend(spawners)
    simulation = {"use_sim_time": True}
    params = {**simulation, "config": str(config_path)}
    controller = Node(package="distributed_controller", executable="safety_filter_fleet_native", namespace="fleet",
        prefix=["taskset --cpu-list " + os.environ["STAGE_C_CONTROLLER_CPUS"]] if "STAGE_C_CONTROLLER_CPUS" in os.environ else [],
        parameters=[params, {"output_dir": str(output), "require_recorder": True,
            "main_actuator_metadata": True, "diagnostic_execution": True, "fleet_owner": True}], output="screen")
    perturbations = {"seed": seed, **{key: config["observation"][key]
        for key in ("position_error_m", "yaw_error_rad", "bias_y_m", "delay_s")}}
    scenario = Node(package="distributed_controller", executable="scenario_node",
        parameters=[params, perturbations, {"native_control": True, "main_actuator_metadata": True,
            "diagnostic_execution": True}], output="screen")
    recorder = Node(package="distributed_controller", executable="telemetry_node",
        parameters=[params, perturbations, {"native_control": True, "main_actuator_metadata": True, "require_recorder": True,
            "config_source": str(config_source), "output_dir": str(output), "execution_delay_s": 0.0}], output="screen")
    actions += [controller, scenario, recorder]
    for process in (controller, scenario, recorder):
        actions.append(RegisterEventHandler(OnProcessExit(target_action=process,
            on_exit=[EmitEvent(event=Shutdown(reason="Critical diagnostic process exited; preserve actual task evidence"))])))
    exclusive_json(output / "diagnostic_launch_manifest.json", {"schema_version": 1, "scope": SCOPE,
        "diagnostic_execution": True, "fleet_owner": True, "controller_executable": "safety_filter_fleet_native",
        "controller_node": "/fleet/safety_filter_fleet", "config_source": str(config_source),
        "configuration_version": config["common"].get("configuration_version", 0),
        "plant_model_version": model_version,
        "robot_descriptions": descriptions,
         "main_actuator_metadata": True,
        "method": config["method"], "gazebo_seed": seed, "gazebo_seed_transport": "gazebo_ros.gzserver.launch.py --seed",
        "plugin_binary": str(plugin.resolve()),
        "native_binary": str(native.resolve()),
        "headless": True, "simulation_task_horizon_s": 90.0, "deadline_statistics_threshold_s": .02,
        "physics_step_s": .001, "physics_update_rate_hz": config["runtime"].get("physics_update_rate_hz", 1000),
        "watchdog_s": .12, "wheel_effort_limit_nm": [20, 20],
        "certification_failures_retained": True, "certification_failure_stops_runner": False,
        "within_step_pointwise_authority_granted": False, "finite_model_authority_granted": False,
        "main_history_authority_granted_by_runner": False})
    return actions


def generate_launch_description():
    plugin_directory = str(Path(get_package_prefix("amr_description")) / "lib")
    return LaunchDescription([DeclareLaunchArgument("config_file"), DeclareLaunchArgument("output_dir"),
        DeclareLaunchArgument("seed", default_value="3111"),
        SetEnvironmentVariable("GAZEBO_MODEL_DATABASE_URI", ""),
        SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"), SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
        SetEnvironmentVariable("MKL_NUM_THREADS", "1"),
        SetEnvironmentVariable("GAZEBO_PLUGIN_PATH", [plugin_directory, ":", EnvironmentVariable("GAZEBO_PLUGIN_PATH", default_value="")]),
        OpaqueFunction(function=setup)])
