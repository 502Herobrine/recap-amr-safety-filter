"""ROS 2 Humble / Gazebo Classic 11 with an optional common native fleet owner."""

import json
from copy import deepcopy
from pathlib import Path

import xacro
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from distributed_controller.world_assets import world_xml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    name = LaunchConfiguration("experiment").perform(context)
    controller_share = Path(get_package_share_directory("distributed_controller"))
    world_share = Path(get_package_share_directory("warehouse_worlds"))
    description_share = Path(get_package_share_directory("amr_description"))
    config_path = controller_share / "config" / f"{name}.json"
    override = LaunchConfiguration("config_file").perform(context)
    if override:
        config_path = Path(override).resolve()
    config_source = config_path.resolve()
    source_bytes = config_source.read_bytes()
    config = json.loads(source_bytes)
    if config["common"]["shape"] != {"half_length": 0.5, "half_width": 0.3}:
        raise ValueError("The physical AMR collision body is fixed at 1.0 by 0.6 metres")
    output = Path(LaunchConfiguration("output_dir").perform(context)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() or any(output.glob("*_physics.csv")):
        raise ValueError(f"Refusing to overwrite an existing physical run: {output}")
    source_archive = output / "original_configuration_source.json"
    if source_archive.exists():
        raise ValueError(f"Refusing to overwrite an archived configuration source: {source_archive}")
    source_archive.write_bytes(source_bytes)
    implementation = LaunchConfiguration("implementation").perform(context)
    native_control = implementation == "cpp"
    fleet_owner = LaunchConfiguration("fleet_owner").perform(context) == "true"
    diagnostic_execution = LaunchConfiguration("diagnostic_execution").perform(context) == "true"
    main_actuator_metadata = LaunchConfiguration("main_actuator_metadata").perform(context) == "true"
    if main_actuator_metadata and not native_control:
        raise ValueError("main_actuator_metadata is a shared native physical task option")
    require_recorder = LaunchConfiguration("require_recorder").perform(context) == "true"
    protocol = LaunchConfiguration("execution_protocol").perform(context)
    if fleet_owner and not native_control:
        raise ValueError("fleet_owner requires the native C++ controller")
    if diagnostic_execution and not (
        native_control and fleet_owner and main_actuator_metadata and protocol == "synchronous"
    ):
        raise ValueError("diagnostic_execution requires cpp, fleet_owner, MAIN metadata and the original synchronous task")
    if diagnostic_execution and float(LaunchConfiguration("execution_delay_s").perform(context)) != 0.0:
        raise ValueError("Diagnostic task execution retains zero execution delay")
    if protocol == "synchronous" and not native_control:
        raise ValueError("The synchronous migration protocol requires the native C++ controller")
    declared_method = LaunchConfiguration("method_name").perform(context)
    if native_control:
        from python_sim.benchmarks.fleet import METHODS

        if declared_method:
            if declared_method not in METHODS:
                raise ValueError(f"Unknown native method: {declared_method}")
            config["method"] = {"name": declared_method, **deepcopy(METHODS[declared_method])}
        elif "method" not in config:
            config["method"] = {"name": "full_local_static_core", **deepcopy(METHODS["full_local_static_core"])}
        config["runtime"]["implementation"] = "cpp"
        config["runtime"]["execution_protocol"] = protocol
        config["runtime"]["fleet_owner"] = fleet_owner
        config["runtime"]["diagnostic_execution"] = diagnostic_execution
        config["plant"]["execution_delay"] = float(
            LaunchConfiguration("execution_delay_s").perform(context)
        )
        # Keep the original task geometry, goals, routes and time limit. The
        # effective configuration is archived beside the untouched source.
        config_path = output / "native_task_config.json"
        config_path.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    elif declared_method:
        raise ValueError("method_name selects the C++ entry; Python reference uses its explicit JSON")
    world_path = output / "generated.world"
    if name != config["scenario"]["name"]:
        raise ValueError("Experiment name and configuration disagree")
    world_path.write_text(world_xml(config["scenario"]["world"], name))
    simulation = {"use_sim_time": True}
    params = {**simulation, "config": str(config_path)}
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("gazebo_ros")) / "launch/gazebo.launch.py")
        ),
        launch_arguments={
            "world": str(world_path),
            "gui": LaunchConfiguration("gui"),
            "pause": LaunchConfiguration("pause"),
            "gui_required": "true",
            "verbose": "false",
            "params_file": str(world_share / "config/gazebo.yaml"),
            "server_required": "true",
        }.items(),
    )
    actions = [gazebo]
    for i, state in enumerate(config["scenario"]["initial_states"]):
        robot = f"amr_{i}"
        urdf = xacro.process_file(
            str(description_share / "urdf/amr.urdf.xacro"),
            mappings={
                "robot_name": robot,
                "robot_id": str(i),
                "fleet_count": str(len(config["scenario"]["initial_states"])),
                "synchronous_control": "true" if protocol == "synchronous" else "false",
                "diagnostic_execution": "true" if diagnostic_execution else "false",
                "motor_time_constant": str(config["plant"]["motor_time_constant"]),
                "execution_delay": LaunchConfiguration("execution_delay_s").perform(context),
                "trace_directory": str(
                    Path(LaunchConfiguration("output_dir").perform(context)).resolve()
                ),
            },
        ).toxml()
        urdf_path = output / f"{robot}.urdf"
        urdf_path.write_text(urdf)
        rsp = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace=robot,
            parameters=[simulation, {"robot_description": urdf, "frame_prefix": robot + "/"}],
        )
        spawn = Node(
            package="gazebo_ros",
            executable="spawn_entity.py",
            name=f"spawn_{robot}",
            arguments=[
                "-entity",
                robot,
                "-file",
                str(urdf_path),
                f"-x={state[0]}",
                f"-y={state[1]}",
                "-z",
                "0.251",
                f"-Y={state[2]}",
                "-timeout",
                "60",
            ],
            output="screen",
        )
        if LaunchConfiguration("publish_robot_state").perform(context) == "true":
            actions.append(rsp)
        actions.append(spawn)
        if fleet_owner:
            continue
        controller = Node(
            package="distributed_controller",
            executable="safety_filter_native" if native_control else "safety_filter",
            namespace=robot,
            parameters=[params, {
                "robot_id": i, "output_dir": str(output),
                **({"require_recorder": require_recorder,
                    "main_actuator_metadata": main_actuator_metadata}
                   if native_control else {}),
            }],
            output="screen",
        )
        actions.append(controller)
        actions.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=controller,
                    on_exit=[EmitEvent(event=Shutdown(reason=f"{robot} controller exited"))],
                )
            )
        )
    if fleet_owner:
        controller = Node(
            package="distributed_controller", executable="safety_filter_fleet_native", namespace="fleet",
            parameters=[params, {
                "fleet_owner": True, "diagnostic_execution": diagnostic_execution,
                "main_actuator_metadata": main_actuator_metadata,
                "require_recorder": require_recorder, "output_dir": str(output),
            }], output="screen",
        )
        actions.append(controller)
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=controller, on_exit=[EmitEvent(event=Shutdown(reason="Common native fleet controller exited"))],
        )))
    perturbations = {
        "seed": int(LaunchConfiguration("seed").perform(context)),
        "position_error_m": float(LaunchConfiguration("position_error_m").perform(context)),
        "yaw_error_rad": float(LaunchConfiguration("yaw_error_rad").perform(context)),
        "bias_y_m": float(LaunchConfiguration("bias_y_m").perform(context)),
        "delay_s": float(LaunchConfiguration("observation_delay_s").perform(context)),
    }
    scenario = Node(
        package="distributed_controller",
        executable="scenario_node",
        parameters=[
            params,
            perturbations,
            {"native_control": native_control, "main_actuator_metadata": main_actuator_metadata},
        ],
        output="screen",
    )
    recorder = Node(
        package="distributed_controller",
        executable="telemetry_node",
        parameters=[
            params,
            perturbations,
            {
                "native_control": native_control,
                "main_actuator_metadata": main_actuator_metadata,
                "fleet_owner": fleet_owner,
                "diagnostic_execution": diagnostic_execution,
                "require_recorder": require_recorder if native_control else False,
                "config_source": str(config_source),
                "output_dir": LaunchConfiguration("output_dir").perform(context),
                "execution_delay_s": float(
                    LaunchConfiguration("execution_delay_s").perform(context)
                ),
            },
        ],
        output="screen",
    )
    actions += [scenario, recorder]
    for critical in (scenario, recorder):
        actions.append(
            RegisterEventHandler(
                OnProcessExit(
                    target_action=critical,
                    on_exit=[EmitEvent(event=Shutdown(reason="Scenario or recorder exited"))],
                )
            )
        )
    duration = float(LaunchConfiguration("duration_s").perform(context))
    if duration > 0:
        actions.append(
            TimerAction(
                period=duration,
                actions=[
                    EmitEvent(event=Shutdown(reason="Requested wall-clock run duration reached"))
                ],
            )
        )
    return actions


def generate_launch_description():
    plugin = str(Path(get_package_prefix("amr_description")) / "lib")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "experiment", default_value="exp1", choices=["exp1", "exp3", "exp3_cascade"]
            ),
            DeclareLaunchArgument("gui", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument(
                "publish_robot_state",
                default_value="true",
                choices=["true", "false"],
                description="Publish articulated TF for RViz; optional in headless audits",
            ),
            DeclareLaunchArgument(
                "pause",
                default_value="false",
                choices=["true", "false"],
                description="Start paused; click Play in Gazebo to begin",
            ),
            DeclareLaunchArgument("output_dir", default_value="results/stage3/latest"),
            DeclareLaunchArgument(
                "config_file", default_value="", description="Calibrated experiment JSON override"
            ),
            DeclareLaunchArgument(
                "duration_s", default_value="0", description="Wall seconds; 0 unlimited"
            ),
            DeclareLaunchArgument("seed", default_value="0"),
            DeclareLaunchArgument(
                "implementation", default_value="cpp", choices=["cpp", "python_reference"],
                description="Native amr_control_core execution or explicit historical Python reference",
            ),
            DeclareLaunchArgument(
                "require_recorder", default_value="true", choices=["true", "false"],
                description="Require current recorder identity and both plugin/recorder command readers",
            ),
            DeclareLaunchArgument(
                "main_actuator_metadata", default_value="false", choices=["true", "false"],
                description="Shared optional same-epoch actuator PRE diagnostics for all native methods",
            ),
            DeclareLaunchArgument(
                "fleet_owner", default_value="false", choices=["true", "false"],
                description="One native owner advances the measured whole fleet once per common source",
            ),
            DeclareLaunchArgument(
                "diagnostic_execution", default_value="false", choices=["true", "false"],
                description="Explicit same-source task/timing diagnostic; original 20ms and certificate failures remain failures",
            ),
            DeclareLaunchArgument(
                "execution_protocol", default_value="synchronous", choices=["synchronous", "asynchronous"],
                description="Shared 20 ms physics-step gate for clean migration or explicit asynchronous execution",
            ),
            DeclareLaunchArgument(
                "method_name", default_value="",
                description="Exact native method name; empty retains JSON or full_local_static_core",
            ),
            DeclareLaunchArgument("position_error_m", default_value="0.0"),
            DeclareLaunchArgument("yaw_error_rad", default_value="0.0"),
            DeclareLaunchArgument("bias_y_m", default_value="0.0"),
            DeclareLaunchArgument("observation_delay_s", default_value="0.0"),
            DeclareLaunchArgument("execution_delay_s", default_value="0.0"),
            SetEnvironmentVariable("GAZEBO_MODEL_DATABASE_URI", ""),
            SetEnvironmentVariable("OPENBLAS_NUM_THREADS", "1"),
            SetEnvironmentVariable("OMP_NUM_THREADS", "1"),
            SetEnvironmentVariable("MKL_NUM_THREADS", "1"),
            SetEnvironmentVariable(
                "GAZEBO_PLUGIN_PATH",
                [plugin, ":", EnvironmentVariable("GAZEBO_PLUGIN_PATH", default_value="")],
            ),
            OpaqueFunction(function=setup),
        ]
    )
