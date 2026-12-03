cmake_minimum_required(VERSION 3.8)
project(distributed_controller)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(amr_control_core REQUIRED)
find_package(amr_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)
add_executable(safety_filter_native src/native_safety_node.cpp)
add_executable(safety_filter_fleet_native src/native_fleet_safety_node.cpp)
target_compile_features(safety_filter_fleet_native PRIVATE cxx_std_17)
target_compile_options(safety_filter_fleet_native PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
target_include_directories(safety_filter_fleet_native PRIVATE include)
ament_target_dependencies(safety_filter_fleet_native amr_interfaces
  rclcpp rclcpp_lifecycle lifecycle_msgs nav_msgs std_msgs std_srvs)
target_link_libraries(safety_filter_fleet_native amr_control_core::amr_control_core
  nlohmann_json::nlohmann_json Threads::Threads)
add_executable(motor_calibration_native src/motor_calibration_node.cpp)
target_compile_features(motor_calibration_native PRIVATE cxx_std_17)
target_compile_options(motor_calibration_native PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
target_include_directories(motor_calibration_native PRIVATE include)
ament_target_dependencies(motor_calibration_native amr_interfaces rclcpp rclcpp_lifecycle rcl_interfaces lifecycle_msgs nav_msgs std_msgs)
target_link_libraries(motor_calibration_native amr_control_core::amr_control_core nlohmann_json::nlohmann_json Threads::Threads)
target_compile_features(safety_filter_native PRIVATE cxx_std_17)
target_compile_options(safety_filter_native PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
target_include_directories(safety_filter_native PRIVATE include)
ament_target_dependencies(safety_filter_native amr_interfaces
  rclcpp rclcpp_lifecycle lifecycle_msgs nav_msgs std_msgs std_srvs)
target_link_libraries(safety_filter_native amr_control_core::amr_control_core
  nlohmann_json::nlohmann_json Threads::Threads)
ament_python_install_package(${PROJECT_NAME})
# Install the existing numerical implementation, without copying or forking it.
ament_python_install_package(python_sim PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../python_sim")
install(PROGRAMS scripts/safety_filter scripts/scenario_node scripts/telemetry_node
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
install(TARGETS safety_filter_native safety_filter_fleet_native motor_calibration_native DESTINATION lib/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(calibration_reader test/test_calibration_reader.cpp)
  target_compile_features(calibration_reader PRIVATE cxx_std_17)
  target_compile_options(calibration_reader PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
  target_include_directories(calibration_reader PRIVATE include)
  ament_target_dependencies(calibration_reader amr_interfaces)
  ament_add_pytest_test(motor_calibration_profiles test/test_motor_calibration_profiles.py TIMEOUT 60)
  ament_add_pytest_test(motor_calibration_audit test/test_motor_calibration_audit.py TIMEOUT 60
    ENV AMR_NUMBA=0 AMR_SAMPLED_NUMBA=0 NUMBA_DISABLE_JIT=1
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1)
  ament_add_pytest_test(motor_calibration_physical_identity test/test_motor_calibration_physical_identity.py TIMEOUT 60
    ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1)
  ament_add_gtest(native_transport test/test_native_transport.cpp)
  target_compile_features(native_transport PRIVATE cxx_std_17)
  target_include_directories(native_transport PRIVATE include)
  ament_target_dependencies(native_transport amr_interfaces)
  target_link_libraries(native_transport amr_control_core::amr_control_core)
  ament_add_gtest(native_fleet_execution test/test_native_fleet_execution.cpp)
  target_compile_features(native_fleet_execution PRIVATE cxx_std_17)
  target_compile_options(native_fleet_execution PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
  target_include_directories(native_fleet_execution PRIVATE include)
  ament_target_dependencies(native_fleet_execution amr_interfaces)
  target_link_libraries(native_fleet_execution amr_control_core::amr_control_core Threads::Threads)
  ament_add_gtest(native_fleet_audit test/test_native_fleet_audit.cpp TIMEOUT 30)
  target_compile_features(native_fleet_audit PRIVATE cxx_std_17)
  target_compile_options(native_fleet_audit PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
  target_include_directories(native_fleet_audit PRIVATE include)
  target_compile_definitions(native_fleet_audit PRIVATE AUDIT_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../../..")
  ament_target_dependencies(native_fleet_audit amr_interfaces rclcpp rclcpp_lifecycle lifecycle_msgs nav_msgs std_msgs std_srvs)
  target_link_libraries(native_fleet_audit amr_control_core::amr_control_core nlohmann_json::nlohmann_json Threads::Threads)
  ament_add_pytest_test(physical_task_policy test/test_physical_task_policy.py TIMEOUT 60
    ENV AMR_NUMBA=0 AMR_SAMPLED_NUMBA=0 NUMBA_DISABLE_JIT=1
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1)
  ament_add_pytest_test(native_ros_node test/test_native_ros_node.py TIMEOUT 120
    ENV ROS_DOMAIN_ID=76 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1)
  ament_add_pytest_test(runtime test/test_runtime.py TIMEOUT 180)
  ament_add_pytest_test(physical_audit test/test_physical_audit.py TIMEOUT 60)
  ament_add_pytest_test(calibration test/test_calibration.py TIMEOUT 60)
  ament_add_pytest_test(validation test/test_validation.py TIMEOUT 60)
  ament_add_pytest_test(cascade test/test_cascade.py TIMEOUT 180)
  ament_add_pytest_test(ros_node test/test_ros_node.py TIMEOUT 60
    ENV ROS_DOMAIN_ID=74 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1)
  set(native_contract_test_env
    AMR_NUMBA=0 AMR_SAMPLED_NUMBA=0 NUMBA_DISABLE_JIT=1
    OPENBLAS_NUMBA_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_stage3_diagnostic_entry.py")
    ament_add_pytest_test(stage3_diagnostic_entry
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_stage3_diagnostic_entry.py"
      TIMEOUT 180 WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../.."
      ENV ${native_contract_test_env})
  endif()
  ament_add_pytest_test(native_fleet_wiring test/test_native_fleet_wiring.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(main_metadata_join test/test_main_metadata_join.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(main_metadata_wiring test/test_main_metadata_wiring.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(recorder_contract test/test_recorder_contract.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(native_execution_audit test/test_native_execution_audit.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(native_validation_preparation test/test_native_validation_preparation.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(native_calibration test/test_native_calibration.py TIMEOUT 60
    ENV ${native_contract_test_env})
  ament_add_pytest_test(native_runtime test/test_native_runtime.py TIMEOUT 180
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/test"
    ENV ${native_contract_test_env})
  ament_add_pytest_test(noise_index test/test_noise_index.py TIMEOUT 180
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/test"
    ENV ${native_contract_test_env})
  ament_add_pytest_test(native_task_wiring test/test_native_task_wiring.py TIMEOUT 180
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/test"
    ENV ${native_contract_test_env})
  ament_add_pytest_test(native_candidate_validation test/test_native_candidate_validation.py TIMEOUT 180
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/test"
    ENV ${native_contract_test_env})
endif()
ament_package()
