cmake_minimum_required(VERSION 3.16)
project(amr_control_core VERSION 0.1.0 LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)
find_package(Boost REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Locate headers and the native library from the selected CasADi installation.
set(AMR_CASADI_ROOT "" CACHE PATH "Native CasADi distribution with include/ and libcasadi.so")
if(NOT AMR_CASADI_ROOT)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import casadi,pathlib; print(pathlib.Path(casadi.__file__).parent)"
    RESULT_VARIABLE casadi_query_status OUTPUT_VARIABLE AMR_CASADI_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_VARIABLE casadi_query_error)
  if(NOT casadi_query_status EQUAL 0)
    message(FATAL_ERROR "A native CasADi installation is required: ${casadi_query_error}")
  endif()
endif()
find_path(AMR_CASADI_INCLUDE casadi/casadi.hpp PATHS "${AMR_CASADI_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(AMR_CASADI_LIBRARY NAMES casadi PATHS "${AMR_CASADI_ROOT}" NO_DEFAULT_PATH REQUIRED)
message(STATUS "Stage3 native CasADi: ${AMR_CASADI_LIBRARY}")

add_library(amr_control_core SHARED
  src/geometry.cpp src/sampling.cpp src/baseline_geometry.cpp
  src/qp.cpp src/responsibility.cpp src/config.cpp src/controller.cpp src/dmpc.cpp src/dmpc_worker.cpp
  src/finite_target.cpp src/finite_execution.cpp src/reference_stop.cpp src/pocket_policy.cpp
  src/terminal_policy.cpp src/native_task_policy.cpp src/exact_hold.cpp)
target_compile_features(amr_control_core PUBLIC cxx_std_17)
target_compile_options(amr_control_core PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
target_include_directories(amr_control_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(amr_control_core SYSTEM PRIVATE "${AMR_CASADI_INCLUDE}")
target_include_directories(amr_control_core SYSTEM PRIVATE "${Boost_INCLUDE_DIRS}")
target_link_libraries(amr_control_core PUBLIC nlohmann_json::nlohmann_json
  PRIVATE Threads::Threads "${AMR_CASADI_LIBRARY}")
set_target_properties(amr_control_core PROPERTIES
  BUILD_RPATH "${AMR_CASADI_ROOT}" INSTALL_RPATH "${AMR_CASADI_ROOT}")

add_executable(native_replay src/native_replay.cpp src/replay_geometry.cpp src/replay_finite_target.cpp
  src/replay_reference_stop.cpp src/replay_constraint_snapshot.cpp)
target_compile_features(native_replay PRIVATE cxx_std_17)
target_compile_options(native_replay PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
target_link_libraries(native_replay PRIVATE amr_control_core)

install(TARGETS amr_control_core EXPORT amr_control_core_targets
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME} INCLUDES DESTINATION include)
install(TARGETS native_replay RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(amr_control_core_targets HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_libraries(amr_control_core)
ament_export_dependencies(nlohmann_json)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  add_executable(benchmark_scalability_native test/benchmark_scalability.cpp)
  target_compile_features(benchmark_scalability_native PRIVATE cxx_std_17)
  target_compile_options(benchmark_scalability_native PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
  target_link_libraries(benchmark_scalability_native PRIVATE amr_control_core)
  ament_add_gtest(scalability_contract test/test_scalability.cpp)
  target_compile_features(scalability_contract PRIVATE cxx_std_17)
  target_compile_options(scalability_contract PRIVATE -fno-fast-math -ffp-contract=off)
  target_compile_definitions(scalability_contract PRIVATE
    SCALABILITY_CONFIG_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../../configs/stage_c_native_full.json")
  target_link_libraries(scalability_contract amr_control_core)
  ament_add_gtest(control_contract test/test_control_contract.cpp)
  target_compile_features(control_contract PRIVATE cxx_std_17)
  target_compile_options(control_contract PRIVATE -fno-fast-math -ffp-contract=off)
  target_link_libraries(control_contract amr_control_core)
  ament_add_gtest(geometry_contract test/test_geometry_contract.cpp)
  target_compile_features(geometry_contract PRIVATE cxx_std_17)
  target_compile_options(geometry_contract PRIVATE -fno-fast-math -ffp-contract=off)
  target_link_libraries(geometry_contract amr_control_core)
  ament_add_gtest(finite_target_contract test/test_finite_target.cpp)
  target_compile_features(finite_target_contract PRIVATE cxx_std_17)
  target_compile_options(finite_target_contract PRIVATE -fno-fast-math -ffp-contract=off)
  target_link_libraries(finite_target_contract amr_control_core)
  ament_add_gtest(finite_execution_contract test/test_finite_execution.cpp)
  target_compile_features(finite_execution_contract PRIVATE cxx_std_17)
  target_compile_options(finite_execution_contract PRIVATE -fno-fast-math -ffp-contract=off)
  target_link_libraries(finite_execution_contract amr_control_core)
  foreach(contract reference_stop pocket_policy exact_hold replan_epoch dmpc_execution dmpc_async diagnostic_assumption slew_viability branch_cost)
    ament_add_gtest(${contract}_contract test/test_${contract}.cpp)
    target_compile_features(${contract}_contract PRIVATE cxx_std_17)
    target_compile_options(${contract}_contract PRIVATE -fno-fast-math -ffp-contract=off)
    target_link_libraries(${contract}_contract amr_control_core)
  endforeach()
  ament_add_gtest(native_task_contract test/test_native_task_policy.cpp)
  target_compile_features(native_task_contract PRIVATE cxx_std_17)
  target_compile_options(native_task_contract PRIVATE -fno-fast-math -ffp-contract=off)
  target_link_libraries(native_task_contract amr_control_core)
  get_property(amr_core_test_names DIRECTORY PROPERTY TESTS)
  set_tests_properties(${amr_core_test_names} PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}:$ENV{LD_LIBRARY_PATH}")
endif()

ament_package()
