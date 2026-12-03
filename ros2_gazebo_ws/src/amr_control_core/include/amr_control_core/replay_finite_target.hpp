#pragma once

#include "amr_control_core/finite_target.hpp"
#include <nlohmann/json.hpp>

namespace amr_control_core {
// Offline numerical replay only; production calls FiniteTargetWorkspace.
nlohmann::json finite_target_replay(const nlohmann::json&);
nlohmann::json finite_target_record(const ControllerConfig&, const StepResult& candidate,
                                   std::size_t robot, const FiniteTargetResult&);
}  // namespace amr_control_core
