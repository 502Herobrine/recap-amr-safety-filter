#pragma once

#include "amr_control_core/reference_stop.hpp"
#include <nlohmann/json.hpp>

namespace amr_control_core {

// Offline diagnostics and binary64 migration replay. The production geometry
// gate uses its preconstructed ReferenceStopWorkspace directly.
nlohmann::json reference_stop_record(const ControllerConfig&, const ReferenceStopGeometry&);
nlohmann::json reference_stop_replay(const std::string& operation, const nlohmann::json& input);

}  // namespace amr_control_core
