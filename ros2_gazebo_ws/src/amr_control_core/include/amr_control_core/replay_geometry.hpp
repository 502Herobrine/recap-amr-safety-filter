#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace amr_control_core {
nlohmann::json geometry_replay_case(const std::string& operation, const nlohmann::json& input);
}
