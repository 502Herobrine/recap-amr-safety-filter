#pragma once

#include <nlohmann/json.hpp>

namespace amr_control_core {
// Offline reconstruction of recorded rows. This interface never calls a
// controller step, an allocator or a QP, and never chooses a new branch.
nlohmann::json constraint_snapshot_replay(const nlohmann::json& input);
}  // namespace amr_control_core
