#include "amr_control_core/replay_reference_stop.hpp"

#include <cstdio>
#include <cstring>

namespace amr_control_core {
namespace {
using Json = nlohmann::json;
Json bounds(Binary64Interval value) { return Json::array({value.lower, value.upper}); }
std::string binary64(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  char text[17]{};
  std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(bits));
  return text;
}
Json exact_bounds(Binary64Interval value) { return Json::array({binary64(value.lower), binary64(value.upper)}); }
double number(const Json& value) {
  if (value.is_number()) return value.get<double>();
  if (value == "inf") return std::numeric_limits<double>::infinity();
  if (value == "-inf") return -std::numeric_limits<double>::infinity();
  if (value == "nan") return std::numeric_limits<double>::quiet_NaN();
  throw std::invalid_argument("Invalid reference-stop replay scalar");
}
template<std::size_t N> std::array<double, N> vector(const Json& value) {
  if (!value.is_array() || value.size() != N)
    throw std::invalid_argument("Invalid reference-stop replay vector shape");
  std::array<double, N> result{};
  for (std::size_t i = 0; i < N; ++i) result[i] = number(value[i]);
  return result;
}
}  // namespace

Json reference_stop_record(const ControllerConfig& config, const ReferenceStopGeometry& value) {
  Json record{{"qualified", value.qualified}, {"reason", reference_stop_reason(value.reason)},
    {"longitudinal_budget_upper", nullptr}, {"angular_budget_upper", nullptr},
    {"position_envelope_upper", nullptr}, {"static_margin_lower", nullptr},
    {"static_entities", Json::array()}};
  if (!value.bounds_available) return record;
  record["longitudinal_budget_upper"] = value.longitudinal_budget_upper;
  record["angular_budget_upper"] = value.angular_budget_upper;
  record["position_envelope_upper"] = value.position_envelope_upper;
  record["static_margin_lower"] = value.static_margin_lower;
  for (const auto& entity : value.static_entities) {
    const std::size_t count = entity.rectangle ? config.obstacles.size : config.walls.size;
    if (entity.index >= count) throw std::invalid_argument("Reference-stop entity outside the complete static map");
    const auto& label = entity.rectangle ? config.obstacles[entity.index].label : config.walls[entity.index].label;
    record["static_entities"].push_back(Json::array({entity.rectangle ? "rectangle" : "wall", label,
      entity.center_distance_lower, entity.protected_tube_margin_lower}));
  }
  return record;
}

Json reference_stop_replay(const std::string& operation, const Json& input) {
  if (operation == "reference_stop_budget") {
    const auto value = sampled_stopping_budget_bounds(number(input.at("speed")),
      number(input.at("stop_rate")), number(input.at("gamma")), number(input.at("dt")));
    return Json{{"bounds", bounds(value)}, {"binary64_bounds", exact_bounds(value)}};
  }
  if (operation == "reference_stop_root") {
    const auto value = vector<2>(input.at("interval"));
    const auto result = reference_stop_root_bounds({value[0], value[1]});
    return Json{{"bounds", bounds(result)}, {"binary64_bounds", exact_bounds(result)}};
  }
  if (operation == "reference_stop_trigonometry") {
    const auto value = reference_stop_trigonometric_bounds(number(input.at("angle")));
    return Json{{"cosine", bounds(value.cosine)}, {"sine", bounds(value.sine)},
      {"binary64_cosine", exact_bounds(value.cosine)}, {"binary64_sine", exact_bounds(value.sine)}};
  }
  if (operation == "reference_stop_geometry") {
    const auto config = config_from_json(input.at("config").dump());
    const std::size_t index = input.value("index", std::size_t{0});
    if (index >= config.count) throw std::invalid_argument("Reference-stop robot outside the configured fleet");
    ReferenceStopWorkspace workspace(config);
    const auto& value = workspace.qualify(vector<5>(input.at("state")), vector<3>(input.at("goal")),
      config.shapes[index], config.stopping, number(input.at("position_tolerance")), number(input.at("clearance")));
    return reference_stop_record(workspace.config(), value);
  }
  throw std::invalid_argument("Unsupported reference-stop replay operation: " + operation);
}

}  // namespace amr_control_core
