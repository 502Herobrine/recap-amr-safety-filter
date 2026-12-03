#include "scalability_scene.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>
#include <sched.h>

using namespace scalability;
using Clock = std::chrono::steady_clock;
using Samples = std::map<std::string, std::vector<double>>;

namespace {
Json statistics(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  auto percentile = [&](double fraction) {
    const double index = fraction * (values.size() - 1);
    const auto low = static_cast<std::size_t>(index);
    const auto high = std::min(low + 1, values.size() - 1);
    return values[low] + (values[high] - values[low]) * (index - low);
  };
  double sum = 0;
  for (double value : values) sum += value;
  return {{"samples", values.size()}, {"p50", percentile(.5)}, {"p99", percentile(.99)},
          {"max", values.back()}, {"min", values.front()}, {"mean", sum / values.size()}};
}
Json statistics(const Samples& samples) {
  Json result;
  for (const auto& item : samples) result[item.first] = statistics(item.second);
  return result;
}
void save(const std::filesystem::path& path, const Json& value) {
  std::ofstream stream(path); stream << value.dump(2) << '\n';
}

// Exact held NET samples plus a Hausdorff speed bound between adjacent samples.
std::array<double, 2> clearance(const FleetInput& input, const StepResult& result,
                                const ControllerConfig& config) {
  constexpr int substeps = 10;
  std::array<double, 2> minima{1e100, 1e100};
  std::array<double, kMaxRobots> speed{};
  for (std::size_t i = 0; i < input.count; ++i) {
    const auto net = applied_net_control(input, result, i, config.stopping.dt);
    const auto end = predict_held_net_state(input.states[i], net, config.stopping.dt);
    speed[i] = std::max(std::abs(input.states[i][3]), std::abs(end[3])) +
      config.shapes[i].radius() * std::max(std::abs(input.states[i][4]), std::abs(end[4]));
  }
  for (int k = 0; k <= substeps; ++k) {
    std::array<State, kMaxRobots> states{};
    for (std::size_t i = 0; i < input.count; ++i) {
      states[i] = predict_held_net_state(input.states[i], applied_net_control(input, result, i, config.stopping.dt),
                                       config.stopping.dt * k / substeps);
      for (const auto& wall : config.walls) for (const auto& point : corners(states[i], config.shapes[i]))
        minima[1] = std::min(minima[1], wall.offset - dot(wall.normal, point) - speed[i] * config.stopping.dt / (2 * substeps));
      for (const auto& obstacle : config.obstacles)
        minima[1] = std::min(minima[1], rectangle_distance(states[i], obstacle.state, config.shapes[i], obstacle.shape) -
                            speed[i] * config.stopping.dt / (2 * substeps));
    }
    for (std::size_t i = 0; i < input.count; ++i) for (std::size_t j = i + 1; j < input.count; ++j)
      minima[0] = std::min(minima[0], rectangle_distance(states[i], states[j], config.shapes[i], config.shapes[j]) -
                          (speed[i] + speed[j]) * config.stopping.dt / (2 * substeps));
  }
  return minima;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "benchmark_scalability_native CONFIG OUTPUT_DIRECTORY\n"; return 2; }
  const std::filesystem::path output = std::filesystem::absolute(argv[2]);
  const auto root = std::filesystem::current_path();
  if (output.empty()) return 2;
  if (std::filesystem::space(root).available < 2ULL * 1024 * 1024 * 1024) return 3;
  cpu_set_t affinity; CPU_ZERO(&affinity); sched_getaffinity(0, sizeof(affinity), &affinity);
  if (CPU_COUNT(&affinity) != 1 || !CPU_ISSET(0, &affinity)) {
    std::cerr << "Timing requires taskset -c 0\n"; return 2;
  }
  std::ifstream maps("/proc/self/maps");
  std::string mapping, library;
  while (std::getline(maps, mapping)) if (mapping.find("/libamr_control_core.so") != std::string::npos) {
    library = mapping.substr(mapping.find_last_of(' ') + 1); break;
  }
  const auto expected_library = std::filesystem::canonical(argv[0]).parent_path() / "libamr_control_core.so";
  if (library != expected_library.string()) {
    std::cerr << "Prepend the worktree build directory to LD_LIBRARY_PATH\n"; return 2;
  }
  std::filesystem::create_directories(output);
  Json summary{{"status", "running"}, {"git_head", "fd7fa06"}, {"method", "full_local_static_core"},
    {"cpu", 0}, {"dt_s", .02}, {"seeds", {3001, 3002, 3003}}, {"steps_per_seed", 250},
    {"warmup_steps", 10}, {"steady_steps_per_seed", 240}, {"groups", Json::object()},
    {"clock", "std::chrono::steady_clock"}, {"control_library_path", library}, {"braked_steps", 0},
    {"units", "ms unless stated in field name"}};
  save(output / "scalability_summary.json", summary);
  for (std::size_t count : {2u, 4u, 6u, 8u}) {
    Samples first, warmup, steady;
    Json records = Json::array(), declarations = Json::array();
    for (unsigned seed : {3001u, 3002u, 3003u}) {
      if (std::filesystem::space(root).available < 2ULL * 1024 * 1024 * 1024) return 3;
      auto task = scene(argv[1], count, seed);
      declarations.push_back({{"seed", seed}, {"configuration", task.declaration}});
      save(output / ("N" + std::to_string(count) + "_configurations.json"), declarations);
      Controller controller(task.config);
      for (int step = 0; step < 250; ++step) {
        references(task.input, task.config);
        const auto start = Clock::now();
        const auto& result = controller.step(task.input);
        const double step_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto active_pairs = interacting(result);
        const auto expected_pairs = count * (count - 1) / 2;
        double rows_sum = 0, rows_max = 0, tier1 = 0, allocated = 0, period_rows = 0, wall_rows = 0;
        std::array<std::size_t, kMaxRobots> static_prefix_counts{};
        static_prefix_counts.fill(kMaxRows);
        Json row_counts = Json::array();
        for (std::size_t i = 0; i < count; ++i) {
          const auto& robot = result.robots[i];
          if (!finite(robot.net_control) || !finite(robot.raw_control)) return 4;
          rows_sum += robot.rows.size; rows_max = std::max(rows_max, double(robot.rows.size));
          row_counts.push_back(robot.rows.size);
          tier1 += robot.tier == 1;
          for (const auto& row : robot.rows) wall_rows += row.family == "wall";
        }
        for (const auto& pair : result.pairs) {
          allocated += pair.allocations.size; period_rows += pair.period.rows.size;
          static_prefix_counts[pair.first] = std::min(static_prefix_counts[pair.first], pair.original_prefix_counts[0]);
          static_prefix_counts[pair.second] = std::min(static_prefix_counts[pair.second], pair.original_prefix_counts[1]);
        }
        double static_prefix_rows = 0;
        std::size_t static_prefix_min = kMaxRows;
        Json static_counts = Json::array();
        for (std::size_t i = 0; i < count; ++i) {
          static_prefix_rows += static_prefix_counts[i];
          static_prefix_min = std::min(static_prefix_min, static_prefix_counts[i]);
          static_counts.push_back(static_prefix_counts[i]);
        }
        Json metrics{{"step_ms", step_ms}, {"step_per_robot_ms", step_ms / count},
          {"geometry_ms", result.timing.geometry_s * 1000}, {"constraints_ms", result.timing.constraints_s * 1000},
          {"responsibility_ms", result.timing.responsibility_s * 1000}, {"qp_ms", result.timing.qp_s * 1000},
          {"qualification_ms", result.timing.qualification_s * 1000}, {"guidance_ms", result.timing.guidance_s * 1000},
          {"active_pairs", active_pairs}, {"rows_per_robot_mean", rows_sum / count},
          {"rows_per_robot_peak", rows_max}, {"tier1_fraction", tier1 / count},
          {"allocation_rows", allocated}, {"period_rows", period_rows}, {"static_prefix_rows", static_prefix_rows},
          {"static_prefix_rows_per_robot_min", static_prefix_min},
          {"wall_rows", wall_rows},
          {"qualified", int(result.qualified)}, {"braked", int(!result.qualified)}};
        const auto bounds = clearance(task.input, result, task.config);
        metrics["pair_clearance_lower_bound_m"] = bounds[0];
        metrics["wall_clearance_lower_bound_m"] = bounds[1];
        Json record{{"robot_count", count}, {"seed", seed}, {"step", step}, {"metrics", metrics}, {"rows_per_robot", row_counts},
                    {"static_prefix_rows_per_robot", static_counts},
                    {"pair_clearance_lower_bound_m", bounds[0]}, {"wall_clearance_lower_bound_m", bounds[1]}};
        record["states"] = Json::array(); record["net_controls"] = Json::array();
        record["raw_controls"] = Json::array(); record["pair_branches"] = Json::array();
        for (std::size_t i = 0; i < count; ++i) {
          record["states"].push_back(task.input.states[i]);
          const auto net = applied_net_control(task.input, result, i, task.config.stopping.dt);
          record["net_controls"].push_back(net);
          record["raw_controls"].push_back(result.qualified ? result.robots[i].raw_control :
            raw_control(task.input.states[i], net, task.config.drives[i]));
        }
        for (const auto& pair : result.pairs) record["pair_branches"].push_back(pair.selected_branch);
        if (!result.qualified) summary["braked_steps"] = summary["braked_steps"].get<int>() + 1;
        const bool safe = bounds[0] >= .02 && bounds[1] >= .02;
        if (safe) record["history_committed"] = advance(controller, task.input, result);
        if (active_pairs != expected_pairs || static_prefix_min == 0 || wall_rows == 0 || !safe ||
            !result.qualified || !record.value("history_committed", false)) {
          records.push_back(record);
          save(output / ("N" + std::to_string(count) + "_records.json"), records);
          summary["status"] = "stopped";
          summary["stop_record"] = record;
          summary["stop_reason"] = active_pairs != expected_pairs ? "Missing interaction branches" :
            static_prefix_min == 0 || wall_rows == 0 ? "Missing static wall support" :
            !safe ? "Full clearance below 20 mm" : !result.qualified ? "Unqualified candidate braked" : "Actual hold commit failed";
          save(output / "scalability_summary.json", summary);
          return 5;
        }
        auto& samples = step == 0 ? first : step < 10 ? warmup : steady;
        for (auto it = metrics.begin(); it != metrics.end(); ++it) samples[it.key()].push_back(it.value().get<double>());
        records.push_back(record);
      }
    }
    summary["groups"][std::to_string(count)] = {{"robot_count", count}, {"expected_pairs", count * (count - 1) / 2},
      {"first_step", statistics(first)}, {"warmup_steps_1_to_9", statistics(warmup)}, {"steady", statistics(steady)},
      {"braked_steps", 0}};
    save(output / ("N" + std::to_string(count) + "_records.json"), records);
    save(output / ("N" + std::to_string(count) + "_configurations.json"), declarations);
    save(output / "scalability_summary.json", summary);
    std::cout << "N=" << count << ": 720 steady fleet cycles, pairs=" << count * (count - 1) / 2 << '\n';
  }
  summary["status"] = "complete";
  save(output / "scalability_summary.json", summary);
  return 0;
}
