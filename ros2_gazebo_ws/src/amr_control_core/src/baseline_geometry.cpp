#include "amr_control_core/geometry.hpp"

#include <algorithm>
#include <limits>

namespace amr_control_core {
namespace {
template<std::size_t N> GeometryEvaluation soft_extreme(const std::array<GeometryEvaluation, N>& jets,
                                                       double scale, std::size_t dimension) {
  double top = -std::numeric_limits<double>::infinity();
  for (const auto& jet : jets) top = std::max(top, scale * jet.value);
  std::array<double, N> weights{};
  double total = 0;
  for (std::size_t k = 0; k < N; ++k) {
    const double value = scale * jets[k].value - top;
    weights[k] = value < -746 ? 0 : std::exp(value);
    total += weights[k];
  }
  GeometryEvaluation result{};
  result.dimension = dimension;
  result.value = (top + std::log(total)) / scale;
  for (double& weight : weights) weight /= total;
  for (std::size_t r = 0; r < dimension; ++r)
    for (std::size_t k = 0; k < N; ++k) result.gradient[r] += weights[k] * jets[k].gradient[r];
  for (std::size_t r = 0; r < dimension; ++r) for (std::size_t s = 0; s < dimension; ++s) {
    double mean = 0, covariance = 0;
    for (std::size_t k = 0; k < N; ++k) {
      mean += weights[k] * jets[k].hessian[r][s];
      covariance += weights[k] * jets[k].gradient[r] * jets[k].gradient[s];
    }
    result.hessian[r][s] = mean + scale * (covariance - result.gradient[r] * result.gradient[s]);
  }
  return result;
}
}

GeometryEvaluation polygon_pair_geometry(const State& qi, const State& qj, const Rectangle& hi,
                                          const Rectangle& hj, double kappa, double clearance) {
  if (!finite(qi) || !finite(qj) || !std::isfinite(kappa) || kappa <= 0 ||
      !std::isfinite(clearance) || clearance < 0)
    throw std::invalid_argument("Invalid polygon geometry parameters");
  constexpr std::array<Vec2, 4> normals{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}};
  constexpr std::array<Vec2, 4> signs{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
  std::array<GeometryEvaluation, 8> faces{};
  for (int owner = 0; owner < 2; ++owner) {
    const auto& qf = owner == 0 ? qi : qj;
    const auto& qv = owner == 0 ? qj : qi;
    const auto& hf = owner == 0 ? hi : hj;
    const auto& hv = owner == 0 ? hj : hi;
    const double cf = std::cos(qf[2]), sf = std::sin(qf[2]);
    const double cv = std::cos(qv[2]), sv = std::sin(qv[2]);
    const std::array<int, 6> mapping = owner == 0 ? std::array<int, 6>{0, 1, 2, 3, 4, 5} :
                                                  std::array<int, 6>{3, 4, 5, 0, 1, 2};
    for (int face = 0; face < 4; ++face) {
      const auto normal = normals[face];
      const double nx = cf * normal[0] - sf * normal[1], ny = sf * normal[0] + cf * normal[1];
      const double dx = -ny, dy = nx;
      std::array<GeometryEvaluation, 4> vertices{};
      for (int corner = 0; corner < 4; ++corner) {
        const double sx = signs[corner][0] * hv.half_length, sy = signs[corner][1] * hv.half_width;
        const double wx = cv * sx - sv * sy, wy = sv * sx + cv * sy, dwx = -wy, dwy = wx;
        const double px = (qv[0] + wx) - qf[0], py = (qv[1] + wy) - qf[1];
        const double projection = nx * px + ny * py;
        auto& jet = vertices[corner];
        jet.dimension = 6;
        jet.value = projection - (face < 2 ? hf.half_length : hf.half_width);
        jet.gradient[mapping[0]] = -nx; jet.gradient[mapping[1]] = -ny;
        jet.gradient[mapping[2]] = dx * px + dy * py;
        jet.gradient[mapping[3]] = nx; jet.gradient[mapping[4]] = ny;
        jet.gradient[mapping[5]] = nx * dwx + ny * dwy;
        const std::array<std::pair<int, double>, 4> terms{{{0, -dx}, {1, -dy}, {3, dx}, {4, dy}}};
        for (const auto& term : terms) {
          jet.hessian[mapping[term.first]][mapping[2]] = term.second;
          jet.hessian[mapping[2]][mapping[term.first]] = term.second;
        }
        jet.hessian[mapping[2]][mapping[2]] = -projection;
        jet.hessian[mapping[2]][mapping[5]] = dx * dwx + dy * dwy;
        jet.hessian[mapping[5]][mapping[2]] = dx * dwx + dy * dwy;
        jet.hessian[mapping[5]][mapping[5]] = -(nx * wx + ny * wy);
      }
      faces[4 * owner + face] = soft_extreme(vertices, -kappa, 6);
    }
  }
  auto result = soft_extreme(faces, kappa, 6);
  result.value -= std::log(8.0) / kappa;
  result.value -= clearance;
  return result;
}
GeometryEvaluation polygon_wall_geometry(const State& q, const Wall& wall, const Rectangle& half,
                                          double kappa, double clearance) {
  if (!finite(q) || !std::isfinite(kappa) || kappa <= 0 || !std::isfinite(clearance) || clearance < 0)
    throw std::invalid_argument("Invalid polygon wall parameters");
  const double c = std::cos(q[2]), s = std::sin(q[2]);
  constexpr std::array<Vec2, 4> signs{{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}};
  std::array<GeometryEvaluation, 4> vertices{};
  for (int k = 0; k < 4; ++k) {
    const double x = signs[k][0] * half.half_length, y = signs[k][1] * half.half_width;
    const double wx = c * x - s * y, wy = s * x + c * y;
    auto& jet = vertices[k];
    jet.value = wall.offset - ((q[0] + wx) * wall.normal[0] + (q[1] + wy) * wall.normal[1]);
    jet.gradient[0] = -wall.normal[0]; jet.gradient[1] = -wall.normal[1];
    jet.gradient[2] = -((-wy) * wall.normal[0] + wx * wall.normal[1]);
    jet.hessian[2][2] = wx * wall.normal[0] + wy * wall.normal[1];
  }
  auto result = soft_extreme(vertices, -kappa, 3);
  result.value -= clearance;
  return result;
}

}  // namespace amr_control_core
