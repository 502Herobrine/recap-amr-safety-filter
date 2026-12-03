#include "amr_control_core/reference_stop.hpp"

#include <boost/multiprecision/cpp_int.hpp>
#include <cstring>
#include <nlohmann/json.hpp>

namespace amr_control_core {
namespace {
using boost::multiprecision::cpp_int;
using boost::multiprecision::cpp_rational;
using ExactUnsigned = boost::multiprecision::number<
  boost::multiprecision::cpp_int_backend<4096, 4096,
    boost::multiprecision::unsigned_magnitude, boost::multiprecision::unchecked, void>>;
using Interval = Binary64Interval;
using Reason = ReferenceStopReason;
constexpr double infinity = std::numeric_limits<double>::infinity();

double down(double value) noexcept { return std::nextafter(value, -infinity); }
double up(double value) noexcept { return std::nextafter(value, infinity); }
Interval point(double value) {
  if (!std::isfinite(value)) throw std::invalid_argument("A geometric qualification operand must be finite");
  return {value, value};
}
Interval add(const Interval& a, const Interval& b) noexcept {
  return {down(a.lower + b.lower), up(a.upper + b.upper)};
}
Interval subtract(const Interval& a, const Interval& b) noexcept {
  return {down(a.lower - b.upper), up(a.upper - b.lower)};
}
Interval multiply(const Interval& a, const Interval& b) noexcept {
  const std::array<double, 4> products{a.lower * b.lower, a.lower * b.upper,
                                       a.upper * b.lower, a.upper * b.upper};
  return {down(*std::min_element(products.begin(), products.end())),
            up(*std::max_element(products.begin(), products.end()))};
}
Interval divide(const Interval& a, const Interval& b) {
  if (b.lower <= 0.0 && b.upper >= 0.0)
    throw std::invalid_argument("The interval denominator must exclude zero");
  const std::array<double, 4> quotients{a.lower / b.lower, a.lower / b.upper,
                                       a.upper / b.lower, a.upper / b.upper};
  return {down(*std::min_element(quotients.begin(), quotients.end())),
            up(*std::max_element(quotients.begin(), quotients.end()))};
}
Interval minimum(const Interval& a, const Interval& b) noexcept {
  return {std::min(a.lower, b.lower), std::min(a.upper, b.upper)};
}
Interval absolute(const Interval& a) noexcept {
  if (a.lower <= 0.0 && a.upper >= 0.0) return {0.0, std::max(std::abs(a.lower), std::abs(a.upper))};
  return {std::min(std::abs(a.lower), std::abs(a.upper)), std::max(std::abs(a.lower), std::abs(a.upper))};
}
Interval square(const Interval& a) noexcept {
  auto result = multiply(absolute(a), absolute(a));
  result.lower = std::max(0.0, result.lower);
  return result;
}

struct BinaryComponents {
  std::uint64_t mantissa = 0;
  int exponent = -1074;
  bool negative = false;
};
BinaryComponents components(double value) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const int exponent = static_cast<int>((bits >> 52) & 0x7ff);
  const auto fraction = bits & ((std::uint64_t{1} << 52) - 1);
  return {exponent ? fraction | (std::uint64_t{1} << 52) : fraction,
          exponent ? exponent - 1023 - 52 : -1074, (bits >> 63) != 0};
}

// All possible binary64 mantissa/exponent cross products fit in 4096 bits.
// The fixed backend's allocator is void, so no heap allocation occurs here.
int compare_square(double candidate, double value) noexcept {
  const auto a = components(candidate), b = components(value);
  ExactUnsigned left = a.mantissa;
  left *= a.mantissa;
  ExactUnsigned right = b.mantissa;
  const int exponent_difference = 2 * a.exponent - b.exponent;
  if (exponent_difference >= 0) left <<= exponent_difference;
  else right <<= -exponent_difference;
  return left < right ? -1 : left > right ? 1 : 0;
}
double root_endpoint(double value, bool upper) {
  if (value == 0.0) return 0.0;
  if (!std::isfinite(value) || value < 0.0)
    throw std::invalid_argument("A square-root operand must be finite and nonnegative");
  double candidate = std::sqrt(value);
  if (!std::isfinite(candidate) || candidate < 0.0)
    throw std::invalid_argument("The initial square-root approximation must be finite and nonnegative");
  while (upper ? compare_square(candidate, value) < 0 : compare_square(candidate, value) > 0)
    candidate = std::nextafter(candidate, upper ? infinity : -infinity);
  double neighbor = std::nextafter(candidate, upper ? -infinity : infinity);
  while (neighbor >= 0.0 && std::isfinite(neighbor) &&
         (upper ? compare_square(neighbor, value) >= 0 : compare_square(neighbor, value) <= 0)) {
    candidate = neighbor;
    neighbor = std::nextafter(candidate, upper ? -infinity : infinity);
  }
  return candidate;
}

cpp_rational exact(double value) {
  if (!std::isfinite(value)) throw std::invalid_argument("Exact rational conversion requires finite binary64");
  const auto binary = components(value);
  cpp_int numerator = binary.mantissa, denominator = 1;
  if (binary.exponent >= 0) numerator <<= binary.exponent;
  else denominator <<= -binary.exponent;
  if (binary.negative) numerator = -numerator;
  return cpp_rational(numerator) / cpp_rational(denominator);
}
cpp_int round_positive_ratio(const cpp_int& numerator, const cpp_int& denominator) {
  cpp_int quotient = numerator / denominator;
  const cpp_int twice_remainder = 2 * (numerator % denominator);
  if (twice_remainder > denominator || (twice_remainder == denominator && (quotient & 1) != 0)) ++quotient;
  return quotient;
}
cpp_int nearest_integer(const cpp_rational& value) {
  cpp_int numerator = boost::multiprecision::numerator(value);
  const cpp_int denominator = boost::multiprecision::denominator(value);
  const bool negative = numerator < 0;
  if (negative) numerator = -numerator;
  cpp_int quotient = round_positive_ratio(numerator, denominator);
  return negative ? -quotient : quotient;
}

// Exact nearest-even conversion supplies the same starting point as Python's
// float(Fraction). Only bounded trigonometric operands use this conversion.
double nearest_binary64(const cpp_rational& value) {
  cpp_int numerator = boost::multiprecision::numerator(value);
  const cpp_int denominator = boost::multiprecision::denominator(value);
  const bool negative = numerator < 0;
  if (negative) numerator = -numerator;
  if (numerator == 0) return 0.0;
  int exponent = static_cast<int>(boost::multiprecision::msb(numerator)) -
    static_cast<int>(boost::multiprecision::msb(denominator));
  if (exponent >= 0 ? numerator < (denominator << exponent) : (numerator << -exponent) < denominator) --exponent;
  std::uint64_t bits = negative ? std::uint64_t{1} << 63 : 0;
  cpp_int significand;
  if (exponent < -1022) {
    significand = round_positive_ratio(numerator << 1074, denominator);
    bits |= significand.convert_to<std::uint64_t>();
  } else {
    const int shift = 52 - exponent;
    significand = shift >= 0 ? round_positive_ratio(numerator << shift, denominator) :
      round_positive_ratio(numerator, denominator << -shift);
    if (significand == (cpp_int{1} << 53)) { significand >>= 1; ++exponent; }
    if (exponent > 1023) throw std::overflow_error("Rational result is outside finite binary64");
    bits |= static_cast<std::uint64_t>(exponent + 1023) << 52;
    bits |= (significand - (cpp_int{1} << 52)).convert_to<std::uint64_t>();
  }
  double result = 0.0;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}
double export_fraction(const cpp_rational& value, bool upper) {
  double candidate = nearest_binary64(value);
  while (upper ? exact(candidate) < value : exact(candidate) > value)
    candidate = std::nextafter(candidate, upper ? infinity : -infinity);
  return candidate;
}

struct RationalInterval { cpp_rational lower, upper; };
RationalInterval fraction_multiply(const RationalInterval& a, const RationalInterval& b) {
  const std::array<cpp_rational, 4> products{a.lower * b.lower, a.lower * b.upper,
                                             a.upper * b.lower, a.upper * b.upper};
  return {*std::min_element(products.begin(), products.end()), *std::max_element(products.begin(), products.end())};
}
cpp_rational power(cpp_rational value, unsigned count) {
  cpp_rational result = 1;
  for (unsigned k = 0; k < count; ++k) result *= value;
  return result;
}
cpp_int factorial(unsigned count) {
  cpp_int result = 1;
  for (unsigned k = 2; k <= count; ++k) result *= k;
  return result;
}
RationalInterval arctan_bounds(unsigned denominator) {
  const cpp_rational x = cpp_rational(1) / denominator;
  cpp_rational total = 0, term = x;
  const cpp_rational x2 = x * x;
  for (unsigned k = 0; k < 100; ++k) {
    const cpp_rational summand = term / (2 * k + 1);
    if (k % 2) total -= summand;
    else total += summand;
    term *= x2;
  }
  const cpp_rational remainder = term / 201;
  return {total, total + remainder};
}
const RationalInterval& pi_bounds() {
  static const RationalInterval result = [] {
    const auto a = arctan_bounds(5), b = arctan_bounds(239);
    return RationalInterval{16 * a.lower - 4 * b.upper, 16 * a.upper - 4 * b.lower};
  }();
  return result;
}
RationalInterval polynomial(const RationalInterval& squared, unsigned parity, unsigned count) {
  std::array<cpp_rational, 21> coefficients{};
  for (unsigned k = 0; k < count; ++k) {
    coefficients[k] = cpp_rational(k % 2 ? -1 : 1) / factorial(2 * k + parity);
  }
  RationalInterval result{coefficients[count - 1], coefficients[count - 1]};
  for (unsigned k = count - 1; k-- > 0;) {
    result = fraction_multiply(result, squared);
    result.lower += coefficients[k]; result.upper += coefficients[k];
  }
  return result;
}
Interval export_enclosure(const RationalInterval& value, const cpp_rational& error) {
  cpp_rational lower = value.lower - error, upper = value.upper + error;
  lower = std::max(cpp_rational(-1), lower); upper = std::min(cpp_rational(1), upper);
  return {export_fraction(lower, false), export_fraction(upper, true)};
}

bool registered_map(const nlohmann::json& world, unsigned depth = 0) {
  if (!world.is_object() || depth > 64) return false;
  const auto kind = world.value("type", "corridor");
  if (kind == "rigid") return world.contains("base") && registered_map(world.at("base"), depth + 1);
  return kind == "corridor" || kind == "intersection" || kind == "warehouse";
}
Interval wall_distance(const std::array<Interval, 2>& position, const Wall& wall) {
  const std::array<Interval, 2> normal{point(wall.normal[0]), point(wall.normal[1])};
  const auto projection = add(multiply(position[0], normal[0]), multiply(position[1], normal[1]));
  const auto numerator = subtract(point(wall.offset), projection);
  const auto norm = reference_stop_root_bounds(add(square(normal[0]), square(normal[1])));
  return divide(numerator, norm);
}
Interval rectangle_distance(const std::array<Interval, 2>& position, const StaticRectangle& obstacle,
                            const TrigonometricBounds& angle) {
  const std::array<Interval, 2> delta{subtract(position[0], point(obstacle.state[0])),
                                      subtract(position[1], point(obstacle.state[1]))};
  const std::array<Interval, 2> local{
    add(multiply(angle.cosine, delta[0]), multiply(angle.sine, delta[1])),
    subtract(multiply(angle.cosine, delta[1]), multiply(angle.sine, delta[0]))};
  std::array<Interval, 2> outside{};
  const std::array<double, 2> extents{obstacle.shape.half_length, obstacle.shape.half_width};
  for (std::size_t k = 0; k < 2; ++k) {
    const auto excess = subtract(absolute(local[k]), point(extents[k]));
    outside[k] = {std::max(0.0, excess.lower), std::max(0.0, excess.upper)};
  }
  return reference_stop_root_bounds(add(square(outside[0]), square(outside[1])));
}
}  // namespace

Binary64Interval reference_stop_root_bounds(Binary64Interval value) {
  return {root_endpoint(std::max(0.0, value.lower), false), root_endpoint(value.upper, true)};
}
Binary64Interval sampled_stopping_budget_bounds(double speed, double stop_rate, double gamma, double dt) {
  if (!std::isfinite(speed) || !std::isfinite(stop_rate) || !std::isfinite(gamma) || !std::isfinite(dt))
    throw std::invalid_argument("The original stopping budget requires finite inputs");
  if (std::min({stop_rate, gamma, dt}) <= 0.0)
    throw std::invalid_argument("The original stopping budget requires positive rates and period");
  if (speed == 0.0) return {};
  const auto s = point(std::abs(speed)), a = point(stop_rate), g = point(gamma), h = point(dt);
  const auto switching = square(divide(multiply(point(2.0), a), g));
  std::array<Interval, 2> branches{}; std::size_t count = 0;
  if (s.lower <= switching.upper)
    branches[count++] = divide(multiply(point(4.0), multiply(s, reference_stop_root_bounds(s))), multiply(point(3.0), g));
  if (s.upper >= switching.lower)
    branches[count++] = add(divide(square(s), multiply(point(2.0), a)),
      divide(multiply(point(8.0), multiply(square(a), a)), multiply(point(3.0), square(square(g)))));
  if (!count) throw std::invalid_argument("The original switch interval has no branch");
  auto continuous = branches[0];
  if (count == 2) continuous = {std::min(branches[0].lower, branches[1].lower), std::max(branches[0].upper, branches[1].upper)};
  const auto capture = minimum(multiply(a, h), divide(multiply(square(g), square(h)), point(4.0)));
  const auto last = multiply(multiply(point(0.5), minimum(s, capture)), h);
  const auto result = add(continuous, last);
  if (!std::isfinite(result.lower) || !std::isfinite(result.upper))
    throw std::invalid_argument("The original budget cannot be enclosed in finite binary64");
  return result;
}
TrigonometricBounds reference_stop_trigonometric_bounds(double angle) {
  if (angle == 0.0) return {};
  if (!std::isfinite(angle)) throw std::invalid_argument("A static rectangle angle must be finite");
  const auto& pi = pi_bounds();
  const auto x = exact(angle);
  const cpp_int quotient = nearest_integer(x / (pi.lower + pi.upper));
  cpp_rational multiple_lower = 2 * quotient * pi.lower, multiple_upper = 2 * quotient * pi.upper;
  if (multiple_lower > multiple_upper) std::swap(multiple_lower, multiple_upper);
  const RationalInterval reduced{x - multiple_upper, x - multiple_lower};
  const cpp_rational magnitude = std::max(boost::multiprecision::abs(reduced.lower), boost::multiprecision::abs(reduced.upper));
  if (magnitude > 4) return {{-1.0, 1.0}, {-1.0, 1.0}};
  auto squared = fraction_multiply(reduced, reduced); squared.lower = std::max(cpp_rational(0), squared.lower);
  const auto cosine = polynomial(squared, 0, 21);
  const auto sine = fraction_multiply(reduced, polynomial(squared, 1, 20));
  const cpp_rational cosine_error = power(magnitude, 41) / factorial(41);
  const cpp_rational sine_error = power(magnitude, 40) / factorial(40);
  return {export_enclosure(cosine, cosine_error), export_enclosure(sine, sine_error)};
}
const char* reference_stop_reason(ReferenceStopReason reason) noexcept {
  switch (reason) {
    case Reason::Qualified: return "original_position_and_complete_static_tube_qualified";
    case Reason::UnsupportedStaticWorld: return "unsupported_static_world";
    case Reason::UnsupportedStateShapeStoppingLaw: return "unsupported_state_shape_or_stopping_law";
    case Reason::InvalidGoal: return "invalid_goal";
    case Reason::InvalidToleranceClearance: return "invalid_original_tolerance_or_clearance";
    case Reason::OutsideReverseVelocityDomain: return "outside_original_reverse_velocity_domain";
    case Reason::UnqualifiedNumericGeometry: return "unqualified_numeric_or_static_geometry";
    case Reason::OutsidePositionBudget: return "outside_original_position_budget";
    case Reason::StaticTubeNotInside: return "static_rotation_tube_not_inside";
  }
  return "unqualified_numeric_or_static_geometry";
}

struct ReferenceStopWorkspace::Scratch {
  ControllerConfig config;
  bool registered = false, numeric_map = true;
  std::array<TrigonometricBounds, kMaxStaticEntities> angles{};
  ReferenceStopGeometry result{};
  explicit Scratch(const ControllerConfig& source) : config(source) {
    try {
      const auto json = nlohmann::json::parse(source.canonical_config);
      registered = json.contains("scenario") && json.at("scenario").contains("world") && registered_map(json.at("scenario").at("world"));
      for (std::size_t i = 0; i < config.obstacles.size; ++i) {
        bool cached = false;
        for (std::size_t j = 0; j < i; ++j) if (config.obstacles[i].state[2] == config.obstacles[j].state[2]) {
          angles[i] = angles[j]; cached = true; break;
        }
        if (!cached) angles[i] = reference_stop_trigonometric_bounds(config.obstacles[i].state[2]);
      }
    } catch (const std::exception&) { numeric_map = false; }
  }
};
ReferenceStopWorkspace::ReferenceStopWorkspace(const ControllerConfig& config) : scratch_(std::make_unique<Scratch>(config)) {}
ReferenceStopWorkspace::~ReferenceStopWorkspace() = default;
const ControllerConfig& ReferenceStopWorkspace::config() const noexcept { return scratch_->config; }
const ReferenceStopGeometry& ReferenceStopWorkspace::qualify(const State& state, const Vec3& goal,
  const Rectangle& shape, const StoppingParameters& stop, double position_tolerance, double clearance) {
  auto& scratch = *scratch_; auto& result = scratch.result;
  result.qualified = result.bounds_available = false; result.static_entities.clear();
  result.longitudinal_budget_upper = result.angular_budget_upper = result.position_envelope_upper = result.static_margin_lower = 0.0;
  auto reject = [&](Reason reason) -> const ReferenceStopGeometry& {
    result.reason = reason;
    result.static_entities.clear();
    return result;
  };
  if (!scratch.registered) return reject(Reason::UnsupportedStaticWorld);
  if (!finite(goal)) return reject(Reason::InvalidGoal);
  if (!std::isfinite(position_tolerance) || position_tolerance <= 0.0 || !std::isfinite(clearance) || clearance < 0.0)
    return reject(Reason::InvalidToleranceClearance);
  if (!(stop.v_min <= state[3] && state[3] <= 0.0) || std::abs(state[4]) > stop.omega_max_reverse)
    return reject(Reason::OutsideReverseVelocityDomain);
  if (!scratch.numeric_map) return reject(Reason::UnqualifiedNumericGeometry);
  try {
    const auto budget = sampled_stopping_budget_bounds(state[3], stop.a_stop, stop.gamma_v, stop.dt);
    const auto angular = sampled_stopping_budget_bounds(state[4], stop.alpha_stop, stop.gamma_omega, stop.dt);
    const std::array<Interval, 2> position{point(state[0]), point(state[1])};
    const std::array<Interval, 2> goal_delta{subtract(position[0], point(goal[0])), subtract(position[1], point(goal[1]))};
    const auto goal_distance = reference_stop_root_bounds(add(square(goal_delta[0]), square(goal_delta[1])));
    const auto envelope = add(goal_distance, budget);
    const auto radius = reference_stop_root_bounds(add(square(point(shape.half_length)), square(point(shape.half_width))));
    const auto tube = add(add(radius, budget), point(clearance));
    double margin = infinity;
    for (std::size_t i = 0; i < scratch.config.walls.size; ++i) {
      const auto gap = wall_distance(position, scratch.config.walls[i]); const double lower = subtract(gap, tube).lower;
      if (!std::isfinite(gap.lower) || !std::isfinite(lower)) return reject(Reason::UnqualifiedNumericGeometry);
      result.static_entities.push({false, i, gap.lower, lower}); margin = std::min(margin, lower);
    }
    for (std::size_t i = 0; i < scratch.config.obstacles.size; ++i) {
      const auto gap = rectangle_distance(position, scratch.config.obstacles[i], scratch.angles[i]);
      const double lower = subtract(gap, tube).lower;
      if (!std::isfinite(gap.lower) || !std::isfinite(lower)) return reject(Reason::UnqualifiedNumericGeometry);
      result.static_entities.push({true, i, gap.lower, lower}); margin = std::min(margin, lower);
    }
    if (!result.static_entities.size) return reject(Reason::UnqualifiedNumericGeometry);
    result.bounds_available = true; result.longitudinal_budget_upper = budget.upper; result.angular_budget_upper = angular.upper;
    result.position_envelope_upper = envelope.upper; result.static_margin_lower = margin;
    result.reason = envelope.upper > position_tolerance ? Reason::OutsidePositionBudget : margin <= 0.0 ? Reason::StaticTubeNotInside : Reason::Qualified;
    result.qualified = result.reason == Reason::Qualified;
    return result;
  } catch (const std::exception&) { return reject(Reason::UnqualifiedNumericGeometry); }
}

}  // namespace amr_control_core
