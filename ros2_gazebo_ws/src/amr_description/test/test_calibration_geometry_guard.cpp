// Synthetic geometry/phase tests only; no physical or NET qualification.
#include "amr_description/calibration_geometry_guard.hpp"
#include <gtest/gtest.h>

namespace cal = safe_amr::calibration;

static std::array<cal::GuardBody, 2> bodies(std::int64_t epoch = 120'000'000) {
  std::array<cal::GuardBody, 2> result{};
  result[0].state = {-3.0, 0.0, 0.0, 0.0, 0.0};
  result[1].state = {3.0, 0.0, 0.0, 0.0, 0.0};
  for (auto& body : result) { body.epoch_ns = epoch; body.previous_force_valid = true; }
  return result;
}

TEST(CalibrationGeometryGuard, FullCornersAndFourAxesRejectRotatedWallOverlap) {
  auto value = bodies();
  const auto vertices = cal::guard_vertices(value[0]);
  EXPECT_DOUBLE_EQ(vertices[0][0], -3.5); EXPECT_DOUBLE_EQ(vertices[0][1], -0.3);
  EXPECT_DOUBLE_EQ(vertices[2][0], -2.5); EXPECT_DOUBLE_EQ(vertices[2][1], 0.3);
  const std::array<std::array<cal::Point, 4>, 2> both{{vertices, cal::guard_vertices(value[1])}};
  EXPECT_DOUBLE_EQ(cal::guard_pair_projection_lower(value, both, 0), 5.0);
  value[0].state[2] = std::acos(-1.0) / 4;
  value[0].quaternion = {0, 0, std::sin(value[0].state[2] / 2), std::cos(value[0].state[2] / 2)};
  value[0].state[1] = 0.15;
  cal::GeometryGuardLatch guard;
  const auto decision = guard.observe(120'000'000, true, true, value);
  EXPECT_TRUE(decision.aborted); EXPECT_EQ(decision.code, cal::AbortCode::Clearance);
  EXPECT_LT(decision.wall_lower_m[0], 0.0);
}

TEST(CalibrationGeometryGuard, TwentyMmLineHasNoSafetyTolerance) {
  EXPECT_TRUE(cal::guard_clearance_safe(0.020, {0.020, 0.020}));
  const double below = std::nextafter(0.020, 0.0);
  EXPECT_FALSE(cal::guard_clearance_safe(below, {0.020, 0.020}));
  EXPECT_FALSE(cal::guard_clearance_safe(1.0, {below, 1.0}));
  EXPECT_FALSE(cal::guard_clearance_safe(std::numeric_limits<double>::quiet_NaN(), {1.0, 1.0}));
}

TEST(CalibrationGeometryGuard, SmallTiltUsesFullLinkPaddingAndOriginalTiltFault) {
  auto value = bodies();
  value[0].quaternion = {std::sin(0.0005), 0, 0, std::cos(0.0005)};
  cal::GeometryGuardLatch guard;
  const auto decision = guard.observe(120'000'000, true, true, value);
  EXPECT_TRUE(decision.valid); EXPECT_FALSE(decision.aborted);
  EXPECT_GT(decision.tilt_padding_m[0], 0.0); EXPECT_LT(decision.tilt_padding_m[0], 0.001);
  auto next = bodies(121'000'000); next[0].tilt_fault = true;
  EXPECT_EQ(guard.observe(121'000'000, true, true, next).code, cal::AbortCode::Tilt);
}

TEST(CalibrationGeometryGuard, OneBootstrapThenMissingEpochAndPersistentAbort) {
  cal::GeometryGuardLatch guard;
  auto first = bodies(); first[1].previous_force_valid = false;
  EXPECT_FALSE(guard.observe(120'000'000, true, true, first).valid);
  EXPECT_FALSE(guard.decision().aborted);
  auto missing = bodies(121'000'000); missing[1].previous_force_valid = false;
  EXPECT_EQ(guard.observe(121'000'000, true, true, missing).code, cal::AbortCode::MissingSample);
  EXPECT_TRUE(guard.observe(122'000'000, true, true, bodies(122'000'000)).aborted);
  EXPECT_EQ(guard.decision().abort_epoch_ns, 121'000'000);
  cal::GeometryGuardLatch gap;
  EXPECT_TRUE(gap.observe(120'000'000, true, true, bodies()).valid);
  EXPECT_EQ(gap.observe(122'000'000, true, true, bodies(122'000'000)).code, cal::AbortCode::Epoch);
}

TEST(CalibrationGeometryGuard, ContactsIdentityAndPreviousSaturationRejectBothFleetMotion) {
  auto value = bodies(); value[1].contact = true;
  cal::GeometryGuardLatch contact;
  EXPECT_EQ(contact.observe(120'000'000, true, true, value).code, cal::AbortCode::Contact);
  cal::GeometryGuardLatch identity;
  EXPECT_EQ(identity.observe(120'000'000, true, false, bodies()).code, cal::AbortCode::FleetIdentity);
  cal::GeometryGuardLatch raw; value = bodies(); value[0].raw_saturated = true;
  EXPECT_EQ(raw.observe(120'000'000, true, true, value).code, cal::AbortCode::RawSaturation);
  cal::GeometryGuardLatch wheel; value = bodies(); value[1].wheel_saturated = true;
  EXPECT_EQ(wheel.observe(120'000'000, true, true, value).code, cal::AbortCode::WheelSaturation);
}

TEST(CalibrationGeometryGuard, LegacyTrackingIIRAndPreForceSaturationStayExplicit) {
  const auto cold = cal::predict_legacy_force({0, 0}, {0, 0}, {0.02, 0}, {0, 0}, true, false, 42, 5, 0.001);
  EXPECT_TRUE(cold.finite); EXPECT_FALSE(cold.raw_saturated); EXPECT_FALSE(cold.wheel_saturated);
  EXPECT_DOUBLE_EQ(cold.raw[0], 0.02 + 12 * (0.02 * 0.001));
  EXPECT_DOUBLE_EQ(cold.memory[0], -std::expm1(-0.001 / 0.02) * cold.desired[0]);
  const auto saturated = cal::predict_legacy_force({2, 0}, {0, 0}, {0, 0}, {0, 0}, false, true, 42, 5, 0.001);
  EXPECT_TRUE(saturated.raw_saturated); EXPECT_DOUBLE_EQ(saturated.raw[0], -1.8);
  const auto memory = cal::predict_legacy_force({0, 0}, {0, 0}, {0, 0}, {100, 100}, false, true, 42, 5, 0.001);
  EXPECT_TRUE(memory.wheel_saturated); EXPECT_DOUBLE_EQ(memory.joint[0], 20.0);
}
