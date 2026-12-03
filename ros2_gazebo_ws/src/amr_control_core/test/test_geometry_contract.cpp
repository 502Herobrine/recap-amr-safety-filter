#include "amr_control_core/sampling.hpp"
#include <gtest/gtest.h>
#include <random>

using namespace amr_control_core;

TEST(ProjectedWallResidual, CoversOneHundredThousandRandomGroups) {
  std::mt19937_64 random(8431);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  DriveParameters drive;
  drive.residual_v_bound = 1.1; drive.residual_omega_bound = .8;
  drive.reserve_residual_in_raw_authority = false;
  const Rectangle shape; const InputBox box{{-1.5, -1.0}, {1.5, 1.0}};
  double excess = 0, expansion = 0;
  for (int sample = 0; sample < 100000; ++sample) {
    State state{0, 0, (2*unit(random)-1)*8*kPi, .6*unit(random), (2*unit(random)-1)*.6};
    const double direction = (2*unit(random)-1)*kPi, yaw_error = .005*unit(random);
    const Vec2 axis{std::cos(direction), std::sin(direction)};
    const double radius = yaw_error + std::abs(state[4])*.02 + .5*(1.0+.8)*.02*.02;
    const auto bounds = wall_residual_bounds(state, shape, drive, axis, .02, box, yaw_error);
    state[2] += (2*unit(random)-1)*radius;
    const double dv = (2*unit(random)-1)*1.1, dw = (2*unit(random)-1)*.8;
    for (int corner = 0; corner < 4; ++corner) {
      const auto r = rotated_corner(state, shape, corner);
      const Vec2 residual{dv*std::cos(state[2])-dw*r[1], dv*std::sin(state[2])+dw*r[0]};
      const double actual = std::abs(dot(axis, residual));
      excess = std::max(excess, actual-bounds[corner]);
      expansion = std::max(expansion, bounds[corner]-(1.1+shape.radius()*.8));
      ASSERT_LE(actual, bounds[corner]+1e-12);
      ASSERT_LE(bounds[corner], 1.1+shape.radius()*.8+1e-12);
    }
  }
  RecordProperty("random_groups", 100000); RecordProperty("corner_checks", 400000);
  RecordProperty("maximum_bound_excess", excess); RecordProperty("maximum_domain_shrink", expansion);
}

TEST(WallEndpoint, ParallelRestRetainsBothYawDirectionsWithDeclaredResidual) {
  const State state{-3, -0.345, 0, 0, 0};
  DriveParameters drive;
  drive.residual_v_bound = 1.1; drive.residual_omega_bound = 0.8;
  drive.reserve_residual_in_raw_authority = false;
  const Rectangle shape;
  const Wall wall{{0, -1}, 0.69, "lower"};
  const InputBox box{{-1.5, -1.0}, {1.5, 1.0}};
  BrakingParameters braking;
  braking.a_eff = 0.5;
  const auto period = wall_cycle_rows(state, shape, drive, wall, 0.0200, 0.02, box);
  const auto endpoint = wall_endpoint_certificate(period, state, shape, drive, box, 0.0005, braking);
  ASSERT_TRUE(endpoint.admissible);
  ASSERT_EQ(endpoint.rows.size, 4u);
  EXPECT_LT(2 * alpha_brk(0.0245, braking) - 0.5 * drive.residual_omega_bound, 0);
  for (double yaw : {-1.0, 1.0}) {
    const Gain controls{{{0, yaw}, {0, 0}}};
    EXPECT_GT(period.minimum_cycle_lower_bound(controls), 0);
    const auto lower = endpoint.minimum_endpoint_lower(controls, braking);
    EXPECT_GT(lower[0], 0); EXPECT_GT(lower[2], 0);
    for (const auto& row : endpoint.rows) {
      EXPECT_GE(row.allocation_row.residual(controls), 0);
      EXPECT_NEAR(row.period_row.effective_acceleration(controls),
                  row.allocation_row.effective_acceleration(controls), 1e-12);
    }
  }
}

TEST(WallEndpoint, IncompleteGeometryAndClosingBrakingStateAreRejected) {
  State state{0, -0.345, 0, 0, -0.5};
  const DriveParameters drive;
  const Rectangle shape;
  const Wall wall{{0, -1}, 0.69, "lower"};
  const InputBox box{{-1.5, -1.0}, {1.5, 1.0}};
  BrakingParameters braking;
  braking.a_eff = 0.5;
  auto period = wall_cycle_rows(state, shape, drive, wall, 0.0200, 0.02, box);
  auto endpoint = wall_endpoint_certificate(period, state, shape, drive, box, 0.0005, braking);
  EXPECT_FALSE(endpoint.admissible);
  EXPECT_EQ(endpoint.reason, WallEndpointCertificate::Reason::InitialBrakingNotQualified);
  period.rows[0].corners[1] = 0;
  endpoint = wall_endpoint_certificate(period, state, shape, drive, box, 0.0005, braking);
  EXPECT_FALSE(endpoint.admissible); EXPECT_EQ(endpoint.rows.size, 0u);
  EXPECT_EQ(endpoint.reason, WallEndpointCertificate::Reason::IncompleteWallPeriod);
}

TEST(WallEndpoint, FreshPositionDrawDebitsBrakingWithoutRefundingInflation) {
  const State state{0, -.3665, 0, 0, 0};
  const Rectangle shape; const DriveParameters drive;
  const Wall wall{{0, -1}, .69, "lower"}; const InputBox box{};
  const BrakingParameters braking;
  const auto period = wall_cycle_rows(state, shape, drive, wall, .022, .02, box);
  const auto exact = wall_endpoint_certificate(period, state, shape, drive, box, .0005, braking);
  const auto noisy = wall_endpoint_certificate(period, state, shape, drive, box, .0005, braking, {.001, 0});
  ASSERT_TRUE(exact.admissible); ASSERT_TRUE(noisy.admissible);
  EXPECT_NEAR(exact.minimum_endpoint_lower({}, braking)[0], .001, 1e-14);
  EXPECT_NEAR(noisy.minimum_endpoint_lower({}, braking)[0], -.001, 1e-14);
  for (std::size_t k = 0; k < 4; ++k) {
    EXPECT_EQ(noisy.rows[k].period_row.h, exact.rows[k].period_row.h);
    EXPECT_EQ(noisy.rows[k].cd, exact.rows[k].cd);
  }
}

TEST(PairEndpoint, InitialAndFreshPositionDrawsCoverEveryVertexPair) {
  const std::array<State, 2> states{{{-1, 0, 0, 0, 0}, {1, 0, 0, 0, 0}}};
  const std::array<Rectangle, 2> shapes{}; const std::array<DriveParameters, 2> drives{};
  const std::array<InputBox, 2> boxes{}; const BrakingParameters braking;
  const auto period = frozen_axis_cycle_rows(states, shapes, drives, {1, 0}, .025, .02, boxes);
  const auto exact = pair_endpoint_certificate(period, states, shapes, drives, boxes, .0005, braking);
  const auto zero = pair_endpoint_certificate(period, states, shapes, drives, boxes, .0005, braking, {});
  const auto noisy = pair_endpoint_certificate(period, states, shapes, drives, boxes, .0005, braking, {.001, 0});
  ASSERT_TRUE(noisy.admissible); ASSERT_EQ(noisy.rows.size, 16u);
  for (std::size_t k = 0; k < 16; ++k) {
    EXPECT_EQ(zero.rows[k].ch, exact.rows[k].ch); EXPECT_EQ(zero.rows[k].cd, exact.rows[k].cd);
    EXPECT_EQ(zero.rows[k].terminal_required_nominal_acceleration, exact.rows[k].terminal_required_nominal_acceleration);
    EXPECT_NEAR(noisy.rows[k].ch, exact.rows[k].ch - .004, 1e-14);
    EXPECT_EQ(noisy.rows[k].period_row.h, exact.rows[k].period_row.h);
    EXPECT_EQ(noisy.rows[k].cd, exact.rows[k].cd);
  }
}

TEST(SampledGeometry, AlmostUnitAxisRetainsOriginalEndpointGap) {
  const std::array<State, 2> states{{
    {5.519862911836759, -5.091056973749287, 0.1453840183402974, 0.5117160625394677, -0.25487127384623465},
    {5.55391312795027, -6.037216356339627, 1.5655805296672718, 0.3120266133856542, 0.13565106651915312}}};
  const Vec2 axis{-std::cos(states[1][2]), -std::sin(states[1][2])};
  const std::array<Rectangle, 2> shapes{};
  const std::array<DriveParameters, 2> drives{};
  const std::array<InputBox, 2> boxes{{{{-1.5, -1.0}, {1.5, 1.0}}, {{-1.5, -1.0}, {1.5, 1.0}}}};
  const auto certificate = frozen_axis_cycle_rows(states, shapes, drives, axis, 0.02, 0.02, boxes);
  ASSERT_TRUE(certificate.admissible);
  ASSERT_EQ(certificate.rows.size, 16u);
  // Original warehouse1011 epoch732. Replacing sqrt(dot) by hypot changes
  // this gap by 8.88e-16, then its inverse endpoint budget by 4.44e-14 m/s^2.
  EXPECT_EQ(certificate.rows[5].gains[1][0], -1.0);
  EXPECT_EQ(certificate.rows[5].h, 0.2043801279307629);
}

TEST(SmoothSAT, CertificateDoesNotExceedExactRectangleClearance) {
  const std::array<State, 4> poses{{{0.0, 0.0, 0.0, 0.0, 0.0},
    {0.02, 0.70, 0.0, 0.0, 0.0}, {0.6, 0.78, 0.07, 0.0, 0.0}, {1.2, 0.2, -0.4, 0.0, 0.0}}};
  const Rectangle shape;
  const GeometryParameters geometry;
  for (std::size_t i = 1; i < poses.size(); ++i) {
    const auto certificate = pair_geometry(poses[0], poses[i], shape, shape, geometry);
    const double exact = rectangle_distance(poses[0], poses[i], shape, shape);
    EXPECT_LE(certificate.value + geometry.pair_clearance, exact + 1e-13);
    for (std::size_t r = 0; r < certificate.dimension; ++r)
      for (std::size_t c = 0; c < certificate.dimension; ++c)
        EXPECT_NEAR(certificate.hessian[r][c], certificate.hessian[c][r], 1e-13);
  }
}

TEST(FixedSmoothDirection, IsARectangleLowerBoundAndRigidCoordinateInvariant) {
  const std::array<State, 2> states{{{-1, -.345, .02, .35, -.01}, {1, .345, kPi - .015, .35, .01}}};
  const std::array<Rectangle, 2> shapes{}; const std::array<DriveParameters, 2> drives{};
  const GeometryParameters geometry; const BrakingParameters braking;
  const auto base = fixed_direction_smooth_evaluation(states, shapes, drives, geometry, braking, {0, 1});
  const auto old = fixed_axis_smooth_evaluation(states, shapes, drives, geometry, braking, 1);
  EXPECT_NEAR(base.h, old.h, 1e-14); EXPECT_NEAR(base.drift, old.drift, 1e-12);
  EXPECT_LE(base.h + geometry.pair_clearance, rectangle_distance(states[0], states[1], shapes[0], shapes[1]) + 1e-12);
  for (double angle : {.3, 1.2, -2.1}) {
    auto rotated = states; const double c = std::cos(angle), s = std::sin(angle);
    for (auto& state : rotated) {
      const double x = state[0], y = state[1]; state[0] = c*x-s*y+2; state[1] = s*x+c*y-3;
      state[2] += angle;
    }
    const auto changed = fixed_direction_smooth_evaluation(rotated, shapes, drives, geometry, braking, {-s, c});
    EXPECT_NEAR(changed.h, base.h, 1e-12); EXPECT_NEAR(changed.psi1, base.psi1, 1e-12);
    EXPECT_NEAR(changed.drift, base.drift, 1e-11);
    for (int body = 0; body < 2; ++body) for (int channel = 0; channel < 2; ++channel)
      EXPECT_NEAR(changed.gains[body][channel], base.gains[body][channel], 1e-12);
  }
}
