#include <amr_interfaces/diagnostic_execution.hpp>
#include <amr_interfaces/fleet_planner_token.hpp>
#include <amr_interfaces/msg/execution_report.hpp>
#include <amr_interfaces/msg/net_command.hpp>
#include <gtest/gtest.h>
#include <array>
#include <limits>

namespace diag = amr_interfaces::diagnostic_execution;
namespace planner = amr_interfaces::fleet_planner;

static diag::View diagnostic_view() {
  return {0, 0, 0, 0, 20'000'000, 1'000'001, 1'000'002, 1, true, false, false};
}
static planner::CommandView planner_view() {
  planner::CommandView c;
  c.header_ns = c.source_epoch_ns = c.not_before_ns = 100'000'000;
  c.hold_until_ns = 120'000'000; c.sequence = 6; c.publish_steady_ns = 25'000'000;
  c.planner_command = c.qualified = true; c.brake = false;
  auto& p = c.planner; p.schema = planner::kSchema; p.fleet_count = 2;
  p.session_generation = 1; p.job = 1; p.session_barrier_steady_ns = 1'000'000;
  p.phase_origin_ns = p.planning_source_ns = 0; p.target_activation_ns = 100'000'000; p.valid_until_ns = 200'000'000;
  p.source_steady_ns = 2'000'000; p.enqueued_steady_ns = 3'000'000;
  p.worker_begin_steady_ns = 4'000'000; p.worker_end_steady_ns = 20'000'000;
  p.result_ready_steady_ns = 21'000'000; p.deadline_steady_ns = 102'000'000;
  p.configuration_version = 3; p.jointly_ready = true;
  return c;
}

TEST(DiagnosticTransport, OriginalUnqualifiedBitIsRetained) {
  std::array<diag::View, 2> views{diagnostic_view(), diagnostic_view()};
  EXPECT_EQ(diag::validate(views.data(), 2, true, true, false, 0, 1'000'000), diag::Code::Accepted);
  EXPECT_FALSE(views[0].original_qualified); EXPECT_FALSE(views[1].original_qualified);
}
TEST(DiagnosticTransport, RequiresBothExplicitFlags) {
  std::array<diag::View, 2> views{diagnostic_view(), diagnostic_view()};
  EXPECT_EQ(diag::validate(views.data(), 2, false, true, false, 0, 1'000'000), diag::Code::ParameterMismatch);
  views[1].diagnostic = false;
  EXPECT_EQ(diag::validate(views.data(), 2, true, true, false, 0, 1'000'000), diag::Code::ParameterMismatch);
}
TEST(DiagnosticTransport, DisabledDefaultNeverGrantsShapeQualification) {
  std::array<diag::View, 2> views{};
  EXPECT_EQ(diag::validate(views.data(), 2, false, true, false, 0, 1'000'000), diag::Code::Disabled);
  EXPECT_FALSE(views[0].original_qualified);
}
TEST(DiagnosticTransport, RejectsAsynchronousTask) {
  auto v = diagnostic_view();
  EXPECT_EQ(diag::validate(&v, 1, true, false, false, 0, 1'000'000), diag::Code::Shape);
}
TEST(DiagnosticTransport, RejectsChangedSourceHoldAndSequence) {
  const auto original = diagnostic_view();
  for (int mutation = 0; mutation < 6; ++mutation) {
    auto v = original;
    if (mutation == 0) v.header_ns = 1;
    if (mutation == 1) v.sequence = 2;
    if (mutation == 2) v.not_before_ns = 1;
    if (mutation == 3) v.not_after_ns = 1;
    if (mutation == 4) ++v.hold_until_ns;
    if (mutation == 5) v.brake = true;
    EXPECT_EQ(diag::validate(&v, 1, true, true, false, 0, 1'000'000), diag::Code::Shape) << mutation;
  }
}
TEST(DiagnosticTransport, MissingSourceWallCannotUseReceiptAsReplacement) {
  auto v = diagnostic_view();
  EXPECT_EQ(diag::validate(&v, 1, true, true, false, 0, -1), diag::Code::PublicationOrder);
  v.receipt_steady_ns = 999'999;
  EXPECT_EQ(diag::validate(&v, 1, true, true, false, 0, 1'000'000), diag::Code::PublicationOrder);
}
TEST(DiagnosticTransport, LateShapeAcceptanceDoesNotClaimDeadlineOrQualification) {
  auto v = diagnostic_view(); v.publish_steady_ns = 100'000'000;
  EXPECT_GT(v.publish_steady_ns - 1'000'000, diag::kControlNs);
  EXPECT_EQ(diag::validate(&v, 1, true, true, false, 0, 1'000'000), diag::Code::Accepted);
  EXPECT_FALSE(v.original_qualified);
}
TEST(DiagnosticTransport, CalibrationReturnsBeforeInspectingNewFields) {
  EXPECT_EQ(diag::validate(nullptr, std::numeric_limits<std::size_t>::max(), true, false, true, -1, -1), diag::Code::CalibrationIgnored);
  EXPECT_EQ(planner::validate(nullptr, std::numeric_limits<std::size_t>::max(), -1, -1, true), planner::Code::CalibrationIgnored);
}
TEST(PlannerTransport, OneCompleteIdentityIsAccepted) {
  std::array<planner::CommandView, 2> views{planner_view(), planner_view()};
  EXPECT_EQ(planner::validate(views.data(), 2, 100'000'000, 26'000'000), planner::Code::Accepted);
}
TEST(PlannerTransport, IndependentlyProducedJointIdentityIsRejected) {
  std::array<planner::CommandView, 2> views{planner_view(), planner_view()}; ++views[1].planner.job;
  EXPECT_EQ(planner::validate(views.data(), 2, 100'000'000, 26'000'000), planner::Code::JointMismatch);
}
TEST(PlannerTransport, SessionJobVersionAndActivationChangesAreRejected) {
  for (int mutation = 0; mutation < 7; ++mutation) {
    std::array<planner::CommandView, 2> views{planner_view(), planner_view()}; auto& p = views[1].planner;
    if (mutation == 0) ++p.session_generation;
    if (mutation == 1) ++p.job;
    if (mutation == 2) ++p.configuration_version;
    if (mutation == 3) ++p.planning_source_ns;
    if (mutation == 4) ++p.session_barrier_steady_ns;
    if (mutation == 5) p.target_activation_ns += planner::kControlNs;
    if (mutation == 6) p.deadline_steady_ns += 1;
    EXPECT_NE(planner::validate(views.data(), 2, 100'000'000, 26'000'000), planner::Code::Accepted) << mutation;
  }
}
TEST(PlannerTransport, HeldCommandsRetainJobAndOriginalReadyDeadline) {
  const auto original = planner_view();
  for (std::int64_t source = 100'000'000; source < 200'000'000; source += 20'000'000) {
    std::array<planner::CommandView, 2> views{original, original};
    for (auto& c : views) {
      c.header_ns = c.source_epoch_ns = c.not_before_ns = source; c.hold_until_ns = source + 20'000'000;
      c.sequence = source / 20'000'000 + 1; c.publish_steady_ns = source + 3'000'000;
    }
    EXPECT_EQ(planner::validate(views.data(), 2, source, source + 4'000'000), planner::Code::Accepted);
    EXPECT_TRUE(views[0].planner == original.planner);
  }
}
TEST(PlannerTransport, LateReadyAndExpiredHoldAreRejected) {
  std::array<planner::CommandView, 2> views{planner_view(), planner_view()};
  for (auto& c : views) { c.planner.result_ready_steady_ns = 103'000'000; c.publish_steady_ns = 104'000'000; }
  EXPECT_EQ(planner::validate(views.data(), 2, 100'000'000, 105'000'000), planner::Code::PlanningDeadline);
  views = {planner_view(), planner_view()};
  for (auto& c : views) { c.header_ns = c.source_epoch_ns = c.not_before_ns = 200'000'000; c.hold_until_ns = 220'000'000; c.sequence = 11; }
  EXPECT_EQ(planner::validate(views.data(), 2, 200'000'000, 26'000'000), planner::Code::OutsideValidity);
}
TEST(PlannerTransport, MixedPlannerModesAreRejected) {
  std::array<planner::CommandView, 2> views{planner_view(), planner_view()}; views[1].planner_command = false;
  EXPECT_EQ(planner::validate(views.data(), 2, 100'000'000, 26'000'000), planner::Code::MixedPlannerModes);
}
TEST(FleetGeneratedMessages, IdentityRoundTripRetainsOriginalQualification) {
  amr_interfaces::msg::NetCommand command;
  planner::write_identity(command, planner_view().planner, true);
  command.diagnostic_execution = true; command.qualified = false;
  amr_interfaces::msg::ExecutionReport report;
  planner::write_identity(report, planner::read_identity(command), command.planner_command);
  report.diagnostic_execution = command.diagnostic_execution; report.original_qualified = command.qualified;
  EXPECT_TRUE(planner::read_identity(report) == planner_view().planner);
  EXPECT_FALSE(command.qualified); EXPECT_FALSE(report.original_qualified);
  EXPECT_TRUE(report.diagnostic_execution);
}
