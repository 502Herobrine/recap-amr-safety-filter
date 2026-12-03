#include <distributed_controller/native_fleet_execution.hpp>
#include <amr_interfaces/diagnostic_execution.hpp>
#include <amr_interfaces/msg/execution_report.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace dc = distributed_controller;
namespace core = amr_control_core;
using Report = amr_interfaces::msg::ExecutionReport;

TEST(FleetExecution, DiagnosticCompleteHoldDoesNotRestoreFailedOriginalDeadline) {
  Report report;
  report.phase = 2; report.complete = report.valid = true;
  report.source_epoch_ns = report.apply_ns = 11'200'000'000;
  report.source_steady_ns = 100;
  report.apply_steady_ns = 20'000'100;
  report.diagnostic_execution = true;
  report.apply_reference_reset_observed = true;
  report.source_apply_reference_pre_equal = false;
  report.requested_net = {0.18, -0.04};
  report.diagnostic_original20ms_gate_passed = false;
  EXPECT_FALSE(dc::original_execution_valid(report));
  EXPECT_TRUE(report.valid); EXPECT_TRUE(report.complete);
  EXPECT_EQ(report.requested_net, (core::Vec2{0.18, -0.04}));
  report.source_apply_reference_pre_equal = true;
  EXPECT_FALSE(dc::original_execution_valid(report));
  report.diagnostic_original20ms_gate_passed = true;
  EXPECT_TRUE(dc::original_execution_valid(report));
  ++report.apply_steady_ns;
  EXPECT_FALSE(dc::original_execution_valid(report));
  report.apply_steady_ns = report.source_steady_ns - 1;
  EXPECT_FALSE(dc::original_execution_valid(report));
  report.apply_steady_ns = report.source_steady_ns;
  report.valid = false;
  EXPECT_FALSE(dc::original_execution_valid(report));
}
TEST(FleetExecution, OriginalTransportKeepsItsExistingValidityContract) {
  Report report; report.diagnostic_execution = false; report.valid = true;
  EXPECT_TRUE(dc::original_execution_valid(report));
  report.valid = false; EXPECT_FALSE(dc::original_execution_valid(report));
}

static std::unique_ptr<core::StepResult> qualified_result() {
  auto r = std::make_unique<core::StepResult>(); r->count = 2; r->qualified = true;
  for (std::size_t i = 0; i < 2; ++i) r->robots[i].execution_qualified = true;
  return r;
}
TEST(FleetPublication, RejectsIncompleteQualificationBeforeAnyMotion) {
  auto r = qualified_result(); r->robots[1].execution_qualified = false;
  int count = 0;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto) { return true; }, [&](auto) { ++count; }), dc::TransportFault::Unqualified);
  EXPECT_EQ(count, 0);
}
TEST(FleetPublication, DefaultQualifiedWholeFleetIsPublished) {
  auto r = qualified_result(); std::vector<std::size_t> published;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto) { return true; }, [&](auto i) { published.push_back(i); }), dc::TransportFault::None);
  EXPECT_EQ(published, (std::vector<std::size_t>{0, 1}));
}
TEST(FleetPublication, BaselineDiagnosticSoftContinuationRetainsOriginalBits) {
  auto r = qualified_result(); r->qualified = false; core::ControllerConfig config; config.count = 2;
  config.method = core::Method::PolyCBF;
  for (std::size_t i = 0; i < 2; ++i) {
    r->robots[i].execution_qualified = r->robots[i].algebraic_feasible = false;
    r->robots[i].raw_control = {0.3, 0.2}; r->robots[i].net_control = {0.2, 0.1};
    r->robots[i].input_box = {{0, 0}, {0, 0}};
  }
  int count = 0;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 100'000'000; }, [](auto) { return true; },
    [&](auto) { ++count; }, true, &config), dc::TransportFault::None);
  EXPECT_EQ(count, 2); EXPECT_FALSE(r->qualified); EXPECT_FALSE(r->robots[0].algebraic_feasible);
  EXPECT_FALSE(r->robots[0].input_box.contains(r->robots[0].raw_control));
}
TEST(FleetPublication, FullDiagnosticUnqualifiedCertificateCannotPublishAnyMotion) {
  for (int rejected = 0; rejected < 3; ++rejected) {
    auto r = qualified_result(); core::ControllerConfig config; config.count = 2;
    r->robots[0].raw_control = {0.3, 0.2}; r->robots[0].net_control = {0.2, 0.1};
    if (rejected == 0) r->qualified = false;
    if (rejected == 1) r->robots[1].execution_qualified = false;
    if (rejected == 2) {
      r->qualified = false; r->robots[0].tier = 2; r->robots[0].maximum_slack = .27851260442217507;
    }
    int publications = 0;
    EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 100'000'000; },
      [](auto) { return true; }, [&](auto) { ++publications; }, true, &config), dc::TransportFault::Unqualified);
    EXPECT_EQ(publications, 0);
  }
}
TEST(FleetPublication, FullQualifiedDiagnosticStillMeasuresLatePublication) {
  auto r = qualified_result(); core::ControllerConfig config; config.count = 2; int count = 0;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 100'000'000; },
    [](auto) { return true; }, [&](auto) { ++count; }, true, &config), dc::TransportFault::None);
  EXPECT_EQ(count, 2);
}
TEST(FleetPublication, DiagnosticPhysicalRawLimitStillRejectsWholeFleet) {
  auto r = qualified_result(); core::ControllerConfig config; config.count = 2;
  r->robots[1].raw_control = {config.drives[1].a_max + 1e-5, 0}; int count = 0;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto) { return true; }, [&](auto) { ++count; }, true, &config), dc::TransportFault::Unqualified);
  EXPECT_EQ(count, 0);
}
TEST(FleetPublication, DiagnosticRequiresExplicitPhysicalConfigurationAndFiniteNet) {
  auto r = qualified_result(); core::ControllerConfig config; config.count = 2; int count = 0;
  auto publish = [&](auto) { ++count; };
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto) { return true; }, publish, true), dc::TransportFault::Unqualified);
  r->robots[1].net_control[1] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto) { return true; }, publish, true, &config), dc::TransportFault::Unqualified);
  EXPECT_EQ(count, 0);
}
TEST(FleetPublication, LastCarDeadlineRetainsBothActualPublications) {
  auto r = qualified_result(); std::int64_t now = 1; std::vector<std::int64_t> timestamps;
  const auto status = dc::publish_complete_fleet(*r, 2, 0, 0, [&] { return now; }, [](auto) { return true; }, [&](auto i) {
    timestamps.push_back(now); now = i == 0 ? 10'000'000 : 20'000'001;
  });
  EXPECT_EQ(status, dc::TransportFault::Deadline); EXPECT_EQ(timestamps, (std::vector<std::int64_t>{1, 10'000'000}));
}
TEST(FleetPublication, ReceiptBudgetIsCheckedBeforeFirstMotion) {
  auto r = qualified_result(); int count = 0;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0.001, [] { return 19'000'001; }, [](auto) { return true; }, [&](auto) { ++count; }), dc::TransportFault::Deadline);
  EXPECT_EQ(count, 0);
}
TEST(FleetPublication, RecorderReadersRemainRequiredInDiagnosticMode) {
  auto r = qualified_result(); core::ControllerConfig config; config.count = 2; int count = 0;
  EXPECT_EQ(dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto i) { return i == 0; }, [&](auto) { ++count; }, true, &config), dc::TransportFault::LogCapacity);
  EXPECT_EQ(count, 1);
}
TEST(FleetPhysicalRest, AllCarsMustBeFreshFiniteAndWithinOriginalTolerance) {
  std::array<dc::FleetTruth, core::kMaxRobots> truth{}; truth[0] = truth[1] = {20'000'000, 0, 0};
  EXPECT_TRUE(dc::fleet_physical_rest(truth, 2, 21'000'000, 0.1, 0.001));
  truth[1].speed = 0.00101; EXPECT_FALSE(dc::fleet_physical_rest(truth, 2, 21'000'000, 0.1, 0.001));
  truth[1].speed = 0; truth[1].yaw_rate = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(dc::fleet_physical_rest(truth, 2, 21'000'000, 0.1, 0.001));
}
TEST(FleetPhysicalRest, InvalidCountAgeAndRelaxedRestToleranceAreRejected) {
  std::array<dc::FleetTruth, core::kMaxRobots> truth{}; truth[0] = truth[1] = {0, 0, 0};
  EXPECT_FALSE(dc::fleet_physical_rest(truth, 0, 1, 0.1, 0.001));
  EXPECT_FALSE(dc::fleet_physical_rest(truth, core::kMaxRobots + 1, 1, 0.1, 0.001));
  EXPECT_FALSE(dc::fleet_physical_rest(truth, 2, 100'000'001, 0.1, 0.001));
  EXPECT_FALSE(dc::fleet_physical_rest(truth, 2, 1, 0.1, 0.002));
}
TEST(FleetReaders, MinimumAndEveryCarAreCheckedWithoutInvalidBounds) {
  dc::FleetReaderCounts r; r.count = 2; r.command[0] = r.emergency[0] = 3; r.command[1] = r.emergency[1] = 2;
  EXPECT_TRUE(r.all_at_least(2)); EXPECT_EQ(r.minimum_command(), 2u); r.emergency[1] = 1;
  EXPECT_FALSE(r.all_at_least(2)); EXPECT_EQ(r.minimum_emergency(), 1u);
  r.count = core::kMaxRobots + 1; EXPECT_FALSE(r.all_at_least(1)); EXPECT_EQ(r.minimum_command(), 0u);
}
static dc::FleetPlannerCommandLedger::Entry ledger_entry() {
  dc::FleetPlannerCommandLedger::Entry e; e.source_epoch_ns = 0; e.sequence = 1; e.count = 2;
  e.published_complete = e.diagnostic = true; e.certificate_qualified = false;
  e.publish_steady_ns[0] = 101; e.publish_steady_ns[1] = 103;
  e.issued_raw[0] = {0.1, 0.2}; e.requested_net[0] = {0.05, 0.1}; return e;
}
static Report report_for(const dc::FleetPlannerCommandLedger::Entry& e) {
  Report r; r.robot_id = 0; r.sequence = e.sequence; r.source_epoch_ns = e.source_epoch_ns;
  r.publish_steady_ns = e.publish_steady_ns[0]; r.raw_control = e.issued_raw[0]; r.requested_net = e.requested_net[0];
  r.diagnostic_execution = e.diagnostic; return r;
}
TEST(FleetLedger, UnqualifiedDiagnosticActualRawAndNetAreBoundExactly) {
  dc::FleetPlannerCommandLedger ledger; auto e = ledger_entry(); ASSERT_TRUE(ledger.record(e));
  auto report = report_for(e); EXPECT_TRUE(ledger.matches(report)); EXPECT_FALSE(report.original_qualified);
  EXPECT_EQ(ledger.find(1, 0)->issued_raw[0], e.issued_raw[0]);
}
TEST(FleetLedger, ChangedActualCommandOrPublicationIsRejected) {
  dc::FleetPlannerCommandLedger ledger; auto e = ledger_entry(); ASSERT_TRUE(ledger.record(e));
  for (int mutation = 0; mutation < 5; ++mutation) {
    auto r = report_for(e);
    if (mutation == 0) ++r.source_epoch_ns;
    if (mutation == 1) r.raw_control[0] += 1e-12;
    if (mutation == 2) r.requested_net[0] += 1e-12;
    if (mutation == 3) ++r.publish_steady_ns;
    if (mutation == 4) r.diagnostic_execution = false;
    EXPECT_FALSE(ledger.matches(r)) << mutation;
  }
}
TEST(FleetLedger, RevocationAndResetCannotRenewOldCommands) {
  dc::FleetPlannerCommandLedger ledger; auto e = ledger_entry(); auto report = report_for(e);
  ASSERT_TRUE(ledger.record(e)); ledger.revoke(e.sequence); EXPECT_FALSE(ledger.matches(report)); EXPECT_EQ(ledger.find(1, 0), nullptr);
  ASSERT_TRUE(ledger.record(e)); ledger.reset(); EXPECT_FALSE(ledger.matches(report));
}
TEST(FleetLedger, PlannerRequiresOriginalGateAndExactEcho) {
  dc::FleetPlannerCommandLedger ledger; auto e = ledger_entry(); e.planner = true; e.identity.schema = dc::fleet_planner::kSchema; e.identity.job = 1; e.identity.configuration_version = 2;
  ASSERT_TRUE(ledger.record(e)); auto r = report_for(e); dc::fleet_planner::write_identity(r, e.identity, true);
  EXPECT_FALSE(ledger.matches(r)); r.planner_gate_checked = r.planner_gate_accepted = true;
  r.planner_gate_epoch_ns = 0; r.planner_gate_code = static_cast<std::uint8_t>(dc::fleet_planner::Code::Accepted);
  EXPECT_TRUE(ledger.matches(r)); ++r.planner_job; EXPECT_FALSE(ledger.matches(r));
}

static core::ExecutionEvidence terminal_evidence(std::size_t robot_id) {
  core::ExecutionEvidence e; e.robot_id = robot_id; e.source_ns = e.epoch_ns = 0; e.sequence = 1;
  e.status = 2; e.complete = e.state_available = true; e.valid = false;
  e.apply_ns = 0; e.hold_until_ns = e.hold_end_ns = 20'000'000; return e;
}
TEST(DiagnosticTerminalBarrier, RealFirstTierTwoCannotBeOverwrittenByCrossTopicNextSource) {
  // Deterministic software counterexample, never a physical acceptance run.
  const auto config = core::config_from_json(R"({
    "common":{"shape":{"half_length":0.5,"half_width":0.3},"drive":{},
      "geometry":{"epsilon_d":0.001,"epsilon_s":0.001,"kappa":100.0,"pair_clearance":0.0205,"wall_clearance":0.0205},
      "braking":{"a_eff":0.5,"k2":2.0},"stopping":{"dt":0.02,"k_v":50.0,"k_omega":20.0,"gamma_v":9.0,"gamma_omega":8.0}},
    "scenario":{"name":"exp1","world":{"x_min":-4.0,"x_max":4.0,"width":1.38},
      "initial_states":[[-3.0,-0.345,0,0,0],[3.0,0.345,3.141592653589793,0,0]],
      "goals":[[3.2,-0.345,0],[-3.2,0.345,3.141592653589793]],"cruise_speed":0.35,"circulation":false,"max_time":90},
    "runtime":{"stop_tolerance":0.001},"method":{"name":"full_local_static_core"}
  })");
  core::Controller controller(config); core::FleetInput input; input.count = 2; input.epoch_ns = 0; input.sequence = 1;
  input.states[0] = {-3.0, .675, 0, 0, 0}; input.states[1] = {3.0, .345, 3.141592653589793, 0, 0};
  const auto& first = controller.step(input);
  ASSERT_FALSE(first.qualified); ASSERT_EQ(first.robots[0].tier, 2); ASSERT_GT(first.robots[0].maximum_slack, 0);
  int motion_publications = 0;
  EXPECT_EQ(dc::publish_complete_fleet(first, 2, 0, 0, [] { return 1; },
    [](auto) { return true; }, [&](auto) { ++motion_publications; }, true, &config), dc::TransportFault::Unqualified);
  EXPECT_EQ(motion_publications, 0);
  ASSERT_TRUE(controller.ready_for_epoch(20'000'000)); ASSERT_TRUE(controller.diagnostic_ready_for_epoch(20'000'000));
  std::array<core::Vec2, core::kMaxRobots> raw{};
  for (std::size_t i = 0; i < 2; ++i) raw[i] = first.robots[i].raw_control;
  dc::DiagnosticTerminalBarrier barrier; ASSERT_TRUE(barrier.begin_complete_publication(0, 1, 2, 101));
  dc::ExecutionJoin join(2); std::size_t step_calls = 1;
  // The next source arrives before either car's old terminal callback.
  if (barrier.permits_core_step(20'000'000)) { input.epoch_ns = 20'000'000; ++input.sequence; controller.step(input); ++step_calls; }
  EXPECT_EQ(step_calls, 1u); EXPECT_EQ(controller.last_result().epoch_ns, 0);
  for (std::size_t i = 0; i < 2; ++i) {
    auto e = terminal_evidence(i); e.raw_control = raw[i]; e.net_control = first.robots[i].net_control;
    e.apply_state = e.end_state = input.states[i];
    ASSERT_TRUE(barrier.observe_terminal(e, 200 + static_cast<std::int64_t>(i)));
    const bool joined = join.add(e); EXPECT_EQ(joined, i == 1);
    if (i == 0) { EXPECT_FALSE(barrier.resolve_actual_join(0, 1, 2, 202)); EXPECT_FALSE(barrier.permits_core_step(20'000'000)); }
  }
  auto* completed = join.take(1); ASSERT_NE(completed, nullptr);
  ASSERT_FALSE(controller.commit_actual(0, completed->evidence, 2));
  const auto failure = controller.last_commit_failure(); EXPECT_EQ(failure, "missing_uncommitted_qualified_candidate");
  EXPECT_FALSE(barrier.permits_core_step(20'000'000));
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, 2));
  EXPECT_EQ(controller.last_commit_failure(), failure); EXPECT_FALSE(controller.committed_history().actual_execution_committed);
  EXPECT_FALSE(barrier.permits_core_step(20'000'000));
  ASSERT_TRUE(barrier.resolve_actual_join(0, 1, 2, 203)); EXPECT_TRUE(barrier.permits_core_step(20'000'000));
  input.epoch_ns = 20'000'000; input.sequence = 2; input.states[0][0] += .001;
  controller.step(input); ++step_calls;
  EXPECT_EQ(step_calls, 2u); EXPECT_EQ(controller.last_result().epoch_ns, 20'000'000);
}
TEST(DiagnosticTerminalBarrier, PartialDuplicateWrongSourceAndPhaseOneCannotRelease) {
  dc::DiagnosticTerminalBarrier b; ASSERT_TRUE(b.begin_complete_publication(0, 1, 2, 100));
  auto e = terminal_evidence(0); e.status = 1; EXPECT_FALSE(b.observe_terminal(e, 101));
  e.status = 2; e.source_ns = 20'000'000; EXPECT_FALSE(b.observe_terminal(e, 102));
  e.source_ns = 0; e.sequence = 2; EXPECT_FALSE(b.observe_terminal(e, 103));
  e.sequence = 1; ASSERT_TRUE(b.observe_terminal(e, 104)); EXPECT_FALSE(b.observe_terminal(e, 105));
  EXPECT_EQ(b.snapshot().terminal_count, 1u); EXPECT_FALSE(b.resolve_actual_join(0, 1, 2, 106));
  e = terminal_evidence(1); e.complete = false; EXPECT_FALSE(b.observe_terminal(e, 107));
  e.complete = true; e.state_available = false; EXPECT_FALSE(b.observe_terminal(e, 108));
  EXPECT_FALSE(b.permits_core_step(20'000'000)); EXPECT_EQ(b.snapshot().terminal_count, 1u);
  e.state_available = true; ASSERT_TRUE(b.observe_terminal(e, 109)); EXPECT_FALSE(e.valid);
  ASSERT_TRUE(b.resolve_actual_join(0, 1, 2, 110)); EXPECT_TRUE(b.permits_core_step(20'000'000));
}
TEST(DiagnosticTerminalBarrier, WrongCompletedJoinIdentityCannotRelease) {
  dc::DiagnosticTerminalBarrier b; ASSERT_TRUE(b.begin_complete_publication(0, 1, 2, 100));
  ASSERT_TRUE(b.observe_terminal(terminal_evidence(0), 101)); ASSERT_TRUE(b.observe_terminal(terminal_evidence(1), 102));
  EXPECT_FALSE(b.resolve_actual_join(20'000'000, 1, 2, 103)); EXPECT_FALSE(b.resolve_actual_join(0, 2, 2, 103));
  EXPECT_FALSE(b.resolve_actual_join(0, 1, 1, 103)); EXPECT_FALSE(b.resolve_actual_join(0, 1, 2, 101));
  EXPECT_FALSE(b.permits_core_step(20'000'000)); ASSERT_TRUE(b.resolve_actual_join(0, 1, 2, 103));
}
TEST(DiagnosticTerminalBarrier, LifecycleResetAndOldPublishedPacketCannotReleaseNewSession) {
  dc::DiagnosticTerminalBarrier b; dc::FleetPlannerCommandLedger ledger;
  auto original = ledger_entry(); ASSERT_TRUE(ledger.record(original)); auto old_report = report_for(original);
  ASSERT_TRUE(b.begin_complete_publication(0, 1, 2, 104)); ASSERT_TRUE(b.observe_terminal(terminal_evidence(0), 105));
  b.fault(); EXPECT_FALSE(b.snapshot().waiting); EXPECT_FALSE(b.permits_core_step(20'000'000));
  EXPECT_FALSE(b.begin_complete_publication(0, 1, 2, 1000));
  b.reset(); ledger.reset(); EXPECT_EQ(b.snapshot().terminal_count, 0u); EXPECT_FALSE(b.snapshot().faulted);
  auto current = original; current.publish_steady_ns[0] = 1001; current.publish_steady_ns[1] = 1003;
  ASSERT_TRUE(ledger.record(current)); ASSERT_TRUE(b.begin_complete_publication(0, 1, 2, 1004));
  EXPECT_FALSE(dc::current_execution_session(100, old_report.publish_steady_ns, 1000)); EXPECT_FALSE(ledger.matches(old_report));
  if (ledger.matches(old_report)) b.observe_terminal(terminal_evidence(0), 2000);
  EXPECT_EQ(b.snapshot().terminal_count, 0u); EXPECT_FALSE(b.permits_core_step(20'000'000));
}
TEST(DiagnosticTerminalBarrier, MissingTerminalWaitNeverRefreshesPublicationWatchdogOrigin) {
  dc::DiagnosticTerminalBarrier b; ASSERT_TRUE(b.begin_complete_publication(0, 1, 2, 100));
  b.record_blocked_source(20'000'000, 200, 300);
  b.record_blocked_source(20'000'000, 200, 600'000'100);
  EXPECT_EQ(b.snapshot().publication_done_steady_ns, 100); EXPECT_EQ(b.snapshot().blocked_receipt_steady_ns, 200);
  EXPECT_EQ(b.snapshot().first_blocked_steady_ns, 300); EXPECT_FALSE(b.permits_core_step(20'000'000));
  b.fault(); EXPECT_FALSE(b.permits_core_step(20'000'000)); EXPECT_EQ(b.snapshot().terminal_count, 0u);
  b.reset(); EXPECT_TRUE(b.permits_core_step(20'000'000));
}
TEST(DiagnosticTerminalBarrier, PhysicalRawPublicationRejectionFaultsWithoutInventingTerminalHold) {
  auto r = qualified_result(); r->qualified = false; r->robots[0].raw_control = {1.80001, 0};
  core::ControllerConfig config; config.count = 2; int publications = 0; dc::DiagnosticTerminalBarrier b;
  const auto status = dc::publish_complete_fleet(*r, 2, 0, 0, [] { return 1; }, [](auto) { return true; },
    [&](auto) { ++publications; }, true, &config);
  EXPECT_EQ(status, dc::TransportFault::Unqualified); EXPECT_EQ(publications, 0);
  if (status != dc::TransportFault::None) b.fault();
  EXPECT_EQ(b.snapshot().source_epoch_ns, -1); EXPECT_EQ(b.snapshot().terminal_count, 0u); EXPECT_FALSE(b.permits_core_step(20'000'000));
}
TEST(DiagnosticInputs, NativeRawBoundaryFiniteNETIsAcceptedOnlyUnderExplicitDiagnosticFlag) {
  namespace diag = amr_interfaces::diagnostic_execution;
  EXPECT_TRUE(diag::command_input_domain({1.8, 1.3}, {1.8, 1.3}, true));
  EXPECT_FALSE(diag::command_input_domain({1.8, 1.3}, {1.8, 1.3}, false));
  EXPECT_TRUE(diag::command_input_domain({-1.8, -1.3}, {-1.8, -1.3}, true));
  EXPECT_FALSE(diag::command_input_domain({-1.8, -1.3}, {-1.8, -1.3}, false));
  EXPECT_TRUE(diag::command_input_domain({1.8, 1.3}, {1.5, 1.0}, false));
  EXPECT_FALSE(diag::command_input_domain({1.8 + 1e-9, 0}, {1, 0}, true));
  EXPECT_TRUE(diag::command_input_domain({1.8 + 1e-9, 0}, {1, 0}, false));
}
TEST(DiagnosticInputs, FiniteNETAndOriginalPhysicalRawBoxRemainRequired) {
  namespace diag = amr_interfaces::diagnostic_execution;
  for (bool diagnostic : {false, true}) {
    EXPECT_FALSE(diag::command_input_domain({1.80001, 0}, {0, 0}, diagnostic));
    EXPECT_FALSE(diag::command_input_domain({0, 1.30001}, {0, 0}, diagnostic));
    EXPECT_FALSE(diag::command_input_domain({0, 0}, {std::numeric_limits<double>::quiet_NaN(), 0}, diagnostic));
    EXPECT_FALSE(diag::command_input_domain({0, 0}, {0, std::numeric_limits<double>::infinity()}, diagnostic));
  }
}
