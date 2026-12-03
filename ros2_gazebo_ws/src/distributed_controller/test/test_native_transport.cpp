#include "distributed_controller/native_recorder.hpp"
#include "distributed_controller/native_transport.hpp"
#include "distributed_controller/native_fleet_execution.hpp"
#include <chrono>
#include <gtest/gtest.h>
#include <memory>

using namespace distributed_controller;

TEST(NativeTimeGate, PreservesTwentyMillisecondDeadlineAndSourceAge) {
  EXPECT_EQ(time_gate(1'000'000'000, -1, 1'010'000'000, 0.019, 0.1), TransportFault::None);
  EXPECT_EQ(time_gate(1'000'000'000, -1, 1'010'000'000, 0.020001, 0.1), TransportFault::Deadline);
  EXPECT_EQ(time_gate(1'000'000'000, -1, 1'100'000'001, 0.001, 0.1), TransportFault::Expired);
  EXPECT_EQ(time_gate(1'000'000'000, 1'000'000'000, 1'010'000'000, 0.001, 0.1), TransportFault::Reordered);
  EXPECT_EQ(time_gate(1'000'000'000, -1, 999'999'999, 0.001, 0.1), TransportFault::FutureSource);
}

TEST(NativeIdentity, MissingLocalCallbackDoesNotChangeSharedSequence) {
  EXPECT_EQ(source_sequence(1'000'000'000), 51);
  EXPECT_EQ(source_sequence(1'020'000'000), 52);
  EXPECT_EQ(source_sequence(1'040'000'000), 53);
}

TEST(NativeFeedbackAge, SynchronousPausePreservesPhysicalAgeAndAdvancingClockExpires) {
  constexpr std::int64_t source = 4'100'000'000;
  EXPECT_FALSE(observation_watchdog_expired(source, source, 0.1, 5.0, true));
  EXPECT_FALSE(observation_watchdog_expired(source, source + kControlPeriodNs, 0.1, 5.0, true));
  EXPECT_TRUE(observation_watchdog_expired(source, source + 120'000'000, 0.1, 0.01, true));
  EXPECT_TRUE(observation_watchdog_expired(source, source + kControlPeriodNs, 0.1, 5.0, false));
  EXPECT_FALSE(observation_watchdog_expired(-1, source, 0.1, 5.0, true));
}

TEST(NativeHistory, ReactivationCannotRenewAnOldSourceWithALatePublicationOrHoldEnd) {
  constexpr std::int64_t old_source = 8'000'000'000;
  constexpr std::int64_t old_publish = 8'002'000'000;
  constexpr std::int64_t new_session = 8'010'000'000;
  EXPECT_TRUE(current_execution_session(old_source, old_publish, old_source));
  EXPECT_FALSE(current_execution_session(old_source, old_publish, new_session));
  EXPECT_FALSE(current_execution_session(old_source, new_session + 1, new_session));
  EXPECT_FALSE(current_execution_session(new_session + 1, new_session, new_session));
  EXPECT_FALSE(current_execution_session(-1, new_session + 1, new_session));
  EXPECT_TRUE(current_execution_session(new_session, new_session + 1, new_session));

  ExecutionJoin join(2);
  amr_control_core::ExecutionEvidence first;
  first.robot_id = 0; first.epoch_ns = first.source_ns = 1'000'000'000;
  first.sequence = 51; first.status = 2; first.valid = first.complete = true;
  EXPECT_FALSE(join.add(first));
  join.reset();
  // The same simulated epoch/sequence after reset needs both new terminals.
  auto second = first; second.robot_id = 1;
  EXPECT_FALSE(join.add(second));
  EXPECT_EQ(join.take(51), nullptr);
  EXPECT_TRUE(join.add(first));
  EXPECT_NE(join.take(51), nullptr);
}

TEST(NativeHistory, RequiresEveryCompletePhysicalHoldAndCannotCommitTwice) {
  ExecutionJoin join(2);
  amr_control_core::ExecutionEvidence first;
  first.robot_id = 0;
  first.epoch_ns = first.source_ns = 1'000'000'000;
  first.sequence = 51;
  first.status = 1;
  first.valid = true;
  first.complete = false;
  EXPECT_FALSE(join.add(first));
  EXPECT_EQ(join.take(51), nullptr);
  first.status = 2;
  first.complete = true;
  EXPECT_FALSE(join.add(first));
  auto inconsistent = first;
  inconsistent.epoch_ns += 1'000'000;
  EXPECT_TRUE(join.incompatible(inconsistent));
  EXPECT_FALSE(join.add(inconsistent));
  EXPECT_EQ(join.take(51), nullptr);
  auto second = first;
  second.robot_id = 1;
  EXPECT_TRUE(join.add(second));
  auto* entry = join.take(51);
  ASSERT_NE(entry, nullptr);
  EXPECT_TRUE(entry->evidence[0].complete);
  EXPECT_TRUE(entry->evidence[1].complete);
  EXPECT_EQ(join.take(51), nullptr);
  EXPECT_FALSE(join.add(second));
}

TEST(NativeHistory, DoesNotCombineDifferentEpochsOrOverwriteFailedHold) {
  ExecutionJoin join(2);
  amr_control_core::ExecutionEvidence first;
  first.robot_id = 0;
  first.epoch_ns = first.source_ns = 1'000'000'000;
  first.sequence = 51;
  first.status = 2;
  first.complete = true;
  first.valid = false;
  EXPECT_FALSE(join.add(first));
  auto repaired = first;
  repaired.valid = true;
  EXPECT_FALSE(join.add(repaired));
  auto second = first;
  second.robot_id = 1;
  second.epoch_ns += kControlPeriodNs;
  second.sequence += 1;
  EXPECT_FALSE(join.add(second));
  EXPECT_EQ(join.take(51), nullptr);
  second.epoch_ns = first.epoch_ns;
  second.sequence = first.sequence;
  EXPECT_TRUE(join.add(second));
  auto* entry = join.take(51);
  ASSERT_NE(entry, nullptr);
  EXPECT_FALSE(entry->evidence[0].valid);
}

class NativeRecorderContract : public ::testing::Test {
protected:
  void SetUp() override {
    const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
    directory = std::filesystem::path(::testing::TempDir()) / ("native_recorder_" + std::to_string(ns));
    std::filesystem::create_directories(directory);
    contract.configure(17, directory / "run", 2, 0.1);
    declaration = contract.identity();
    declaration["kind"] = "recording_readiness";
    declaration["publisher_match_api"] = "rcl_subscription_get_publisher_count";
    declaration["schema_version"] = 2;
    declaration["ready"] = true;
    declaration["recorder_id"] = std::string(32, '1');
    declaration["steady_ns"] = 1'000'000'000;
    declaration["publisher_matches"] = nlohmann::json::object();
    for (const auto& topic : recorder_required_topics(2)) declaration["publisher_matches"][topic] = 1;
  }

  void TearDown() override { std::filesystem::remove_all(directory); }

  std::filesystem::path directory;
  RecorderContract contract;
  nlohmann::json declaration;
};

TEST_F(NativeRecorderContract, BindsConfigurationVersionAndRunDirectory) {
  EXPECT_EQ(contract.identity()["configuration_version"], 17);
  auto modified = declaration;
  modified["configuration_version"] = 18;
  EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000));
  modified = declaration;
  modified["output_directory"] = (directory / "other_run").string();
  EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000));
}

TEST_F(NativeRecorderContract, RetainedDeclarationCannotBorrowANewActivationOrNewReceipt) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  EXPECT_TRUE(contract.binding_valid(1'000'002'000, 999'999'999));
  EXPECT_TRUE(contract.binding_valid(1'100'000'000, 999'999'999));
  EXPECT_FALSE(contract.binding_valid(1'100'000'001, 999'999'999));
  EXPECT_FALSE(contract.binding_valid(1'000'000'999, 999'999'999));
  EXPECT_FALSE(contract.binding_valid(1'000'002'000, 1'000'000'001));
  contract.reset();
  EXPECT_FALSE(contract.binding_valid(1'000'002'000, 999'999'999));
  // A new receipt of an old payload does not update its declaration time.
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'050'000'000));
  EXPECT_FALSE(contract.binding_valid(1'050'000'001, 1'020'000'000));
  declaration["steady_ns"] = 1'050'000'000;
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'050'000'001));
  EXPECT_TRUE(contract.binding_valid(1'050'000'002, 1'020'000'000));
}

TEST_F(NativeRecorderContract, RequiresEveryActualPublisherMatchAndAcceptsExplicitRevocation) {
  for (const auto& topic : recorder_required_topics(2)) {
    auto modified = declaration;
    modified["publisher_matches"][topic] = 0;
    EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000)) << topic;
    modified["ready"] = false;
    ASSERT_TRUE(contract.observe(modified.dump(), 1'000'001'000)) << topic;
    EXPECT_FALSE(contract.binding_valid(1'000'002'000, 999'999'999));
  }
  auto modified = declaration;
  modified["publisher_matches"].erase("/amr_0/net_command");
  EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000));
  modified = declaration;
  modified["publisher_matches"]["/amr_0/net_command"] = true;
  EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000));
}

TEST_F(NativeRecorderContract, RejectsFutureMalformedAndUnboundedDeclarationsWithoutThrowing) {
  EXPECT_FALSE(contract.observe(declaration.dump(), 999'999'999));
  EXPECT_FALSE(contract.observe("not JSON", 1'000'001'000));
  auto modified = declaration;
  modified["steady_ns"] = 1.0;
  EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000));
  modified = declaration;
  modified["recorder_id"] = "old-run";
  EXPECT_FALSE(contract.observe(modified.dump(), 1'000'001'000));
  EXPECT_FALSE(contract.observe(std::string(kRecorderDeclarationCapacity + 1, ' '), 1'000'001'000));
  EXPECT_FALSE(contract.binding_valid(1'000'002'000, 999'999'999));
}

TEST_F(NativeRecorderContract, AdmissionRequiresBothReadersAndExactlyOneCurrentRecorderPublisher) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  EXPECT_FALSE(admission.capture(contract, 1, 2, 1, 1'000'002'000, 999'999'999));
  EXPECT_FALSE(admission.capture(contract, 2, 1, 1, 1'000'002'000, 999'999'999));
  EXPECT_FALSE(admission.capture(contract, 2, 2, 0, 1'000'002'000, 999'999'999));
  EXPECT_FALSE(admission.capture(contract, 2, 2, 2, 1'000'002'000, 999'999'999));
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  EXPECT_TRUE(admission.valid());
  EXPECT_EQ(admission.net_readers(), 2u);
  EXPECT_EQ(admission.emergency_readers(), 2u);
  EXPECT_EQ(admission.recorder_publishers(), 1u);
  EXPECT_EQ(admission.received_steady_ns(), 1'000'001'000);
  EXPECT_EQ(admission.snapshot_steady_ns(), 1'000'002'000);
  EXPECT_FALSE(admission.capture(contract, 2, 2, 1, 1'100'000'001, 999'999'999));
  EXPECT_FALSE(admission.valid());
}

TEST_F(NativeRecorderContract, OriginalAdmissionSurvivesPendingClockHeartbeatsAndClearsAtNewSession) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  const auto original_admission = admission.declaration();
  const auto original_id = admission.recorder_id();
  declaration["steady_ns"] = 1'050'000'000;
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'050'001'000));
  EXPECT_NE(contract.declaration(), original_admission);
  EXPECT_EQ(admission.declaration(), original_admission);
  EXPECT_EQ(admission.received_steady_ns(), 1'000'001'000);
  EXPECT_EQ(admission.snapshot_steady_ns(), 1'000'002'000);
  EXPECT_EQ(contract.recorder_id(), original_id);
  // A recorder replacement has its own UUID even if configuration and DDS
  // counts agree. The active node compares this ID to its original admission.
  declaration["recorder_id"] = std::string(32, '4');
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'050'001'000));
  EXPECT_NE(contract.recorder_id(), admission.recorder_id());
  admission.reset();
  EXPECT_FALSE(admission.valid());
  EXPECT_TRUE(admission.declaration().empty());
  EXPECT_TRUE(admission.recorder_id().empty());
  EXPECT_EQ(admission.received_steady_ns(), -1);
  EXPECT_EQ(admission.snapshot_steady_ns(), -1);
  EXPECT_EQ(admission.net_readers(), 0u);
  EXPECT_EQ(admission.emergency_readers(), 0u);
  EXPECT_EQ(admission.recorder_publishers(), 0u);
  EXPECT_FALSE(admission.capture(contract, 2, 2, 1, 1'060'000'001, 1'060'000'000));
  declaration["steady_ns"] = 1'070'000'000;
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'070'001'000));
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'070'002'000, 1'060'000'000));
  EXPECT_GE(nlohmann::json::parse(admission.declaration()).at("steady_ns").get<std::int64_t>(), 1'060'000'000);
}

TEST_F(NativeRecorderContract, DiagnosticStaleHeartbeatKeepsOriginalAgeFailureAndAdmissionBytes) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  const auto admitted_bytes = admission.declaration();
  const auto fresh = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'000, 999'999'999, true, true);
  EXPECT_TRUE(fresh.original_binding_valid);
  EXPECT_TRUE(fresh.runtime_ready);
  EXPECT_FALSE(fresh.diagnostic_freshness_bypassed);
  const auto expired = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 999'999'999, true, true);
  EXPECT_FALSE(expired.original_binding_valid);
  EXPECT_TRUE(expired.diagnostic_freshness_bypassed);
  EXPECT_TRUE(expired.runtime_ready);
  EXPECT_FALSE(contract.binding_valid(1'100'000'001, 999'999'999));
  EXPECT_EQ(admission.declaration(), admitted_bytes);
  EXPECT_EQ(admission.snapshot_steady_ns(), 1'000'002'000);
  const auto strict = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 999'999'999, true, false);
  EXPECT_FALSE(strict.runtime_ready);
  EXPECT_FALSE(strict.diagnostic_freshness_bypassed);
}

TEST_F(NativeRecorderContract, DiagnosticCannotAdmitFromAnExpiredOrMissingDeclaration) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  auto decision = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 999'999'999, false, true);
  EXPECT_FALSE(decision.runtime_ready);
  EXPECT_FALSE(decision.diagnostic_freshness_bypassed);
  decision = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 999'999'999, true, true);
  EXPECT_FALSE(decision.runtime_ready);
  EXPECT_FALSE(decision.diagnostic_freshness_bypassed);
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  contract.reset();
  decision = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 999'999'999, true, true);
  EXPECT_FALSE(decision.runtime_ready);
  EXPECT_FALSE(decision.diagnostic_freshness_bypassed);
}

TEST_F(NativeRecorderContract, DiagnosticPreservesEveryReaderAndUniqueRecorderRequirement) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  for (const auto readers : {std::array<std::size_t, 3>{1, 2, 1}, {2, 1, 1}, {2, 2, 0}, {2, 2, 2}}) {
    const auto decision = recorder_runtime_readiness(contract, admission, readers[0], readers[1], readers[2],
      1'100'000'001, 999'999'999, true, true);
    EXPECT_FALSE(decision.transport_ready);
    EXPECT_FALSE(decision.runtime_ready);
    EXPECT_FALSE(decision.diagnostic_freshness_bypassed);
  }
}

TEST_F(NativeRecorderContract, DiagnosticRefusesRevocationMalformedReplacementAndNewSession) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  const auto denied = [&] {
    const auto decision = recorder_runtime_readiness(contract, admission, 2, 2, 1,
      1'100'000'001, 999'999'999, true, true);
    EXPECT_FALSE(decision.runtime_ready);
    EXPECT_FALSE(decision.diagnostic_freshness_bypassed);
  };
  auto modified = declaration;
  modified["ready"] = false;
  ASSERT_TRUE(contract.observe(modified.dump(), 1'000'001'000));
  denied();
  EXPECT_FALSE(contract.observe("not JSON", 1'000'001'000));
  denied();
  modified = declaration;
  modified["recorder_id"] = std::string(32, '4');
  ASSERT_TRUE(contract.observe(modified.dump(), 1'000'001'000));
  denied();
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  const auto new_session = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 1'000'000'001, true, true);
  EXPECT_FALSE(new_session.runtime_ready);
  EXPECT_FALSE(new_session.diagnostic_freshness_bypassed);
  const auto future_receipt = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'000'000'999, 999'999'999, true, true);
  EXPECT_FALSE(future_receipt.runtime_ready);
}

TEST_F(NativeRecorderContract, NewActualHeartbeatRestoresOriginalGateWithoutBorrowingADiagnosticReceipt) {
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
  RecorderAdmission admission;
  ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
  EXPECT_TRUE(recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'100'000'001, 999'999'999, true, true).diagnostic_freshness_bypassed);
  declaration["steady_ns"] = 1'200'000'000;
  ASSERT_TRUE(contract.observe(declaration.dump(), 1'200'001'000));
  const auto decision = recorder_runtime_readiness(contract, admission, 2, 2, 1,
    1'200'002'000, 999'999'999, true, true);
  EXPECT_TRUE(decision.original_binding_valid);
  EXPECT_TRUE(decision.runtime_ready);
  EXPECT_FALSE(decision.diagnostic_freshness_bypassed);
  EXPECT_EQ(admission.snapshot_steady_ns(), 1'000'002'000);
}

class NativeRecorderPublication : public NativeRecorderContract {
protected:
  void SetUp() override {
    NativeRecorderContract::SetUp();
    ASSERT_TRUE(contract.observe(declaration.dump(), 1'000'001'000));
    ASSERT_TRUE(admission.capture(contract, 2, 2, 1, 1'000'002'000, 999'999'999));
    physical.count = 2;
    result = std::make_unique<amr_control_core::StepResult>();
    result->count = 2; result->qualified = true;
    result->robots[0].execution_qualified = result->robots[1].execution_qualified = true;
  }

  void reset_publication() {
    audit = {}; published.fill(false); consumer_failed.store(false, std::memory_order_release);
    now_ns = 1'099'000'000;
  }

  template<class AfterMotion>
  TransportFault publish(bool diagnostic, AfterMotion&& after_motion, bool require_recorder = true) {
    // Invoke the production fleet loop and the exact helper called by the node.
    // Recorder age crosses 100ms while this command stays within its 20ms span.
    return publish_complete_fleet(*result, 2, 1'095'000'000, 0, [this] { return now_ns; },
      [this, diagnostic, require_recorder](std::size_t robot) {
        const auto minimum = require_recorder ? 2u : 1u;
        const auto check = recorder_publication_readiness(contract, admission,
          minimum, minimum, minimum, minimum, require_recorder ? 1 : 0,
          now_ns, 999'999'999, true, diagnostic, require_recorder, consumer_failed,
          [this] { return now_ns; });
        return audit.record(robot, check);
      }, [this, &after_motion](std::size_t robot) {
        published[robot] = true;
        after_motion(robot);
      }, diagnostic, &physical);
  }

  RecorderAdmission admission;
  RecorderPublicationAudit<amr_control_core::kMaxRobots> audit{};
  amr_control_core::ControllerConfig physical{};
  std::unique_ptr<amr_control_core::StepResult> result;
  std::array<bool, 2> published{};
  std::atomic<bool> consumer_failed{false};
  std::int64_t now_ns = 1'099'000'000;
};

TEST_F(NativeRecorderPublication, ActualTwoCarLoopCrossingOriginalHundredMillisecondsIsRecorded) {
  const auto admission_bytes = admission.declaration();
  for (const bool diagnostic : {false, true}) {
    SCOPED_TRACE(diagnostic);
    reset_publication();
    const auto status = publish(diagnostic, [this](std::size_t robot) {
      if (robot == 0) now_ns = 1'100'000'001;
    });
    EXPECT_EQ(status, diagnostic ? TransportFault::None : TransportFault::LogCapacity);
    EXPECT_EQ(published, (std::array<bool, 2>{true, diagnostic}));
    EXPECT_FALSE(fleet_deadline_missed(1'095'000'000, now_ns, 0));
    ASSERT_EQ(audit.check_count, 2u);
    EXPECT_EQ(audit.recorder_check_count, 2u);
    EXPECT_EQ(audit.log_check_count, 2u);
    EXPECT_TRUE(audit.log_ready);
    EXPECT_FALSE(audit.original_gate_passed);
    EXPECT_EQ(audit.diagnostic_freshness_bypassed, diagnostic);
    EXPECT_EQ(audit.diagnostic_freshness_bypass_check_count, diagnostic ? 1u : 0u);
    EXPECT_TRUE(audit.checks[0].original_binding_valid);
    EXPECT_FALSE(audit.checks[1].original_binding_valid);
    EXPECT_FALSE(audit.checks[1].original_gate_passed);
    EXPECT_EQ(audit.checks[1].publication_ready, diagnostic);
    EXPECT_EQ(audit.checks[0].check_steady_ns, 1'099'000'000);
    EXPECT_EQ(audit.checks[1].check_steady_ns, 1'100'000'001);
    for (std::size_t robot = 0; robot < 2; ++robot) {
      EXPECT_EQ(audit.checks[robot].declared_steady_ns, 1'000'000'000);
      EXPECT_EQ(audit.checks[robot].received_steady_ns, 1'000'001'000);
      EXPECT_EQ(audit.checks[robot].log_check_steady_ns, audit.checks[robot].check_steady_ns);
      EXPECT_TRUE(audit.checks[robot].log_checked);
      EXPECT_TRUE(audit.checks[robot].log_ready);
    }
    EXPECT_EQ(admission.declaration(), admission_bytes);
    EXPECT_EQ(admission.snapshot_steady_ns(), 1'000'002'000);
  }
}

TEST_F(NativeRecorderPublication, ActualConsumerFailureBeforeFirstMotionCannotBeBypassed) {
  for (const bool diagnostic : {false, true}) {
    SCOPED_TRACE(diagnostic);
    reset_publication();
    consumer_failed.store(true, std::memory_order_release);
    EXPECT_EQ(publish(diagnostic, [](std::size_t) {}), TransportFault::LogCapacity);
    EXPECT_EQ(published, (std::array<bool, 2>{false, false}));
    EXPECT_EQ(audit.check_count, 1u);
    EXPECT_TRUE(audit.checks[0].original_gate_passed);
    EXPECT_TRUE(audit.checks[0].log_checked);
    EXPECT_FALSE(audit.checks[0].log_ready);
    EXPECT_FALSE(audit.checks[0].publication_ready);
    EXPECT_FALSE(audit.checks[1].checked);
    EXPECT_FALSE(audit.checks[1].log_checked);
    EXPECT_FALSE(audit.checks[1].log_ready);
    EXPECT_EQ(audit.diagnostic_freshness_bypass_check_count, 0u);
  }
}

TEST_F(NativeRecorderPublication, ActualConsumerFailureAfterCarZeroLeavesCarOneUnpublished) {
  for (const bool diagnostic : {false, true}) {
    SCOPED_TRACE(diagnostic);
    reset_publication();
    EXPECT_EQ(publish(diagnostic, [this](std::size_t robot) {
      if (robot == 0) {
        now_ns = 1'099'001'000;
        consumer_failed.store(true, std::memory_order_release);
      }
    }), TransportFault::LogCapacity);
    EXPECT_EQ(published, (std::array<bool, 2>{true, false}));
    ASSERT_EQ(audit.check_count, 2u);
    EXPECT_TRUE(audit.original_gate_passed);
    EXPECT_TRUE(audit.checks[0].log_ready);
    EXPECT_FALSE(audit.checks[1].log_ready);
    EXPECT_FALSE(audit.log_ready);
    EXPECT_FALSE(audit.checks[1].publication_ready);
    EXPECT_FALSE(audit.diagnostic_freshness_bypassed);
    EXPECT_FALSE(fleet_deadline_missed(1'095'000'000, now_ns, 0));
  }
}

TEST_F(NativeRecorderPublication, StaleContinuationAndLogFailureAreIndependentInActualPartialRound) {
  reset_publication();
  EXPECT_EQ(publish(true, [this](std::size_t robot) {
    if (robot == 0) {
      now_ns = 1'100'000'001;
      consumer_failed.store(true, std::memory_order_release);
    }
  }), TransportFault::LogCapacity);
  EXPECT_EQ(published, (std::array<bool, 2>{true, false}));
  ASSERT_EQ(audit.check_count, 2u);
  EXPECT_FALSE(audit.original_gate_passed);
  EXPECT_TRUE(audit.diagnostic_freshness_bypassed);
  EXPECT_EQ(audit.diagnostic_freshness_bypass_check_count, 1u);
  EXPECT_TRUE(audit.checks[1].recorder_ready);
  EXPECT_FALSE(audit.checks[1].log_ready);
  EXPECT_FALSE(audit.checks[1].publication_ready);
}

TEST_F(NativeRecorderPublication, NewHeartbeatCannotEraseAnEarlierActualGateFailureOrBypass) {
  reset_publication();
  now_ns = 1'100'000'001;
  const auto admission_bytes = admission.declaration();
  EXPECT_EQ(publish(true, [this](std::size_t robot) {
    if (robot == 0) {
      declaration["steady_ns"] = 1'101'000'000;
      EXPECT_TRUE(contract.observe(declaration.dump(), 1'101'001'000));
      now_ns = 1'101'002'000;
    }
  }), TransportFault::None);
  EXPECT_EQ(published, (std::array<bool, 2>{true, true}));
  ASSERT_EQ(audit.check_count, 2u);
  EXPECT_FALSE(audit.checks[0].original_binding_valid);
  EXPECT_TRUE(audit.checks[1].original_binding_valid);
  EXPECT_EQ(audit.checks[0].declared_steady_ns, 1'000'000'000);
  EXPECT_EQ(audit.checks[1].declared_steady_ns, 1'101'000'000);
  EXPECT_EQ(audit.checks[1].received_steady_ns, 1'101'001'000);
  EXPECT_FALSE(audit.original_gate_passed);
  EXPECT_TRUE(audit.diagnostic_freshness_bypassed);
  EXPECT_EQ(audit.diagnostic_freshness_bypass_check_count, 1u);
  EXPECT_EQ(admission.declaration(), admission_bytes);
}

TEST_F(NativeRecorderPublication, DisabledRecorderAndUninvokedChecksNeverReceiveRecorderOrLogCredit) {
  reset_publication();
  EXPECT_EQ(audit.check_count, 0u);
  EXPECT_EQ(audit.recorder_check_count, 0u);
  EXPECT_EQ(audit.log_check_count, 0u);
  EXPECT_FALSE(audit.original_gate_passed);
  EXPECT_FALSE(audit.log_ready);
  contract.reset();
  EXPECT_EQ(publish(false, [](std::size_t) {}, false), TransportFault::None);
  EXPECT_EQ(published, (std::array<bool, 2>{true, true}));
  EXPECT_EQ(audit.check_count, 2u);
  EXPECT_EQ(audit.recorder_check_count, 0u);
  EXPECT_EQ(audit.log_check_count, 2u);
  EXPECT_FALSE(audit.original_gate_passed);
  EXPECT_FALSE(audit.diagnostic_freshness_bypassed);
  EXPECT_EQ(audit.diagnostic_freshness_bypass_check_count, 0u);
  for (std::size_t robot = 0; robot < 2; ++robot) {
    EXPECT_FALSE(audit.checks[robot].recorder_checked);
    EXPECT_EQ(audit.checks[robot].declared_steady_ns, -1);
    EXPECT_EQ(audit.checks[robot].received_steady_ns, -1);
    EXPECT_TRUE(audit.checks[robot].log_checked);
    EXPECT_TRUE(audit.checks[robot].log_ready);
  }
}

TEST_F(NativeRecorderPublication, OriginalWholeFleetRejectionDoesNotInventAPublicationCheck) {
  reset_publication();
  result->robots[1].execution_qualified = false;
  EXPECT_EQ(publish(false, [](std::size_t) {}), TransportFault::Unqualified);
  EXPECT_EQ(published, (std::array<bool, 2>{false, false}));
  EXPECT_EQ(audit.check_count, 0u);
  EXPECT_EQ(audit.log_check_count, 0u);
  EXPECT_EQ(audit.recorder_check_count, 0u);
  EXPECT_FALSE(audit.log_ready);
  EXPECT_FALSE(audit.checks[0].checked);
  EXPECT_FALSE(audit.checks[1].checked);
}
