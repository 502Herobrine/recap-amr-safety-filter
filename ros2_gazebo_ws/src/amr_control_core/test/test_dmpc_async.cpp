#include "amr_control_core/dmpc_worker.hpp"

#include <gtest/gtest.h>
#include <chrono>
#include <thread>
#include <type_traits>

using namespace amr_control_core;
using Json = nlohmann::json;

namespace {
std::int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
Json document(std::size_t horizon = 3) {
  auto result = Json::parse(R"({
    "common": {
      "shape":{"half_length":0.5,"half_width":0.3},"drive":{},
      "geometry":{"epsilon_d":0.001,"epsilon_s":0.001,"kappa":100.0,
                  "pair_clearance":0.0205,"wall_clearance":0.0205},
      "braking":{"a_eff":0.5,"k2":2.0},
      "stopping":{"dt":0.02,"k_v":50.0,"k_omega":20.0,"gamma_v":9.0,"gamma_omega":8.0},
      "dmpc":{"horizon_steps":3,"planning_step":0.1}
    },
    "scenario": {
      "name":"exp1","world":{"x_min":-4.0,"x_max":4.0,"width":1.38},
      "initial_states":[[-3.0,-0.345,0.0,0.0,0.0],[3.0,0.345,3.141592653589793,0.0,0.0]],
      "goals":[[3.2,-0.345,0.0],[-3.2,0.345,3.141592653589793]],
      "cruise_speed":0.35,"circulation":false,"max_time":90.0
    },
    "runtime":{"stop_tolerance":0.001},"method":{"name":"dmpc_core"}
  })");
  result["common"]["dmpc"]["horizon_steps"] = horizon;
  return result;
}
FleetInput initial(const Json& doc) {
  FleetInput result{}; result.count = 2; result.epoch_ns = 7'613'000'000; result.sequence = 381;
  for (std::size_t i = 0; i < 2; ++i) result.states[i] = doc["scenario"]["initial_states"][i].get<State>();
  return result;
}
void next_source(DMPCHeldPlanOwner& owner, FleetInput& input, const DMPCSession& session, int steps = 1) {
  for (int k = 0; k < steps; ++k) {
    input.epoch_ns += 20'000'000; ++input.sequence;
    ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  }
}
DMPCPlanningSnapshot future_snapshot(DMPCHeldPlanOwner& owner, const FleetInput& input,
    const DMPCSession& session, std::uint64_t job = 1) {
  DMPCPlanningSnapshot snapshot;
  DMPCOfflineHeldMotion motion{}; motion.source_epoch_ns = input.epoch_ns;
  motion.hold_until_ns = input.epoch_ns + 100'000'000;
  const auto now = now_ns();
  EXPECT_EQ(owner.prepare_snapshot(input, session, job, motion.hold_until_ns, {now, now}, snapshot, {}, &motion),
            DMPCAsyncStatus::Accepted);
  return snapshot;
}
void compare_plan(const DMPCPlan& a, const DMPCPlan& b) {
  ASSERT_EQ(a.horizon, b.horizon);
  for (std::size_t k = 0; k <= a.horizon; ++k) for (std::size_t j = 0; j < 5; ++j)
    EXPECT_NEAR(a.states[k][j], b.states[k][j], 1e-12) << k << "/" << j;
  for (std::size_t k = 0; k < a.horizon; ++k) for (std::size_t j = 0; j < 2; ++j)
    EXPECT_NEAR(a.inputs[k][j], b.inputs[k][j], 1e-12) << k << "/" << j;
}
}

TEST(DMPCAsync, RealOCPMatchesOriginalWrapperAndHeldCommandsAtEvery20msSource) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  NativeDMPC reference(config), worker_planner(config);
  DMPCHeldPlanOwner owner(config); const auto session = dmpc_session(1, 0, config.configuration_version);
  owner.reset_session(session);
  auto input = initial(doc); input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  const auto snapshot = future_snapshot(owner, input, session);
  auto outcome = worker_planner.replan(snapshot);
  ASSERT_TRUE(outcome.plan); ASSERT_FALSE(outcome.plan->planning_deadline_missed());
  ASSERT_EQ(outcome.status, DMPCAsyncStatus::PlanReady);
  EXPECT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::FutureActivation);
  next_source(owner, input, session, 5);
  ASSERT_TRUE(owner.replan_due());
  auto expected = std::make_unique<StepResult>(), actual = std::make_unique<StepResult>();
  reference.step(input, *expected);
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(outcome.plan->diagnostic(i).accepted);
    compare_plan(reference.plan(i), outcome.plan->plan(i));
  }
  ASSERT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::PlanReady);
  for (int held = 0; held < 5; ++held) {
    if (held) {
      for (std::size_t i = 0; i < 2; ++i) input.states[i] = predict_held_net_state(input.states[i], expected->robots[i].net_control, .02);
      next_source(owner, input, session);
      reference.step(input, *expected);
      EXPECT_FALSE(owner.replan_due());
    }
    const auto checked = owner.apply_held(input, session, *actual);
    ASSERT_TRUE(checked.qualified) << dmpc_async_status(checked.status);
    EXPECT_EQ(actual->history_pending, false);
    EXPECT_EQ(actual->epoch_ns, input.epoch_ns);
    EXPECT_EQ(checked.identity.planning_source_ns, snapshot.source().epoch_ns);
    EXPECT_EQ(checked.identity.target_activation_ns, snapshot.target().epoch_ns);
    for (std::size_t i = 0; i < 2; ++i) {
      EXPECT_EQ(actual->robots[i].tier, expected->robots[i].tier);
      EXPECT_EQ(actual->robots[i].maximum_slack, 0.0);
      EXPECT_EQ(actual->robots[i].solution.safety_slack.size, 0u);
      for (std::size_t j = 0; j < 2; ++j) {
        EXPECT_NEAR(actual->robots[i].net_control[j], expected->robots[i].net_control[j], 1e-12);
        EXPECT_NEAR(actual->robots[i].raw_control[j], expected->robots[i].raw_control[j], 1e-12);
      }
      for (std::size_t j = 0; j < kDMPCResidualCategories; ++j)
        EXPECT_LE(actual->robots[i].planner_applied[j], actual->robots[i].planner_tolerances[j]);
    }
  }
  for (std::size_t i = 0; i < 2; ++i) input.states[i] = predict_held_net_state(input.states[i], expected->robots[i].net_control, .02);
  next_source(owner, input, session);
  DMPCPlanningSnapshot warm;
  const auto now = now_ns();
  ASSERT_EQ(owner.prepare_snapshot(input, session, 2, input.epoch_ns, {now, now}, warm, outcome.plan), DMPCAsyncStatus::Accepted);
  auto warm_outcome = worker_planner.replan(warm);
  ASSERT_TRUE(warm_outcome.plan);
  reference.step(input, *expected);
  for (std::size_t i = 0; i < 2; ++i) compare_plan(reference.plan(i), warm_outcome.plan->plan(i));
  EXPECT_EQ(Json::parse(worker_planner.audit_json())["source_phase_origin_ns"], -1);
  EXPECT_EQ(Json::parse(worker_planner.audit_json())["last_source_epoch_ns"], -1);
}

TEST(DMPCAsync, FullTwentyStepGraphReallySolvesAndRecordsDeadlineWithoutChangingTolerance) {
  const auto doc = document(20); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  const auto outcome = planner.replan(future_snapshot(owner, input, session));
  ASSERT_TRUE(outcome.plan);
  EXPECT_EQ(outcome.plan->plan(0).horizon, 20u);
  EXPECT_GT(outcome.plan->replan_round_seconds(), 0);
  RecordProperty("native_full_horizon", 20);
  RecordProperty("native_replan_round_seconds", std::to_string(outcome.plan->replan_round_seconds()));
  RecordProperty("planning_deadline_missed", outcome.plan->planning_deadline_missed() ? "true" : "false");
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& d = outcome.plan->diagnostic(i);
    ASSERT_TRUE(d.accepted) << d.status;
    EXPECT_GT(d.ocp_seconds, 0);
    RecordProperty("native_ocp_" + std::to_string(i) + "_seconds", std::to_string(d.ocp_seconds));
    for (std::size_t j = 0; j < kDMPCResidualCategories; ++j) {
      EXPECT_EQ(d.tolerances[j], 1e-6);
      EXPECT_LE(d.applied[j], d.tolerances[j]);
    }
  }
  EXPECT_EQ(outcome.status, outcome.plan->planning_deadline_missed() ? DMPCAsyncStatus::PlanningDeadline : DMPCAsyncStatus::PlanReady);
}

TEST(DMPCAsync, RealCoupledNeighborGraphsRetainBothOriginalParameterWitnesses) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.states[0][0] = -1; input.states[1][0] = 1;
  input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  const auto outcome = planner.replan(future_snapshot(owner, input, session)); ASSERT_TRUE(outcome.plan);
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(outcome.plan->diagnostic(i).accepted) << outcome.plan->diagnostic(i).status;
    EXPECT_EQ(outcome.plan->original_problem(i).neighbors, 1u);
    EXPECT_EQ(outcome.plan->original_problem(i).count, 10u * 3u + 3u * config.walls.size);
  }
  next_source(owner, input, session, 5);
  ASSERT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::PlanReady);
  auto result = std::make_unique<StepResult>();
  ASSERT_TRUE(owner.apply_held(input, session, *result).qualified);
  for (std::size_t i = 0; i < 2; ++i) for (std::size_t j = 0; j < kDMPCResidualCategories; ++j)
    EXPECT_LE(result->robots[i].planner_applied[j], result->robots[i].planner_tolerances[j]);
}

TEST(DMPCAsync, DeclaredNoiseDelayAndNETErrorsCannotAuthorizeAnOfflineFuture) {
  for (int variant = 0; variant < 3; ++variant) {
    auto doc = document();
    if (variant == 0) doc["observation"] = {{"position_error_m", .03}, {"yaw_error_rad", 1.5 * kPi / 180}};
    if (variant == 1) doc["plant"]["execution_delay"] = .02;
    if (variant == 2) doc["runtime"]["execution_net_error_v"] = .001;
    const auto config = config_from_json(doc.dump()); DMPCHeldPlanOwner owner(config);
    const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
    auto input = initial(doc); input.deterministic_f1_plant_offline = true;
    ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
    DMPCOfflineHeldMotion motion{}; motion.source_epoch_ns = input.epoch_ns; motion.hold_until_ns = input.epoch_ns + 100'000'000;
    DMPCPlanningSnapshot snapshot; const auto now = now_ns();
    EXPECT_EQ(owner.prepare_snapshot(input, session, 1, motion.hold_until_ns, {now, now}, snapshot, {}, &motion),
      DMPCAsyncStatus::UnsupportedTargetPrediction);
    EXPECT_FALSE(snapshot.supported());
  }
}

TEST(DMPCAsync, UnsupportedPhysicalFutureHasNoCallerProvidedTargetOracle) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  DMPCPlanningSnapshot snapshot; const auto now = now_ns();
  DMPCOfflineHeldMotion motion{}; motion.source_epoch_ns = input.epoch_ns; motion.hold_until_ns = input.epoch_ns + 100'000'000;
  EXPECT_EQ(owner.prepare_snapshot(input, session, 1, motion.hold_until_ns, {now, now}, snapshot), DMPCAsyncStatus::UnsupportedTargetPrediction);
  EXPECT_EQ(owner.prepare_snapshot(input, session, 1, motion.hold_until_ns, {now, now}, snapshot, {}, &motion), DMPCAsyncStatus::UnsupportedTargetPrediction);
  EXPECT_FALSE(snapshot.supported());
  const auto outcome = planner.replan(snapshot);
  EXPECT_EQ(outcome.status, DMPCAsyncStatus::UnsupportedTargetPrediction); EXPECT_FALSE(outcome.plan);
  EXPECT_EQ(owner.prepare_snapshot(input, session, 1, input.epoch_ns, {now, now}, snapshot), DMPCAsyncStatus::Accepted);
  EXPECT_TRUE(snapshot.supported());
}

TEST(DMPCAsync, OriginalTierTwoFallbackAndItsFailedResidualRemainVisibleAtApply) {
  auto doc = document(); doc["method"]["name"] = "dmpc"; doc["common"]["dmpc"]["max_iterations"] = 1;
  const auto config = config_from_json(doc.dump()); DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  const auto outcome = planner.replan(future_snapshot(owner, input, session));
  ASSERT_TRUE(outcome.plan); ASSERT_FALSE(outcome.plan->planning_deadline_missed());
  next_source(owner, input, session, 5);
  ASSERT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::PlanReady);
  auto result = std::make_unique<StepResult>();
  const auto checked = owner.apply_held(input, session, *result);
  EXPECT_FALSE(checked.qualified); EXPECT_EQ(checked.status, DMPCAsyncStatus::OriginalAppliedResidualRejected);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(outcome.plan->tier(i), 2); EXPECT_FALSE(outcome.plan->diagnostic(i).accepted);
    EXPECT_EQ(result->robots[i].tier, 2);
    EXPECT_GT(result->robots[i].planner_applied[4], result->robots[i].planner_tolerances[4]);
    EXPECT_EQ(result->robots[i].maximum_slack, result->robots[i].planner_maximum_violation);
    EXPECT_TRUE(result->robots[i].input_box.contains(result->robots[i].raw_control));
  }
}

TEST(DMPCAsync, AnchorJointDigestModesAndSessionCannotBeRelabelled) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  const auto outcome = planner.replan(future_snapshot(owner, input, session));
  ASSERT_TRUE(outcome.plan); next_source(owner, input, session, 5);
  auto wrong_identity = outcome.plan->identity(); ++wrong_identity.job;
  EXPECT_EQ(owner.activate(input, session, outcome.plan, wrong_identity, now_ns()), DMPCAsyncStatus::JointPlanMismatch);
  ASSERT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::PlanReady);
  auto result = std::make_unique<StepResult>();
  const auto original = owner.apply_held(input, session, *result); ASSERT_TRUE(original.qualified);
  for (std::size_t i = 0; i < 2; ++i) input.states[i] = predict_held_net_state(input.states[i], result->robots[i].net_control, .02);
  input.states[0][0] += 0.0001; next_source(owner, input, session);
  const auto bad_anchor = owner.apply_held(input, session, *result);
  EXPECT_FALSE(bad_anchor.qualified); EXPECT_EQ(bad_anchor.status, DMPCAsyncStatus::OriginalAnchorMismatch);
  EXPECT_GT(bad_anchor.residuals[0][5], 1e-6);
  for (std::size_t i = 0; i < 2; ++i) input.states[i] = predict_held_net_state(input.states[i], result->robots[i].net_control, .02);
  input.modes[0] = MotionMode::YIELD_BRAKE; next_source(owner, input, session);
  const auto changed_mode = owner.apply_held(input, session, *result);
  EXPECT_FALSE(changed_mode.qualified); EXPECT_EQ(changed_mode.status, DMPCAsyncStatus::ModeChanged);
  const auto new_session = dmpc_session(2, 0, config.configuration_version); owner.reset_session(new_session);
  input.epoch_ns = 0; input.sequence = 1;
  ASSERT_EQ(owner.observe_source(input, new_session), DMPCAsyncStatus::Accepted);
  EXPECT_EQ(owner.activate(input, new_session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::RetiredSession);
  EXPECT_FALSE(owner.active_plan());
}

TEST(DMPCAsync, MissingSourceLatchesUntilNewSessionAndExpiredPlanDoesNotExtendHold) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.modes.fill(MotionMode::YIELD_HOLD);
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  DMPCPlanningSnapshot snapshot; const auto now = now_ns();
  ASSERT_EQ(owner.prepare_snapshot(input, session, 1, input.epoch_ns, {now, now}, snapshot), DMPCAsyncStatus::Accepted);
  const auto outcome = planner.replan(snapshot); ASSERT_TRUE(outcome.plan);
  ASSERT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::PlanReady);
  next_source(owner, input, session, 5);
  auto result = std::make_unique<StepResult>();
  EXPECT_EQ(owner.apply_held(input, session, *result).status, DMPCAsyncStatus::ExpiredPlan);
  EXPECT_FALSE(result->qualified);
  input.epoch_ns += 40'000'000; EXPECT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::SourceGap);
  input.epoch_ns += 20'000'000; EXPECT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::SourceGap);
  EXPECT_FALSE(owner.active_plan());
  const auto next_session = dmpc_session(2, 0, config.configuration_version); owner.reset_session(next_session);
  input.epoch_ns = 0; EXPECT_EQ(owner.observe_source(input, next_session), DMPCAsyncStatus::Accepted);
  EXPECT_TRUE(owner.replan_due());
}

TEST(DMPCAsync, ActualWorkerDeadlineMissIsRetainedAndNeverActivates) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.modes.fill(MotionMode::YIELD_HOLD);
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  DMPCPlanningSnapshot snapshot; const auto old = now_ns() - 25'000'000;
  ASSERT_EQ(owner.prepare_snapshot(input, session, 1, input.epoch_ns, {old, old}, snapshot), DMPCAsyncStatus::Accepted);
  const auto outcome = planner.replan(snapshot);
  ASSERT_TRUE(outcome.plan); EXPECT_TRUE(outcome.plan->planning_deadline_missed());
  EXPECT_EQ(outcome.status, DMPCAsyncStatus::PlanningDeadline);
  EXPECT_EQ(owner.activate(input, session, outcome.plan, outcome.plan->identity(), now_ns()), DMPCAsyncStatus::PlanningDeadline);
  EXPECT_FALSE(owner.active_plan());
}

TEST(DMPCWorker, BoundedQueuesPreserveOrderAndRetiredJobsHaveNoSolverAuthority) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); const auto session = dmpc_session(1, 0, config.configuration_version);
  owner.reset_session(session); NativeDMPCWorker worker(config, session);
  auto input = initial(doc); input.modes.fill(MotionMode::YIELD_HOLD);
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  std::array<DMPCPlanningSnapshot, 4> jobs;
  for (std::size_t k = 0; k < jobs.size(); ++k) {
    if (k) next_source(owner, input, session, 5);
    const auto now = now_ns();
    ASSERT_EQ(owner.prepare_snapshot(input, session, k + 1, input.epoch_ns, {now, now}, jobs[k]), DMPCAsyncStatus::Accepted);
  }
  EXPECT_EQ(worker.submit(jobs[0]), DMPCAsyncStatus::Accepted);
  EXPECT_EQ(worker.submit(jobs[0]), DMPCAsyncStatus::DuplicateJob);
  EXPECT_EQ(worker.submit(jobs[1]), DMPCAsyncStatus::Accepted);
  EXPECT_EQ(worker.submit(jobs[2]), DMPCAsyncStatus::QueueFull);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::PlanReady);
  EXPECT_EQ(worker.submit(jobs[2]), DMPCAsyncStatus::Accepted);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::PlanReady);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::OutcomeQueueFull);
  EXPECT_EQ(worker.submit(jobs[3]), DMPCAsyncStatus::Accepted);
  DMPCWorkerOutcome first, second, third;
  ASSERT_TRUE(worker.try_pop(first)); ASSERT_TRUE(worker.try_pop(second));
  EXPECT_EQ(first.requested_identity.job, 1u); EXPECT_EQ(second.requested_identity.job, 2u);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::PlanReady);
  ASSERT_TRUE(worker.try_pop(third)); EXPECT_EQ(third.requested_identity.job, 3u);
  const auto new_session = dmpc_session(2, 0, config.configuration_version); worker.reset_session(new_session);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::RetiredSession);
  DMPCWorkerOutcome retired; ASSERT_TRUE(worker.try_pop(retired));
  EXPECT_EQ(retired.requested_identity.job, 4u); EXPECT_FALSE(retired.result.plan);
  EXPECT_EQ(worker.submit(jobs[3]), DMPCAsyncStatus::RetiredSession);
  EXPECT_EQ(worker.submit(DMPCPlanningSnapshot{}), DMPCAsyncStatus::UnsupportedTargetPrediction);
}

TEST(DMPCWorker, RealNativeThreadSolvesSnapshotWithoutOwnerScheduleOrControllerCalls) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  NativeDMPCWorker worker(config, session); auto input = initial(doc); input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  const auto snapshot = future_snapshot(owner, input, session);
  worker.start(); EXPECT_TRUE(worker.running());
  EXPECT_THROW(worker.service_once(), std::logic_error);
  ASSERT_EQ(worker.submit(snapshot), DMPCAsyncStatus::Accepted);
  next_source(owner, input, session, 5);
  DMPCWorkerOutcome outcome;
  const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!worker.try_pop(outcome) && std::chrono::steady_clock::now() < timeout) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  worker.stop(); EXPECT_FALSE(worker.running());
  ASSERT_TRUE(outcome.result.plan);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_TRUE(outcome.result.plan->diagnostic(i).accepted);
    EXPECT_GT(outcome.result.plan->diagnostic(i).ocp_seconds, 0);
  }
  EXPECT_TRUE(owner.replan_due());
  EXPECT_EQ(outcome.requested_identity.planning_source_ns, snapshot.source().epoch_ns);
  EXPECT_EQ(outcome.requested_identity.target_activation_ns, input.epoch_ns);
}

TEST(DMPCWorker, PendingOutcomeRetirementPreservesImmutablePlanAndStopRejectsNewJobs) {
  const auto doc = document(); const auto config = config_from_json(doc.dump()); DMPCHeldPlanOwner owner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  NativeDMPCWorker worker(config, session); auto input = initial(doc); input.modes.fill(MotionMode::YIELD_HOLD);
  ASSERT_EQ(owner.observe_source(input, session), DMPCAsyncStatus::Accepted);
  std::array<DMPCPlanningSnapshot, 3> jobs;
  for (std::size_t k = 0; k < jobs.size(); ++k) {
    if (k) next_source(owner, input, session, 5);
    const auto now = now_ns();
    ASSERT_EQ(owner.prepare_snapshot(input, session, k + 1, input.epoch_ns, {now, now}, jobs[k]), DMPCAsyncStatus::Accepted);
  }
  ASSERT_EQ(worker.submit(jobs[0]), DMPCAsyncStatus::Accepted); ASSERT_EQ(worker.submit(jobs[1]), DMPCAsyncStatus::Accepted);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::PlanReady); EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::PlanReady);
  ASSERT_EQ(worker.submit(jobs[2]), DMPCAsyncStatus::Accepted); ASSERT_EQ(worker.service_once(), DMPCAsyncStatus::OutcomeQueueFull);
  worker.reset_session(dmpc_session(2, 0, config.configuration_version));
  DMPCWorkerOutcome outcome; ASSERT_TRUE(worker.try_pop(outcome)); ASSERT_TRUE(worker.try_pop(outcome));
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::RetiredSession);
  ASSERT_TRUE(worker.try_pop(outcome)); ASSERT_TRUE(outcome.result.plan);
  EXPECT_EQ(outcome.requested_identity.job, 3u); EXPECT_EQ(outcome.result.plan->identity().session, session);
  EXPECT_EQ(outcome.result.status, DMPCAsyncStatus::RetiredSession);
  EXPECT_GT(outcome.result_ready_steady_ns, 0);
  EXPECT_GE(outcome.result_ready_steady_ns, outcome.worker_entry_steady_ns);
  worker.stop(); EXPECT_EQ(worker.submit(jobs[2]), DMPCAsyncStatus::WorkerStopped);
  EXPECT_EQ(worker.service_once(), DMPCAsyncStatus::WorkerStopped);
}

TEST(DMPCWorker, LiveSessionResetRetiresOldAuthorityAndPreservesTheNewGeneration) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  DMPCHeldPlanOwner owner(config); const auto old_session = dmpc_session(1, 0, config.configuration_version);
  owner.reset_session(old_session); NativeDMPCWorker worker(config, old_session);
  auto input = initial(doc); input.deterministic_f1_plant_offline = true;
  ASSERT_EQ(owner.observe_source(input, old_session), DMPCAsyncStatus::Accepted);
  const auto old_job = future_snapshot(owner, input, old_session);
  worker.start(); ASSERT_EQ(worker.submit(old_job), DMPCAsyncStatus::Accepted);
  const auto new_session = dmpc_session(2, now_ns(), config.configuration_version);
  worker.reset_session(new_session); owner.reset_session(new_session);
  input.epoch_ns = 0; input.sequence = 1; input.modes.fill(MotionMode::YIELD_HOLD);
  ASSERT_EQ(owner.observe_source(input, new_session), DMPCAsyncStatus::Accepted);
  const auto new_job = future_snapshot(owner, input, new_session);
  ASSERT_EQ(worker.submit(new_job), DMPCAsyncStatus::Accepted);
  next_source(owner, input, new_session, 5);
  std::array<DMPCWorkerOutcome, 2> outcomes;
  std::size_t received = 0;
  const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (received < outcomes.size() && std::chrono::steady_clock::now() < timeout) {
    if (worker.try_pop(outcomes[received])) ++received;
    else std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  worker.stop(); ASSERT_EQ(received, 2u);
  EXPECT_EQ(outcomes[0].requested_identity.session, old_session);
  if (outcomes[0].result.plan)
    EXPECT_EQ(owner.activate(input, new_session, outcomes[0].result.plan,
      outcomes[0].result.plan->identity(), now_ns()), DMPCAsyncStatus::RetiredSession);
  else EXPECT_EQ(outcomes[0].result.status, DMPCAsyncStatus::RetiredSession);
  EXPECT_FALSE(owner.active_plan());
  const auto& fresh = outcomes[1]; ASSERT_TRUE(fresh.result.plan);
  EXPECT_EQ(fresh.requested_identity.session, new_session);
  EXPECT_EQ(fresh.result.plan->identity().session, new_session);
  const auto status = owner.activate(input, new_session, fresh.result.plan,
    fresh.result.plan->identity(), now_ns());
  if (fresh.result.status == DMPCAsyncStatus::PlanningDeadline) {
    EXPECT_EQ(status, DMPCAsyncStatus::PlanningDeadline); EXPECT_FALSE(owner.active_plan());
  } else {
    ASSERT_EQ(fresh.result.status, DMPCAsyncStatus::PlanReady);
    ASSERT_EQ(status, DMPCAsyncStatus::PlanReady);
    auto result = std::make_unique<StepResult>(); EXPECT_TRUE(owner.apply_held(input, new_session, *result).qualified);
  }
}

TEST(DMPCControllerBridge, GuidanceRunsOnceAndQualifiedHeldPlanUsesOriginalPendingCommit) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  Controller controller(config), synchronous(config);
  DMPCHeldPlanOwner owner(config); NativeDMPC planner(config);
  const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.native_task_guidance = true; input.terminal_recovery = true;
  input.deterministic_f1_plant_offline = true;
  auto cycle = std::make_unique<DMPCControlCycle>(); cycle->owner = &owner; cycle->session = session; cycle->now_steady_ns = now_ns();
  const auto& first = controller.step_with_held_dmpc(input, *cycle);
  const auto& reference = synchronous.step(input);
  EXPECT_EQ(first.effective_modes, reference.effective_modes);
  EXPECT_EQ(first.effective_references, reference.effective_references);
  EXPECT_EQ(first.effective_nominal_raw, reference.effective_nominal_raw);
  EXPECT_EQ(first.mission_complete, reference.mission_complete);
  EXPECT_FALSE(first.qualified); EXPECT_EQ(cycle->source_status, DMPCAsyncStatus::Accepted);
  EXPECT_TRUE(cycle->effective_input.deterministic_f1_plant_offline);
  EXPECT_GT(first.timing.guidance_s, 0);
  std::array<ExecutionEvidence, kMaxRobots> evidence{};
  EXPECT_FALSE(controller.commit_actual(input.epoch_ns, evidence, input.count));
  EXPECT_EQ(controller.last_commit_failure(), "missing_uncommitted_qualified_candidate");
  const auto snapshot = future_snapshot(owner, cycle->effective_input, session);
  const auto outcome = planner.replan(snapshot); ASSERT_TRUE(outcome.plan);
  cycle->ready = outcome.plan; cycle->jointly_ready_identity = outcome.plan->identity();
  for (int k = 1; k <= 5; ++k) {
    input.epoch_ns += 20'000'000; ++input.sequence; cycle->now_steady_ns = now_ns();
    const auto& result = controller.step_with_held_dmpc(input, *cycle);
    EXPECT_EQ(cycle->source_status, DMPCAsyncStatus::Accepted);
    if (k < 5) {
      EXPECT_EQ(cycle->activation_status, DMPCAsyncStatus::FutureActivation);
      EXPECT_FALSE(result.qualified);
    }
  }
  const auto& accepted = controller.last_result(); ASSERT_TRUE(accepted.qualified) << dmpc_async_status(cycle->checked.status);
  EXPECT_EQ(cycle->activation_status, DMPCAsyncStatus::PlanReady);
  EXPECT_FALSE(accepted.history_pending); // Original DMPC does not gain Full B/history authority.
  EXPECT_EQ(accepted.effective_modes, cycle->effective_input.modes);
  EXPECT_EQ(accepted.effective_references, cycle->effective_input.references);
  EXPECT_GT(accepted.timing.guidance_s, 0); EXPECT_GT(accepted.timing.qualification_s, 0);
  EXPECT_EQ(accepted.timing.ocp_s, 0); EXPECT_FALSE(accepted.timing.replanned);
  for (std::size_t i = 0; i < 2; ++i) {
    auto& e = evidence[i]; const auto& r = accepted.robots[i];
    e.robot_id = i; e.epoch_ns = e.source_ns = e.receipt_ns = e.apply_ns = input.epoch_ns; e.sequence = input.sequence;
    e.hold_until_ns = e.hold_end_ns = input.epoch_ns + 20'000'000;
    e.raw_control = r.raw_control; e.net_control = r.net_control;
    e.apply_state = input.states[i]; e.end_state = predict_held_net_state(e.apply_state, e.net_control, .02);
    e.valid = e.complete = e.state_available = true; e.status = 2;
  }
  evidence[0].maximum_net_error[0] = 1e-5;
  evidence[0].end_state[0] += .001;
  evidence[0].end_state[3] += .0001;
  EXPECT_TRUE(controller.commit_actual(input.epoch_ns, evidence, input.count)) << controller.last_commit_failure();
  EXPECT_FALSE(controller.commit_actual(input.epoch_ns, evidence, input.count));
  EXPECT_EQ(controller.last_commit_failure(), "missing_uncommitted_qualified_candidate");
}

TEST(DMPCControllerBridge, ROSFalseOfflineAuthorityStaysFalseAndFuturePredictionRemainsUnsupported) {
  const auto doc = document(); const auto config = config_from_json(doc.dump()); Controller controller(config);
  DMPCHeldPlanOwner owner(config); const auto session = dmpc_session(1, 0, config.configuration_version); owner.reset_session(session);
  auto input = initial(doc); input.native_task_guidance = true;
  auto cycle = std::make_unique<DMPCControlCycle>(); cycle->owner = &owner; cycle->session = session; cycle->now_steady_ns = now_ns();
  EXPECT_FALSE(controller.step_with_held_dmpc(input, *cycle).qualified);
  EXPECT_FALSE(cycle->effective_input.deterministic_f1_plant_offline);
  DMPCPlanningSnapshot snapshot; const auto now = now_ns();
  EXPECT_EQ(owner.prepare_snapshot(cycle->effective_input, session, 1, input.epoch_ns + 100'000'000,
      {now, now}, snapshot), DMPCAsyncStatus::UnsupportedTargetPrediction);
  EXPECT_FALSE(snapshot.supported());
}

static_assert(std::is_same<decltype(std::declval<const DMPCJointPlan>().plan(0)), const DMPCPlan&>::value,
              "Published plans expose const references only");
