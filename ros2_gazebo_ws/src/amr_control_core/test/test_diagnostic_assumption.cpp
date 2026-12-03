#include "amr_control_core/dmpc.hpp"

#include <gtest/gtest.h>
#include <limits>
#include <memory>

using namespace amr_control_core;
using Json = nlohmann::json;

namespace {
Json document(const char* method = "full_local_static_core") {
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
    "runtime":{"stop_tolerance":0.001},"method":{"name":"full_local_static_core"}
  })");
  result["method"]["name"] = method;
  return result;
}
FleetInput initial(const Json& doc) {
  FleetInput input{}; input.count = doc["scenario"]["initial_states"].size(); input.epoch_ns = 0; input.sequence = 1;
  input.native_task_guidance = true;
  for (std::size_t i = 0; i < input.count; ++i) input.states[i] = doc["scenario"]["initial_states"][i].get<State>();
  return input;
}
std::array<Vec2, kMaxRobots> issued(const StepResult& result) {
  std::array<Vec2, kMaxRobots> raw{};
  for (std::size_t i = 0; i < result.count; ++i) raw[i] = result.robots[i].raw_control;
  return raw;
}
// Local F1 contract fixtures only. The diagnostic API never constructs or
// modifies an ExecutionEvidence, and these tests make no physical acceptance.
std::array<ExecutionEvidence, kMaxRobots> model_contract(const Controller& controller, const FleetInput& input) {
  std::array<ExecutionEvidence, kMaxRobots> evidence{};
  const auto& result = controller.last_result(); const auto& config = controller.config();
  for (std::size_t i = 0; i < input.count; ++i) {
    auto& e = evidence[i]; const auto& r = result.robots[i];
    e.robot_id = i; e.epoch_ns = e.source_ns = e.receipt_ns = input.epoch_ns; e.sequence = input.sequence;
    e.apply_ns = input.epoch_ns + config.dispatch_delay_ns + config.execution_delay_ns;
    e.hold_until_ns = e.hold_end_ns = e.apply_ns + 20'000'000;
    e.raw_control = r.raw_control; e.net_control = r.net_control;
    e.apply_state = input.states[i]; e.end_state = predict_held_net_state(e.apply_state, e.net_control, .02);
    e.valid = e.complete = e.state_available = true; e.status = 2;
  }
  return evidence;
}
void record_failed_actual(Controller& controller, const FleetInput& input) {
  auto evidence = model_contract(controller, input);
  evidence[0].physical_fault = true;
  ASSERT_FALSE(controller.commit_actual(input.epoch_ns, evidence, input.count));
  ASSERT_FALSE(controller.last_commit_failure().empty());
}
void advance(FleetInput& input, const StepResult& result) {
  for (std::size_t i = 0; i < input.count; ++i)
    input.states[i] = predict_held_net_state(input.states[i], result.robots[i].net_control, .02);
  input.epoch_ns += 20'000'000; ++input.sequence;
}
}

TEST(DiagnosticAssumption, ResolvesOnlyDiagnosticReadinessAndPreservesActualFailureAndRawResult) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); auto input = initial(doc);
  const auto& result = controller.step(input); ASSERT_TRUE(result.qualified);
  const auto before = Controller::audit_json(result); const auto raw = issued(result);
  record_failed_actual(controller, input);
  const auto failure = controller.last_commit_failure();
  EXPECT_EQ(failure, "actual_physical_fault");
  EXPECT_FALSE(controller.ready_for_epoch(20'000'000)); EXPECT_FALSE(controller.diagnostic_ready_for_epoch(20'000'000));
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  const auto& d = controller.last_diagnostic_model_assumption();
  EXPECT_TRUE(d.committed); EXPECT_TRUE(d.pending_resolved); EXPECT_TRUE(d.original_candidate_qualified);
  EXPECT_TRUE(d.history_model_assumed); EXPECT_TRUE(d.history_complete);
  EXPECT_EQ(d.history_entries, 1u); EXPECT_EQ(d.expected_history_entries, 1u);
  EXPECT_EQ(d.issued_raw, raw); EXPECT_EQ(d.source_epoch_ns, 0); EXPECT_EQ(d.target_epoch_ns, 20'000'000);
  EXPECT_EQ(d.original_input_boxes[0].lower, result.robots[0].input_box.lower);
  EXPECT_EQ(d.original_input_boxes[0].upper, result.robots[0].input_box.upper);
  EXPECT_TRUE(d.original_input_box_contains_raw[0]); EXPECT_TRUE(d.physical_raw_box_contains_raw[0]);
  EXPECT_EQ(d.physical_raw_boxes[0].lower, (Vec2{-1.8, -1.3}));
  EXPECT_EQ(d.physical_raw_boxes[0].upper, (Vec2{1.8, 1.3}));
  EXPECT_FALSE(d.actual_execution_committed); EXPECT_EQ(d.original_actual_commit_failure, failure);
  EXPECT_EQ(controller.last_commit_failure(), failure);
  EXPECT_EQ(Controller::audit_json(controller.last_result()), before);
  EXPECT_FALSE(controller.ready_for_epoch(20'000'000)); EXPECT_TRUE(controller.diagnostic_ready_for_epoch(20'000'000));
  EXPECT_FALSE(controller.diagnostic_ready_for_epoch(40'000'000));
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
  EXPECT_FALSE(controller.restore_committed_history(controller.committed_history()));
}

TEST(DiagnosticAssumption, NextRealObservationStillDrivesAllGeometryAndOneTaskAdvance) {
  const auto doc = document(); const auto config = config_from_json(doc.dump());
  Controller controller(config), reference(config); auto input = initial(doc);
  const auto& first = controller.step(input); const auto& original = reference.step(input);
  EXPECT_EQ(first.effective_references, original.effective_references);
  EXPECT_EQ(first.effective_nominal_raw, original.effective_nominal_raw);
  const auto raw = issued(first); record_failed_actual(controller, input);
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  input.epoch_ns = 20'000'000; input.sequence = 2;
  input.states[0][0] += .041; input.states[1][0] -= .033;
  input.states[0][3] = .05; input.states[1][3] = .04;
  const auto& result = controller.step(input); const auto& expected = reference.step(input);
  EXPECT_EQ(result.source_states, input.states); EXPECT_EQ(result.effective_modes, expected.effective_modes);
  EXPECT_EQ(result.effective_references, expected.effective_references);
  EXPECT_EQ(result.effective_nominal_raw, expected.effective_nominal_raw);
  EXPECT_EQ(result.history_status, "diagnostic_model_assumption_previous_epoch"); EXPECT_TRUE(result.history_context_accepted);
  EXPECT_EQ(result.history_input_epoch, input.epoch_ns); EXPECT_EQ(result.history_input_entries.size, 1u);
  const double h = pair_geometry(input.states[0], input.states[1], config.shapes[0], config.shapes[1], config.geometry).value;
  EXPECT_EQ(result.robots[0].pair_h, h); EXPECT_EQ(result.robots[1].pair_h, h);
  EXPECT_GT(result.robots[0].rows.size, 0u); EXPECT_GT(result.timing.qp_s, 0);
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
}

TEST(DiagnosticAssumption, PairlessSuccessfulHoldAdvancesAfterAnEarlierFailedHold) {
  for (const char* method : {"poly_cbf", "dmpc_core"}) {
    const auto doc = document(method); Controller controller(config_from_json(doc.dump())); auto input = initial(doc);
    ASSERT_FALSE(controller.config().pair_braking_continuation);
    const auto& first = controller.step(input); ASSERT_TRUE(first.qualified);
    const auto raw = issued(first); record_failed_actual(controller, input);
    ASSERT_TRUE(controller.commit_diagnostic_model_assumption(input.epoch_ns, raw, input.count));
    advance(input, first);
    ASSERT_TRUE(controller.diagnostic_ready_for_epoch(input.epoch_ns));
    const auto& restored = controller.step(input); ASSERT_TRUE(restored.qualified);
    ASSERT_TRUE(controller.commit_actual(input.epoch_ns, model_contract(controller, input), input.count));
    advance(input, restored);
    EXPECT_EQ(controller.committed_history().entries.size, 0u);
    EXPECT_TRUE(controller.diagnostic_ready_for_epoch(input.epoch_ns));
    EXPECT_FALSE(controller.diagnostic_ready_for_epoch(input.epoch_ns + 20'000'000));
    const auto& next = controller.step(input); ASSERT_TRUE(next.qualified);
    ASSERT_TRUE(controller.commit_actual(input.epoch_ns, model_contract(controller, input), input.count));
    advance(input, next);
    EXPECT_TRUE(controller.diagnostic_ready_for_epoch(input.epoch_ns));
  }
}

TEST(DiagnosticAssumption, MissingActualFailureAndWrongRawCountOrEpochCannotConsumePending) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); const auto input = initial(doc);
  const auto raw = issued(controller.step(input));
  EXPECT_FALSE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  EXPECT_EQ(controller.last_diagnostic_model_assumption().reason, "diagnostic_requires_recorded_actual_commit_failure");
  EXPECT_FALSE(controller.retire_diagnostic_candidate(0));
  EXPECT_EQ(controller.last_diagnostic_model_assumption().retirement_reason,
            "diagnostic_retirement_requires_recorded_actual_commit_failure");
  record_failed_actual(controller, input);
  EXPECT_FALSE(controller.commit_diagnostic_model_assumption(1, raw, input.count));
  EXPECT_FALSE(controller.commit_diagnostic_model_assumption(0, raw, 1));
  auto altered = raw; altered[0][0] += 1e-5;
  EXPECT_FALSE(controller.commit_diagnostic_model_assumption(0, altered, input.count));
  altered = raw; altered[0][0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(controller.commit_diagnostic_model_assumption(0, altered, input.count));
  EXPECT_FALSE(controller.ready_for_epoch(20'000'000)); EXPECT_FALSE(controller.diagnostic_ready_for_epoch(20'000'000));
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
  EXPECT_EQ(controller.committed_history().entries.size, 0u);
  const auto assumption_failure = controller.last_diagnostic_model_assumption().reason;
  auto missing_hold = model_contract(controller, input); missing_hold[0].complete = false;
  ASSERT_FALSE(controller.commit_actual(0, missing_hold, input.count));
  const auto actual_failure = controller.last_commit_failure();
  EXPECT_EQ(actual_failure, "actual_source_apply_hold_or_original_command_mismatch");
  EXPECT_FALSE(controller.retire_diagnostic_candidate(1));
  ASSERT_TRUE(controller.retire_diagnostic_candidate(0));
  EXPECT_EQ(controller.last_diagnostic_model_assumption().reason, assumption_failure);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().original_actual_commit_failure, actual_failure);
  EXPECT_TRUE(controller.last_diagnostic_model_assumption().retired);
  EXPECT_TRUE(controller.last_diagnostic_model_assumption().pending_resolved);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().committed);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().history_model_assumed);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().actual_execution_committed);
  EXPECT_FALSE(controller.ready_for_epoch(20'000'000));
  EXPECT_TRUE(controller.diagnostic_ready_for_epoch(20'000'000));
  EXPECT_TRUE(controller.diagnostic_ready_for_epoch(40'000'000));
  auto next = input; next.epoch_ns = 40'000'000; next.sequence = 3;
  for (int k = 0; k < 13; ++k) {
    next.states[0][0] += .001; next.states[1][0] -= .001;
    const auto& reevaluated = controller.step(next);
    EXPECT_EQ(reevaluated.source_states, next.states);
    EXPECT_EQ(reevaluated.history_input_entries.size, 0u);
    EXPECT_EQ(reevaluated.history_status, k == 0 ? "diagnostic_model_retired_source_gap" :
                                                "diagnostic_model_retired_previous_epoch");
    auto unavailable = model_contract(controller, next); unavailable[0].complete = false;
    EXPECT_FALSE(controller.commit_actual(next.epoch_ns, unavailable, next.count));
    ASSERT_TRUE(controller.retire_diagnostic_candidate(next.epoch_ns));
    EXPECT_FALSE(controller.committed_history().actual_execution_committed);
    EXPECT_TRUE(controller.diagnostic_ready_for_epoch(next.epoch_ns + 20'000'000));
    next.epoch_ns += 20'000'000; ++next.sequence;
  }
}

TEST(DiagnosticAssumption, DuplicateAssumptionCannotRecommitOrEraseTheOriginalFailure) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); const auto input = initial(doc);
  const auto raw = issued(controller.step(input)); record_failed_actual(controller, input);
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  const auto failure = controller.last_commit_failure();
  EXPECT_FALSE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  EXPECT_EQ(controller.last_diagnostic_model_assumption().reason, "diagnostic_duplicate_or_old_source");
  EXPECT_EQ(controller.last_commit_failure(), failure); EXPECT_TRUE(controller.diagnostic_ready_for_epoch(20'000'000));
  EXPECT_FALSE(controller.retire_diagnostic_candidate(0));
  EXPECT_EQ(controller.last_diagnostic_model_assumption().retirement_reason,
            "diagnostic_retirement_duplicate_or_old_source");
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
}

TEST(DiagnosticAssumption, ThirteenRealCoreCyclesReuseOnlyDiagnosticallyResolvedRingSlots) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); auto input = initial(doc);
  for (int k = 0; k < 13; ++k) {
    const auto& result = controller.step(input); ASSERT_TRUE(result.qualified) << k;
    EXPECT_EQ(result.robots[0].tier, 1); EXPECT_EQ(result.robots[1].tier, 1);
    const auto raw = issued(result); record_failed_actual(controller, input);
    ASSERT_TRUE(controller.commit_diagnostic_model_assumption(input.epoch_ns, raw, input.count)) << k;
    EXPECT_TRUE(controller.diagnostic_ready_for_epoch(input.epoch_ns + 20'000'000));
    EXPECT_FALSE(controller.ready_for_epoch(input.epoch_ns + 20'000'000));
    EXPECT_FALSE(controller.committed_history().actual_execution_committed);
    advance(input, result);
  }
  auto saturated_doc = document();
  // A coflow unit fixture isolates the physical raw upper limit while retaining
  // the required two-robot fleet and every pair/wall constraint. This is not a
  // replacement for the unchanged counterflow Exp 1 physical task.
  saturated_doc["scenario"]["initial_states"][1] = {-3.0, .345, 0.0, 0.0, 0.0};
  saturated_doc["scenario"]["goals"][1] = {3.2, .345, 0.0};
  saturated_doc["common"]["drive"]["damping_v_bound"] = 0.0;
  saturated_doc["common"]["drive"]["damping_omega_bound"] = 0.0;
  Controller saturated(config_from_json(saturated_doc.dump())); auto saturated_input = initial(saturated_doc);
  saturated_input.native_task_guidance = false; saturated_input.nominal_provided = true;
  saturated_input.references_provided = false;
  for (std::size_t i = 0; i < saturated_input.count; ++i) {
    saturated_input.states[i][3] = .3; saturated_input.nominal_controls[i] = {1e6, 0.0};
  }
  const auto& limit_result = saturated.step(saturated_input);
  ASSERT_EQ(limit_result.robots[0].raw_control[0], saturated.config().drives[0].a_max);
  const auto limit_raw = issued(limit_result); const auto limit_before = Controller::audit_json(limit_result);
  record_failed_actual(saturated, saturated_input);
  ASSERT_TRUE(saturated.commit_diagnostic_model_assumption(0, limit_raw, saturated_input.count));
  EXPECT_EQ(Controller::audit_json(saturated.last_result()), limit_before);
  EXPECT_TRUE(saturated.last_diagnostic_model_assumption().physical_raw_box_contains_raw[0]);
  EXPECT_FALSE(saturated.last_diagnostic_model_assumption().actual_execution_committed);
}

TEST(DiagnosticAssumption, OriginalTierTwoAndUnqualifiedRowsRemainByteIdentical) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); auto input = initial(doc);
  input.native_task_guidance = false; input.states[0][1] = .675;
  const auto& result = controller.step(input); ASSERT_FALSE(result.qualified);
  ASSERT_EQ(result.robots[0].tier, 2); EXPECT_GT(result.robots[0].maximum_slack, 0);
  const auto before = Controller::audit_json(result); const auto raw = issued(result);
  record_failed_actual(controller, input); EXPECT_EQ(controller.last_commit_failure(), "missing_uncommitted_qualified_candidate");
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(input.epoch_ns, raw, input.count));
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().original_candidate_qualified);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().pending_resolved);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().original_input_boxes[0].lower,
            result.robots[0].input_box.lower);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().original_input_boxes[0].upper,
            result.robots[0].input_box.upper);
  EXPECT_TRUE(controller.last_diagnostic_model_assumption().original_input_box_contains_raw[0]);
  EXPECT_TRUE(controller.last_diagnostic_model_assumption().physical_raw_box_contains_raw[0]);
  EXPECT_EQ(Controller::audit_json(controller.last_result()), before);
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
  Controller stop(config_from_json(doc.dump())); auto stopped = initial(doc);
  stopped.native_task_guidance = false; stopped.modes.fill(MotionMode::YIELD_HOLD);
  const auto& singleton = stop.step(stopped); ASSERT_TRUE(singleton.qualified);
  EXPECT_EQ(singleton.robots[0].input_box.lower, (Vec2{0.0, 0.0}));
  EXPECT_EQ(singleton.robots[0].input_box.upper, (Vec2{0.0, 0.0}));
  const auto stop_raw = issued(singleton); const auto singleton_before = Controller::audit_json(singleton);
  auto actual_motion = model_contract(stop, stopped); actual_motion[0].physical_fault = true;
  ASSERT_FALSE(stop.commit_actual(0, actual_motion, stopped.count));
  EXPECT_EQ(stop.last_commit_failure(), "actual_physical_fault");
  ASSERT_TRUE(stop.commit_diagnostic_model_assumption(0, stop_raw, stopped.count));
  EXPECT_EQ(Controller::audit_json(stop.last_result()), singleton_before);
  EXPECT_TRUE(stop.last_diagnostic_model_assumption().original_input_box_contains_raw[0]);
  EXPECT_TRUE(stop.last_diagnostic_model_assumption().physical_raw_box_contains_raw[0]);
  EXPECT_FALSE(stop.last_diagnostic_model_assumption().actual_execution_committed);
  EXPECT_FALSE(stop.ready_for_epoch(20'000'000));
  EXPECT_TRUE(stop.diagnostic_ready_for_epoch(20'000'000));
  stopped.epoch_ns = 20'000'000; ++stopped.sequence; stopped.modes.fill(MotionMode::CRUISE);
  stopped.states[0][0] += .001; stopped.states[0][3] = .001;
  const auto& observed_motion = stop.step(stopped);
  EXPECT_EQ(observed_motion.source_states, stopped.states);
  EXPECT_EQ(observed_motion.source_states[0][3], .001);
  EXPECT_FALSE(stop.committed_history().actual_execution_committed);
}

TEST(DiagnosticAssumption, AsynchronousQualificationFailureIsRecordedAndNeverPromoted) {
  auto doc = document(); doc["plant"]["execution_delay"] = .02;
  Controller controller(config_from_json(doc.dump())); const auto input = initial(doc);
  const auto& result = controller.step(input); ASSERT_FALSE(result.qualified);
  const auto raw = issued(result); const auto before = Controller::audit_json(result);
  record_failed_actual(controller, input); ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().original_candidate_qualified);
  EXPECT_EQ(Controller::audit_json(controller.last_result()), before);
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
}

TEST(DiagnosticAssumption, SynchronousOriginalDMPCReallySolvesOnceAndKeepsItsHundredMsPhase) {
  const auto doc = document("dmpc_core"); const auto config = config_from_json(doc.dump());
  Controller controller(config), reference(config); auto input = initial(doc);
  const auto& first = controller.step(input); ASSERT_TRUE(first.qualified);
  const auto& original_first = reference.step(input); ASSERT_TRUE(original_first.qualified);
  EXPECT_EQ(first.robots[0].raw_control, original_first.robots[0].raw_control);
  EXPECT_EQ(first.robots[1].raw_control, original_first.robots[1].raw_control);
  auto original_hold = model_contract(reference, input);
  ASSERT_TRUE(reference.commit_actual(0, original_hold, input.count)) << reference.last_commit_failure();
  EXPECT_TRUE(first.timing.replanned); EXPECT_GT(first.timing.ocp_s, 0);
  const auto raw = issued(first); const auto before = Controller::audit_json(first);
  const Vec2 first_net0 = first.robots[0].net_control, first_net1 = first.robots[1].net_control;
  record_failed_actual(controller, input); ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  EXPECT_EQ(Controller::audit_json(controller.last_result()), before);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().history_entries, 0u);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().history_model_assumed);
  advance(input, first);
  const auto& held = controller.step(input);
  const auto& original_held = reference.step(input);
  EXPECT_FALSE(held.timing.replanned); EXPECT_EQ(held.timing.ocp_s, 0); EXPECT_TRUE(held.qualified);
  EXPECT_FALSE(original_held.timing.replanned); EXPECT_EQ(original_held.timing.ocp_s, 0);
  EXPECT_EQ(held.robots[0].raw_control, original_held.robots[0].raw_control);
  EXPECT_EQ(held.robots[1].raw_control, original_held.robots[1].raw_control);
  EXPECT_EQ(held.robots[0].net_control, first_net0);
  EXPECT_EQ(held.robots[1].net_control, first_net1);
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
}

TEST(DiagnosticAssumption, PolyKeepsOriginalQPAndDoesNotAcquirePairBHistory) {
  const auto doc = document("poly_cbf"); Controller controller(config_from_json(doc.dump())); const auto input = initial(doc);
  const auto& result = controller.step(input); const auto raw = issued(result);
  const auto before = Controller::audit_json(result); record_failed_actual(controller, input);
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  EXPECT_EQ(Controller::audit_json(controller.last_result()), before);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().expected_history_entries, 0u);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().history_entries, 0u);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().history_model_assumed);
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
}

TEST(DiagnosticAssumption, LaterActualHoldAcceptanceCannotExportAssumedEpisodeAsActualHistory) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); auto input = initial(doc);
  const auto& first = controller.step(input); const auto raw = issued(first); record_failed_actual(controller, input);
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  advance(input, first); ASSERT_TRUE(controller.step(input).qualified);
  auto evidence = model_contract(controller, input);
  ASSERT_TRUE(controller.commit_actual(input.epoch_ns, evidence, input.count)) << controller.last_commit_failure();
  EXPECT_FALSE(controller.committed_history().actual_execution_committed);
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().actual_execution_committed);
}

TEST(DiagnosticAssumption, ResetSessionRestoresOriginalInitialHistoryAndActualCommitBehavior) {
  const auto doc = document(); Controller controller(config_from_json(doc.dump())); auto input = initial(doc);
  const auto raw = issued(controller.step(input)); record_failed_actual(controller, input);
  ASSERT_TRUE(controller.commit_diagnostic_model_assumption(0, raw, input.count));
  controller.reset_session();
  EXPECT_FALSE(controller.last_diagnostic_model_assumption().committed);
  EXPECT_EQ(controller.last_diagnostic_model_assumption().source_epoch_ns, -1);
  EXPECT_EQ(controller.committed_history().entries.size, 0u); EXPECT_TRUE(controller.ready_for_epoch(0));
  ASSERT_TRUE(controller.step(input).qualified); EXPECT_EQ(controller.last_result().history_status, "initial");
  auto evidence = model_contract(controller, input);
  ASSERT_TRUE(controller.commit_actual(input.epoch_ns, evidence, input.count)) << controller.last_commit_failure();
  EXPECT_TRUE(controller.committed_history().actual_execution_committed);
}
