#define main native_fleet_application_main
#include "../src/native_fleet_safety_node.cpp"
#undef main
#include <gtest/gtest.h>
#include <future>

namespace dc = distributed_controller;
namespace distributed_controller {
struct NativeFleetAuditTestAccess {
  static void prepare(NativeFleetSafetyNode& n) {
    n.consumer_stop_.store(true);
    n.diagnostics_.join();
    n.consumer_stop_.store(false);
    n.config_ = core::config_from_json(R"({
      "common":{"shape":{"half_length":0.5,"half_width":0.3},"drive":{},
        "geometry":{"epsilon_d":0.001,"epsilon_s":0.001,"kappa":100,"pair_clearance":0.0205,"wall_clearance":0.0205},
        "braking":{"a_eff":0.5,"k2":2},"stopping":{"dt":0.02,"k_v":50,"k_omega":20,"gamma_v":9,"gamma_omega":8}},
      "scenario":{"name":"exp1","world":{"x_min":-4,"x_max":4,"width":1.38},
        "initial_states":[[-3,-0.345,0,0,0],[3,0.345,3.141592653589793,0,0]],
        "goals":[[3.2,-0.345,0],[-3.2,0.345,3.141592653589793]],"cruise_speed":0.35,"circulation":false,"max_time":90},
      "runtime":{"stop_tolerance":0.001},"method":{"name":"full_local_static_core"}
    })");
    n.controller_ = std::make_unique<core::Controller>(n.config_);
    n.input_.count = 2; n.enabled_ = true;
    for (std::size_t i = 0; i < n.fleet_count_; ++i) n.command_pubs_[i]->on_activate();
  }
  static void source(NativeFleetSafetyNode& n, std::int64_t epoch = 0) {
    auto m = std::make_shared<Observation>();
    m->header.frame_id = "world"; m->header.stamp.nanosec = epoch;
    m->states = {-3,-.345,0,0,0,3,.345,3.141592653589793,0,0};
    m->modes = {"CRUISE","CRUISE"}; m->references = {.35,0,.35,0}; m->priority = .5;
    n.pending_ = m; n.received_wall_ = Clock::now(); n.received_sim_ns_ = epoch;
  }
  static void full(NativeFleetSafetyNode& n, bool execution) {
    if (execution) n.execution_producer_head_.store(n.kExecutionAuditCapacity);
    else n.producer_head_.store(n.kAuditCapacity);
  }
  static void consume(NativeFleetSafetyNode& n, bool execution) {
    if (execution) n.execution_consumer_tail_.store(1, std::memory_order_release);
    else n.consumer_tail_.store(1, std::memory_order_release);
  }
  static void process(NativeFleetSafetyNode& n, bool execution) {
    if (execution) {
      Report r; r.source_epoch_ns = 0;
      n.record_execution_event(r, ExecutionEvent::RejectedEvidence, false, "test_event");
    } else n.process_pending();
  }
  static void failed(NativeFleetSafetyNode& n) { n.consumer_failed_.store(true); }
  static void waiting(NativeFleetSafetyNode& n) {
    n.diagnostic_terminal_barrier_.begin_complete_publication(0, 1, 2, 1);
    source(n, 20'000'000);
  }
  static void readiness_lost(NativeFleetSafetyNode& n, bool receive) {
    n.require_recorder_ = true; n.ready_announced_ = true;
    if (receive) { auto m = n.pending_; n.pending_.reset(); n.receive(m); }
    else n.process_pending();
  }
  static void check(NativeFleetSafetyNode& n, bool fault, bool execution) {
    EXPECT_EQ(n.latched_fault_, fault ? TransportFault::LogCapacity : TransportFault::None);
    EXPECT_EQ(n.lost_frames_, fault && !execution ? 1u : 0u);
    EXPECT_EQ(n.lost_execution_events_, fault && execution ? 1u : 0u);
    if (!fault) {
      EXPECT_EQ(n.audit_backpressure_.waits, execution ? 2u : 1u);
      EXPECT_GT(n.audit_backpressure_.total_wait_s, 0);
      EXPECT_LT(n.audit_backpressure_.max_wait_s, 5);
      if (!execution) {
        EXPECT_EQ(n.producer_head_.load(), n.kAuditCapacity + 1);
        EXPECT_TRUE(n.frames_[0].has_result);
        EXPECT_TRUE(n.frames_[0].error.empty());
      } else EXPECT_EQ(n.execution_producer_head_.load(), n.kExecutionAuditCapacity + 1);
    }
  }
  static void retained(NativeFleetSafetyNode& n) { EXPECT_TRUE(n.pending_); EXPECT_EQ(n.cycles_, 0u); }
};
}

class FleetAudit : public testing::Test {
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
  void SetUp() override {
    rclcpp::NodeOptions options;
    options.parameter_overrides({rclcpp::Parameter("config", std::string(AUDIT_REPO_ROOT) + "/configs/stage_c_native_full.json"),
      rclcpp::Parameter("require_recorder", false), rclcpp::Parameter("diagnostic_execution", true)});
    node = std::make_shared<dc::NativeFleetSafetyNode>(options);
    dc::NativeFleetAuditTestAccess::prepare(*node);
    observer = std::make_shared<rclcpp::Node>("audit_observer");
    subscription = observer->create_subscription<std_msgs::msg::Int64>("/fleet/control_epoch_complete",
      rclcpp::QoS(1).reliable().transient_local(), [this](std_msgs::msg::Int64::ConstSharedPtr m) { epochs.push_back(m->data); });
    for (int i = 0; i < 2; ++i) {
      const auto prefix = "/amr_" + std::to_string(i) + "/";
      command_subs.push_back(observer->create_subscription<dc::Command>(prefix + "net_command",
        rclcpp::QoS(1).reliable(), [](dc::Command::ConstSharedPtr) {}));
      command_subs.push_back(observer->create_subscription<dc::Command>(prefix + "emergency_stop",
        rclcpp::QoS(128).reliable(), [this](dc::Command::ConstSharedPtr m) { brakes += m->brake; }));
    }
    executor.add_node(observer);
    drain();
  }
  void drain() {
    const auto end = dc::Clock::now() + std::chrono::milliseconds(200);
    while (dc::Clock::now() < end) executor.spin_once(std::chrono::milliseconds(5));
  }
  std::shared_ptr<dc::NativeFleetSafetyNode> node;
  std::shared_ptr<rclcpp::Node> observer;
  rclcpp::Subscription<std_msgs::msg::Int64>::SharedPtr subscription;
  std::vector<rclcpp::Subscription<dc::Command>::SharedPtr> command_subs;
  rclcpp::executors::SingleThreadedExecutor executor;
  std::vector<std::int64_t> epochs;
  int brakes = 0;
};

TEST_F(FleetAudit, BothFullRingsResumeWithoutDroppingRecords) {
  for (bool execution : {false, true}) {
    dc::NativeFleetAuditTestAccess::source(*node);
    dc::NativeFleetAuditTestAccess::full(*node, execution);
    auto consumer = std::async(std::launch::async, [&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      dc::NativeFleetAuditTestAccess::consume(*node, execution);
    });
    dc::NativeFleetAuditTestAccess::process(*node, execution);
    consumer.get();
    dc::NativeFleetAuditTestAccess::check(*node, false, execution);
  }
  drain(); ASSERT_EQ(epochs, (std::vector<std::int64_t>{0}));
}

TEST_F(FleetAudit, FullControlRingTimeoutBrakesAndCompletesConsumedSource) {
  dc::NativeFleetAuditTestAccess::source(*node);
  dc::NativeFleetAuditTestAccess::full(*node, false);
  const auto begin = dc::Clock::now();
  dc::NativeFleetAuditTestAccess::process(*node, false);
  EXPECT_GE(dc::Clock::now() - begin, dc::kDiagnosticAuditWaitLimit);
  EXPECT_LT(dc::Clock::now() - begin, std::chrono::seconds(6));
  dc::NativeFleetAuditTestAccess::check(*node, true, false);
  drain(); ASSERT_EQ(epochs, (std::vector<std::int64_t>{0}));
  EXPECT_GE(brakes, 2);
}

TEST_F(FleetAudit, FailedConsumerCompletesImmediatelyForBothRings) {
  dc::NativeFleetAuditTestAccess::source(*node);
  dc::NativeFleetAuditTestAccess::failed(*node);
  const auto begin = dc::Clock::now();
  dc::NativeFleetAuditTestAccess::process(*node, true);
  dc::NativeFleetAuditTestAccess::process(*node, false);
  EXPECT_LT(dc::Clock::now() - begin, std::chrono::milliseconds(100));
  drain(); ASSERT_FALSE(epochs.empty()); EXPECT_EQ(epochs.back(), 0);
}

TEST_F(FleetAudit, PriorTerminalWaitRetainsSourceWithoutCompletion) {
  dc::NativeFleetAuditTestAccess::waiting(*node);
  dc::NativeFleetAuditTestAccess::process(*node, false);
  drain(); EXPECT_TRUE(epochs.empty());
  dc::NativeFleetAuditTestAccess::retained(*node);
}

TEST_F(FleetAudit, LostReadinessCompletesDroppedPendingSource) {
  dc::NativeFleetAuditTestAccess::source(*node);
  dc::NativeFleetAuditTestAccess::readiness_lost(*node, false);
  drain(); ASSERT_EQ(epochs, (std::vector<std::int64_t>{0}));
}

TEST_F(FleetAudit, LostReadinessInReceiveCompletesUnqueuedSource) {
  dc::NativeFleetAuditTestAccess::source(*node);
  dc::NativeFleetAuditTestAccess::readiness_lost(*node, true);
  drain(); ASSERT_EQ(epochs, (std::vector<std::int64_t>{0}));
}

TEST(AuditWait, StopContextAndNondiagnosticCapacityDoNotWait) {
  std::atomic<std::uint64_t> tail{0}; std::atomic<bool> failed{false}, stop{false};
  dc::AuditBackpressureStatistics stats; std::uint64_t peak = 0;
  auto now = dc::Clock::time_point{}; int sleeps = 0;
  const auto attempt = [&](bool diagnostic, bool running) {
    return dc::audit_slot_available(16, tail, 16, diagnostic, failed, stop,
      [&] { return running; }, stats, peak, [&] { return now; },
      [&] { ++sleeps; now += dc::kDiagnosticAuditWaitStep; }, dc::kDiagnosticAuditWaitLimit);
  };
  EXPECT_FALSE(attempt(false, true)); EXPECT_EQ(stats.waits, 0u);
  EXPECT_FALSE(attempt(true, false)); EXPECT_EQ(sleeps, 0);
  stop.store(true); EXPECT_FALSE(attempt(true, true)); EXPECT_EQ(sleeps, 0);
  stop.store(false); EXPECT_FALSE(attempt(true, true));
  EXPECT_EQ(sleeps, 5000); EXPECT_DOUBLE_EQ(stats.max_wait_s, 5.0); EXPECT_EQ(peak, 16u);
}
