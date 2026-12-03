#include <amr_description/lockstep.hpp>
#include <gtest/gtest.h>
#include <atomic>
#include <future>
#include <thread>

using safe_amr::lockstep::Outcome;
using namespace std::chrono_literals;

TEST(Lockstep, BothCommandsRequiredAndExactlyOnePeriodReleased) {
  std::mutex mutex;
  std::condition_variable changed;
  bool first = false, second = false, published_complete = false, dead = false;
  std::atomic<long> simulation_ns{0};
  std::promise<void> entered;
  auto worker = std::async(std::launch::async, [&] {
    std::unique_lock<std::mutex> lock(mutex);
    entered.set_value();
    return safe_amr::lockstep::cycle(changed, lock, std::chrono::steady_clock::now() + 2s,
      [&] { return first && second && published_complete; }, [&] { return dead; },
      [&] { simulation_ns += 20'000'000; });
  });
  entered.get_future().wait();
  { std::lock_guard<std::mutex> lock(mutex); first = true; }
  changed.notify_all();
  EXPECT_EQ(worker.wait_for(30ms), std::future_status::timeout);
  EXPECT_EQ(simulation_ns, 0);
  { std::lock_guard<std::mutex> lock(mutex); second = true; }
  changed.notify_all();
  EXPECT_EQ(worker.wait_for(30ms), std::future_status::timeout);
  EXPECT_EQ(simulation_ns, 0);
  { std::lock_guard<std::mutex> lock(mutex); published_complete = true; }
  changed.notify_all();
  EXPECT_EQ(worker.get(), Outcome::Released);
  EXPECT_EQ(simulation_ns, 20'000'000);
}

TEST(Lockstep, ControllerExitAndTimeoutNeverAdvance) {
  std::mutex mutex;
  std::condition_variable changed;
  int advances = 0;
  std::unique_lock<std::mutex> lock(mutex);
  EXPECT_EQ(safe_amr::lockstep::cycle(changed, lock, std::chrono::steady_clock::now() + 20ms,
    [] { return false; }, [] { return false; }, [&] { ++advances; }), Outcome::Timeout);
  EXPECT_EQ(safe_amr::lockstep::cycle(changed, lock, std::chrono::steady_clock::now() + 2s,
    [] { return true; }, [] { return true; }, [&] { ++advances; }), Outcome::Interrupted);
  EXPECT_EQ(advances, 0);
}
