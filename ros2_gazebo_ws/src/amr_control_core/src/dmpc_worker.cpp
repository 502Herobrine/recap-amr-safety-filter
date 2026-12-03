#include "amr_control_core/dmpc_worker.hpp"

#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace amr_control_core {
namespace {
std::int64_t now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
template<class T> class TwoSlotSPSC {
  // Three ring entries provide exactly two pending entries, without allocation.
  std::array<T, 3> slots_{};
  std::atomic<std::size_t> head_{0}, tail_{0};
public:
  bool push(const T& value) {
    const auto head = head_.load(std::memory_order_relaxed);
    const auto next = (head + 1) % slots_.size();
    if (next == tail_.load(std::memory_order_acquire)) return false;
    slots_[head] = value; head_.store(next, std::memory_order_release); return true;
  }
  bool pop(T& value) {
    const auto tail = tail_.load(std::memory_order_relaxed);
    if (tail == head_.load(std::memory_order_acquire)) return false;
    value = std::move(slots_[tail]); tail_.store((tail + 1) % slots_.size(), std::memory_order_release); return true;
  }
};
}

struct NativeDMPCWorker::Workspace {
  NativeDMPC planner;
  std::uint64_t configuration_version = 0;
  // One lifecycle writer publishes generation and barrier as one versioned
  // tuple. A reader cannot retire a valid job using a mixed old/new session.
  std::atomic<std::uint64_t> session_revision{0};
  std::atomic<std::uint64_t> generation{0};
  std::atomic<std::int64_t> barrier{-1};
  TwoSlotSPSC<DMPCPlanningSnapshot> requests;
  TwoSlotSPSC<DMPCWorkerOutcome> outcomes;
  DMPCWorkerOutcome pending{};
  bool pending_valid = false;
  // Producer-owned job ledger; the worker never advances a source schedule.
  std::uint64_t last_job = 0;
  std::int64_t last_activation = -1;
  std::atomic<bool> active{false}, stop_requested{false};
  std::thread thread;
  std::mutex sleep_mutex;
  std::condition_variable wake;
  explicit Workspace(const ControllerConfig& config, const DMPCSession& session) : planner(config), configuration_version(session.configuration_version) {
    if (dmpc_session(session.generation, session.barrier_steady_ns, config.configuration_version) != session)
      throw std::invalid_argument("Worker session does not match configured model");
    generation.store(session.generation); barrier.store(session.barrier_steady_ns);
  }
  DMPCSession current_session() const noexcept {
    DMPCSession result{}; result.configuration_version = configuration_version;
    for (;;) {
      const auto revision = session_revision.load(std::memory_order_seq_cst);
      if (revision & 1u) continue;
      result.generation = generation.load(std::memory_order_seq_cst);
      result.barrier_steady_ns = barrier.load(std::memory_order_seq_cst);
      if (revision == session_revision.load(std::memory_order_seq_cst)) return result;
    }
  }
  DMPCAsyncStatus work_once() {
    if (pending_valid) {
      if (pending.requested_identity.session != current_session()) pending.result.status = DMPCAsyncStatus::RetiredSession;
      else if (pending.result.plan && now_ns() > pending.result.plan->deadline_steady_ns()) pending.result.status = DMPCAsyncStatus::PlanningDeadline;
      if (!outcomes.push(pending)) return DMPCAsyncStatus::OutcomeQueueFull;
      const auto status = pending.result.status;
      pending = {}; pending_valid = false; return status;
    }
    DMPCPlanningSnapshot snapshot;
    if (!requests.pop(snapshot)) return DMPCAsyncStatus::NoPlan;
    pending.worker_entry_steady_ns = now_ns();
    pending.requested_identity = snapshot.identity();
    if (snapshot.identity().session != current_session()) pending.result.status = DMPCAsyncStatus::RetiredSession;
    else {
      try { pending.result = planner.replan(snapshot); }
      catch (const std::exception& error) {
        pending.result.status = DMPCAsyncStatus::InvalidSnapshot;
        std::copy_n(error.what(), std::min<std::size_t>(std::char_traits<char>::length(error.what()), pending.failure.size() - 1), pending.failure.begin());
      }
      if (snapshot.identity().session != current_session()) pending.result.status = DMPCAsyncStatus::RetiredSession;
    }
    pending.result_ready_steady_ns = now_ns();
    if (pending.result.status == DMPCAsyncStatus::PlanReady && pending.result_ready_steady_ns > snapshot.deadline_steady_ns())
      pending.result.status = DMPCAsyncStatus::PlanningDeadline;
    const auto status = pending.result.status;
    if (!outcomes.push(pending)) { pending_valid = true; return DMPCAsyncStatus::OutcomeQueueFull; }
    pending = {}; return status;
  }
  void loop() {
    while (!stop_requested.load(std::memory_order_acquire)) {
      const auto status = work_once();
      if (status == DMPCAsyncStatus::NoPlan || status == DMPCAsyncStatus::OutcomeQueueFull) {
        std::unique_lock<std::mutex> lock(sleep_mutex);
        wake.wait_for(lock, std::chrono::milliseconds(2));
      }
    }
  }
};
NativeDMPCWorker::NativeDMPCWorker(const ControllerConfig& config, const DMPCSession& session)
  : workspace_(std::make_unique<Workspace>(config, session)) {}
NativeDMPCWorker::~NativeDMPCWorker() { stop(); }
void NativeDMPCWorker::start() {
  auto& w = *workspace_;
  bool expected = false;
  if (!w.active.compare_exchange_strong(expected, true)) throw std::logic_error("DMPC worker already running");
  w.stop_requested.store(false, std::memory_order_release);
  try { w.thread = std::thread([&w] { w.loop(); }); }
  catch (...) { w.active.store(false); throw; }
}
void NativeDMPCWorker::stop() noexcept {
  auto& w = *workspace_;
  w.stop_requested.store(true, std::memory_order_release); w.wake.notify_all();
  if (w.thread.joinable()) w.thread.join();
  w.active.store(false, std::memory_order_release);
}
void NativeDMPCWorker::reset_session(const DMPCSession& session) {
  auto& w = *workspace_;
  if (session.configuration_version != w.configuration_version || !session.generation || session.barrier_steady_ns < 0 ||
      session.generation <= w.generation.load(std::memory_order_acquire))
    throw std::invalid_argument("Worker session requires same model and increasing generation");
  w.session_revision.fetch_add(1, std::memory_order_seq_cst);
  w.barrier.store(session.barrier_steady_ns, std::memory_order_seq_cst);
  w.generation.store(session.generation, std::memory_order_seq_cst);
  w.session_revision.fetch_add(1, std::memory_order_seq_cst);
  w.last_job = 0; w.last_activation = -1; w.wake.notify_all();
}
DMPCAsyncStatus NativeDMPCWorker::submit(const DMPCPlanningSnapshot& snapshot) {
  auto& w = *workspace_;
  if (w.stop_requested.load(std::memory_order_acquire)) return DMPCAsyncStatus::WorkerStopped;
  if (!snapshot.supported()) return DMPCAsyncStatus::UnsupportedTargetPrediction;
  if (snapshot.identity().session != w.current_session()) return DMPCAsyncStatus::RetiredSession;
  if (snapshot.identity().job <= w.last_job || snapshot.identity().target_activation_ns <= w.last_activation)
    return DMPCAsyncStatus::DuplicateJob;
  if (!w.requests.push(snapshot)) return DMPCAsyncStatus::QueueFull;
  w.last_job = snapshot.identity().job; w.last_activation = snapshot.identity().target_activation_ns;
  w.wake.notify_one(); return DMPCAsyncStatus::Accepted;
}
bool NativeDMPCWorker::try_pop(DMPCWorkerOutcome& result) {
  auto& w = *workspace_;
  const bool found = w.outcomes.pop(result);
  if (found) w.wake.notify_one();
  return found;
}
DMPCAsyncStatus NativeDMPCWorker::service_once() {
  if (running()) throw std::logic_error("Manual service cannot share the native worker workspace");
  if (workspace_->stop_requested.load(std::memory_order_acquire)) return DMPCAsyncStatus::WorkerStopped;
  return workspace_->work_once();
}
bool NativeDMPCWorker::running() const noexcept { return workspace_->active.load(std::memory_order_acquire); }

}  // namespace amr_control_core
