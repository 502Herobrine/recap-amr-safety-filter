#pragma once

#include "amr_control_core/dmpc.hpp"

namespace amr_control_core {

struct DMPCWorkerOutcome {
  DMPCPlanIdentity requested_identity{};
  DMPCReplanResult result{};
  std::array<char, 256> failure{};
  std::int64_t worker_entry_steady_ns = -1, result_ready_steady_ns = -1;
};

// One producer/control owner and one consumer/planner worker. Both queues
// have two initialized slots; queue saturation refuses a job without dropping
// an older request/outcome. All CasADi/IPOPT calls use this worker's own planner.
// start/stop/session reset belong to lifecycle management, not the control tick.
class NativeDMPCWorker {
public:
  explicit NativeDMPCWorker(const ControllerConfig&, const DMPCSession&);
  ~NativeDMPCWorker();
  NativeDMPCWorker(const NativeDMPCWorker&) = delete;
  NativeDMPCWorker& operator=(const NativeDMPCWorker&) = delete;
  void start();
  void stop() noexcept;
  void reset_session(const DMPCSession&);
  DMPCAsyncStatus submit(const DMPCPlanningSnapshot&);
  bool try_pop(DMPCWorkerOutcome&);
  // Deterministic local execution of the actual OCP, available before start().
  // This is not an oracle and cannot run concurrently with the worker thread.
  DMPCAsyncStatus service_once();
  bool running() const noexcept;
private:
  struct Workspace;
  std::unique_ptr<Workspace> workspace_;
};

}  // namespace amr_control_core
