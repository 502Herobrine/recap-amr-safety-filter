# `amr_control_core`

Native C++17 (`binary64`) distributed safety filter core for rectangular differential-drive AMRs.

## Main Components

- `include/amr_control_core/controller.hpp`, `src/controller.cpp`: RECAP two-tier QP safety filter, full static/pair constraint assembly, responsibility allocation, execution qualification, and history management.
- `include/amr_control_core/geometry.hpp`: Smooth SAT separation, rectangular vertex-pair derivatives, and directional sampled-data remainders.
- `include/amr_control_core/dmpc.hpp`, `src/dmpc.cpp`, `include/amr_control_core/dmpc_worker.hpp`: Native C++ Shape-Aware DMPC baseline (CasADi/IPOPT) with asynchronous replanning worker and 20 ms hold interface.
- `test/benchmark_scalability.cpp`: Native $N \in \{2, 4, 6, 8\}$ fleet control-step latency and scalability benchmark.
