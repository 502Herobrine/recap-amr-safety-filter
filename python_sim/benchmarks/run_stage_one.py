"""Run from the repository root: python -m python_sim.benchmarks.run_stage_one."""

from __future__ import annotations

import argparse
from pathlib import Path

from .stage_one import DEFAULT_CONFIG, load_config, run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["all", "exp1", "exp3"], default="all")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("results/stage1"))
    parser.add_argument("--max-time", type=float, help="Override simulation horizon (seconds)")
    parser.add_argument(
        "--backup-at",
        type=float,
        help="Request a joint stopping backup at this time; terminate after an admitted hold",
    )
    parser.add_argument(
        "--plot", action="store_true", help="Save trajectory/diagnostic PNG, PDF and SVG figures"
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--require-initial-backup",
        action="store_true",
        default=None,
        help="Require joint stopping-backup admission before the first control",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    names = ["exp1", "exp3"] if args.scenario == "all" else [args.scenario]
    results = []

    def progress(name, t, states, modes):
        poses = ", ".join(
            f"({s.x:.2f},{s.y:.2f})/{m.value}" for s, m in zip(states, modes, strict=True)
        )
        print(f"{name} t={t:.1f}s {poses}", flush=True)

    for name in names:
        result = run_experiment(
            name,
            config,
            max_time=args.max_time,
            backup_at=args.backup_at,
            require_initial_backup=args.require_initial_backup,
            progress=None if args.quiet else progress,
        )
        directory = args.output / name
        result.save(directory)
        results.append(result)
        s = result.summary
        print(
            f"{name}: success={s['success']}, termination={s['termination']}, "
            f"t={s['simulated_time_s']:.2f}s, "
            f"pair_min={s['minimum_pair_distance_m']:.4f}m, "
            f"wall_min={s['minimum_wall_distance_m']:.4f}m, "
            f"Tier2={s['tier2_solves']}, max_slack={s['maximum_safety_slack']:.3g}",
            flush=True,
        )
        if args.plot:
            from .plot_stage_one import plot_result

            plot_result(result, directory)
    return (
        0
        if all(
            result.summary["success"]
            or (
                result.summary["backup_completed"]
                and result.summary["continuous_geometric_clearance_verified"]
                and result.summary["failure"] is None
            )
            for result in results
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
