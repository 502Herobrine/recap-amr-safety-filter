"""Plot actual stage-one logs; no simulation or synthetic data is generated here.

Standalone: ``python -m python_sim.benchmarks.plot_stage_one --input results/stage1``.
``plot_result(..., style=plot_style)`` also supports a custom
helper, so its run_plots/check_figures workflow can audit the same plotting code.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from python_sim.core.smooth_sat_cbf import Rectangle

from . import _plot_style
from .stage_one import ExperimentResult
from .world import CorridorWorld, rectangle_vertices


def plot_result(
    result: ExperimentResult,
    directory: Path | str,
    *,
    style=None,
    output_directory: Path | str | None = None,
    language: str = "auto",
) -> list[str]:
    directory = Path(directory)
    destination = Path(output_directory) if output_directory is not None else directory / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    style = _plot_style if style is None else style
    with matplotlib.rc_context():
        cjk = style.apply(base_size=10, palette="nature", preset="light")
        language = ("zh" if cjk else "en") if language == "auto" else language
        if language not in ("zh", "en"):
            raise ValueError("Figure language must be auto, zh or en")

        def text(chinese, english):
            return chinese if language == "zh" else english

        a, summary = result.arrays, result.summary
        name = summary["experiment"]
        common = result.configuration["common"]
        scenario = result.configuration["experiments"][name]
        world, shape = CorridorWorld(**scenario["world"]), Rectangle(**common["shape"])
        times, t = a["times"], a["times"][:-1]
        robot_names = ["AMR A", "AMR B"]
        for robot in robot_names:
            style.series_color(robot)
        paths = []
        snapshot_times = []

        def robot_style(index):
            return {
                **style.series_style(robot_names[index], marker=False),
                "linestyle": "-" if index == 0 else "--",
            }

        def save(fig, axes, role, columns=2):
            style.figure_legend_above(fig, axes, ncol=columns)
            paths.extend(style.save_publication(fig, str(destination / f"{name}_{role}")))
            plt.close(fig)

        # Spatial layout: actual body polygons at recorded times, with the
        # finite shoulder solids visible. Both axes use the same metric scale.
        fig, ax = style.combo_axes(1)
        fig.set_size_inches(fig.get_figwidth(), 2.9 if name == "exp3" else 2.55)
        fig.set_layout_engine("compressed")
        boundary = world.boundary_polygon()
        ax.plot(boundary[:, 0], boundary[:, 1], color="#333333", linewidth=1.3)
        for obstacle in world.obstacles:
            ax.add_patch(
                Polygon(
                    rectangle_vertices(obstacle.pose, obstacle.shape),
                    facecolor="#E5E5E5",
                    edgecolor="#666666",
                    linewidth=0.8,
                )
            )
        if name == "exp1":
            indices = [
                0,
                int(np.argmin(a["pair_clearance"])),
                int(np.argmin(abs(a["states"][:, 0, 0] - a["states"][:, 1, 0]))),
                len(times) - 1,
            ]
        else:
            events = summary["yield_events"]
            hold_event = next((event for event in events if event["current"] == "YIELD_HOLD"), None)
            indices = [0, len(times) - 1]
            if hold_event is not None:
                indices.insert(1, round(hold_event["time"] / summary["dt_s"]))
        indices = sorted(set(indices))
        snapshot_times = times[indices].tolist()
        for i, robot in enumerate(robot_names):
            color = style.series_color(robot)
            ax.plot(
                a["states"][:, i, 0],
                a["states"][:, i, 1],
                label=robot,
                **robot_style(i),
            )
            for index in indices:
                pose = a["states"][index, i, :3]
                ax.add_patch(
                    Polygon(
                        rectangle_vertices(pose, shape),
                        facecolor=color,
                        edgecolor=color,
                        alpha=0.16,
                        linewidth=1,
                    )
                )
                ax.plot(
                    [pose[0], pose[0] + 0.3 * math.cos(pose[2])],
                    [pose[1], pose[1] + 0.3 * math.sin(pose[2])],
                    color=color,
                    linewidth=1,
                )
            ax.scatter(*a["states"][0, i, :2], color=color, marker="o", s=14, zorder=4)
            ax.scatter(*a["states"][-1, i, :2], color=color, marker="*", s=42, zorder=4)
        if name == "exp3" and summary["pocket_hold_state"] is not None:
            pose = summary["pocket_hold_state"]
            ax.annotate(
                "Exact stop",
                xy=pose[:2],
                xytext=(12, 10),
                textcoords="offset points",
                ha="left",
                va="bottom",
                arrowprops={"arrowstyle": "-", "color": "#444444"},
            )
        ax.set(
            xlabel="Longitudinal position x (m)",
            ylabel="Lateral position y (m)",
            xlim=(world.x_min - 0.08, world.x_max + 0.08),
        )
        ax.set_aspect("equal", adjustable="box")
        save(fig, [ax], "trajectory_layout")

        fig, axes = style.combo_axes(2)
        series = [
            ("pair_clearance", "Pair clearance"),
            ("wall_clearance", "Minimum wall clearance"),
        ]
        for key, label in series:
            values = a[key] if a[key].ndim == 1 else a[key].min(axis=1)
            lower = a[key + "_lower_bound"]
            lower = lower if lower.ndim == 1 else lower.min(axis=1)
            axes[0].plot(t, values, label=label, **style.series_style(label, marker=False))
            axes[0].fill_between(t, lower, values, color=style.series_color(label), alpha=0.18)
        for required in {
            common["geometry"]["pair_clearance"],
            common["geometry"]["wall_clearance"],
        }:
            axes[0].axhline(required, color="#777777", linestyle="--", linewidth=1)
        positive = (
            a["pair_clearance_lower_bound"].min() > 0 and a["wall_clearance_lower_bound"].min() > 0
        )
        if positive:
            axes[0].set_yscale("log")
            axes[0].set_ylabel("True clearance (m, log scale)")
        else:
            axes[0].set_ylabel("True clearance (m)")
        annotation = (
            "Wall bound"
            + f" {summary['wall_clearance_lower_bound_m'] * 1000:.1f} mm"
        )
        axes[0].text(0.04, 0.10, annotation, transform=axes[0].transAxes, fontsize=8)
        for values, label in [
            (a["pair_h"], "Pair barrier"),
            (a["wall_h"].min(axis=1), "Minimum wall barrier"),
        ]:
            axes[1].plot(t, values, label=label, **style.series_style(label, marker=False))
        axes[1].axhline(0, color="#777777", linestyle="--", linewidth=1)
        axes[1].set_ylabel("Geometric barrier h (m)")
        for ax in axes:
            ax.set_xlabel("Time (s)")
        save(fig, axes, "safety_diagnostic")

        if name == "exp1":
            fig, axes = style.combo_axes(2)
            for i, robot in enumerate(robot_names):
                heading = a["states"][:, i, 2] - scenario["goals"][i][2]
                axes[0].plot(
                    times,
                    np.degrees(np.arctan2(np.sin(heading), np.cos(heading))),
                    label=robot,
                    **robot_style(i),
                )
                axes[1].plot(t, a["wall_drift"][:, i], label=robot, **robot_style(i))
            axes[0].set_ylabel("Heading error (deg)")
            axes[1].set_ylabel("Minimum wall braking drift (m/s²)")
            for ax in axes:
                ax.set_xlabel("Time (s)")
            save(fig, axes, "controller_diagnostic")
        else:
            fig, axes = style.combo_axes(2)
            mode_order = [
                "CRUISE",
                "YIELD_BRAKE",
                "YIELD_REV_CRUISE",
                "YIELD_REV_STOP",
                "YIELD_HOLD",
                "PASS",
            ]
            labels = ["Cruise", "Brake", "Reverse", "Stop", "Hold", "Pass"]
            for i, robot in enumerate(robot_names):
                axes[0].plot(
                    times,
                    a["states"][:, i, 0],
                    label=robot,
                    **robot_style(i),
                )
                indices = np.array([mode_order.index(mode) for mode in a["modes"][:, i]])
                axes[1].step(t, indices, where="post", label=robot, **robot_style(i))
            axes[0].set_ylabel("Longitudinal position x (m)")
            axes[1].set_yticks(range(len(labels)), labels)
            axes[1].set_ylabel("Motion mode")
            axes[1].set_ylim(-0.35, len(labels) - 0.65)
            for ax in axes:
                ax.set_xlabel("Time (s)")
            save(fig, axes, "yield_diagnostic")

        if name == "exp3" and hold_event is not None:
            fig, axes = style.combo_axes(2)
            trigger = next(
                event["time"] for event in events if event["current"] == "YIELD_REV_STOP"
            )
            hold_time = hold_event["time"]
            mask = (times >= trigger - 0.2) & (times <= hold_time + 0.25)
            last, clock = a["states"][mask, 0], times[mask] - trigger
            budget, stopping = common["pocket_budget"], common["stopping"]
            quantities = [
                (abs(last[:, 3]) / abs(stopping["v_min"]), "Speed ratio"),
                (abs(last[:, 4]) / budget["omega_trigger"], "Yaw-rate ratio"),
            ]
            for values, label in quantities:
                axes[0].plot(clock, values, label=label, **style.series_style(label, marker=False))
            pose = np.asarray(scenario["pocket_pose"])
            errors = [
                (
                    np.linalg.norm(last[:, :2] - pose[:2], axis=1) / budget["position_tolerance"],
                    "Position-error ratio",
                ),
                (
                    abs(np.arctan2(np.sin(last[:, 2] - pose[2]), np.cos(last[:, 2] - pose[2])))
                    / budget["heading_tolerance"],
                    "Heading-error ratio",
                ),
            ]
            for values, label in errors:
                axes[1].plot(clock, values, label=label, **style.series_style(label, marker=False))
            axes[1].axhline(1, color="#777777", linestyle="--", linewidth=1)
            axes[0].set_ylabel("Rate / trigger bound")
            axes[1].set_ylabel("Pose error / stop tolerance")
            for ax in axes:
                ax.axvline(hold_time - trigger, color="#777777", linestyle=":", linewidth=1)
                ax.set_xlabel("Time from stop trigger (s)")
            save(fig, axes, "stop_diagnostic")
    manifest = {
        "experiment": name,
        "language": language,
        "style": "portable Nature" if style is _plot_style else "custom",
        "files": [Path(path).name for path in paths],
        "body_snapshot_times_s": snapshot_times,
        "captions": {
            "trajectory_layout": "Recorded center paths and full-body snapshots at different times; circle=start, star=end.",
            "safety_diagnostic": "True distances with between-check lower-bound bands; sampled smooth barriers.",
            "stop_diagnostic": {
                "speed_denominator_mps": abs(common["stopping"]["v_min"]),
                "yaw_rate_denominator_radps": common["pocket_budget"]["omega_trigger"],
                "position_denominator_m": common["pocket_budget"]["position_tolerance"],
                "heading_denominator_rad": common["pocket_budget"]["heading_tolerance"],
            }
            if name == "exp3"
            else None,
        },
    }
    (destination / f"{name}_figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/stage1"))
    parser.add_argument("--output", type=Path, help="Default: <input>/figures")
    parser.add_argument("--scenario", choices=["all", "exp1", "exp3"], default="all")
    parser.add_argument("--language", choices=["auto", "zh", "en"], default="auto")
    args = parser.parse_args()
    destination = args.output or args.input / "figures"
    names = ["exp1", "exp3"] if args.scenario == "all" else [args.scenario]
    for name in names:
        directory = args.input / name
        paths = plot_result(
            ExperimentResult.load(directory),
            directory,
            output_directory=destination,
            language=args.language,
        )
        print(f"{name}: {len(paths)} files in {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
