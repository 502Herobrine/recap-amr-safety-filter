"""Plot audited Exp 2 trajectories, six-pair safety and four-robot progress."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from python_sim.core.smooth_sat_cbf import Rectangle

from . import _plot_style
from .records import write_json
from .exp2 import PAIRS
from .stage_one import ROOT, ExperimentResult
from .world import IntersectionWorld, rectangle_vertices


def plot_experiment(directory, *, style=None, language="auto", output_directory=None):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Only completed and replay-audited attempts may be plotted")
    result = ExperimentResult.load(directory / "full")
    a, s, config = result.arrays, result.summary, result.configuration
    world = IntersectionWorld(**config["experiment"]["world"])
    shape = Rectangle(**config["common"]["shape"])
    destination = Path(output_directory) if output_directory is not None else directory / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    style = _plot_style if style is None else style
    paths, snapshot = [], 0
    if s["control_steps"]:
        snapshot = int(np.argmin(a["pair_clearance_lower_bound"].min(axis=1)))
    with matplotlib.rc_context():
        cjk = style.apply(base_size=10, palette="nature", preset="light")
        language = ("zh" if cjk else "en") if language == "auto" else language
        if language not in ("zh", "en"):
            raise ValueError("Figure language must be auto, zh or en")

        def text(zh, en):
            return zh if language == "zh" else en

        labels = [f"AMR {name}" for name in "ABCD"]
        colors = [style.series_color(label) for label in labels]
        linestyles = ("-", "--", "-.", ":")

        def save(fig, axes, role, columns=4):
            style.figure_legend_above(fig, axes, ncol=columns)
            paths.extend(style.save_publication(fig, str(destination / f"exp2_{role}")))
            plt.close(fig)

        def draw_world(ax, limit):
            for obstacle in world.obstacles:
                ax.add_patch(
                    Polygon(
                        rectangle_vertices(obstacle.pose, obstacle.shape),
                        facecolor="#E7E7E7",
                        edgecolor="none",
                        zorder=0,
                    )
                )
            boundary = world.boundary_polygon()
            ax.add_patch(Polygon(boundary, facecolor="none", edgecolor="#555555", linewidth=1))
            ax.set(
                xlim=(-limit, limit),
                ylim=(-limit, limit),
                xlabel="Position x (m)",
                ylabel="Position y (m)",
            )
            ax.set_aspect("equal", adjustable="box")

        fig, axes = style.combo_axes(2)
        draw_world(axes[0], world.half_extent + 0.08)
        draw_world(axes[1], min(world.half_extent + 0.08, 2.5))
        for robot, (label, color) in enumerate(zip(labels, colors, strict=True)):
            axes[0].plot(
                a["states"][:, robot, 0],
                a["states"][:, robot, 1],
                color=color,
                linestyle=linestyles[robot],
                label=label,
            )
            axes[0].scatter(*a["states"][0, robot, :2], s=15, marker="o", color=color, zorder=4)
            axes[0].scatter(*a["states"][-1, robot, :2], s=42, marker="*", color=color, zorder=4)
            pose = a["states"][snapshot, robot, :3]
            axes[1].add_patch(
                Polygon(
                    rectangle_vertices(pose, shape), facecolor=color, edgecolor=color, alpha=0.3
                )
            )
            tip = pose[:2] + 0.35 * np.array([np.cos(pose[2]), np.sin(pose[2])])
            axes[1].annotate(
                "",
                xy=tip,
                xytext=pose[:2],
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.3},
            )
            axes[1].annotate(
                label,
                xy=pose[:2],
                xytext=(5, 9),
                textcoords="offset points",
                color=color,
                fontsize=8,
            )
        axes[0].set_title("Full trajectories", loc="right")
        axes[1].set_title(
            "Joint snapshot" + f"  t={a['times'][snapshot]:.2f} s", loc="right"
        )
        save(fig, axes, "trajectory_layout")

        if s["control_steps"]:
            fig, axes = style.combo_axes(2)
            t = a["times"][:-1]
            for index, (i, j) in enumerate(PAIRS):
                name = f"{'ABCD'[i]}–{'ABCD'[j]}"
                axes[0].plot(
                    t,
                    a["pair_clearance_lower_bound"][:, index],
                    label=name,
                    color=style.series_color(name),
                    linestyle=("-", "-", "--", "-.", "--", ":")[index],
                )
            for robot, label in enumerate(labels):
                axes[1].plot(
                    t,
                    a["wall_clearance_lower_bound"][:, robot],
                    label=label,
                    color=colors[robot],
                    linestyle=linestyles[robot],
                )
            for ax, key, ylabel in zip(
                axes,
                ("pair_clearance", "wall_clearance"),
                (
                    "Pair clearance lower bound (m)",
                    "Wall clearance lower bound (m)",
                ),
                strict=True,
            ):
                ax.axhline(
                    config["common"]["geometry"][key], color="#666666", linestyle=":", linewidth=1
                )
                ax.set(xlabel="Time (s)", ylabel=ylabel)
                if np.min(a[key + "_lower_bound"]) > 0:
                    ax.set_yscale("log")
            save(fig, axes, "safety_diagnostic", columns=5)

            fig, axes = style.combo_axes(3)
            values = (a["states"][:, :, 3], a["states"][:, :, 4], a["goal_remaining_m"])
            ylabels = (
                "Linear speed (m/s)",
                "Angular speed (rad/s)",
                "Remaining goal distance (m)",
            )
            fallback = a["control_source"] != "qp"
            starts = np.flatnonzero(fallback & ~np.r_[False, fallback[:-1]])
            ends = np.flatnonzero(fallback & ~np.r_[fallback[1:], False]) + 1
            for ax, value, ylabel in zip(axes, values, ylabels, strict=True):
                for robot, label in enumerate(labels):
                    ax.plot(
                        a["times"],
                        value[:, robot],
                        color=colors[robot],
                        linestyle=linestyles[robot],
                        label=label,
                    )
                for first, last in zip(starts, ends, strict=True):
                    ax.axvspan(
                        a["times"][first],
                        a["times"][last],
                        color="#888888",
                        alpha=0.13,
                        linewidth=0,
                    )
                ax.set(xlabel="Time (s)", ylabel=ylabel)
            axes[-1].axhline(
                config["common"]["nominal"]["goal_position_tolerance"],
                color="#666666",
                linestyle=":",
                linewidth=1,
            )
            save(fig, axes, "progress_diagnostic")
    write_json(
        destination / "exp2_figure_manifest.json",
        {
            "scope": "one fixed four-robot Full task; actual recorded data only",
            "success": s["success"],
            "termination": s["termination"],
            "language": language,
            "style": "portable Nature" if style is _plot_style else "custom",
            "snapshot_time_s": float(a["times"][snapshot]),
           "files": [Path(p).name for p in paths],
            "captions": {
                "layout": "The left panel shows complete trajectories, initial circles and actual final stars. The right panel shows simultaneous full bodies at the beginning of the interval with minimum pair lower bound; corner rectangles are solid obstacles.",
                "safety": "All six pairs and all four robots are retained. Bounds subtract full-body motion between physical samples. Dotted lines are required clearances. Some curves overlap because the initial state and task are rotation symmetric.",
                "progress": "Linear and angular speeds have separate units. Gray strips mark actual certified-backup intervals. The distance tolerance alone is insufficient: arrival also requires final heading and exactly zero speed in both channels.",
            },
        },
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "exp2")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--language", choices=("auto", "zh", "en"), default="auto")
    args = parser.parse_args()
    plot_experiment(args.input, language=args.language, output_directory=args.output)


if __name__ == "__main__":
    main()
