"""Publication figures from saved paired Exp 1 traces; never runs a simulation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

from python_sim.core.smooth_sat_cbf import Rectangle

from . import _plot_style
from ._comparison_audit import audit_trial
from .records import write_json
from .exp1_comparison import METHODS
from .stage_one import ExperimentResult
from .world import CorridorWorld, rectangle_vertices


def plot_comparison(directory, *, style=None, language="auto", output_directory=None):
    directory = Path(directory)
    results = {method: ExperimentResult.load(directory / "standard" / method) for method in METHODS}
    # These figures describe the completed standard pair only. Independent
    # seed runs may still be executing; none of their partial data is plotted.
    for result in results.values():
        audit_trial(result)
    destination = Path(output_directory) if output_directory is not None else directory / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    style = _plot_style if style is None else style
    paths, snapshots = [], {}
    labels = {"full": "Full", "disk_hocbf": "Disk-HOCBF"}
    with matplotlib.rc_context():
        cjk = style.apply(base_size=10, palette="nature", preset="light")
        language = ("zh" if cjk else "en") if language == "auto" else language
        if language not in ("zh", "en"):
            raise ValueError("Figure language must be auto, zh or en")

        def text(zh, en):
            return zh if language == "zh" else en

        def method_style(method):
            return {
                **style.series_style(labels[method], marker=False),
                "linestyle": "-" if method == "full" else "--",
            }

        def save(fig, axes, role):
            style.figure_legend_above(fig, axes, ncol=2)
            paths.extend(style.save_publication(fig, str(destination / f"exp1_{role}")))
            plt.close(fig)

        # Shared x axis justifies two stacked corridor strips: both bodies are
        # legible at the same metric scale instead of shrinking long hallways.
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.3, 3.6), layout="constrained")
        for ax, method in zip(axes, METHODS, strict=True):
            result = results[method]
            a, scenario = result.arrays, result.configuration["experiments"]["exp1"]
            shape = Rectangle(**result.configuration["common"]["shape"])
            world = CorridorWorld(**scenario["world"])
            boundary = world.boundary_polygon()
            ax.plot(boundary[:, 0], boundary[:, 1], color="#444444", linewidth=1)
            closest = int(np.argmin(abs(a["states"][:, 0, 0] - a["states"][:, 1, 0])))
            indices = sorted({0, closest, len(a["times"]) - 1})
            snapshots[method] = a["times"][indices].tolist()
            for robot in range(2):
                label = f"AMR {'AB'[robot]}"
                color = style.series_color(label)
                ax.plot(
                    a["states"][:, robot, 0],
                    a["states"][:, robot, 1],
                    color=color,
                    linestyle="-" if robot == 0 else "--",
                    label=label,
                )
                for index in indices:
                    pose = a["states"][index, robot, :3]
                    ax.add_patch(
                        Polygon(
                            rectangle_vertices(pose, shape),
                            facecolor=color,
                            edgecolor=color,
                            alpha=0.18,
                            linewidth=1,
                        )
                    )
                    ax.plot(
                        [pose[0], pose[0] + 0.25 * math.cos(pose[2])],
                        [pose[1], pose[1] + 0.25 * math.sin(pose[2])],
                        color=color,
                        linewidth=1,
                    )
                ax.scatter(*a["states"][0, robot, :2], color=color, marker="o", s=12)
                ax.scatter(*a["states"][-1, robot, :2], color=color, marker="*", s=42, zorder=4)
                if method == "disk_hocbf":
                    ax.add_patch(
                        Circle(
                            a["states"][closest, robot, :2],
                            shape.radius,
                            fill=False,
                            edgecolor=color,
                            linestyle=":",
                            linewidth=1.1,
                        )
                    )
            ax.set_title(f"{labels[method]}  |  t = {a['times'][-1]:.2f} s", loc="right")
            ax.set(
                xlim=(world.x_min - 0.08, world.x_max + 0.08),
                ylim=(-world.width / 2 - 0.08, world.width / 2 + 0.08),
                ylabel="Lateral position (m)",
            )
            ax.set_aspect("equal", adjustable="box")
        axes[-1].set_xlabel("Longitudinal position (m)")
        save(fig, axes, "baseline_layout")

        fig, axes = style.combo_axes(2)
        for ax, key, title in zip(
            axes,
            ("pair_clearance", "wall_clearance"),
            (
                "True pair clearance (m)",
                "True wall clearance (m)",
            ),
            strict=True,
        ):
            for method, result in results.items():
                a = result.arrays
                if not result.summary["control_steps"]:
                    continue
                values, lower = a[key], a[key + "_lower_bound"]
                if values.ndim == 2:
                    values, lower = values.min(axis=1), lower.min(axis=1)
                t = a["times"][:-1]
                ax.plot(t, values, label=labels[method], **method_style(method))
                ax.fill_between(
                    t, lower, values, alpha=0.18, color=style.series_color(labels[method])
                )
            required = results["full"].configuration["common"]["geometry"][key]
            ax.axhline(required, color="#777777", linestyle=":", linewidth=1)
            ax.set(xlabel="Time (s)", ylabel=title)
            if all(
                result.summary.get(f"{key}_lower_bound_m", 0) is not None
                and result.summary.get(f"{key}_lower_bound_m", 0) > 0
                for result in results.values()
            ):
                ax.set_yscale("log")
        save(fig, axes, "baseline_safety_diagnostic")

        fig, axes = style.combo_axes(2)
        for method, result in results.items():
            a = result.arrays
            remaining = a["goal_remaining_m"].max(axis=1)
            longitudinal_order = a["states"][:, 1, 0] - a["states"][:, 0, 0]
            for ax, values in zip(axes, (remaining, longitudinal_order), strict=True):
                ax.plot(a["times"], values, label=labels[method], **method_style(method))
                ax.scatter(
                    a["times"][-1],
                    values[-1],
                    color=style.series_color(labels[method]),
                    marker="*",
                    s=38,
                    zorder=4,
                )
        tolerance = results["full"].configuration["common"]["nominal"]["goal_position_tolerance"]
        axes[0].axhline(tolerance, color="#777777", linestyle=":", linewidth=1)
        axes[1].axhline(0, color="#777777", linestyle=":", linewidth=1)
        axes[0].set_ylabel("Maximum remaining goal distance (m)")
        axes[1].set_ylabel("Longitudinal separation B − A (m)")
        for ax in axes:
            ax.set_xlabel("Time (s)")
        save(fig, axes, "baseline_progress_comparison")
    figure_manifest = {
        "scope": "completed standard case only; paired seed statistics are reported separately",
        "language": language,
        "body_snapshot_times_s": snapshots,
        "style": "portable Nature" if style is _plot_style else "custom",
       "files": [Path(p).name for p in paths],
        "captions": {
            "layout": "Recorded full-body poses at different times; stars mark endpoints. Dotted circles show the baseline envelope at minimum longitudinal separation.",
            "safety": "True rectangular distances for both methods. Shading extends to the between-check motion lower bound; dotted line is the required clearance. Curves end at actual run termination.",
            "progress": "Maximum Euclidean remaining distance across both robots; B.x-A.x changes sign only after passing. The position tolerance alone is insufficient: success also requires heading and exact rest.",
        },
    }
    write_json(destination / "exp1_baseline_figure_manifest.json", figure_manifest)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/exp1_baseline"))
    parser.add_argument("--language", choices=("auto", "zh", "en"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot_comparison(args.input, language=args.language, output_directory=args.output)


if __name__ == "__main__":
    main()
