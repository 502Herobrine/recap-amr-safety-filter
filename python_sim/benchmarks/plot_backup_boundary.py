"""Plot candidate admissibility and measured computation costs from saved scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import _plot_style
from .stage_one import ExperimentResult


def plot_boundary(directory, *, style=None, language="auto"):
    directory = Path(directory)
    result = ExperimentResult.load(directory)
    a, cfg = result.arrays, result.configuration
    style = _plot_style if style is None else style
    destination = directory / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    with matplotlib.rc_context():
        cjk = style.apply(base_size=10, palette="nature", preset="light")
        language = ("zh" if cjk else "en") if language == "auto" else language
        if language not in ("zh", "en"):
            raise ValueError("Figure language must be auto, zh or en")

        def text(zh, en):
            return zh if language == "zh" else en

        n = cfg["points_per_axis"]
        residual = a["minimum_residual"].reshape(3, n, n)
        scale = float(np.max(abs(residual)))
        fig, axes = style.combo_axes(3, sharey=True)
        for index, (ax, omega) in enumerate(zip(axes, cfg["omegas"], strict=True)):
            image = ax.pcolormesh(
                cfg["hs"],
                cfg["vs"],
                residual[index],
                cmap="coolwarm",
                vmin=-scale,
                vmax=scale,
                shading="nearest",
            )
            accepted = a["accepted"].reshape(3, n, n)[index]
            ax.text(
                0.04,
                0.96,
                f"ω = {omega:+.2f} rad/s\n"
                + f"Admitted {accepted.sum()}/{n * n}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
            ax.set(
                xlabel="Wall certificate h (m)",
                ylabel="Forward speed (m/s)" if index == 0 else "",
                title=f"ω = {omega:+.2f} rad/s",
            )
            ax.grid(False)
        fig.colorbar(
            image,
            ax=list(axes),
            label="Minimum hard-row residual",
            shrink=0.85,
        )
        paths += style.save_publication(fig, destination / "backup_boundary_comparison")
        plt.close(fig)

        fig, axes = style.combo_axes(2)
        for omega in cfg["omegas"]:
            selected = a["parameters_h_v_omega"][:, 2] == omega
            label = f"ω = {omega:+.2f} rad/s"
            axes[0].scatter(
                np.repeat(a["prediction_steps_including_hold"][selected], cfg["repeats"]),
                a["wall_ms"][selected].ravel(),
                s=4,
                alpha=0.4,
                color=style.series_color(label),
                label=label,
            )
        axes[0].axhline(10, linestyle="--", color="#777777", linewidth=1)
        axes[0].set(
            xlabel="Prediction steps with hold",
            ylabel="Full admission time (ms)",
        )
        for key, label in [
            ("wall_ms", "Wall clock"),
            ("thread_cpu_ms", "Thread CPU"),
        ]:
            samples = np.sort(a[key].ravel())
            axes[1].step(
                samples,
                np.arange(1, len(samples) + 1) / len(samples),
                where="post",
                label=label,
                **style.series_style(label, marker=False),
            )
        axes[1].axvline(10, linestyle="--", color="#777777", linewidth=1)
        axes[1].set(
            xlabel="Time (ms)",
            ylabel="Cumulative proportion",
            ylim=(0, 1.02),
        )
        cpu_values = np.unique(a["thread_cpu_ms"])
        if len(cpu_values) <= 3 and cpu_values[-1] > np.max(a["wall_ms"]):
            axes[1].text(
                0.40,
                0.16,
                "Coarsely quantized thread clock\nNo per-call scheduling inference",
                transform=axes[1].transAxes,
                fontsize=8,
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
            )
        style.figure_legend_above(fig, axes, ncol=3)
        paths += style.save_publication(fig, destination / "backup_boundary_timing")
        plt.close(fig)
    manifest = {
        "schema_version": 1,
        "language": language,
        "inputs": ["summary.json", "config.json", "trace.npz"],
        "files": [Path(path).name for path in paths],
        "all_timing_samples_retained": True,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/backup_boundary"))
    args = parser.parse_args()
    for path in plot_boundary(args.input):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
