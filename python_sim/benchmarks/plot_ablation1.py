"""Plot saved Ablation-1 traces and the separately fixed boundary probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from . import _plot_style
from .records import write_json
from .exp1_comparison import ABLATION_METHODS
from .stage_one import ExperimentResult


def finite_minimum(values):
    result = np.where(np.isfinite(values), values, np.inf).reshape(len(values), -1).min(axis=1)
    return np.where(np.isfinite(result), result, np.nan)


def plot_comparison(
    directory, *, boundary_directory=None, output_directory=None, style=None, language="auto"
):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or tuple(manifest["methods"]) != ABLATION_METHODS:
        raise ValueError("Complete Full / Ablation-1 results are required")
    results = {m: ExperimentResult.load(directory / "standard" / m) for m in ABLATION_METHODS}
    if any(not r.summary["control_steps"] for r in results.values()):
        raise ValueError("The standard trace plots require two executed trials")
    destination = Path(output_directory) if output_directory else directory / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    style = _plot_style if style is None else style
    paths = []
    labels = {"full": "Full", "ablation1": "Ablation-1"}
    selected_case = None
    with matplotlib.rc_context():
        cjk = style.apply(base_size=10, palette="nature", preset="light")
        language = ("zh" if cjk else "en") if language == "auto" else language
        if language not in ("zh", "en"):
            raise ValueError("Figure language must be auto, zh or en")

        def text(zh, en):
            return zh if language == "zh" else en

        def line(ax, t, values, method):
            ax.plot(
                t,
                values,
                label=labels[method],
                **{
                    **style.series_style(labels[method], marker=False),
                    "linestyle": "-" if method == "full" else "--",
                },
            )

        def save(fig, axes, name, legend=True):
            if legend:
                style.figure_legend_above(fig, axes, ncol=2)
            paths.extend(style.save_publication(fig, str(destination / name)))
            plt.close(fig)

        fig, axes = style.combo_axes(2)
        for method, result in results.items():
            a = result.arrays
            t = a["times"][:-1]
            gap, bound = (
                a["wall_clearance"].min(axis=1),
                a["wall_clearance_lower_bound"].min(axis=1),
            )
            line(axes[0], t, gap, method)
            axes[0].fill_between(t, bound, gap, alpha=0.2, color=style.series_color(labels[method]))
            line(axes[1], t, finite_minimum(a["parallel_applied_residual"]), method)
        axes[0].axhline(
            results["full"].configuration["common"]["geometry"]["wall_clearance"],
            color="#777777",
            linestyle=":",
            linewidth=1,
        )
        axes[1].axhline(0, color="#777777", linestyle=":", linewidth=1)
        axes[0].set_ylabel("Wall clearance and bound (m)")
        axes[1].set_ylabel("Minimum coupled residual (rad/s²)")
        for ax in axes:
            ax.set_xlabel("Time (s)")
        save(fig, axes, "ablation1_task_diagnostic")

        fig, axes = style.combo_axes(2)
        for method, result in results.items():
            a = result.arrays
            line(axes[0], a["times"], np.degrees(a["states"][:, 0, 2]), method)
            line(axes[1], a["times"][:-1], a["wall_psi1"].min(axis=1), method)
        activation = np.degrees(
            results["full"].configuration["common"]["parallel"]["angle_activation"]
        )
        for angle in (-activation, activation):
            axes[0].axhline(angle, color="#777777", linestyle=":", linewidth=1)
        axes[1].axhline(0, color="#777777", linestyle=":", linewidth=1)
        axes[0].set_ylabel("AMR A heading (°)")
        axes[1].set_ylabel("Minimum wall braking barrier Ψ (m/s)")
        for ax in axes:
            ax.set_xlabel("Time (s)")
        save(fig, axes, "ablation1_heading_diagnostic")

        if boundary_directory is not None:
            boundary_directory = Path(boundary_directory)
            boundary = json.loads(
                (boundary_directory / "manifest.json").read_text(encoding="utf-8")
            )
            if boundary["status"] != "complete":
                raise ValueError("Boundary probes must be complete before plotting")
            if boundary.get("schema_version") != 2:
                raise ValueError("Tier-2 boundary figures require schema-2 probe records")
            records = json.loads((boundary_directory / "records.json").read_text(encoding="utf-8"))
            # Fixed by the analytic witness coordinates, never chosen for a
            # largest observed effect. The probe's demand includes turning.
            selected_case = next(
                case["case_id"]
                for case in boundary["cases"]
                if case["h_m"] == 0.02
                and case["heading_rad"] == 0
                and case["omega_upper_fraction"] == 1
            )
            probes = {
                m: ExperimentResult.load(boundary_directory / selected_case / m)
                for m in ABLATION_METHODS
            }
            if any(not r.summary["control_steps"] for r in probes.values()):
                raise ValueError("The fixed illustrative boundary pair was not admitted")
            fig, axes = style.combo_axes(2)
            for method, result in probes.items():
                a, t = result.arrays, result.arrays["times"][:-1]
                # CorridorWorld orders bottom, top, left and right walls.
                line(axes[0], t, a["parallel_state_margin"][:, 0, 1, 0], method)
                gap, bound = a["wall_clearance"][:, 0], a["wall_clearance_lower_bound"][:, 0]
                line(axes[1], t, gap, method)
                axes[1].fill_between(
                    t, bound, gap, alpha=0.2, color=style.series_color(labels[method])
                )
            axes[0].axhline(0, color="#777777", linestyle=":", linewidth=1)
            axes[1].axhline(
                probes["full"].configuration["common"]["geometry"]["wall_clearance"],
                color="#777777",
                linestyle=":",
                linewidth=1,
            )
            axes[0].set_ylabel("Upper omega margin (rad/s)")
            axes[1].set_ylabel("Wall clearance and bound (m)")
            for ax in axes:
                ax.set_xlabel("Time (s)")
            save(fig, axes, "ablation1_boundary_diagnostic")

            lookup = {(r["case_id"], r["method"]): r for r in records}
            protocol = boundary["protocol"]
            distances, angles, fractions = (
                protocol[name] for name in ("wall_h_m", "heading_rad", "omega_upper_fraction")
            )
            matrices = []
            for angle in angles:
                values = np.full((len(distances), len(fractions)), np.nan)
                for case in boundary["cases"]:
                    if case["heading_rad"] != angle:
                        continue
                    first, second = [lookup[case["case_id"], method] for method in ABLATION_METHODS]
                    if first["control_steps"] and second["control_steps"]:
                        values[
                            distances.index(case["h_m"]),
                            fractions.index(case["omega_upper_fraction"]),
                        ] = second["tier2_solves"] - first["tier2_solves"]
                matrices.append(values)
            maximum = max(1, max(float(np.nanmax(abs(v))) for v in matrices))
            norm = TwoSlopeNorm(0, vmin=-maximum, vmax=maximum)
            fig, axes = style.combo_axes(3)
            for ax, angle, values in zip(axes, angles, matrices, strict=True):
                im = ax.imshow(
                    np.ma.masked_invalid(values), cmap="RdBu_r", norm=norm, aspect="equal"
                )
                ax.set_facecolor("#eeeeee")
                ax.grid(False)
                ax.set_xticks(range(len(fractions)), [f"{v:g}" for v in fractions])
                ax.set_yticks(range(len(distances)), [f"{v:g}" for v in distances])
                ax.set_title(f"θ = {np.degrees(angle):g}°", loc="right")
                ax.set_xlabel("Initial omega fraction")
                for (i, j), value in np.ndenumerate(values):
                    ax.text(
                        j,
                        i,
                        "×" if not np.isfinite(value) else f"{value:+.0f}",
                        ha="center",
                        va="center",
                        color="white"
                        if np.isfinite(value) and abs(value) > 0.65 * maximum
                        else "#222222",
                    )
            axes[0].set_ylabel("Initial barrier h (m)")
            colorbar = fig.colorbar(
                im, ax=list(axes), location="bottom", shrink=0.85, pad=0.22, aspect=35
            )
            colorbar.set_label("Tier-2 solve difference: Ablation-1 - Full")
            save(fig, axes, "ablation1_boundary_tier2_comparison", legend=False)
    write_json(
        destination / "ablation1_figure_manifest.json",
        {
            "language": language,
            "style": "portable Nature" if style is _plot_style else "custom",
            "boundary_case_id": selected_case,
            "files": [Path(p).name for p in paths],
            "captions": {
                "task": "Standard case: true wall clearance and motion lower bound; counterfactual full coupled-row residuals on active walls, evaluated on applied inputs for both methods.",
                "heading": "Robot A heading with activation angle markers; minimum primary wall braking barrier across the two robots.",
                "boundary": "Fixed h=0.02 m, theta=0, omega=upper-bound probe, net demand [0.5,0.3], two-second ordinary-QP response after initial backup admission; distinct from the analytical [0.5,0] counterexample.",
                "grid": "Ablation-1 minus Full Tier-2 solve counts over 100 steps; crosses are non-comparable pairs with at least one initial rejection, not zero differences. Rejections remain in the report denominator.",
            },
        },
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/ablation1"))
    parser.add_argument("--boundary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--language", choices=("auto", "zh", "en"), default="auto")
    args = parser.parse_args()
    plot_comparison(
        args.input,
        boundary_directory=args.boundary,
        output_directory=args.output,
        language=args.language,
    )


if __name__ == "__main__":
    main()
