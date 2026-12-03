"""Small portable plotting defaults for installations without the figure skill.

The plotter also accepts a custom ``plot_style`` module;
that optional helper and its QA reports belong in results/, not in the package.
Keep font/style configuration here rather than in individual figure routines.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

_COLORS = ("#3C5488", "#E64B35", "#00A087", "#4DBBD5", "#F39B7F", "#8491B4")
_SERIES: dict[str, int] = {}


def apply(base_size=10, palette="nature", preset="light"):
    if palette != "nature" or preset != "light":
        raise ValueError("Portable defaults provide the Nature/light style")
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(
        (
            font
            for font in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "SimSun")
            if font in fonts
        ),
        None,
    )
    matplotlib.rcParams.update(
        {
            "font.family": ([cjk] if cjk else []) + ["DejaVu Sans"],
            "font.size": base_size,
            "axes.labelsize": base_size,
            "axes.titlesize": base_size,
            "legend.fontsize": base_size - 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "--",
            "axes.unicode_minus": False,
            "lines.linewidth": 1.5,
            "figure.constrained_layout.use": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    return cjk


def combo_axes(n=2, **kwargs):
    return plt.subplots(1, n, figsize=(6.3, 3.2), **kwargs)


def series_color(name):
    slot = _SERIES.setdefault(name, len(_SERIES))
    return _COLORS[slot % len(_COLORS)]


def series_style(name, marker=False):
    return {"color": series_color(name)}


def figure_legend_above(fig, axes=None, ncol=2, **kwargs):
    entries = {}
    for ax in fig.axes if axes is None else np.asarray(axes).ravel():
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    if entries:
        fig.legend(
            entries.values(),
            entries.keys(),
            loc="outside upper center",
            ncol=ncol,
            frameon=False,
            **kwargs,
        )


def save_publication(fig, stem, dpi=350, formats=("png", "pdf", "svg")):
    if len(fig.axes) > 1:
        for letter, ax in zip("abcdefghijklmnopqrstuvwxyz", fig.axes, strict=False):
            ax.set_title(f"({letter})", loc="left", fontweight="bold")
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = stem.with_suffix("." + extension)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        paths.append(str(path))
    return paths
