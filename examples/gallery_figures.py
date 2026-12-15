"""Draw the PyPlasmode visual gallery from the tables written by pattern_gallery.py."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

# One colour code for every PyPlasmode figure: grey for observed data and for anything with no
# signal, purple for the generating signal, navy for text and for what a method returned, and
# teal for the simulated outcome.
NAVY = "#15224A"
PURPLE = "#7A2FB8"
TEAL = "#2A9D8F"
GREY = "#8E96A3"
SLATE = "#55607A"
RULE = "#E3E5EA"

SIGNAL_MAP = LinearSegmentedColormap.from_list("pyplasmode_signal", [SLATE, "#FFFFFF", PURPLE])
OBSERVED_MAP = LinearSegmentedColormap.from_list("pyplasmode_observed", ["#FFFFFF", NAVY])
# Three series in one panel are told apart by line style as well as colour.
SERIES_STYLES = ((TEAL, "-"), (NAVY, "--"), (GREY, ":"))

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    # Text is saved as outlines, so the figures look the same in every browser.
    "svg.fonttype": "path",
    "svg.hashsalt": "pyplasmode",
    "pdf.fonttype": 42,
}


def read_table(path: Path) -> list[dict[str, str]]:
    """Read one source table."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _letter(axis: Axes, letter: str) -> None:
    axis.text(
        -0.08, 1.05, letter, transform=axis.transAxes, fontsize=11, fontweight="bold", va="bottom"
    )


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    figure.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    figure.savefig(path.with_suffix(".png"), dpi=240)
    plt.close(figure)


def signal_shapes(tables: Path, output: Path) -> None:
    """Six generating signals over the same two features."""
    panels: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_table(tables / "signal-shapes.csv"):
        panels[row["panel"]].append(row)
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 5.5), layout="constrained")
    image = None
    for axis, (letter, rows) in zip(axes.flat, sorted(panels.items()), strict=True):
        first = np.unique([float(row["x1"]) for row in rows])
        second = np.unique([float(row["x2"]) for row in rows])
        surface = np.empty((len(second), len(first)))
        for row in rows:
            column = int(np.searchsorted(first, float(row["x1"])))
            surface[int(np.searchsorted(second, float(row["x2"]))), column] = float(row["signal"])
        extent = (first[0], first[-1], second[0], second[-1])
        image = axis.imshow(
            surface,
            origin="lower",
            extent=extent,
            cmap=SIGNAL_MAP,
            vmin=-3,
            vmax=3,
            aspect="auto",
            interpolation="nearest",
        )
        values = np.unique(np.round(surface, 9))
        levels = [level for level in (-2, -1, 0, 1, 2) if values[0] < level < values[-1]]
        if len(values) == 1:
            axis.text(0, 0, "0", ha="center", va="center", color=GREY, fontsize=9)
        elif len(values) > 2 and levels:
            lines = axis.contour(first, second, surface, levels=levels, colors=NAVY, linewidths=0.6)
            axis.clabel(lines, fmt="%d", fontsize=7)
        axis.set_xticks([-1.5, 0, 1.5])
        axis.set_yticks([-1.5, 0, 1.5])
        axis.set_xlabel("P1 (SD)")
        axis.set_ylabel("P2 (SD)")
        _letter(axis, letter)
    assert image is not None
    bar = figure.colorbar(image, ax=axes, orientation="horizontal", fraction=0.035, aspect=70)
    bar.set_label("Generating signal (SD)")
    bar.outline.set_visible(False)  # type: ignore[operator]
    _save(figure, output / "signal-shapes")


def correlated_recovery(tables: Path, output: Path) -> None:
    """Feature correlations beside exact-feature and group recovery for two rankings."""
    cells = read_table(tables / "feature-correlations.csv")
    names = list(dict.fromkeys(cell["row"] for cell in cells))
    matrix = np.empty((len(names), len(names)))
    for cell in cells:
        matrix[names.index(cell["row"]), names.index(cell["column"])] = float(cell["correlation"])
    figure, axes = plt.subplots(
        1, 3, figsize=(7.2, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1, 1]}
    )
    heat = axes[0]
    heat.imshow(matrix, cmap=OBSERVED_MAP, vmin=0, vmax=1)
    for (row, column), value in np.ndenumerate(matrix):
        shown = f"{abs(value) if round(value, 1) == 0 else value:.1f}"
        heat.text(
            column,
            row,
            shown,
            ha="center",
            va="center",
            fontsize=7,
            color="#FFFFFF" if value > 0.5 else NAVY,
        )
    heat.set_xticks(range(len(names)), names)
    heat.set_yticks(range(len(names)), names)
    heat.set_xlabel("Feature")
    heat.set_ylabel("Feature")
    heat.spines[:].set_visible(False)
    heat.tick_params(length=0)
    _letter(heat, "a")

    curves: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in read_table(tables / "correlated-recovery.csv"):
        curves[row["panel"], row["order"]].append((int(row["depth"]), float(row["recovery"])))
    styles = {
        "Generator first": {"color": PURPLE, "linestyle": "-", "marker": "o", "markersize": 5},
        "Substitute first": {"color": NAVY, "linestyle": "--", "marker": "^", "markersize": 3},
    }
    labels = {"b": "Exact-feature recall", "c": "Group recall"}
    for axis, letter in zip(axes[1:], ("b", "c"), strict=True):
        for order, style in styles.items():
            depths, recovery = zip(*sorted(curves[letter, order]), strict=True)
            axis.plot(depths, recovery, linewidth=1.4, label=order, **style)
        axis.set_xticks(range(1, len(names) + 1))
        axis.set_yticks([0, 0.5, 1])
        axis.set_ylim(-0.05, 1.1)
        axis.grid(axis="y", color=RULE, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.set_xlabel("Features selected")
        axis.set_ylabel(labels[letter])
        _letter(axis, letter)
    handles, names_shown = axes[1].get_legend_handles_labels()
    figure.legend(handles, names_shown, loc="outside lower center", ncols=2)
    _save(figure, output / "correlated-recovery")


def outcome_families(tables: Path, output: Path) -> None:
    """How each outcome family responds to the generating signal."""
    series: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for row in read_table(tables / "outcome-families.csv"):
        series[row["panel"]][row["series"]].append((float(row["x"]), float(row["y"])))
    figure = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    grid = figure.add_gridspec(2, 3)
    panels = (
        ("a", "binary", grid[0, 0], "Event probability", [0, 0.5, 1]),
        ("b", "continuous", grid[0, 1], "Mean outcome", [35, 40, 45]),
        ("c", "count", grid[0, 2], "Mean count", [0, 5, 10]),
        ("d", "ordinal", grid[1, 0], "Category probability", [0, 0.5, 1]),
        ("e", "survival", grid[1, 1:], "Event-free probability", [0, 0.5, 1]),
    )
    for letter, family, cell, label, ticks in panels:
        axis = figure.add_subplot(cell)
        lines = series[family]
        for (name, points), (colour, style) in zip(lines.items(), SERIES_STYLES, strict=False):
            x, y = zip(*points, strict=True)
            axis.plot(x, y, color=colour, linestyle=style, linewidth=1.4, label=name)
            axis.set_xlim(x[0], x[-1])
        axis.set_yticks(ticks)
        if family != "continuous":
            axis.set_ylim(ticks[0], ticks[-1] if ticks[-1] == 1 else None)
        axis.grid(axis="y", color=RULE, linewidth=0.6)
        axis.set_axisbelow(True)
        if family == "survival":
            axis.set_xticks([0, 5, 10])
            axis.set_xlabel("Time (years)")
        else:
            axis.set_xticks([-2, 0, 2])
            axis.set_xlabel("Signal (SD)")
        axis.set_ylabel(label)
        if len(lines) > 1:
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=len(lines))
        _letter(axis, letter)
    _save(figure, output / "outcome-families")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="folder of source tables")
    parser.add_argument("--output", type=Path, required=True, help="folder for the figures")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        signal_shapes(arguments.tables, arguments.output)
        correlated_recovery(arguments.tables, arguments.output)
        outcome_families(arguments.tables, arguments.output)


if __name__ == "__main__":
    main()
