"""Regenerate the editable Figure 2B SVG from the archived summary counts."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parent
COLORS = ("#C46B12", "#087E87")


def main():
    with (ROOT / "coverage.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 3:
        raise ValueError("Expected three coverage metrics")
    plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans",
                         "font.size": 8, "svg.hashsalt": "figure2b"})
    fig, axes = plt.subplots(3, 1, figsize=(4, 3.65))
    fig.subplots_adjust(left=.09, right=.94, top=.74, bottom=.09, hspace=1.4)
    fig.text(.025, .96, "B", weight="bold", fontsize=11, va="top")
    fig.text(.09, .96, "Public repository search coverage", weight="bold",
             fontsize=10, va="top")
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=color, label=label,
               markersize=5)
        for label, color in zip(("Experimental", "Predicted"), COLORS)
    ], loc="upper left", bbox_to_anchor=(.075, .90), ncol=2, frameon=False)
    for ax, row in zip(axes, rows):
        values = [int(row[key]) for key in ("experimental", "predicted")]
        xmax = int(row["axis_max"])
        if not all(0 <= value <= xmax for value in values) or xmax <= 0:
            raise ValueError(f"Counts outside axis range: {row['metric']}")
        ax.set_title(row["metric"], loc="left", fontsize=8, weight="bold")
        ax.hlines(0, min(values), max(values), color="#AEB6BE", linewidth=1.2)
        ax.scatter(values, [0, 0], c=COLORS, s=23, zorder=3)
        for value, key, color, offset in zip(
            values, ("experimental_library", "predicted_library"), COLORS, (-6, 6)
        ):
            denominator = int(row[key]) if row[key] else None
            if denominator is not None and not 0 <= value <= denominator:
                raise ValueError(f"Invalid library denominator: {row['metric']}")
            label = f"{value:,}" if denominator is None else f"{value:,} of {denominator:,}"
            ax.annotate(label, (value, 0), xytext=(0, offset),
                        textcoords="offset points", ha="center",
                        va="top" if offset < 0 else "bottom", color=color,
                        fontsize=7.5, weight="bold")
        ax.set(xlim=(0, xmax), ylim=(-1, 1), yticks=[])
        ax.set_xticks([0, xmax // 2, xmax])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(axis="x", labelsize=6.5, length=2, pad=2)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#AEB6BE")
        ax.spines["bottom"].set_linewidth(.6)
    fig.savefig(ROOT / "Figure2B_Repository_Coverage_Editable.svg",
                facecolor="white", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
