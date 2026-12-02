#!/usr/bin/env python3
"""Render the majority-vote error curve used on slide 4.

By default this script reads the frozen statistics from the paired 100-question
experiment and writes vector (SVG/PDF) figures next to this file.  A different
metrics JSON or output stem can be supplied for a reproduced experiment.

Example:
    python plot_majority_vote_curve.py
    python plot_majority_vote_curve.py --metrics /path/to/metrics.json \
        --output /path/to/vote_error_curve
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

# Some shared compute nodes have a read-only home directory.  Use a small
# temporary Matplotlib cache unless the caller already supplied one.
MPL_CACHE = Path(tempfile.gettempdir()) / "arc_zero_matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_path = Path(__file__).resolve().parent / "ProductSans-Regular.ttf"
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams["font.family"] = "Product Sans"


HERE = Path(__file__).resolve().parent
DEFAULT_METRICS = HERE / "fig6_metrics.json"
DEFAULT_OUTPUT = HERE / "majority_vote_error_curve"

# Keep the slide palette synchronized with majority100/deck.py.
VOTE_COLOR = "#C95D42"
EXECUTION_COLOR = "#1E8A78"
AXIS_LABEL_SIZE = 16
TICK_LABEL_SIZE = 14
LEGEND_SIZE = 14
ANNOTATION_SIZE = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot plurality-vote error versus the number of sampled answers."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=DEFAULT_METRICS,
        help=f"metrics.json input (default: {DEFAULT_METRICS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="output path stem; .svg and .pdf are appended",
    )
    return parser.parse_args()


def load_metrics(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        metrics = json.load(handle)

    required = {"K", "curve", "execution"}
    missing = required.difference(metrics)
    if missing:
        raise ValueError(f"{path} is missing required fields: {sorted(missing)}")

    if len(metrics["K"]) != len(metrics["curve"]):
        raise ValueError("K and curve must have the same number of entries")
    return metrics


def render(metrics: dict, output_stem: Path) -> tuple[Path, Path]:
    """Write the presentation-style curve as SVG and PDF."""
    ks = metrics["K"]
    curve = metrics["curve"]
    execution = metrics["execution"]

    values = [100 * record["error"] for record in curve]
    lower = [100 * record["ci95"][0] for record in curve]
    upper = [100 * record["ci95"][1] for record in curve]
    execution_error = 100 * execution["error"]
    execution_lower = 100 * execution["ci95"][0]
    execution_upper = 100 * execution["ci95"][1]

    # The two methods occupy widely separated error ranges (~3% versus ~65%).
    # Use two linear y-axis segments and omit the empty interval between them.
    vote_range = max(upper) - min(lower)
    vote_ymin = max(0, min(lower) - 0.18 * vote_range)
    vote_ymax = min(102, max(upper) + 0.18 * vote_range)
    execution_ymax = max(10, execution_upper * 1.2)
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    fig, (upper_axis, lower_axis) = plt.subplots(
        2,
        1,
        figsize=(8, 4),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": (2.1, 1), "hspace": 0.05},
    )
    vote_line, = upper_axis.plot(
        ks,
        values,
        "o-",
        color=VOTE_COLOR,
        linewidth=2.7,
        label="Majority Vote",
    )
    execution_line = lower_axis.axhline(
        execution_error,
        color=EXECUTION_COLOR,
        linestyle="--",
        linewidth=2.5,
        label="Program Execution",
    )
    upper_axis.set_ylim(50, 90)
    lower_axis.set_ylim(0, 5)
    upper_axis.set_yticks([50, 60, 70, 80, 90])
    lower_axis.set_yticks([0, 2.5, 5])

    lower_axis.set(
        xscale="log",
        xticks=ks,
        xticklabels=ks,
        xlabel="Number of Sampled Answers (K)",
    )
    lower_axis.xaxis.label.set_fontsize(AXIS_LABEL_SIZE)
    lower_axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.supylabel("Label Error (%)", fontsize=AXIS_LABEL_SIZE)

    # Hide the touching spines and mark both sides of the omitted y interval.
    upper_axis.spines.bottom.set_visible(False)
    lower_axis.spines.top.set_visible(False)
    upper_axis.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    lower_axis.tick_params(axis="x", which="both", top=False)
    break_size = 0.008
    break_kwargs = {"color": "black", "clip_on": False, "linewidth": 1.2}
    upper_axis.plot(
        (-break_size, +break_size),
        (-break_size, +break_size),
        transform=upper_axis.transAxes,
        **break_kwargs,
    )
    upper_axis.plot(
        (1 - break_size, 1 + break_size),
        (-break_size, +break_size),
        transform=upper_axis.transAxes,
        **break_kwargs,
    )
    lower_axis.plot(
        (-break_size, +break_size),
        (1 - break_size, 1 + break_size),
        transform=lower_axis.transAxes,
        **break_kwargs,
    )
    lower_axis.plot(
        (1 - break_size, 1 + break_size),
        (1 - break_size, 1 + break_size),
        transform=lower_axis.transAxes,
        **break_kwargs,
    )

    for axis in (upper_axis, lower_axis):
        axis.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
        axis.grid(axis="y", alpha=0.15)
    upper_axis.legend(
        [vote_line, execution_line],
        ["Majority Vote", "Program Execution"],
        fontsize=LEGEND_SIZE,
        loc="best",
        frameon=False,
    )

    for k, value in zip(ks, values):
        upper_axis.annotate(
            f"{value:.1f}",
            (k, value),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=ANNOTATION_SIZE,
            color=VOTE_COLOR,
        )
    lower_axis.annotate(
        f"{execution_error:.1f}",
        (ks[-1], execution_error),
        xytext=(-8, 10),
        textcoords="offset points",
        ha="right",
        fontsize=ANNOTATION_SIZE,
        color=EXECUTION_COLOR,
    )

    svg_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(svg_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return svg_path, pdf_path


def main() -> None:
    args = parse_args()
    metrics = load_metrics(args.metrics)
    svg_path, pdf_path = render(metrics, args.output)
    print(f"Wrote {svg_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
