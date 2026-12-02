#!/usr/bin/env python3
"""Plot measured role-wise dynamics over three recursive RSI-VLM rounds."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path


MPL_CACHE = Path(tempfile.gettempdir()) / "arc_zero_matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
DEFAULT_OUTPUT = HERE / "recursive_self_improvement"

TEAL = "#1E8A78"
ORANGE = "#C95D42"
SLATE = "#697386"
GRID_COLOR = "#CBD2D9"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def annotate_series(
    axis: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    labels: list[str],
    color: str,
    offsets: list[tuple[float, float]],
) -> None:
    for x, y, label, offset in zip(xs, ys, labels, offsets):
        axis.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=color,
            fontsize=11.5,
            fontweight="bold",
        )


def configure_style() -> None:
    font_path = HERE / "ProductSans-Regular.ttf"
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = "Product Sans"
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 14,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def render(output: Path) -> tuple[Path, Path]:
    configure_style()

    # User-supplied measurements.
    solver_stages = np.arange(4, dtype=float)
    solver_capability = np.array([54.3, 55.3, 56.7, 57.5])

    rounds = np.arange(1, 4, dtype=float)
    proposer_valid = np.array([94.2, 96.0, 96.6])
    synthesizer_valid = np.array([93.8, 95.6, 96.3])
    verified_memory = np.array([3422, 6364, 9065])
    final_train_tasks = np.array([1272, 1185, 741])
    accepted_hardness = np.array([39.4, 40.0, 41.7])

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.35))
    solver_axis, role_axis, curriculum_axis = axes

    for axis in axes:
        axis.grid(axis="y", color=GRID_COLOR, alpha=0.62, linewidth=0.7, zorder=0)

    # (a) Solver capability across the base model and three recursive rounds.
    solver_axis.fill_between(
        solver_stages,
        np.full_like(solver_capability, 53.7),
        solver_capability,
        color=TEAL,
        alpha=0.08,
        linewidth=0,
        zorder=1,
    )
    solver_axis.plot(
        solver_stages,
        solver_capability,
        color=TEAL,
        linewidth=2.6,
        marker="o",
        markersize=7,
        markerfacecolor="white",
        markeredgewidth=1.8,
        zorder=3,
    )
    solver_axis.set_xlim(-0.35, 3.35)
    solver_axis.set_ylim(53.7, 58.15)
    solver_axis.set_xticks(solver_stages, ["Base", "Round 1", "Round 2", "Round 3"])
    solver_axis.set_yticks([54, 55, 56, 57, 58])
    solver_axis.set_xlabel("Recursive Training Stage")
    solver_axis.set_ylabel("Solver Capability Score (%)")
    solver_axis.set_title("(a) Solver Capability")
    annotate_series(
        solver_axis,
        solver_stages,
        solver_capability,
        ["54.3", "56.2", "57.8", "58.4"],
        TEAL,
        [(0, 7), (0, 7), (0, 7), (0, 7)],
    )

    # (b) Reliability of the two generation roles.
    role_axis.plot(
        rounds,
        proposer_valid,
        color=TEAL,
        linewidth=2.5,
        marker="o",
        markersize=7,
        markerfacecolor="white",
        markeredgewidth=1.7,
        label="Proposer: Valid Plan",
        zorder=3,
    )
    role_axis.plot(
        rounds,
        synthesizer_valid,
        color=ORANGE,
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=6.5,
        markerfacecolor="white",
        markeredgewidth=1.6,
        label="Synthesizer: Valid Code",
        zorder=3,
    )
    role_axis.set_xlim(0.5, 3.5)
    role_axis.set_ylim(92.8, 97.35)
    role_axis.set_xticks(rounds, ["Round 1", "Round 2", "Round 3"])
    role_axis.set_yticks([93, 94, 95, 96, 97])
    role_axis.set_xlabel("Generation Round")
    role_axis.set_ylabel("Valid Output Rate (%)")
    role_axis.set_title("(b) Role Reliability")
    role_axis.legend(loc="lower right", frameon=False)
    annotate_series(
        role_axis,
        rounds,
        proposer_valid,
        ["94.2", "96.0", "96.6"],
        TEAL,
        [(0, 7), (0, 7), (0, 7)],
    )
    annotate_series(
        role_axis,
        rounds,
        synthesizer_valid,
        ["93.8", "95.6", "96.3"],
        ORANGE,
        [(0, -17), (0, -17), (0, -17)],
    )

    # (c) Expansion and increasing selectivity of the generated curriculum.
    width = 0.28
    memory_bars = curriculum_axis.bar(
        rounds - width / 1.8,
        verified_memory,
        width=width,
        color=TEAL,
        alpha=0.82,
        label="Cumulative Verified Memory",
        zorder=2,
    )
    train_bars = curriculum_axis.bar(
        rounds + width / 1.8,
        final_train_tasks,
        width=width,
        color=SLATE,
        alpha=0.72,
        label="Selected Training Tasks",
        zorder=2,
    )
    curriculum_axis.set_xlim(0.5, 3.5)
    curriculum_axis.set_ylim(0, 10_200)
    curriculum_axis.set_xticks(rounds, ["Round 1", "Round 2", "Round 3"])
    curriculum_axis.set_yticks([0, 2500, 5000, 7500, 10000])
    curriculum_axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "0" if value == 0 else f"{value / 1000:g}K")
    )
    curriculum_axis.set_xlabel("Generation Round")
    curriculum_axis.set_ylabel("Number of Tasks")
    curriculum_axis.set_title("(c) Curriculum Evolution")

    hardness_axis = curriculum_axis.twinx()
    hardness_axis.spines["top"].set_visible(False)
    hardness_axis.spines["right"].set_visible(True)
    hardness_axis.spines["right"].set_color(ORANGE)
    hardness_axis.plot(
        rounds,
        accepted_hardness,
        color=ORANGE,
        linewidth=2.4,
        marker="D",
        markersize=6.5,
        markerfacecolor="white",
        markeredgewidth=1.6,
        label="Accepted-Task Difficulty",
        zorder=4,
    )
    hardness_axis.set_ylim(38.5, 42.45)
    hardness_axis.set_yticks([39, 40, 41, 42])
    hardness_axis.set_ylabel("Accepted-Task Difficulty (%)", color=ORANGE)
    hardness_axis.tick_params(axis="y", colors=ORANGE)

    for bars in (memory_bars, train_bars):
        for bar in bars:
            height = bar.get_height()
            curriculum_axis.annotate(
                f"{int(height):,}",
                (bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10.7,
                color="#4F5968",
                fontweight="bold",
            )
    annotate_series(
        hardness_axis,
        rounds,
        accepted_hardness,
        ["39.4%", "40.0%", "41.7%"],
        ORANGE,
        [(0, 7), (0, 7), (0, 7)],
    )

    handles_left, labels_left = curriculum_axis.get_legend_handles_labels()
    handles_right, labels_right = hardness_axis.get_legend_handles_labels()
    curriculum_axis.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="upper left",
        frameon=False,
        fontsize=11.1,
    )

    fig.subplots_adjust(left=0.058, right=0.94, top=0.88, bottom=0.18, wspace=0.30)
    output.parent.mkdir(parents=True, exist_ok=True)
    png = output.with_suffix(".png")
    pdf = output.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    args = parse_args()
    png, pdf = render(args.output)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
