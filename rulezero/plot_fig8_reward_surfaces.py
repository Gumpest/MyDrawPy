"""Analytical reward comparisons; no model inference or training is performed.

Run: python3 analysis/reward_design/compare_rewards.py
The thresholds and rollout counts are illustrative analysis settings.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rsi_reward_mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.stats import binom


NAMES = [
    "Additive Gap + Difficulty",
    "Gated Difficulty",
    "Gated Positive Gap",
    "Visual Bridging Reward",
]
SHORT = ["PPT sum", "Current\nproduct", "Gated\ngap", "Proposed\ngap"]
COLORS = ["#9773b4", "#c0643a", "#4c8c78", "#236bb1"]


def rewards(text, visual, lower, upper):
    gap = np.maximum(text - visual, 0)
    gate = (visual >= lower) & (visual <= upper)
    return [
        gap + 1 - visual,
        text * gate * (1 - visual),
        gate * gap,
        4 * visual * gap,
    ]


def expectation(index, text, visual, count, lower, upper):
    """Exact expectation under independent binomial counts for the two views."""
    text, visual = np.broadcast_arrays(text, visual)
    shape = text.shape
    successes = np.arange(count + 1)
    rates = successes / count
    kernel = rewards(rates[:, None], rates[None, :], lower, upper)[index]
    text_pmf = binom.pmf(successes[:, None], count, text.reshape(1, -1))
    visual_pmf = binom.pmf(successes[:, None], count, visual.reshape(1, -1))
    return np.sum((kernel.T @ text_pmf) * visual_pmf, axis=0).reshape(shape)


def save(fig, directory, name, svg=False):
    fig.savefig(directory / f"{name}.png", dpi=190, facecolor="white")
    fig.savefig(directory / f"{name}.pdf", facecolor="white")
    if svg:
        fig.savefig(directory / f"{name}.svg", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lower", type=float, default=0.125)
    parser.add_argument("--upper", type=float, default=0.75)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not 0 < args.lower < args.upper < 1:
        raise ValueError("Require 0 < lower < upper < 1")
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    lower, upper = args.lower, args.upper
    scales = np.array([2.0, 1 - lower, 1 - lower, 1.0])
    formulas = [
        r"$[a^{\mathrm{t}}-a^{\mathrm{v}}]_+ + (1-a^{\mathrm{v}})$",
        r"$a^{\mathrm{t}}g(a^{\mathrm{v}})(1-a^{\mathrm{v}})$",
        r"$g(a^{\mathrm{v}})[a^{\mathrm{t}}-a^{\mathrm{v}}]_+$",
        r"$4a^{\mathrm{v}}[a^{\mathrm{t}}-a^{\mathrm{v}}]_+$",
    ]
    font_path = Path(__file__).resolve().parent / "ProductSans-Regular.ttf"
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = "Product Sans"
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.pad_inches": 0.1,
    })
    axis = np.linspace(0, 1, 401)
    visual, text = np.meshgrid(axis, axis)
    surfaces = rewards(text, visual, lower, upper)
    assert all(np.all(np.isfinite(z)) and np.all(z >= 0) for z in surfaces)
    proposed = surfaces[3]
    assert np.max(proposed) <= 1 + 1e-12
    assert np.all(proposed[text <= visual] == 0)
    assert np.all(proposed[:, 0] == 0) and np.all(proposed[:, -1] == 0)
    assert np.allclose(proposed[-1, :], 4 * axis * (1 - axis))
    best_visual = axis[np.argmax(proposed, axis=1)]
    assert np.max(np.abs(best_visual - axis / 2)) <= 1 / 400

    # Paper-ready 2x2 comparison. The heat maps are normalized independently
    # because the purpose is to compare where each reward places its mass, not
    # the arbitrary raw scale of different objectives.
    fig, axs = plt.subplots(2, 2, figsize=(7.15, 6.35), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.095, right=0.865, bottom=0.17, top=0.93,
        hspace=0.34, wspace=0.18,
    )
    title_colors = ["#222222"] * 4
    for index, ax in enumerate(axs.flat):
        heat = ax.imshow(
            surfaces[index] / scales[index], origin="lower", extent=(0, 1, 0, 1),
            cmap="viridis", vmin=0, vmax=1, aspect="equal", interpolation="nearest",
        )
        # Equal-success boundary: rewards that explicitly use a positive gap
        # vanish on and below this diagonal.
        ax.plot(
            axis, axis, color="white", lw=1.0, ls=(0, (2.2, 2.2)),
            alpha=0.9, zorder=4,
        )
        if index in (1, 2):
            ax.axvline(
                lower, color="white", lw=0.9, ls=(0, (4, 2.5)),
                alpha=0.72, zorder=4,
            )
            ax.axvline(
                upper, color="white", lw=0.9, ls=(0, (4, 2.5)),
                alpha=0.72, zorder=4,
            )
            ax.text(
                lower + 0.018, 0.035, r"$\tau_{\mathrm{l}}$",
                color="white", fontsize=9, ha="left", va="bottom", zorder=5,
            )
            ax.text(
                upper - 0.018, 0.035, r"$\tau_{\mathrm{u}}$",
                color="white", fontsize=9, ha="right", va="bottom", zorder=5,
            )

        # Preferred visual success for every fixed textual success. A tiny
        # horizontal offset keeps the boundary optimum in panel A visible.
        if index == 0:
            optimum_x, optimum_y = np.full_like(axis, 0.008), axis
        elif index == 1:
            optimum_x, optimum_y = np.full_like(axis[1:], lower), axis[1:]
        elif index == 2:
            valid = axis >= lower
            optimum_x, optimum_y = np.full(np.count_nonzero(valid), lower), axis[valid]
        else:
            optimum_x, optimum_y = axis / 2, axis
        ax.plot(
            optimum_x, optimum_y, color="#ffc857", lw=2.0,
            solid_capstyle="round", zorder=6,
        )

        ax.set_title(
            f"{chr(65+index)}. {NAMES[index]}\n{formulas[index]}",
            color=title_colors[index],
            fontweight="bold" if index == 3 else "normal",
            pad=6,
        )
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.tick_params(length=3, width=0.65, pad=2.5)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.05 if index == 3 else 0.65)
            spine.set_edgecolor(COLORS[3] if index == 3 else "#333333")

    fig.supxlabel(r"Visual Success Rate $a^{\mathrm{v}}$", y=0.079, fontsize=12)
    fig.supylabel(r"Textual Success Rate $a^{\mathrm{t}}$", x=0.018, fontsize=12)
    cax = fig.add_axes([0.895, 0.225, 0.022, 0.59])
    colorbar = fig.colorbar(heat, cax=cax, ticks=[0, 0.25, 0.5, 0.75, 1])
    colorbar.set_label("Per-Panel Normalized Reward", fontsize=11, labelpad=7)
    colorbar.ax.tick_params(labelsize=10, length=2.5, width=0.6)
    colorbar.outline.set_linewidth(0.6)

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#ffc857", lw=2.0,
               label=r"Preferred $a^{\mathrm{v}}$ for Fixed $a^{\mathrm{t}}$"),
        Line2D([0], [0], color="#777777", lw=1.0, ls=(0, (2.2, 2.2)),
               label=r"Equal Success: $a^{\mathrm{v}}=a^{\mathrm{t}}$"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.48, 0.012),
        ncol=2, frameon=False, handlelength=2.8, columnspacing=1.8, fontsize=10.2,
    )

    # Keep the diagnostic filenames and also export a stable paper asset.
    paper_directory = Path(__file__).resolve().parents[2] / "fig"
    paper_directory.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(
            paper_directory / f"visual_bridging_reward_comparison.{extension}",
            dpi=450, facecolor="white",
        )
    save(fig, directory, "reward_surfaces", svg=True)

    fig, axs = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.22, top=0.69, wspace=0.2)
    for fixed_text, ax in zip([0.5, 0.75, 1.0], axs):
        for index, values in enumerate(rewards(fixed_text, axis, lower, upper)):
            ax.plot(axis, values / scales[index], color=COLORS[index], lw=2.3,
                    label=NAMES[index])
        ax.axvline(fixed_text / 2, color=COLORS[3], ls=":", alpha=0.6)
        ax.set_title(rf"Textual success $t={fixed_text:g}$")
        ax.set_xlabel(r"Visual success $v$")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.18)
    axs[0].set_ylabel("Display-normalized reward")
    fig.suptitle("Positive gap alone still prefers the hardest admissible tasks", fontsize=15, y=0.97)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.9),
               ncol=2, frameon=False)
    fig.text(0.5, 0.05,
             "Blue: multiplying by visual success moves the optimum inside the interval. "
             "Panel normalization matches the surface figure.",
             ha="center", fontsize=10)
    save(fig, directory, "reward_slices")

    # Two plausible alternatives with an interior optimum, alongside the proposal.
    # All three displayed formulas have a global maximum of one.
    alternative_surfaces = [
        4 * text * visual * (1 - visual),
        proposed,
        (27 / 4) * visual * (1 - visual) * np.maximum(text - visual, 0),
    ]
    alternative_titles = [
        "Text-weighted visual variance\n" + r"$4tv(1-v)$",
        "Success-weighted positive gap\n" + r"$4v[t-v]_+$",
        "Variance-weighted positive gap\n" + r"$\frac{27}{4}v(1-v)[t-v]_+$",
    ]
    alternative_optima = [
        np.full_like(axis, 0.5),
        axis / 2,
        (1 + axis - np.sqrt(axis**2 - axis + 1)) / 3,
    ]
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.4))
    fig.subplots_adjust(left=0.065, right=0.89, bottom=0.19, top=0.76, wspace=0.28)
    for ax, values, title, optimum in zip(
        axs, alternative_surfaces, alternative_titles, alternative_optima
    ):
        heat = ax.imshow(values, origin="lower", extent=(0, 1, 0, 1),
                         cmap="viridis", vmin=0, vmax=1, aspect="equal")
        ax.plot(axis, axis, color="white", lw=1, ls=":", alpha=0.8)
        ax.plot(optimum[1:], axis[1:], color="#ffcc66", lw=2)
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel(r"Visual success $v$")
        ax.set_ylabel(r"Textual success $t$")
    cax = fig.add_axes([0.93, 0.26, 0.015, 0.43])
    fig.colorbar(heat, cax=cax, label="Raw reward (all three maxima = 1)")
    fig.suptitle("Other balanced designs: strict gap versus a soft textual preference", fontsize=15, y=0.96)
    fig.text(0.5, 0.045,
             "Gold: preferred visual success for fixed textual success. "
             "Left: rewards tasks even without a positive modality gap.\n"
             "Right: the additional (1-v) factor shifts the t=1 optimum from 1/2 to 1/3. "
             "Neither optimum is a proven learning optimum.",
             ha="center", fontsize=10)
    save(fig, directory, "balanced_alternatives")

    counts = [8, 16, 32]
    shades = ["#dc7535", "#729348", "#357fa4"]
    grid = np.linspace(0, 1, 301)
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.4))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.22, top=0.70, wspace=0.28)
    for ax, index, title in zip(
        axs[:2], [1, 3], ["Current gated product", "Proposed success-weighted gap"]
    ):
        ax.plot(grid, rewards(0.9, grid, lower, upper)[index], color="#333333",
                lw=2, ls="--", label="Known true rates")
        for count, color in zip(counts, shades):
            ax.plot(grid, expectation(index, 0.9, grid, count, lower, upper),
                    color=color, lw=2, label=f"K={count} / view")
        ax.set_title(title + "\n" + r"True $p_T=0.9$")
        ax.set_xlabel(r"True visual success probability $p_V$")
        ax.set_ylabel("Expected raw reward")
        ax.set_ylim(-0.025, 1)
    axs[2].axhline(0, color="#333333", lw=2, ls="--")
    for count, color in zip(counts, shades):
        axs[2].plot(grid, expectation(3, grid, grid, count, lower, upper), color=color, lw=2)
    axs[2].set_title(r"Proposed reward when $p_T=p_V$")
    axs[2].set_xlabel("Equal true success probability")
    axs[2].set_ylabel("Expected raw reward (true gap is zero)")
    axs[2].set_ylim(-0.005, 0.23)
    for ax in axs:
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.18)
    fig.suptitle("Finite rollout counts: gate uncertainty and positive-gap bias", fontsize=15, y=0.97)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.9),
               ncol=4, frameon=False)
    fig.text(0.5, 0.055,
             "Exact binomial enumeration; independent rollouts and fixed true success probabilities. "
             "No model training.\n"
             "Clipping an estimated gap creates positive bias even when the two true success rates are equal.",
             ha="center", fontsize=10)
    save(fig, directory, "sampling_effects")

    cases = [
        ("Hard visual", 0.875, 0.125),
        ("Moderate visual", 0.875, 0.375),
        ("Equal success", 0.5, 0.5),
        ("Mostly solved", 0.875, 0.75),
    ]
    case_scores = np.array([rewards(t, v, lower, upper) for _, t, v in cases], dtype=float)
    advantages = (case_scores - case_scores.mean(axis=0)) / case_scores.std(axis=0)
    assert np.allclose(advantages.mean(axis=0), 0)
    assert np.allclose(advantages.std(axis=0), 1)
    scaled_scores = 0.2 * case_scores
    assert np.allclose(
        advantages, (scaled_scores - scaled_scores.mean(axis=0)) / scaled_scores.std(axis=0)
    )
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4))
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.22, top=0.79, wspace=0.42)
    for ax, values, title, cmap, minimum, maximum in [
        (axs[0], case_scores, "Raw generation reward", "YlGnBu", 0, 2),
        (axs[1], advantages, "Within-group standardized advantage", "RdBu", -1.8, 1.8),
    ]:
        heat = ax.imshow(values, cmap=cmap, vmin=minimum, vmax=maximum, aspect="auto")
        ax.set_xticks(range(4), SHORT, fontsize=9)
        ax.set_yticks(range(4), [f"{name}\nt={t:g}, v={v:g}" for name, t, v in cases], fontsize=9)
        ax.set_title(title)
        for row in range(4):
            for col in range(4):
                fraction = (values[row, col] - minimum) / (maximum - minimum)
                color = "white" if (fraction > 0.7 or (minimum < 0 and fraction < 0.2)) else "#151515"
                ax.text(col, row, f"{values[row, col]:.3f}", ha="center", va="center", color=color)
        fig.colorbar(heat, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Toy GRPO group: rankings matter after reward normalization", fontsize=15, y=0.95)
    fig.text(0.5, 0.045,
             "Four hypothetical valid programs from one prompt group; population standard deviation, "
             "epsilon omitted.\n"
             "Actual clipped policy loss also depends on token probabilities, masks, and KL. "
             "These are not training gradients.",
             ha="center", fontsize=10)
    save(fig, directory, "grpo_advantages")

    summary = {
        "scope": "Analytical illustration and exact binomial enumeration, no training or inference",
        "gate": {"lower": lower, "upper": upper, "illustrative": True},
        "formula_names": NAMES,
        "display_divisors": scales.tolist(),
        "case_scores": [
            {"case": name, "text": t, "visual": v,
             "rewards": dict(zip(NAMES, case_scores[row].tolist())),
             "advantages": dict(zip(NAMES, advantages[row].tolist()))}
            for row, (name, t, v) in enumerate(cases)
        ],
        "proposed_no_gap_noise": {
            str(count): float(expectation(3, 0.5, 0.5, count, lower, upper)) for count in counts
        },
        "optimal_visual_for_fixed_text": {
            "ppt_sum": "0",
            "current_gated_product": "lower, for text > 0",
            "gated_positive_gap": "lower, for text > lower",
            "proposed": "text / 2, for text > 0",
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (directory / "scenario_scores.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "text_success", "visual_success", *NAMES])
        for (name, t, v), row in zip(cases, case_scores):
            writer.writerow([name, t, v, *row])
    print(json.dumps(summary, indent=2))
    print(f"Saved figures and tables to {directory}")


if __name__ == "__main__":
    main()
