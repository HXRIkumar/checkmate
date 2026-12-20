"""Draw docs/assets/progress.png: practice items decided correctly after each step.

The numbers are the practice-clip table in docs/REAL_RESULTS.md, section 2.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

TOTAL = 55
STEPS = [
    ("Tuned in simulation only", 0),
    ("Detector fine-tuned on real frames", 11),
    ("Follow a product hidden in the hand", 24),
    ("Recognise products from one photo", 29),
    ("Recognition repairs broken paths", 48),
    ("Let go of tracks that jump products", 53),
    ("Alarm only for unaccounted items (real-v1)", 54),
    ("One box per split pack (real-v2)", 55),
]
SURFACE, INK, MUTED, GRID, BAR = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0"


def main():
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160, facecolor=SURFACE)
    fig.subplots_adjust(left=0.385, right=0.95, top=0.8, bottom=0.08)
    ax.set(xlim=(0, TOTAL + 3), ylim=(len(STEPS) - 0.5, -0.5))
    for x in (0, 11, 22, 33, 44, 55):
        ax.axvline(x, color=GRID, lw=1, zorder=0)
    for y, (_, n) in enumerate(STEPS):
        if n:
            # Rounded at the data end, square at the baseline (clipped by the axis).
            ax.add_patch(
                FancyBboxPatch(
                    (-2, y - 0.23), n + 2, 0.46, fc=BAR, ec="none", mutation_aspect=0.11,
                    boxstyle="round,pad=0,rounding_size=0.5", zorder=2,
                )
            )  # fmt: skip
        ax.text(n + 0.8, y, str(n), va="center", color=INK, fontsize=12, weight="bold",
                bbox={"fc": SURFACE, "ec": "none", "pad": 1.5})  # fmt: skip
    ax.set_yticks(range(len(STEPS)), [name for name, _ in STEPS], fontsize=11.5, color=INK)
    ax.set_xticks((0, 11, 22, 33, 44, 55))
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.03, 0.925, "From 0 to 55 of 55 items decided correctly", fontsize=17, weight="bold", color=INK)
    fig.text(
        0.03, 0.865, "10 practice clips of real packing, 55 items. These clips were used for tuning; "
        "the locked test result is 28 of 31.", fontsize=11, color=MUTED,
    )  # fmt: skip
    fig.savefig(Path(__file__).parents[1] / "docs/assets/progress.png", facecolor=SURFACE)


if __name__ == "__main__":
    main()
