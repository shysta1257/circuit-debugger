"""Chart for the bug-detection benchmark: share of generated mistakes caught by the
rule checker before and after the direction-aware LED checks (results/*.json).

    python experiments/plot_benchmark.py   # writes results/bug_benchmark.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def main() -> None:
    before = json.loads((ROOT / "bug_benchmark_before.json").read_text())["summary"]
    after = json.loads((ROOT / "bug_benchmark.json").read_text())["summary"]
    names = [k for k in after if k != "all"] + ["all"]
    labels = [f"{n.replace('-', ' ')} (n={after[n]['mutants']})" for n in names]
    y = range(len(names))[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.6))
    b1 = ax.barh(
        [v + h / 2 for v in y],
        [before[n]["check_rate"] for n in names],
        h,
        color=ORANGE,
        label="Before",
    )
    b2 = ax.barh(
        [v - h / 2 for v in y],
        [after[n]["check_rate"] for n in names],
        h,
        color=BLUE,
        label="After direction-aware LED checks",
    )
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_width() + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.0%}",
                va="center",
                fontsize=8,
                color=TEXT,
            )
    ax.set_yticks(list(y), labels, fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xlabel("Mistakes caught by the rule checker (no design given)", color=MUTED, fontsize=9)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        "Generated wiring mistakes in 6 correct circuits",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(ROOT / "bug_benchmark.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
