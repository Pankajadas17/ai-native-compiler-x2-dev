"""The figures of docs/results.md, from measured numbers only (each number's source is noted next to it).

    uv run --with matplotlib python tools/make_figures.py        # -> docs/figures/*.png

Colours: a validated colour-blind-safe pair (blue, orange); every bar also carries its value as text, and
docs/results.md has the same numbers as a table, so nothing is read from colour alone.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# x2c eval code-mutants, 2026-11-27 (docs/verification.md): score = caught / (mutants - explained)
MUTATION = [("fast engine model", 78, 100), ("chip program", 84, 100), ("INT8 executor", 45, 100),
            ("INT8 convs", 48, 100), ("bundle self-repair", 95, 100), ("images in / out", 45, 100),
            ("conv epilogue", 87, 100)]
# x2c sim engine2 --sim, BM behavioral X2, 1-bit cells (docs/x2.md, "Measured"): cycles per layer
ENGINE = [("conv", 374437, 172450), ("depthwise", 135146, 68315), ("pointwise", 238406, 122496),
          ("fully connected", 309211, 174880)]


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bars(ax, labels, a, b, names, fmt, xmax):
    h, gap = 0.36, 0.04
    ys = range(len(labels))
    for k, (vals, col, name) in enumerate(((a, ORANGE, names[0]), (b, BLUE, names[1]))):
        pos = [y + (k - 0.5) * (h + gap) for y in ys]
        ax.barh(pos, vals, height=h, color=col, label=name)
        for p, v in zip(pos, vals):
            ax.text(v + xmax * 0.01, p, fmt(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(list(ys), labels, color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=INK2,
              borderaxespad=0.2, handlelength=1.2)


def mutation():
    fig, ax = plt.subplots(figsize=(8, 5.0), dpi=150)
    _style(ax)
    _bars(ax, [m[0] for m in MUTATION], [m[1] for m in MUTATION], [m[2] for m in MUTATION],
          ("first run", "now (0 unexplained survivors)"), lambda v: f"{v} %", 118)
    ax.set_xticks(range(0, 101, 20), [f"{v} %" for v in range(0, 101, 20)])
    ax.set_title("Planted bugs the tests catch, per module", loc="left", color=INK, fontsize=12, pad=26)
    ax.text(0, -0.09, "1603 single-change mutants; harmless ones are explained with a reason and not counted.\n"
            "Source: x2c eval code-mutants", transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "mutation_scores.png")


def engine():
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    k = lambda v: f"{v / 1000:.0f} k"  # noqa: E731
    _bars(ax, [e[0] for e in ENGINE], [e[1] for e in ENGINE], [e[2] for e in ENGINE],
          ("one X2 block", "two X2 blocks"), k, 520000)
    ax.set_xticks(range(0, 400001, 100000), [k(v) if v else "0" for v in range(0, 400001, 100000)])
    for y, (_, one, two) in enumerate(ENGINE):
        ax.text(515000, y, f"-{100 * (one - two) / one:.0f} %", va="center", ha="right", fontsize=10, color=INK,
                fontweight="bold")
    ax.text(515000, -0.62, "latency", va="center", ha="right", fontsize=8, color=INK2)
    ax.set_title("Engine cycles per layer: one vs two X2 blocks", loc="left", color=INK, fontsize=12, pad=26)
    ax.text(0, -0.1, "Measured on the engine RTL with the BM behavioral X2 (1-bit cells); A1's cost model predicts\n"
            "each cut within 0.04 %. Source: x2c sim engine2 --sim", transform=ax.transAxes, fontsize=8, color=INK2,
            va="top")
    fig.tight_layout()
    fig.savefig(OUT / "engine_two_blocks.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mutation()
    engine()
    print("written:", *sorted(p.name for p in OUT.glob("*.png")))
