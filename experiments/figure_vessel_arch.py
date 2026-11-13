"""GPT-2 small drawn as a transformer diagram that also reads as a vessel (design sheet, not in the paper).

Every head reads from the residual stream and writes back into it, so each head is drawn as a side branch that
leaves the stream and rejoins it at a sum node. Red = kept by the rule on IOI in all 5 seeds at the lowest upkeep
(results/gpt2_ioi_wang), pink = kept in some seeds, grey dashed = closed. MLPs are drawn but not pruned.
  A  heads as nested loops off the stream, like capillary loops
  B  one attention block per layer, heads as tubes inside it

  python experiments/figure_vessel_arch.py  ->  figures/vessel_arch.png
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, PINK, K, G1, G2, G3 = "#b2182b", "#e8a5a5", "#111111", "#6b6b6b", "#bdbdbd", "#efefef"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.titlesize": 7.5, "axes.titlelocation": "left", "savefig.dpi": 400})

R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
times = {}
for r in R:
    for h in map(tuple, r["kept"]):
        times[h] = times.get(h, 0) + 1
state = lambda l, h: "kept" if times.get((l, h)) == len(R) else "some" if (l, h) in times else "closed"
COL = {"kept": RED, "some": PINK, "closed": G2}
N_ALL = sum(c == len(R) for c in times.values())
LAYER = 1.0                                                   # height of one layer


def line(ax, x, y, st, lw_on=1.1):
    on = st != "closed"
    ax.plot(x, y, color=COL[st], lw=lw_on if on else 0.35, ls="-" if on else (0, (1.0, 1.0)),
            solid_capstyle="round", zorder=3 if on else 1)


def adder(ax, x, y, s=3.4):
    ax.plot(x, y, marker="o", ms=s, mfc="white", mec=K, mew=0.5, zorder=6)
    ax.plot(x, y, marker="+", ms=s * 0.7, mec=K, mew=0.5, zorder=7)


def ends(ax, top):
    """Embedding at the bottom, unembedding at the top, in the usual trapezoid style."""
    ax.add_patch(Polygon([(-0.55, -0.55), (0.55, -0.55), (0.3, -0.15), (-0.3, -0.15)], closed=True,
                         fc="white", ec=K, lw=0.6, zorder=5))
    ax.add_patch(Polygon([(-0.3, top + 0.15), (0.3, top + 0.15), (0.55, top + 0.55), (-0.55, top + 0.55)],
                         closed=True, fc="white", ec=K, lw=0.6, zorder=5))
    ax.text(0, -0.75, "tokens", ha="center", va="top", fontsize=5.6)
    ax.text(0, top + 0.75, "next token", ha="center", va="bottom", fontsize=5.6)


def loops(ax):
    top = 12 * LAYER
    ax.plot([0, 0], [-0.15, top + 0.15], color=RED, lw=3.0, solid_capstyle="butt", zorder=2)
    for l in range(12):
        y0, y1 = l * LAYER + 0.08, l * LAYER + 0.62
        t = np.linspace(0, np.pi, 30)
        for side, hs in ((-1, range(6)), (1, range(6, 12))):
            for i, h in enumerate(sorted(hs, key=lambda h: h % 6)):
                w = 0.35 + 0.33 * i                           # nested: each head a wider loop
                x = side * w * np.sin(t)
                y = y0 + (y1 - y0) * (1 - np.cos(t)) / 2
                line(ax, x, y, state(l, h), lw_on=1.0)
        adder(ax, 0, y1)
        ax.add_patch(FancyBboxPatch((-0.2, l * LAYER + 0.72), 0.4, 0.17, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=G3, ec=G2, lw=0.4, zorder=5))
        ax.text(-2.55, l * LAYER + 0.35, f"L{l}", fontsize=4.6, color=G1, va="center")
    ax.text(0.3, 0.8, "MLP", fontsize=4.4, color=G1, va="center")
    ends(ax, top)
    ax.set(xlim=(-2.7, 2.7), ylim=(-1.2, top + 1.2)); ax.axis("off")


def blocks(ax):
    top = 12 * LAYER
    xr = -1.9                                                  # the residual stream runs up the left
    ax.plot([xr, xr], [-0.15, top + 0.15], color=RED, lw=3.0, solid_capstyle="butt", zorder=2)
    xs = np.linspace(-1.15, 1.95, 12)
    for l in range(12):
        y0, y1 = l * LAYER + 0.12, l * LAYER + 0.62
        ax.add_patch(FancyBboxPatch((-1.35, y0), 3.5, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="white", ec=G2, lw=0.45, zorder=1))
        ax.plot([xr, -1.35], [y0 - 0.04] * 2, color=RED, lw=0.6, zorder=2)            # read from the stream
        live = [x for h, x in zip(range(12), xs) if state(l, h) != "closed"]
        if live:                                                                       # write back to the stream
            ax.plot([xr, max(live)], [y1 + 0.06] * 2, color=RED, lw=0.9, zorder=2, solid_capstyle="round")
        for h, x in enumerate(xs):
            line(ax, [x, x], [y0 + 0.06, y1 - 0.06], state(l, h), lw_on=1.4)
        adder(ax, xr, y1 + 0.06)
        ax.text(2.25, (y0 + y1) / 2, f"L{l}", fontsize=4.6, color=G1, va="center")
    ends_x = lambda: None
    ax.add_patch(Polygon([(xr - 0.55, -0.55), (xr + 0.55, -0.55), (xr + 0.3, -0.15), (xr - 0.3, -0.15)], closed=True,
                         fc="white", ec=K, lw=0.6, zorder=5))
    ax.add_patch(Polygon([(xr - 0.3, top + 0.15), (xr + 0.3, top + 0.15), (xr + 0.55, top + 0.55), (xr - 0.55, top + 0.55)],
                         closed=True, fc="white", ec=K, lw=0.6, zorder=5))
    ax.text(xr, -0.75, "tokens", ha="center", va="top", fontsize=5.6)
    ax.text(xr, top + 0.75, "next token", ha="center", va="bottom", fontsize=5.6)
    ax.text(0.3, top + 0.35, "12 heads per layer", fontsize=5.0, color=G1, ha="center")
    ax.set(xlim=(-2.6, 2.7), ylim=(-1.2, top + 1.2)); ax.axis("off")


fig, axs = plt.subplots(1, 2, figsize=(5.2, 4.4))
loops(axs[0]); axs[0].set_title(f"A  Heads as loops off the stream ({N_ALL} of 144 kept)", fontsize=6.8)
blocks(axs[1]); axs[1].set_title("B  Attention blocks, heads as tubes", fontsize=6.8)
fig.text(0.01, 0.005, "GPT-2 small on IOI, data. Red = kept in all 5 seeds, pink = some, grey dashed = closed. "
         "MLPs (grey boxes in A) are not pruned.", fontsize=5.6, color=G1)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = os.path.join(ROOT, "figures", "vessel_arch.png")
fig.savefig(out, facecolor="white")
print("wrote", out)
