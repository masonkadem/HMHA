"""Figure 1, from vessels to heads (illustration, not data).

  a  a vessel tree: branches that carry flow stay (red),
     branches that carry little regress (dashed gray)
  b  an attention layer in the style of figures/fig_architecture_dims: head bars, a valve under each
     (red = open), summed and read out
  c  Murray (1926): pumping work + upkeep of blood, lowest at one width
  d  heads: loss + upkeep x open heads; closing heads moves downhill until the heads needed

  python experiments/figure_hero.py  ->  paper/neuroai/fig_hero.pdf (and .png)

With --gpt2, panel b is data instead: GPT-2 small after the rule on IOI, drawn as a pruned tree (trunk = residual
stream, a branch per layer, a twig per head; red = kept in all 5 seeds at the lowest upkeep, pink = in some,
grey = closed; results/gpt2_ioi_wang)  ->  paper/neuroai/fig_hero_gpt2.pdf (and .png)
"""
import os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED = "#b2182b"
K, G1, G2, G3 = "#1a1a1a", "#666666", "#a6a6a6", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "savefig.dpi": 450, "pdf.fonttype": 42})
title = lambda ax, letter, text: ax.set_title(rf"$\mathbf{{{letter}}}$   {text}", pad=4)

fig = plt.figure(figsize=(3.35, 2.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.42, wspace=0.22)

# ---------------------------------------------------------------- a  vessel tree
ax = fig.add_subplot(gs[0, 0]); ax.axis("off"); ax.set(xlim=(-0.95, 0.95), ylim=(-0.02, 1.02))
rng = np.random.default_rng(3)
FADE = {(0, 1), (1, 1, 0), (0, 0, 0, 1)}                            # low-flow branches that regress


def branch(path, x, y, ang, length, width, depth, faded):
    x2, y2 = x + length * np.cos(ang), y + length * np.sin(ang)
    faded = faded or tuple(path) in FADE
    if faded:
        ax.plot([x, x2], [y, y2], color=G2, lw=max(0.6, width * 0.55), ls=(0, (1.6, 1.1)), zorder=2)
    else:
        ax.plot([x, x2], [y, y2], color=RED, lw=width, solid_capstyle="round", zorder=3)
    if depth == 0:
        return
    for i, d in enumerate((-1, 1)):
        branch(path + [i], x2, y2, ang + d * (0.42 + 0.12 * rng.random()), length * 0.72, width * 0.68, depth - 1, faded)


branch([], 0, 0, np.pi / 2, 0.3, 4.5, 4, False)
ax.text(0.95, 0.1, "little flow:\nregresses", fontsize=5.3, color=G1, ha="right", va="bottom")
ax.text(-0.95, 0.1, "flow:\nkept", fontsize=5.3, color=RED, ha="left", va="bottom")
title(ax, "a", "Brain vessels")

GPT2 = "--gpt2" in sys.argv
BMODE = "collateral" if "--collateral" in sys.argv else "states" if "--states" in sys.argv else None
if BMODE == "collateral":
    # ------------------------------------------------------------ b  collateral value: a copy is worth nothing
    ax = fig.add_subplot(gs[0, 1]); ax.axis("off"); ax.set(xlim=(0, 10), ylim=(0, 8.6))
    LWc = 0.7
    hx = (3.3, 5.6, 7.9)
    for j, (x, lab) in enumerate(zip(hx, ("A", "A", "B"))):
        closed = j == 0
        ax.add_patch(Rectangle((x - 0.55, 4.4), 1.1, 2.0, fc="white", ec=G2 if closed else K, lw=LWc,
                               ls=(0, (2, 1.5)) if closed else "-"))
        ax.text(x, 5.4, lab, fontsize=6.5, ha="center", va="center", color=G2 if closed else K)
        ax.plot([x, x], [4.4, 4.1], color=G2 if closed else K, lw=LWc)
        ax.add_patch(Rectangle((x - 0.25, 3.45), 0.5, 0.65, fc="white" if closed else RED, ec=G2 if closed else RED, lw=0.6))
        ax.plot([x, x], [3.45, 3.0], color=G2 if closed else K, lw=LWc)
    ax.plot([hx[0], hx[-1]], [3.0, 3.0], color=K, lw=LWc)
    ax.annotate("", xy=(5.6, 2.35), xytext=(5.6, 3.0), arrowprops=dict(arrowstyle="-|>", color=K, lw=LWc, mutation_scale=4.5, shrinkA=0, shrinkB=0))
    ax.add_patch(Polygon([(3.8, 2.35), (7.4, 2.35), (6.2, 1.25), (5.0, 1.25)], closed=True, fc="white", ec=K, lw=LWc))
    ax.text(5.6, 1.8, "refit", fontsize=5.0, ha="center", va="center", color=G1)
    ax.add_patch(FancyArrowPatch((3.3, 6.55), (5.55, 6.55), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>",
                                 mutation_scale=5, color=RED, lw=0.8))
    ax.text(4.45, 8.15, "the copy takes over", fontsize=5.2, color=RED, ha="center", va="center")
    ax.text(0.05, 5.4, "copy\nscore 0", fontsize=5.2, color=G1, ha="left", va="center")
    ax.text(7.9, 6.95, "unique, kept", fontsize=5.2, color=K, ha="center", va="center")
    title(ax, "b", "Collateral value")
elif BMODE == "states":
    # ------------------------------------------------------------ b  head states: a head regresses gradually
    ax = fig.add_subplot(gs[0, 1]); ax.axis("off"); ax.set(xlim=(0, 10), ylim=(0, 8.6))
    LWs, cx, bw, bh = 0.7, 3.4, 4.6, 2.05
    rows = ((7.0, "open", r"$g=1$", RED, "-", "#f6dcdf"), (4.2, "closing", r"$g$ fades", RED, "-", "white"),
            (1.4, "closed", r"$g=0$", G2, (0, (2, 1.5)), "white"))
    for y, name, sub, ec, ls, fc in rows:
        ax.add_patch(Rectangle((cx - bw / 2, y - bh / 2), bw, bh, fc=fc, ec=ec, lw=LWs, ls=ls))
        ax.text(cx, y + 0.42, name, fontsize=6.2, ha="center", va="center", color=K if name != "closed" else G1)
        ax.text(cx, y - 0.5, sub, fontsize=5.2, ha="center", va="center", color=G1)
    for (y0, y1), lab in (((7.0, 4.2), r"value $<\kappa$"), ((4.2, 1.4), r"$\tau$ steps")):
        ax.annotate("", xy=(cx, y1 + bh / 2), xytext=(cx, y0 - bh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=K, lw=0.9, mutation_scale=5.5, shrinkA=0, shrinkB=0))
        ax.text(cx + 0.25, (y0 + y1) / 2, lab, fontsize=5.2, ha="left", va="center", color=K)
    xr = cx + bw / 2 + 1.1
    ax.plot([cx + bw / 2, xr, xr], [1.4, 1.4, 7.0], color=G1, lw=0.8)
    ax.annotate("", xy=(cx + bw / 2, 7.0), xytext=(xr, 7.0),
                arrowprops=dict(arrowstyle="-|>", color=G1, lw=0.8, mutation_scale=5.5, shrinkA=0, shrinkB=0))
    ax.text(xr + 0.2, 4.2, "reopen if\ngain " + r"$>2\kappa$", fontsize=5.2, ha="left", va="center", color=G1)
    title(ax, "b", "A head regresses gradually")
if GPT2:
    # ------------------------------------------------------------ b  GPT-2 small after the rule, as a pruned tree
    R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb"))
         for s in range(5)]
    times = {}
    for r_ in R:
        for h in map(tuple, r_["kept"]):
            times[h] = times.get(h, 0) + 1
    state = lambda l, h: "kept" if times.get((l, h)) == len(R) else "some" if (l, h) in times else "closed"
    PINK = "#e8a5a5"
    # drawn like panel a: the residual stream is the trunk, from the tokens (bottom) to the output (top); each
    # layer sends a branch up-left (heads 0-5) and up-right (6-11), and each head is a curved twig on it
    ax = fig.add_subplot(gs[0, 1]); ax.axis("off"); ax.set(xlim=(-3.15, 2.75), ylim=(-0.9, 13.4))
    ax.plot([0, 0], [-0.6, 12.2], color=RED, lw=2.6, solid_capstyle="round", zorder=2)
    ang = np.radians(35)
    for l in range(12):
        for side, hs in ((-1, range(5, -1, -1)), (1, range(6, 12))):
            at = lambda i: (side * (0.35 + 0.42 * i) * np.cos(ang), l + (0.35 + 0.42 * i) * np.sin(ang))
            sts = [state(l, h) for h in hs]
            far = max([i for i, s_ in enumerate(sts) if s_ != "closed"], default=-1)
            ax.plot([0, at(5)[0]], [l, at(5)[1]], color=G2, lw=0.35, ls=(0, (1.0, 1.0)), zorder=1)
            if far >= 0:
                ax.plot([0, at(far)[0]], [l, at(far)[1]], color=RED, lw=1.0, solid_capstyle="round", zorder=2)
            for i, s_ in enumerate(sts):
                bx, by = at(i)
                tx, ty = bx + side * 0.18, by + 0.38
                mx, my = (bx + tx) / 2, (by + ty) / 2                      # straight twig
                t_ = np.linspace(0, 1, 16)
                xs = (1 - t_) ** 2 * bx + 2 * (1 - t_) * t_ * mx + t_ ** 2 * tx
                ys = (1 - t_) ** 2 * by + 2 * (1 - t_) * t_ * my + t_ ** 2 * ty
                on = s_ != "closed"
                ax.plot(xs, ys, color=RED if s_ == "kept" else PINK if on else G2, lw=0.9 if on else 0.3,
                        ls="-" if on else (0, (1.0, 1.0)), solid_capstyle="round", zorder=3 if on else 1)
                if on:
                    ax.scatter(tx, ty, s=3.5, color=RED if s_ == "kept" else PINK, lw=0, zorder=4)
    n_all = sum(1 for c in times.values() if c == len(R))
    ax.text(0.35, -0.75, "tokens", fontsize=5.0, color=G1, ha="left", va="center")
    ax.text(-3.15, 11.2, "L11", fontsize=4.8, color=G1, ha="left", va="center")
    ax.text(-3.15, 0.2, "L0", fontsize=4.8, color=G1, ha="left", va="center")
    title(ax, "b", f"GPT-2 small: {n_all} of 144 kept")

# ---------------------------------------------------------------- b  attention heads, architecture style
ax = fig.add_subplot(gs[0, 1]) if not (GPT2 or BMODE) else None
if GPT2 or BMODE:
    ax = fig.add_axes([0, 0, 0.01, 0.01]); ax.set_visible(False)             # the schematic is drawn off-figure
ax.axis("off"); ax.set(xlim=(0, 10), ylim=(0, 8.6))
LW = 0.7


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=K, lw=LW, mutation_scale=4.5, shrinkA=0, shrinkB=0))


xs = np.linspace(1.4, 8.6, 8)
OPEN = {0, 2, 3, 6}
arrow(5.0, 8.4, 5.0, 7.55)
ax.plot([xs[0], xs[-1]], [7.55, 7.55], color=K, lw=LW)
for i, x in enumerate(xs):
    on = i in OPEN
    arrow(x, 7.55, x, 7.0)
    ax.add_patch(Rectangle((x - 0.32, 5.0), 0.64, 2.0, fc="white", ec=K if on else G2, lw=LW,
                           ls="-" if on else (0, (2, 1.5))))
    ax.plot([x, x], [5.0, 4.6], color=K if on else G2, lw=LW)
    ax.add_patch(Rectangle((x - 0.2, 3.95), 0.4, 0.65, fc=RED if on else "white", ec=RED if on else G2, lw=0.6))
    ax.plot([x, x], [3.95, 3.45], color=K if on else G2, lw=LW)
ax.plot([xs[0], xs[-1]], [3.45, 3.45], color=K, lw=LW)
arrow(5.0, 3.45, 5.0, 2.75)
ax.add_patch(Polygon([(2.6, 2.75), (7.4, 2.75), (5.7, 1.45), (4.3, 1.45)], closed=True, fc="white", ec=K, lw=LW))
arrow(5.0, 1.45, 5.0, 0.6)
ax.text(9.15, 6.0, "heads", fontsize=5.2, color=G1, ha="left", va="center")
ax.text(9.15, 4.27, "valves", fontsize=5.2, color=RED, ha="left", va="center")
ax.text(7.7, 2.1, "read-out", fontsize=5.2, color=G1, ha="left", va="center")
if not (GPT2 or BMODE):
    title(ax, "b", "Attention heads")

# ---------------------------------------------------------------- c  Murray's law
ax = fig.add_subplot(gs[1, 0])
r = np.linspace(0.55, 2.4, 200)
work, up = 1 / r ** 4, 0.5 * r ** 2
ax.plot(r, work, color=G1, lw=0.8)
ax.plot(r, up, color=G1, lw=0.8, ls=(0, (3, 2)))
ax.plot(r, work + up, color=RED, lw=1.3)
i = np.argmin(work + up)
ax.plot(r[i], (work + up)[i], "o", color=RED, ms=3.5)
ax.text(1.0, 3.8, "pumping work", fontsize=5.3, color=G1, va="top")
ax.text(2.42, 1.35, "upkeep", fontsize=5.3, color=G1, ha="right", va="top")
ax.text(r[i] + 0.1, (work + up)[i] - 0.45, "best width", fontsize=5.3, color=RED, va="top")
ax.set(xlim=(0.5, 2.45), ylim=(0, 4), xticks=[], yticks=[], xlabel="vessel width", ylabel="cost")
title(ax, "c", "Murray's law")

# ---------------------------------------------------------------- d  heads
ax = fig.add_subplot(gs[1, 1])
k = np.arange(0, 13)
loss, upk = 0.06 + 0.94 * np.maximum(0, 1 - k / 4), 0.06 * k
tot = loss + upk
ax.plot(k, loss, color=G1, lw=0.8)
ax.plot(k, upk, color=G1, lw=0.8, ls=(0, (3, 2)))
ax.plot(k, tot, color=RED, lw=1.3)
for a in range(12, 4, -1):
    ax.add_patch(FancyArrowPatch((a, tot[a] + 0.08), (a - 1, tot[a - 1] + 0.08), arrowstyle="-|>",
                                 mutation_scale=4.5, color=K, lw=0.5))
ax.plot(4, tot[4], "o", color=RED, ms=3.5)
ax.text(12.3, tot[12] + 0.16, "all heads", fontsize=5.3, ha="right")
ax.text(4.5, 0.18, "heads needed", fontsize=5.3, color=RED, ha="left", va="center")
ax.text(2.4, 0.3, "loss", fontsize=5.3, color=G1, ha="right")
ax.text(12.4, 0.5, "upkeep", fontsize=5.3, color=G1, ha="right", va="top")
ax.set(xlim=(-0.3, 12.6), ylim=(-0.05, 1.25), xticks=[0, 4, 8, 12], yticks=[], xlabel="kept heads", ylabel="cost")
title(ax, "d", "Our method")

def align_titles(fig):
    """Start every panel title (and its letter) at the panel's left edge, axis labels included, so panel
    letters line up down the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for a in fig.axes:
        t = a._left_title
        if not a.get_visible() or not t.get_text():
            continue
        t.set_visible(False)
        x0 = a.get_tightbbox(r).x0
        t.set_visible(True)
        t.set_x((x0 - a.bbox.x0) / a.bbox.width)


align_titles(fig)

out = os.path.join(ROOT, "paper", "neuroai", f"fig_hero_{BMODE}" if BMODE else "fig_hero_gpt2" if GPT2 else "fig_hero")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out)
