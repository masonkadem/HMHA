"""GPT-2 small after the rule, drawn as a pruned tree: candidate panels for Figure 1 (b) or a wide strip.

Every mark is data: the trunk is the residual stream, each layer branches into its 12 heads, and a head is red
if the rule keeps it on IOI in all 5 seeds at the lowest upkeep (results/gpt2_ioi_wang), pink if in some seeds,
and a thin grey twig if closed. No edges between heads are drawn.

  python experiments/figure_pruned_gpt2.py  ->  paper/neuroai/fig_pruned_gpt2_options.png
                                                  paper/neuroai/fig_pruned_gpt2_vertical.pdf, _horizontal.pdf
"""
import os, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, PINK, K, G1, G2 = "#b2182b", "#e8a5a5", "#111111", "#6b6b6b", "#bdbdbd"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.titlesize": 7.5, "axes.titlelocation": "left",
                     "savefig.dpi": 450, "pdf.fonttype": 42})

R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
times = {}
for r in R:
    for h in map(tuple, r["kept"]):
        times[h] = times.get(h, 0) + 1
kept = {h for h, c in times.items() if c == len(R)}
some = {h for h, c in times.items() if c < len(R)}
state = lambda l, h: "kept" if (l, h) in kept else "some" if (l, h) in some else "closed"
STYLE = {"kept": (RED, 1.5, "-", 9), "some": (PINK, 1.5, "-", 9), "closed": (G2, 0.45, (0, (1.2, 1.0)), 1.5)}


def tree(ax, horizontal=False):
    """Trunk along one axis; layer l branches at position l, heads 0-5 on one side, 6-11 on the other."""
    P = (lambda a, b: (b, -a)) if not horizontal else (lambda a, b: (a, b))   # (along trunk, across) -> (x, y)
    ax.axis("off")
    ax.plot(*zip(P(-0.7, 0), P(11.7, 0)), color=RED, lw=3.2, solid_capstyle="round", zorder=2)
    for l in range(12):
        for side in (-1, 1):
            hs = range(6) if side < 0 else range(6, 12)
            reach = [abs(side * (0.9 + (h % 6 if side > 0 else 5 - h % 6) * 0.42)) for h in hs]
            live = [r_ for h, r_ in zip(hs, reach) if state(l, h) != "closed"]
            ax.plot(*zip(P(l, 0), P(l, side * max(reach))), color=G2, lw=0.45, ls=(0, (1.2, 1.0)), zorder=1)
            if live:
                ax.plot(*zip(P(l, 0), P(l, side * max(live))), color=RED, lw=1.3, solid_capstyle="round", zorder=2)
            for h, r_ in zip(hs, reach):
                c, lw, ls, s = STYLE[state(l, h)]
                ax.plot(*zip(P(l, side * r_), P(l + 0.32, side * r_)), color=c, lw=lw, ls=ls, zorder=2,
                        solid_capstyle="round")
                ax.scatter(*P(l + 0.36, side * r_), s=s, color=c, lw=0, zorder=3)
    return P


fig = plt.figure(figsize=(7.0, 2.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.9], wspace=0.15)

# ---------------------------------------------------------------- option 1: vertical, Figure 1 panel size
ax = fig.add_subplot(gs[0])
P = tree(ax)
ax.text(*P(-1.2, 0), "tokens", ha="center", va="bottom", fontsize=5.8)
ax.text(*P(12.25, 0), "next token", ha="center", va="top", fontsize=5.8)
for l in (0, 11):
    ax.text(*P(l + 0.1, -3.55), f"layer {l}", ha="right", va="center", fontsize=5.2, color=G1)
ax.text(*P(5.5, 3.25), f"{len(kept)} of 144\nheads kept", ha="left", va="center", fontsize=6, color=RED)
ax.set_title(r"$\mathbf{b}$   GPT-2 small, pruned", pad=2)

# ---------------------------------------------------------------- option 2: horizontal strip
ax = fig.add_subplot(gs[1])
P = tree(ax, horizontal=True)
ax.text(*P(-1.0, 0), "tokens", ha="right", va="center", fontsize=5.8)
ax.text(*P(12.0, 0), "next\ntoken", ha="left", va="center", fontsize=5.8)
for l in (0, 5, 11):
    ax.text(*P(l, -3.25), f"L{l}", ha="center", va="top", fontsize=5.2, color=G1)
ax.text(*P(11.9, 3.0), f"{len(kept)} of 144 heads kept", ha="right", va="bottom", fontsize=6, color=RED)
ax.set_title("Option 2: horizontal strip", pad=2)

out = os.path.join(ROOT, "paper", "neuroai", "fig_pruned_gpt2_options")
fig.savefig(out + ".png", bbox_inches="tight", facecolor="white")
for name, horiz, size in (("vertical", False, (1.6, 1.9)), ("horizontal", True, (3.35, 1.2))):
    f, a = plt.subplots(figsize=size)
    tree(a, horizontal=horiz)
    f.savefig(os.path.join(ROOT, "paper", "neuroai", f"fig_pruned_gpt2_{name}.pdf"), bbox_inches="tight", facecolor="white")
print("wrote", out + ".png", "| kept", len(kept), "some", len(some))
