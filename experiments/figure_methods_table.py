"""Table 1 of the NeuroAI paper as a one-column graphic: method, whether it re-fits others, fades closures,
acts during training, how stopping is set, and the two results on the same 30 retrieval runs.
  python experiments/figure_methods_table.py  ->  paper/neuroai/fig_methods.pdf (and .png)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(HERE))
exec(src)                                  # RUNS, RULE, score(), colors, rcParams from the Figure 2 script

ROWS = [  # name, subtitle, refit, fade, during training, stops by, result key
    ("Ours", "collateral value + fade", True, True, True, "upkeep", RULE),
    None, ("Published methods",),
    ("ZipLM-style", "once, after training", True, False, False, "upkeep",
     {**RULE, "oneshot": 1, "budget_hold_frac": 0.3}),
    ("Michel et al.", r"gate gradient $|\partial L / \partial g_h|$", False, False, False, "loss bar", dict(supply="prune")),
    ("Voita, weak", r"$L_0$ gate, small $\lambda$", False, False, True, "penalty",
     dict(supply="l0", budget_hold_frac=0.1, l0_lambda=0.05)),
    ("Voita, strong", r"$L_0$ gate, larger $\lambda$", False, False, True, "penalty",
     dict(supply="l0", budget_hold_frac=0.1, l0_lambda=1.0)),
    None, ("Ablations of our method",),
    ("no fade", "heads close at once", True, False, True, "upkeep", {**RULE, "taper": 0}),
    ("no refit", "others fixed when scored", False, True, True, "upkeep", {**RULE, "local_value": "ablate"}),
    ("random head", "closes a random head", True, True, True, "upkeep", {**RULE, "local_value": "random"}),
]

FS = 6.7
fig = plt.figure(figsize=(3.35, 2.78))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set(xlim=(0, 1), ylim=(0, 1))
X = dict(method=0.01, refit=0.39, fade=0.48, train=0.58, size=0.695, bars=0.795)
BW = 0.085
top, dy = 0.89, 0.074
for key, name in (("method", "Method"), ("refit", "Refit"), ("fade", "Fade"),
                  ("train", "During\ntraining"), ("size", "Stops\nby")):
    ax.text(X[key], top + 0.015, name, fontsize=FS, fontweight="bold", va="bottom",
            ha="left" if key == "method" else "center")
from matplotlib.patches import Rectangle
for j, (c, lab) in enumerate(((K, "exact count"), (G2, "stayed solved"))):
    ax.add_patch(Rectangle((X["bars"], top + 0.055 - 0.04 * j), 0.025, 0.022, color=c, lw=0))
    ax.text(X["bars"] + 0.032, top + 0.066 - 0.04 * j, lab, fontsize=FS - 0.5, fontweight="bold", va="center")
ax.plot([0.01, 0.99], [top, top], color=K, lw=0.6)
y = top - 0.04
for row in ROWS:
    if row is None:
        ax.plot([0.01, 0.99], [y + 0.014, y + 0.014], color=G3, lw=0.5); y -= 0.014; continue
    if len(row) == 1:
        ax.text(X["method"], y - 0.002, row[0], fontsize=FS - 0.3, color=G1, va="center"); y -= 0.052; continue
    name, sub, refit, fade, train, size, kw = row
    ours = name == "Ours"
    c = RED if ours else K
    if ours:
        ax.add_patch(Rectangle((0.005, y - 0.045), 0.99, 0.078, color="#f8e9e9", lw=0, zorder=0))
    if sub:
        ax.text(X["method"], y + 0.009, name, fontsize=FS + 0.2, color=c,
                fontweight="bold" if ours else "normal", va="center")
        ax.text(X["method"], y - 0.021, sub, fontsize=FS - 1.0, color=RED if ours else G1, va="center")
    else:
        ax.text(X["method"], y - 0.005, name, fontsize=FS + 0.2, color=c, va="center")
    for key, flag in (("refit", refit), ("fade", fade), ("train", train)):
        ax.plot(X[key], y - 0.005, "o" if flag else "_",
                color=(RED if ours else K) if flag else G2, ms=3.2 if flag else 5, mew=0.8)
    ax.text(X["size"], y - 0.005, size, fontsize=FS - 0.2, color=c, va="center", ha="center",
            fontweight="bold" if ours else "normal")
    ex, ok, n = score(kw)
    for j, (v, col) in enumerate(((ex, RED if ours else K), (ok, PINK if ours else G2))):
        yy = y + 0.006 - 0.025 * j
        ax.add_patch(Rectangle((X["bars"], yy - 0.009), BW, 0.018, facecolor="white", edgecolor=G3, lw=0.4))
        ax.add_patch(Rectangle((X["bars"], yy - 0.009), BW * v / n, 0.018, color=col, lw=0))
        ax.text(X["bars"] + BW + 0.012, yy, f"{v}/{n}", fontsize=FS - 0.6, color=c, va="center")
    print(name, ex, ok, n)
    y -= dy
ax.plot([0.01, 0.99], [y + 0.025, y + 0.025], color=K, lw=0.6)
ax.text(0.01, y - 0.005, r"30 retrieval runs, needing 2, 4 or 8 heads.   ● yes   – no",
        fontsize=FS - 0.6, color=G1, va="center")
out = os.path.join(HERE, "..", "paper", "neuroai", "fig_methods")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", pad_inches=0.01, facecolor="white")
print("wrote", out + ".pdf")
