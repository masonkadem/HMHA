"""Table 1 of the NeuroAI paper as a one-column graphic, in the style of fig_main panel c: method, head score,
whether it prunes during training, what sets the size, and the two results on the same 30 retrieval runs.
  python experiments/figure_methods_table.py  ->  paper/neuroai/fig_methods.pdf (and .png)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(HERE))
exec(src)                                  # RUNS, RULE, score(), colors, rcParams from the Figure 2 script

ROWS = [  # name, score line 1, score line 2, during training, size set by, result key (None: not run here)
    ("Ours", r"$\mathrm{min}_W\, L_{-h} - \mathrm{min}_W\, L$", "loss, others re-fitted", True, "task", RULE),
    None, ("Published methods",),
    ("ZipLM-style", "same score", "once, after training", True, "target",
     {**RULE, "oneshot": 1, "budget_hold_frac": 0.3}),
    ("Michel et al.", r"$|\partial L / \partial g_h|$", "gate gradient", False, "target", dict(supply="prune")),
    ("Voita, weak", r"$L + \lambda \Sigma_h P(g_h \neq 0)$", "$L_0$ gate", True, "penalty",
     dict(supply="l0", budget_hold_frac=0.1, l0_lambda=0.05)),
    ("Voita, strong", "same, larger $\lambda$", "", True, "penalty", dict(supply="l0", budget_hold_frac=0.1, l0_lambda=1.0)),
    ("CHG", "learned gate", "", False, "penalty", None),
    ("ACDC", "edge patching", "", False, "threshold", None),
    None, ("Our rule, one part removed",),
    ("no fade", "same score", "heads close at once", True, "", {**RULE, "taper": 0}),
    ("no re-fit", r"$L_{-h}(W) - L(W)$", "loss, others fixed", True, "", {**RULE, "local_value": "ablate"}),
    ("random head", "random choice", "", True, "", {**RULE, "local_value": "random"}),
]

FS = 6.8
fig = plt.figure(figsize=(3.35, 3.2))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set(xlim=(0, 1), ylim=(0, 1))
X = dict(method=0.01, score=0.235, train=0.635, size=0.74, bars=0.82)
BW = 0.085
top, dy = 0.90, 0.064
for key, name in (("method", "Method"), ("score", "Head score"), ("train", "During\ntraining"), ("size", "Size\nset by")):
    ax.text(X[key], top + 0.015, name, fontsize=FS, fontweight="bold", va="bottom",
            ha="left" if key in ("method", "score") else "center")
from matplotlib.patches import Rectangle
for j, (c, lab) in enumerate(((K, "exact count"), (G2, "stayed solved"))):
    ax.add_patch(Rectangle((X["bars"], top + 0.055 - 0.04 * j), 0.025, 0.022, color=c, lw=0))
    ax.text(X["bars"] + 0.035, top + 0.066 - 0.04 * j, lab, fontsize=FS - 0.4, fontweight="bold", va="center")
ax.plot([0.01, 0.99], [top, top], color=K, lw=0.6)
y = top - 0.04
for row in ROWS:
    if row is None:
        ax.plot([0.01, 0.99], [y + 0.012, y + 0.012], color=G3, lw=0.5); y -= 0.012; continue
    if len(row) == 1:
        ax.text(X["method"], y - 0.005, row[0], fontsize=FS - 0.3, color=G1, va="center"); y -= 0.045; continue
    name, s1, s2, train, size, kw = row
    ours = name == "Ours"
    c = RED if ours else K
    if ours:
        ax.add_patch(Rectangle((0.005, y - 0.045), 0.99, 0.078, color="#f8e9e9", lw=0, zorder=0))
    ax.text(X["method"], y - 0.005, name, fontsize=FS + 0.2, color=c, va="center")
    if s2:
        ax.text(X["score"], y + 0.008, s1, fontsize=FS, color=c, va="center")
        ax.text(X["score"], y - 0.022, s2, fontsize=FS - 0.8, color=RED if ours else G1, va="center")
    else:
        ax.text(X["score"], y - 0.005, s1, fontsize=FS, color=c, va="center")
    if size:
        ax.plot(X["train"], y - 0.005, "o" if train else "_", color=c if train else G2, ms=3 if train else 5, mew=0.8)
        ax.text(X["size"], y - 0.005, size, fontsize=FS, color=c, va="center", ha="center",
                fontweight="bold" if ours else "normal")
    if kw is None:
        ax.text(X["bars"], y - 0.005, "not run", fontsize=FS - 0.8, color=G1, va="center")
    else:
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
