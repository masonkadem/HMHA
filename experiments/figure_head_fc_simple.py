"""Functional connectivity of the heads the rule keeps in GPT-2 small, simplest version (exploratory, not in the paper).
Activity table from experiments/gpt2_head_fc_simple.py (1500 held-out IOI prompts x 144 heads, size of each head's
write at the final token); connectivity = plain correlation between heads, no clean-up.
  a  each dot is one prompt: activity of two kept heads with the same role (the most correlated such pair), and of
     the first of them against a kept head with a different role (the pair closest to r = 0)
  b  correlation between the 19 kept heads, grouped by the role Wang et al. (2023) gave them
  c  the same matrix drawn as a network: edges where r > EDGE (red) or r < -EDGE (blue)

  python experiments/figure_head_fc_simple.py  ->  figures/head_fc_simple.png (and .pdf)
"""
import os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SEED, EDGE, N_SHOW = 1, 0.3, 40
RED, BLUE, K, G1, G2 = "#b2182b", "#2166ac", "#111111", "#6b6b6b", "#bdbdbd"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.titlesize": 7.2, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.dpi": 400, "pdf.fonttype": 42})
title = lambda ax, l, t: ax.set_title(rf"$\mathbf{{{l}}}$   {t}", pad=4)

WANG = {"previous token": [(2, 2), (4, 11)], "duplicate token": [(0, 1), (0, 10), (3, 0)],
        "induction": [(5, 5), (5, 8), (5, 9), (6, 9)], "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
        "name movers": [(9, 6), (9, 9), (10, 0)],
        "backup name movers": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
        "negative name movers": [(10, 7), (11, 10)]}
ROLE = {h: r for r, hs in WANG.items() for h in hs}
COL = {"previous token": "#8c6bb1", "duplicate token": "#41ae76", "induction": "#2c7fb8", "S-inhibition": "#f28e2b",
       "name movers": RED, "backup name movers": "#e7298a", "outside circuit": "#9e9e9e"}
SHORT = {"previous token": "prev.", "duplicate token": "dup.", "induction": "induction", "S-inhibition": "S-inhib.",
         "name movers": "name movers", "backup name movers": "backup NM", "outside circuit": "other"}
idx = lambda h: h[0] * 12 + h[1]
role = lambda h: ROLE.get(h, "outside circuit")

A = np.load(os.path.join(ROOT, "results", "gpt2_head_fc", f"activity_s{SEED}.npy"))
C = np.corrcoef(A.T)
R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
t = {}
for r in R:
    for h in map(tuple, r["kept"]):
        t[h] = t.get(h, 0) + 1
kept = sorted((h for h, c in t.items() if c == len(R)), key=lambda h: (list(COL).index(role(h)), h))

fig = plt.figure(figsize=(7.0, 2.45))
gs = fig.add_gridspec(1, 4, width_ratios=[0.62, 0.62, 1.0, 1.05], wspace=0.45)

# ---------------------------------------------------------------- a  one pair with the same role, one without
pr = lambda a, b: C[idx(a), idx(b)]
a_, b_ = max(((a, b) for i, a in enumerate(kept) for b in kept[i + 1:] if role(a) == role(b) and role(a) in WANG),
             key=lambda p: pr(*p))
c_ = min((h for h in kept if role(h) != role(a_)), key=lambda h: abs(pr(a_, h)))
for j, (x, y) in enumerate(((a_, b_), (a_, c_))):
    ax = fig.add_subplot(gs[j])
    ax.scatter(A[:, idx(x)], A[:, idx(y)], s=1.2, color=COL[role(y)], alpha=0.35, lw=0)
    ax.set_xlabel(f"head {x[0]}.{x[1]} ({SHORT[role(x)]})", fontsize=5.6)
    ax.set_ylabel(f"head {y[0]}.{y[1]} ({SHORT[role(y)]})", fontsize=5.6, color=COL[role(y)])
    ax.set(xticks=[], yticks=[])
    ax.text(0.04, 0.96, f"r = {pr(x, y):.2f}", transform=ax.transAxes, fontsize=6, va="top",
            color=RED if pr(x, y) > EDGE else K)
    if j == 0:
        title(ax, "a", "Same role vs. different role")

# ---------------------------------------------------------------- b  matrix of the kept heads
ax = fig.add_subplot(gs[2])
M = np.array([[C[idx(a), idx(b)] for b in kept] for a in kept]); np.fill_diagonal(M, np.nan)
im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
start = 0
for r_ in COL:
    n = sum(role(h) == r_ for h in kept)
    if n:
        ax.add_patch(Rectangle((start - 0.5, start - 0.5), n, n, fill=False, ec=K, lw=0.7))
        ax.text(-1.0, start + (n - 1) / 2, SHORT[r_], ha="right", va="center", fontsize=5.2, color=COL[r_])
        start += n
ax.set(xticks=[], yticks=[])
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.ax.tick_params(labelsize=5); cb.set_label("correlation", fontsize=5.5)
title(ax, "b", f"The {len(kept)} kept heads")

# ---------------------------------------------------------------- c  network
ax = fig.add_subplot(gs[3]); ax.axis("off"); ax.set(xlim=(-1.35, 1.35), ylim=(-1.3, 1.25), aspect="equal")
ang = {h: np.pi / 2 - 2 * np.pi * i / len(kept) for i, h in enumerate(kept)}
P = {h: np.array([np.cos(a), np.sin(a)]) for h, a in ang.items()}
pairs = sorted((abs(C[idx(a), idx(b)]), a, b) for i, a in enumerate(kept) for b in kept[i + 1:])
for w, a, b in pairs:
    if w > EDGE:
        r_ = C[idx(a), idx(b)]
        ax.add_patch(FancyArrowPatch(P[a] * 0.92, P[b] * 0.92, connectionstyle="arc3,rad=0.2", arrowstyle="-",
                                     color=RED if r_ > 0 else BLUE, lw=0.4 + 2.5 * (w - EDGE), alpha=0.8, zorder=1))
for h in kept:
    ax.scatter(*P[h], s=40, color=COL[role(h)], ec="white", lw=0.5, zorder=3)
    ax.text(*(P[h] * 1.17), f"{h[0]}.{h[1]}", ha="center", va="center", fontsize=5.0)
ax.text(1.35, -1.42, f"lines: r > {EDGE} (red), r < −{EDGE} (blue)", fontsize=5.0, color=G1, ha="right")
title(ax, "c", "As a network")

out = os.path.join(ROOT, "figures", "head_fc_simple")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out)
