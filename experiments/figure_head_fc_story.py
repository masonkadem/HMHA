"""Functional connectivity of the heads the rule keeps in GPT-2 small on IOI (exploratory direction; predictions for
prompt seed 1 written after seed 0: results/gpt2_head_fc/predictions_round3.md). Plain correlations only.
  a  correlation between the 19 kept heads across prompts, grouped by the role Wang et al. (2023) gave them
  b  'task map': each head coloured by the correlation of its activity with the logit difference; kept heads outlined
  c  remove one kept head (replace it by its mean output): change in every later head's activity, against how much
     that head co-activated with the removed one. Each dot is one pair.
  d  mean co-activation of heads that drop and of heads that rise by more than 0.3 SD, on both prompt sets

  python experiments/figure_head_fc_story.py  ->  figures/head_fc_story.png (and .pdf)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SEED, T = 1, 0.3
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
ORDER = list(WANG) + ["outside circuit"]
SHORT = {"previous token": "prev.", "duplicate token": "dup.", "induction": "induction", "S-inhibition": "S-inhib.",
         "name movers": "name movers", "backup name movers": "backup NM", "outside circuit": "other"}
role = lambda h: ROLE.get(h, "outside circuit")
idx = lambda h: h[0] * 12 + h[1]

D = {s: np.load(os.path.join(ROOT, "results", "gpt2_head_fc", f"round3_s{s}.npz")) for s in (0, 1)}
d = D[SEED]
kept = sorted((tuple(k) for k in d["kept"]), key=lambda h: (ORDER.index(role(h)), h))
C, task_r, shift = d["C"], d["task_r"], d["shift"]
kept_rows = [tuple(k) for k in d["kept"]]                     # row order of 'shift'

fig = plt.figure(figsize=(6.2, 4.6))
rows = fig.add_gridspec(2, 1, hspace=0.45)
top = rows[0].subgridspec(1, 2, wspace=0.45)
bot = rows[1].subgridspec(1, 2, width_ratios=[1.6, 0.8], wspace=0.45)
gs = [top[0], top[1], bot[0], bot[1]]

# ---------------------------------------------------------------- a  kept-head matrix
ax = fig.add_subplot(gs[0])
M = np.array([[C[idx(a), idx(b)] for b in kept] for a in kept]); np.fill_diagonal(M, np.nan)
im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
s0 = 0
for r_ in ORDER:
    n = sum(role(h) == r_ for h in kept)
    if n:
        ax.add_patch(Rectangle((s0 - 0.5, s0 - 0.5), n, n, fill=False, ec=K, lw=0.6))
        ax.text(-0.9, s0 + (n - 1) / 2, SHORT[r_], ha="right", va="center", fontsize=5.0)
        s0 += n
ax.set(xticks=[], yticks=[])
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.ax.tick_params(labelsize=5)
title(ax, "a", "Kept heads co-activate by role")

# ---------------------------------------------------------------- b  task map
ax = fig.add_subplot(gs[1])
im = ax.imshow(task_r.reshape(12, 12), cmap="RdBu_r", vmin=-0.5, vmax=0.5, interpolation="nearest")
for l, h in kept:
    ax.add_patch(Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, ec=K, lw=0.8))
ax.set(xticks=[0, 11], yticks=[0, 11], xlabel="head", ylabel="layer")
ax.tick_params(length=0, labelsize=5.5)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.ax.tick_params(labelsize=5)
cb.set_label("r with correct-name margin", fontsize=5.5)
title(ax, "b", "Activity tracks the task (boxes: kept)")

# ---------------------------------------------------------------- c  remove a kept head: who drops, who rises
ax = fig.add_subplot(gs[2])
xs, ys = [], []
for i, (l, h) in enumerate(kept_rows):
    for j in range(144):
        if j // 12 > l:
            xs.append(C[idx((l, h)), j]); ys.append(shift[i, j])
xs, ys = np.array(xs), np.array(ys)
col = np.where(ys < -T, RED, np.where(ys > T, BLUE, G2))
ax.scatter(xs, ys, s=2.5, c=col, lw=0, alpha=0.8)
ax.axhline(0, color=G1, lw=0.4)
ax.set(xlabel="co-activation with the removed head (r)", ylabel="activity change (SD)", ylim=(-1.4, 1.2))
ax.text(0.98, 0.05, "partners drop", color=RED, fontsize=5.6, ha="right", transform=ax.transAxes)
ax.text(0.98, 0.93, "quiet backups rise", color=BLUE, fontsize=5.6, ha="right", va="top", transform=ax.transAxes)
title(ax, "c", "Remove one kept head")

# ---------------------------------------------------------------- d  both prompt sets
ax = fig.add_subplot(gs[3])
for k, s in enumerate((0, 1)):
    dd = D[s]; kr = [tuple(x) for x in dd["kept"]]
    drop, rise = [], []
    for i, (l, h) in enumerate(kr):
        for j in range(144):
            if j // 12 > l:
                v = dd["shift"][i, j]
                (drop if v < -T else rise if v > T else []).append(dd["C"][idx((l, h)), j])
    for m, (vals, c) in enumerate(((drop, RED), (rise, BLUE))):
        ax.bar(m * 1.0 + (k - 0.5) * 0.38, np.mean(vals), width=0.34, color=c, alpha=0.55 if s == 0 else 1.0, lw=0)
ax.axhline(0, color=G1, lw=0.4)
ax.set(xticks=[0, 1], ylim=(-0.05, 0.3), yticks=[0, 0.1, 0.2, 0.3], ylabel="mean co-activation r")
ax.set_xticklabels(["drop", "rise"])
ax.text(0.5, 0.29, "light: seed 0\ndark: seed 1", fontsize=5.0, color=G1, ha="center", va="top")
title(ax, "d", "Both prompt sets")

out = os.path.join(ROOT, "figures", "head_fc_story")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out)
