"""Head functional connectivity in GPT-2 small on IOI, round 2 (exploratory direction; predictions for seed 1 in
results/gpt2_head_fc/predictions_round2.md, written after seed 0 and before seed 1 ran).
  a  co-activation of the 26 published-circuit heads plus heads the rule keeps outside it, ordered by role
     (seed 1, the confirmation prompts)
  b  role gap: same-role minus different-role co-activation among the kept heads, against shuffled roles
  c  roles recovered without labels: ARI of clustering by co-activation, against shuffled roles
  d  modularity of the kept heads, full model and with only the kept heads open

  python experiments/figure_head_fc2.py  ->  figures/head_fc2.png (and .pdf)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gpt2_head_fc2 import WANG, ROLE, idx, role_gap, ari_stat

RED, BLUE, K, G1, G2 = "#b2182b", "#2166ac", "#111111", "#6b6b6b", "#bdbdbd"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.titlesize": 7.2, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.dpi": 400, "pdf.fonttype": 42})
title = lambda ax, l, t: ax.set_title(rf"$\mathbf{{{l}}}$   {t}", pad=4)
D_ = os.path.join(ROOT, "results", "gpt2_head_fc")
S = {s: json.load(open(os.path.join(D_, f"round2_s{s}.json"))) for s in (0, 1)}
C = {s: np.load(os.path.join(D_, f"C_full_s{s}.npy")) for s in (0, 1)}
kept = [tuple(h) for h in S[1]["kept"]]
kl = [ROLE.get(h, f"outside {h}") for h in kept]
circ = sorted(ROLE); cl = [ROLE[h] for h in circ]
rng = np.random.default_rng(7)

fig = plt.figure(figsize=(7.0, 2.55))
gs = fig.add_gridspec(1, 4, width_ratios=[2.0, 1, 1, 0.75], wspace=0.5)

# ---------------------------------------------------------------- a  role-ordered matrix
ax = fig.add_subplot(gs[0])
heads = [h for r in WANG for h in sorted(WANG[r])] + [h for h in kept if h not in ROLE]
M = np.array([[C[1][idx(a), idx(b)] for b in heads] for a in heads]); np.fill_diagonal(M, np.nan)
im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
edges = np.cumsum([len(WANG[r]) for r in WANG])
for e in edges[:-1]:
    ax.axhline(e - 0.5, color="white", lw=0.8); ax.axvline(e - 0.5, color="white", lw=0.8)
ax.set(xticks=[], yticks=[(a + b) / 2 - 0.5 for a, b in zip(np.r_[0, edges[:-1]], edges)])
short = {"previous token": "prev. token", "duplicate token": "duplicate", "induction": "induction",
         "S-inhibition": "S-inhib.", "name movers": "name mov.", "backup name movers": "backup NM",
         "negative name movers": "neg. NM"}
ax.set_yticklabels([short[r] for r in WANG], fontsize=5.4)
for i, h in enumerate(heads):
    if h in kept:
        ax.plot(len(heads) - 0.1, i, ">", ms=2.2, color=RED, clip_on=False)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.06); cb.ax.tick_params(labelsize=5); cb.set_label("co-activation r", fontsize=5.5)
title(ax, "a", "Circuit heads, by role")
ax.text(len(heads) + 0.8, -1.5, "kept", fontsize=5, color=RED, ha="center")


def null_panel(ax, letter, name, stat, heads_, labels, key, n):
    null = np.array([stat(C[1], heads_, list(rng.permutation(labels))) for _ in range(n)])
    ax.hist(null, bins=30, color=G2, lw=0)
    for s, mk in ((0, "o"), (1, "D")):
        v = S[s][key]["obs"] if key == "role_gap" else S[s][key]["ari"]
        ax.axvline(v, color=RED if s == 1 else K, lw=0.9, ls="-" if s == 1 else "--")
    v1 = S[1][key]["obs"] if key == "role_gap" else S[1][key]["ari"]
    p = S[1][key]["p"]
    ax.text(v1 - 0.01, ax.get_ylim()[1] * 0.97, "seed 1\n" + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}"),
            color=RED, fontsize=5.2, va="top", ha="right")
    ax.set(xlabel=name, yticks=[])
    ax.spines["left"].set_visible(False)


ax = fig.add_subplot(gs[1])
null_panel(ax, "b", "same role minus different role (r)", role_gap, kept, kl, "role_gap", 3000)
title(ax, "b", "Same role, co-active")
ax = fig.add_subplot(gs[2])
null_panel(ax, "c", "adjusted Rand index", ari_stat, circ, cl, "roles_unsupervised", 400)
title(ax, "c", "Roles without labels")
fig.text(0.40, -0.06, "grey: role labels shuffled;  dashed: seed 0 (exploration);  red: seed 1 (predicted beforehand)",
         fontsize=5.3, color=G1)

# ---------------------------------------------------------------- d  modularity full vs pruned
ax = fig.add_subplot(gs[3])
for j, s in enumerate((0, 1)):
    m = S[s]["modularity"]
    ax.plot([0, 1], [m["full"], m["pruned"]], color=RED if s else K, lw=0.9, ls="-" if s else "--", marker="o", ms=3)
ax.set(xlim=(-0.4, 1.4), xticks=[0, 1], ylim=(0, 0.3), yticks=[0, 0.1, 0.2, 0.3], ylabel="modularity Q (roles)")
ax.set_xticklabels(["full", "pruned"])
title(ax, "d", "Pruned: less modular")

out = os.path.join(ROOT, "figures", "head_fc2")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out)
