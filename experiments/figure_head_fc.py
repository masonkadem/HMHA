"""fMRI-style figure of GPT-2 small's heads on IOI (exploratory, not in the paper).
  a  connectivity matrix, 144 x 144 heads ordered by layer (results/gpt2_head_fc); ticks mark the heads the rule
     keeps in all 5 seeds (results/gpt2_ioi_wang)
  b  the kept heads as a network: nodes on a circle grouped by the role Wang et al. (2023) assigned, edges where
     |r| > EDGE (red = rise together, blue = opposite), width by |r|

  python experiments/figure_head_fc.py  ->  figures/head_fc.png
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, BLUE, K, G1, G2 = "#b2182b", "#2166ac", "#111111", "#6b6b6b", "#bdbdbd"
EDGE = 0.3
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "axes.titlesize": 7.5, "axes.titlelocation": "left", "savefig.dpi": 400})

fc = pickle.load(open(os.path.join(ROOT, "results", "gpt2_head_fc", "fc.pkl"), "rb"))
C = fc["C"]
R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
times = {}
for r in R:
    for h in map(tuple, r["kept"]):
        times[h] = times.get(h, 0) + 1
kept = sorted(h for h, c in times.items() if c == len(R))
WANG = {"previous token": [(2, 2), (4, 11)], "duplicate token": [(0, 1), (0, 10), (3, 0)],
        "induction": [(5, 5), (5, 8), (5, 9), (6, 9)], "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
        "name movers": [(9, 6), (9, 9), (10, 0)],
        "backup name movers": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
        "negative name movers": [(10, 7), (11, 10)]}
role = {h: r for r, hs in WANG.items() for h in hs}
ROLE_COL = {"previous token": "#8c6bb1", "duplicate token": "#41ae76", "induction": "#2c7fb8",
            "S-inhibition": "#fe9929", "name movers": RED, "backup name movers": "#e7298a",
            "negative name movers": "#636363", "outside circuit": "#bdbdbd"}
idx = lambda h: h[0] * 12 + h[1]

# ---------------------------------------------------------------- do same-role kept heads co-activate more?
same, diff = [], []
for i, a in enumerate(kept):
    for b in kept[i + 1:]:
        (same if role.get(a, "x") == role.get(b, "y") else diff).append(C[idx(a), idx(b)])
layer_same = [C[i, j] for i in range(144) for j in range(i + 1, 144) if i // 12 == j // 12]
layer_diff = [C[i, j] for i in range(144) for j in range(i + 1, 144) if i // 12 != j // 12]
print(f"kept heads, same role: mean r {np.mean(same):.3f} (n={len(same)}); different role: {np.mean(diff):.3f} (n={len(diff)})")
print(f"all heads, same layer: mean r {np.mean(layer_same):.3f}; different layer: {np.mean(layer_diff):.3f}")
print(f"split-half reliability {fc['reliability']:.3f}, {fc['n']} prompts")

fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.25))

# ---------------------------------------------------------------- a  matrix
ax = axs[0]
M = C.copy(); np.fill_diagonal(M, np.nan)
im = ax.imshow(M, cmap="RdBu_r", vmin=-0.6, vmax=0.6, interpolation="nearest")
for l in range(1, 12):
    ax.axhline(l * 12 - 0.5, color="white", lw=0.4); ax.axvline(l * 12 - 0.5, color="white", lw=0.4)
for h in kept:
    ax.plot([-4.5, -1.5], [idx(h)] * 2, color=K, lw=0.8, clip_on=False)
    ax.plot([idx(h)] * 2, [-4.5, -1.5], color=K, lw=0.8, clip_on=False)
ax.set(xticks=[6 + 12 * l for l in range(0, 12, 2)], yticks=[6 + 12 * l for l in range(0, 12, 2)])
ax.set_xticklabels([f"L{l}" for l in range(0, 12, 2)], fontsize=5.5)
ax.set_yticklabels([f"L{l}" for l in range(0, 12, 2)], fontsize=5.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label("correlation", fontsize=6)
ax.set_title(r"$\mathbf{a}$   Co-activation of all 144 heads", pad=8)

# ---------------------------------------------------------------- b  network of the kept heads
ax = axs[1]; ax.axis("off"); ax.set(xlim=(-1.55, 1.55), ylim=(-1.4, 1.35), aspect="equal")
order = sorted(kept, key=lambda h: (list(ROLE_COL).index(role.get(h, "outside circuit")), h))
ang = {h: np.pi / 2 - 2 * np.pi * i / len(order) for i, h in enumerate(order)}
P = {h: np.array([np.cos(a), np.sin(a)]) for h, a in ang.items()}
pairs = [(abs(C[idx(a), idx(b)]), a, b) for i, a in enumerate(order) for b in order[i + 1:]]
for w, a, b in sorted(pairs):
    if w < EDGE:
        continue
    r_ = C[idx(a), idx(b)]
    ax.add_patch(FancyArrowPatch(P[a] * 0.93, P[b] * 0.93, connectionstyle="arc3,rad=0.25", arrowstyle="-",
                                 color=RED if r_ > 0 else BLUE, lw=0.4 + 2.2 * (w - EDGE), alpha=0.75, zorder=1))
for h in order:
    c = ROLE_COL[role.get(h, "outside circuit")]
    ax.scatter(*P[h], s=55, color=c, ec="white", lw=0.6, zorder=3)
    ax.text(*(P[h] * 1.16), f"{h[0]}.{h[1]}", ha="center", va="center", fontsize=5.4, color=K)
used = [r_ for r_ in ROLE_COL if any(role.get(h, "outside circuit") == r_ for h in kept)]
for i, r_ in enumerate(used):
    ax.scatter(-1.5 + 1.05 * (i % 3), -1.22 - 0.14 * (i // 3), s=12, color=ROLE_COL[r_], lw=0)
    ax.text(-1.45 + 1.05 * (i % 3), -1.22 - 0.14 * (i // 3), r_, fontsize=5.2, va="center")
ax.text(1.55, 1.3, f"edges: |r| > {EDGE}\nred together, blue opposite", fontsize=5.2, color=G1, ha="right", va="top")
ax.set_title(rf"$\mathbf{{b}}$   The {len(kept)} kept heads as a network", pad=8)

fig.text(0.01, -0.02, f"GPT-2 small, {fc['n']} held-out IOI prompts. Activity = size of each head's write at the final "
         f"token; template means and global signal removed. Split-half reliability r = {fc['reliability']:.2f}. "
         "Co-activation, not wiring.", fontsize=5.6, color=G1)
out = os.path.join(ROOT, "figures", "head_fc.png")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
