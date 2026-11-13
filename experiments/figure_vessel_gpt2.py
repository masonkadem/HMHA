"""Prototype: GPT-2 small drawn as a pruned vessel tree (not in the paper).

The residual stream is the trunk; each layer branches into its 12 heads (0-5 left, 6-11 right). Heads the rule
keeps on IOI in all 5 seeds at the lowest upkeep (results/gpt2_ioi_wang) are thick red branches; heads kept in
some seeds pink; closed heads thin, grey and dashed, like regressed vessels. Arcs join kept heads whose
composition score from the weights (results/gpt2_composition, Elhage et al. 2021) is strong: z > Z_MIN against
all head pairs of the same type. Weight-only scores ignore the inputs and miss part of the published circuit
(duplicate token -> S-inhibition is not recovered), so the arcs are a measured lower bound, not the circuit.

  python experiments/figure_vessel_gpt2.py  ->  paper/neuroai/fig_vessel_gpt2.pdf (and .png)
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, PINK, K, G1, G2 = "#b2182b", "#e8a5a5", "#111111", "#6b6b6b", "#b8b8b8"
TYPE = {"K": ("#2c6fbb", "keys"), "V": ("#3a9a5b", "values"), "Q": ("#8a5cad", "queries")}
Z_MIN = 2.0
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 6.5, "savefig.dpi": 450, "pdf.fonttype": 42})

R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
times = {}
for r in R:
    for h in map(tuple, r["kept"]):
        times[h] = times.get(h, 0) + 1
kept = {h for h, c in times.items() if c == len(R)}
some = {h for h, c in times.items() if c < len(R)}
Z = pickle.load(open(os.path.join(ROOT, "results", "gpt2_composition", "scores.pkl"), "rb"))["z"]


def pos(l, h):
    """Head h of layer l: heads 0-5 to the left of the trunk, 6-11 to the right; layer 0 at the top."""
    side = -1 if h < 6 else 1
    return side * (1.0 + (h % 6 if side > 0 else 5 - h % 6) * 0.55), -l * 1.0


fig, ax = plt.subplots(figsize=(3.4, 4.9))
ax.axis("off")
ax.set(xlim=(-5.0, 4.6), ylim=(-13.9, 1.3))
ax.plot([0, 0], [0.8, -12.0], color=RED, lw=4.0, solid_capstyle="round", zorder=2)      # the trunk
ax.text(0, 1.05, "tokens", ha="center", va="bottom", fontsize=6)
ax.text(0, -12.15, "next token", ha="center", va="top", fontsize=6)
for l in range(12):
    for side in (-1, 1):
        hs = [h for h in range(12) if (h < 6) == (side < 0)]
        far = max((abs(pos(l, h)[0]) for h in hs if (l, h) in kept | some), default=0.0)
        y = pos(l, hs[0])[1]
        ax.plot([0, side * 4.0], [y, y], color=G2, lw=0.5, ls=(0, (2, 1.6)), zorder=1)
        if far:
            ax.plot([0, side * far], [y, y], color=RED, lw=1.6, solid_capstyle="round", zorder=2)
        for h in hs:
            x, yh = pos(l, h)
            on, part = (l, h) in kept, (l, h) in some
            ax.plot([x, x], [y, y - 0.42], color=RED if on else PINK if part else G2,
                    lw=1.5 if (on or part) else 0.5, ls="-" if (on or part) else (0, (1.5, 1.2)), zorder=2)
            ax.scatter(x, y - 0.46, s=14 if (on or part) else 2.5, color=RED if on else PINK if part else G2,
                       zorder=3, lw=0)
    ax.text(-4.95, pos(l, 0)[1], f"L{l}", fontsize=5.2, color=G1, va="center")

edges = []                                            # each kept head's strongest incoming arc from a kept head
for B in kept:
    cand = [(z, t, A, B) for t in "KVQ" for (A, B2), z in Z[t].items() if B2 == B and A in kept and z > Z_MIN]
    if cand:
        edges.append(max(cand))
for z, t, A, B in sorted(edges):
    (xa, ya), (xb, yb) = pos(*A), pos(*B)
    ax.add_patch(FancyArrowPatch((xa, ya - 0.46), (xb, yb - 0.46), connectionstyle="arc3,rad=0.25",
                                 arrowstyle="-|>", mutation_scale=4, color=TYPE[t][0],
                                 lw=0.4 + 0.25 * min(z, 6), alpha=0.8, zorder=4))
used = [t for t in TYPE if any(e[1] == t for e in edges)]
for i, t in enumerate(used):
    c, name = TYPE[t]
    ax.plot([1.6, 2.1], [-13.0 - 0.45 * i] * 2, color=c, lw=1.2)
    ax.text(2.2, -13.0 - 0.45 * i, f"output feeds {name}", va="center", fontsize=5.4, color=c)
for i, (c, s, lab) in enumerate(((RED, 14, "kept, all seeds"), (PINK, 14, "kept, some seeds"), (G2, 3, "closed"))):
    ax.scatter([-4.6], [-13.0 - 0.45 * i], s=s, color=c, lw=0)
    ax.text(-4.35, -13.0 - 0.45 * i, lab, va="center", fontsize=5.4)
ax.set_title("GPT-2 small on IOI, pruned like a vessel tree", fontsize=7, loc="left")
print(f"{len(kept)} kept, {len(some)} some; {len(edges)} arcs with z > {Z_MIN}:",
      sorted((f"{A[0]}.{A[1]}->{B[0]}.{B[1]} {t} {z:.1f}") for z, t, A, B in edges))
out = os.path.join(ROOT, "paper", "neuroai", "fig_vessel_gpt2")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out)
