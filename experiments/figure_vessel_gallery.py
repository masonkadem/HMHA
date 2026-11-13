"""Design sheet: eight ways to draw GPT-2 small after the rule so it reads like a vessel tree (not in the paper).

GPT-2 panels are data: a head is red if the rule keeps it on IOI in all 5 seeds at the lowest upkeep
(results/gpt2_ioi_wang), pink if in some seeds, grey if closed. Panels marked 'illustration' are stylised
drawings of vessels, not anatomy data.

  python experiments/figure_vessel_gallery.py  ->  figures/vessel_gallery.png
"""
import os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, PINK, G1, G2 = "#b2182b", "#e8a5a5", "#6b6b6b", "#bdbdbd"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.titlesize": 7.5, "axes.titlelocation": "left", "savefig.dpi": 300})

R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
times = {}
for r in R:
    for h in map(tuple, r["kept"]):
        times[h] = times.get(h, 0) + 1
state = lambda l, h: "kept" if times.get((l, h)) == len(R) else "some" if (l, h) in times else "closed"
COL = {"kept": RED, "some": PINK, "closed": G2}
N_ALL = sum(c == len(R) for c in times.values())


def twig(ax, x0, y0, x1, y1, st, bend=0.0, lw_on=1.2):
    """A head: a curved line from its branch to its tip, red and solid if kept, thin grey dashes if closed."""
    t = np.linspace(0, 1, 20)
    mx, my = (x0 + x1) / 2 - bend * (y1 - y0), (y0 + y1) / 2 + bend * (x1 - x0)
    x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * mx + t ** 2 * x1
    y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * my + t ** 2 * y1
    on = st != "closed"
    ax.plot(x, y, color=COL[st], lw=lw_on if on else 0.35, ls="-" if on else (0, (1.0, 1.0)),
            solid_capstyle="round", zorder=3 if on else 1)
    if on:
        ax.scatter(x1, y1, s=5, color=COL[st], lw=0, zorder=4)


def leaf(ax, curved=False, widths=False, all_open=False):
    """Midrib = residual stream (bottom = tokens, top = next token); each layer sends a vein up-left and
    up-right; each head is a veinlet. widths: a vein's width counts the kept heads it supplies."""
    ax.plot([0, 0], [-0.6, 12.2], color=RED, lw=2.6, solid_capstyle="round", zorder=2)
    for l in range(12):
        for side, hs in ((-1, range(5, -1, -1)), (1, range(6, 12))):
            sts = ["kept" if all_open else state(l, h) for h in hs]
            n_on = sum(s != "closed" for s in sts)
            ang = np.radians(35)
            far = max([i for i, s in enumerate(sts) if s != "closed"], default=-1)
            for i, (h, st) in enumerate(zip(hs, sts)):
                bx, by = side * (0.35 + 0.42 * i) * np.cos(ang), l + (0.35 + 0.42 * i) * np.sin(ang)
                tx, ty = bx + side * 0.18, by + 0.38
                twig(ax, bx, by, tx, ty, st, bend=side * 0.25 if curved else 0.0, lw_on=0.9)
            ex = side * (0.35 + 0.42 * 5) * np.cos(ang); ey = l + (0.35 + 0.42 * 5) * np.sin(ang)
            ax.plot([0, ex], [l, ey], color=G2, lw=0.35, ls=(0, (1.0, 1.0)), zorder=1)
            if far >= 0:
                fx = side * (0.35 + 0.42 * far) * np.cos(ang); fy = l + (0.35 + 0.42 * far) * np.sin(ang)
                ax.plot([0, fx], [l, fy], color=RED, lw=(0.5 + 0.55 * n_on) if widths else 1.0,
                        solid_capstyle="round", zorder=2)
    ax.set(xlim=(-2.6, 2.6), ylim=(-1.0, 13.5)); ax.axis("off")


def retina(ax):
    """Optic disc in the centre; one vessel per layer radiating out; heads as side twigs along it."""
    ax.add_patch(Ellipse((0, 0), 0.9, 0.9, fc="#f3d2d2", ec=RED, lw=0.8, zorder=2))
    for l in range(12):
        a = np.pi / 2 - 2 * np.pi * l / 12
        d = np.array([np.cos(a), np.sin(a)]); n = np.array([-d[1], d[0]])
        sts = [state(l, h) for h in range(12)]
        far = max([i for i, s in enumerate(sts) if s != "closed"], default=-1)
        pts = [0.6 + 0.3 * i for i in range(12)]
        ax.plot(*zip(0.45 * d, pts[-1] * d), color=G2, lw=0.35, ls=(0, (1.0, 1.0)), zorder=1)
        if far >= 0:
            ax.plot(*zip(0.45 * d, pts[far] * d), color=RED, lw=1.0, solid_capstyle="round", zorder=2)
        for i, st in enumerate(sts):
            p = pts[i] * d; side = 1 if i % 2 else -1
            q = p + side * 0.28 * n + 0.12 * d
            twig(ax, *p, *q, st, bend=side * 0.3, lw_on=0.9)
        ax.text(*(pts[-1] + 0.45) * d, f"L{l}", fontsize=4.2, color=G1, ha="center", va="center")
    ax.set(xlim=(-4.6, 4.6), ylim=(-4.6, 4.6), aspect="equal"); ax.axis("off")


def comb(ax):
    """The current Figure 1b candidate: trunk top to bottom, a straight branch per layer, a straight twig per head."""
    ax.plot([0, 0], [0.5, -11.7], color=RED, lw=2.4, solid_capstyle="round", zorder=2)
    for l in range(12):
        for side, hs in ((-1, range(6)), (1, range(6, 12))):
            reach = lambda h: 0.6 + (h % 6 if h >= 6 else 5 - h) * 0.42
            live = [reach(h) for h in hs if state(l, h) != "closed"]
            ax.plot([0, side * 2.7], [-l, -l], color=G2, lw=0.35, ls=(0, (1.0, 0.9)), zorder=1)
            if live:
                ax.plot([0, side * max(live)], [-l, -l], color=RED, lw=0.9, zorder=2)
            for h in hs:
                twig(ax, side * reach(h), -l, side * reach(h), -l - 0.32, state(l, h), lw_on=1.0)
    ax.set(xlim=(-3.2, 3.2), ylim=(-12.3, 1.0)); ax.axis("off")


def brain_vessels(ax, rng_seed=4):
    """Illustration: a brain outline with a branching artery, low-flow branches regressed (dashed grey)."""
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(1.55 * np.cos(th) * (1 + 0.08 * np.sin(3 * th)), 1.1 * np.sin(th) * (1 + 0.05 * np.cos(4 * th)) + 0.2,
            color=G1, lw=0.8)
    rng = np.random.default_rng(rng_seed)

    def br(x, y, ang, L, w, d, faded):
        x2, y2 = x + L * np.cos(ang), y + L * np.sin(ang)
        faded = faded or (d < 3 and rng.random() < 0.3)
        ax.plot([x, x2], [y, y2], color=G2 if faded else RED, lw=max(0.35, w * (0.5 if faded else 1)),
                ls=(0, (1.2, 1.0)) if faded else "-", solid_capstyle="round", zorder=2)
        if d:
            for s in (-1, 1):
                br(x2, y2, ang + s * (0.45 + 0.25 * rng.random()), L * 0.72, w * 0.7, d - 1, faded)
    br(-0.1, -0.85, np.pi / 2 + 0.15, 0.55, 3.0, 5, False)
    ax.set(xlim=(-1.9, 1.9), ylim=(-1.1, 1.5), aspect="equal"); ax.axis("off")


fig, axs = plt.subplots(2, 4, figsize=(9.0, 5.4))
axs = axs.ravel()
comb(axs[0]);          axs[0].set_title("1  Comb (current Fig. 1b)")
leaf(axs[1]);          axs[1].set_title("2  Leaf veins")
leaf(axs[2], curved=True); axs[2].set_title("3  Leaf, curved twigs")
leaf(axs[3], curved=True, widths=True); axs[3].set_title("4  Vein width = kept heads")
retina(axs[4]);        axs[4].set_title("5  Retina: a vessel per layer")
leaf(axs[5], curved=True, all_open=True); axs[5].set_title("6a  Before: all 144 open")
leaf(axs[6], curved=True); axs[6].set_title(f"6b  After: {N_ALL} kept")
brain_vessels(axs[7]); axs[7].set_title("7  Brain vessels (illustration)")
fig.text(0.01, 0.005, "Panels 1-6: GPT-2 small on IOI, data (red = kept in all 5 seeds, pink = some, grey dashed = closed). "
         "Panel 7: illustration. In 2-6 the residual stream runs bottom (tokens) to top.", fontsize=6, color=G1)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = os.path.join(ROOT, "figures", "vessel_gallery.png")
fig.savefig(out, facecolor="white")
print("wrote", out)
