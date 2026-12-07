"""Explainer: where the valves sit inside a transformer, what is switched off, and how a unit is valued.

Left: the model as a stack (trapezoids for embed and unembed, one box per layer with its heads and MLP).
Middle: one layer opened up. Each head h writes a matrix z_h (tokens x d_head) that is multiplied by its valve g_h
before W_O^h adds it to the residual stream; the MLP's output is multiplied by its valve g_MLP. Right: valuing.

  python experiments/figure_valves_explained.py  ->  figures/valves_explained.png / .pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, GREY = "#1b1b1b", "#6b6b6b", "#c9c9c9"
RED, PINK, BLUE, YEL, STREAM = "#c0262d", "#f6d5d6", "#dce6f0", "#fbe7a8", "#8aa6c1"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "savefig.dpi": 220})
rng = np.random.default_rng(3)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.1, ms=10):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw))


def mat(ax, x, y, r, c, cs, kind="act", closed=False, lower=False):
    """A matrix as a grid, top-left at (x, y). kind: act (activations, shaded), weight (red frame), data."""
    v = rng.uniform(0.15, 1.0, (r, c))
    for i in range(r):
        for j in range(c):
            if lower and j > i:
                fc = "white"
            elif closed:
                fc = "#eeeeee"
            elif kind == "weight":
                fc = "white"
            elif kind == "data":
                fc = YEL
            else:
                fc = plt.cm.Blues(0.15 + 0.6 * v[i, j])
            ax.add_patch(Rectangle((x + j * cs, y - (i + 1) * cs), cs, cs, fc=fc,
                                   ec="#bbbbbb" if closed else ("#d77" if kind == "weight" else "#8a8a8a"), lw=0.5))
    if kind == "weight":
        ax.add_patch(Rectangle((x, y - r * cs), c * cs, r * cs, fill=False, ec=RED, lw=1.6))
    if closed:
        ax.plot([x, x + c * cs], [y, y - r * cs], color="#999999", lw=1.0)
        ax.plot([x, x + c * cs], [y - r * cs, y], color="#999999", lw=1.0)
    return x + c * cs, y - r * cs


def valve(ax, x, y, label, closed=False):
    ax.add_patch(Circle((x, y), 0.36, fc="white" if not closed else "#eeeeee", ec=RED if not closed else "#999999", lw=1.6))
    ax.text(x, y, "×", ha="center", va="center", fontsize=13, color=RED if not closed else "#999999", weight="bold")
    ax.text(x, y - 0.55, label, ha="center", va="top", fontsize=9, color=RED if not closed else MUTED)


def txt(ax, x, y, s, fs=9.5, color=INK, ha="left", va="top", weight="normal"):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, linespacing=1.3)


def plus(ax, x, y):
    ax.add_patch(Circle((x, y), 0.3, fc="white", ec=INK, lw=1.2))
    ax.text(x, y, "+", ha="center", va="center", fontsize=12, color=INK)


def model_glyph(ax):
    cx = 3.5
    txt(ax, 0.4, 17.4, "a  The model", fs=13, weight="bold")
    ax.plot([cx, cx], [1.8, 15.6], color=STREAM, lw=5, solid_capstyle="butt", zorder=0)
    ax.add_patch(Polygon([[cx - 2.3, 15.4], [cx + 2.3, 15.4], [cx + 1.4, 16.6], [cx - 1.4, 16.6]], fc="white", ec=INK, lw=1.2))
    txt(ax, cx, 16.0, "unembed → logits", fs=9, ha="center", va="center")
    ax.add_patch(Polygon([[cx - 1.4, 1.4], [cx + 1.4, 1.4], [cx + 2.3, 2.6], [cx - 2.3, 2.6]], fc="white", ec=INK, lw=1.2))
    txt(ax, cx, 2.0, "embed", fs=9, ha="center", va="center")
    txt(ax, cx, 1.15, "tokens", fs=9, ha="center", color=MUTED)
    kept = {(1, 2): True, (2, 1): True}                       # an illustration: one head in each of two layers
    for l in range(4):
        y0 = 3.0 + l * 3.05
        ax.add_patch(FancyBboxPatch((cx - 2.4, y0), 4.8, 2.6, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white", ec="#888888", lw=1.0, ls="--" if l == 1 else "-"))
        txt(ax, cx - 2.25, y0 + 2.45, f"layer {l + 1}", fs=8.5, color=MUTED)
        for h in range(4):
            x = cx - 2.1 + h * 0.62
            on = kept.get((l, h), False)
            ax.add_patch(Rectangle((x, y0 + 1.1), 0.48, 0.48, fc=RED if on else "#eeeeee", ec=RED if on else "#999999", lw=0.8))
            if not on:
                ax.plot([x, x + 0.48], [y0 + 1.1, y0 + 1.58], color="#aaaaaa", lw=0.7)
        ax.add_patch(Rectangle((cx + 0.55, y0 + 0.95), 1.55, 0.8, fc="#eeeeee", ec="#999999", lw=0.8))
        ax.plot([cx + 0.55, cx + 2.1], [y0 + 0.95, y0 + 1.75], color="#aaaaaa", lw=0.7)
        txt(ax, cx + 1.32, y0 + 0.82, "MLP", fs=8, ha="center", color=MUTED)
        txt(ax, cx - 1.0, y0 + 0.82, "heads", fs=8, ha="center", color=MUTED)
    txt(ax, 0.4, 0.75, "red: kept   grey ×: closed (valve 0)", fs=8.5, color=MUTED)
    return cx + 2.4, 3.0 + 3.05, 3.0 + 3.05 + 2.6           # layer 2's right edge and its y-range


def layer_zoom(ax, link):
    X0 = 8.2
    txt(ax, X0, 17.4, "b  Inside one layer: what each valve multiplies", fs=13, weight="bold")
    ax.add_patch(FancyBboxPatch((X0, 1.0), 13.9, 15.8, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="#fcfcfc", ec="#888888", lw=1.0, ls="--", zorder=-2))
    lx, ly0, ly1 = link
    ax.plot([lx, X0], [ly1, 16.8], color="#999999", lw=0.8, ls="--")
    ax.plot([lx, X0], [ly0, 1.0], color="#999999", lw=0.8, ls="--")
    S = 21.2                                                  # the residual stream, flowing up
    ax.plot([S, S], [1.4, 16.3], color=STREAM, lw=6, solid_capstyle="butt", zorder=-1)
    arrow(ax, S, 15.9, S, 16.6, color=STREAM, lw=2.5, ms=16)
    txt(ax, S - 0.25, 16.6, "residual stream x\n(tokens × d_model)", fs=8.5, color=MUTED, ha="right")
    # attention input bus and MLP input bus
    bus = X0 + 0.7
    ax.plot([S, bus, bus], [1.8, 1.8, 9.0], color=INK, lw=0.9)
    txt(ax, bus + 0.15, 2.25, "LN(x)", fs=8.5, color=MUTED)
    ax.plot([S, bus, bus], [10.3, 10.3, 13.6], color=INK, lw=0.9)
    txt(ax, bus + 0.15, 10.75, "LN(x)", fs=8.5, color=MUTED)

    # ---- heads
    txt(ax, X0 + 0.4, 9.9, "Attention: head h writes z_h  (tokens × d_head),  × its valve g_h,  then W_O^h", fs=10, weight="bold")
    rows = [(8.2, "h1", False), (5.85, "h2", True), (3.5, "h3", False)]
    cs = 0.27
    for yc, hn, closed in rows:
        top = yc + 0.68
        arrow(ax, bus, yc, X0 + 1.35, yc, lw=0.9)
        txt(ax, X0 + 0.95, yc + 0.08, hn, fs=9, color=INK, va="bottom", weight="bold")
        xe, _ = mat(ax, X0 + 1.4, top, 5, 5, cs, lower=True)
        arrow(ax, xe + 0.1, yc, xe + 1.0, yc, lw=0.9)
        txt(ax, xe + 0.55, yc + 0.12, "× V_h", fs=8, ha="center", va="bottom", color=MUTED)
        ze, _ = mat(ax, xe + 1.1, top, 5, 2, cs, closed=closed)
        arrow(ax, ze + 0.1, yc, ze + 0.75, yc, lw=0.9)
        valve(ax, ze + 1.15, yc, "g = 0" if closed else "g = 1", closed=closed)
        arrow(ax, ze + 1.55, yc, ze + 2.15, yc, lw=0.9)
        we, _ = mat(ax, ze + 2.2, yc + 0.27, 2, 4, cs, kind="weight")
        arrow(ax, we + 0.1, yc, 19.75, 5.85, lw=0.9, color="#555555")
        if closed:
            txt(ax, xe + 1.0, yc - 0.85, "closed: writes 0 (trained models)\nor its mean on neutral prompts (GPT-2)",
                fs=8.3, color=MUTED)
        if hn == "h1":
            txt(ax, X0 + 1.4, top - 1.5, "attention\npattern A_h", fs=8, color=MUTED)
            txt(ax, xe + 1.1, top - 1.5, "z_h = A_h V_h", fs=8, color=MUTED)
            txt(ax, we - 1.1, top - 1.0, "W_O^h", fs=8, color=RED)
    ax.add_patch(Circle((20.05, 5.85), 0.32, fc="white", ec=INK, lw=1.1))
    txt(ax, 20.05, 5.85, "Σ", fs=11, ha="center", va="center")
    arrow(ax, 20.37, 5.85, S - 0.32, 5.85, lw=1.0)
    plus(ax, S, 5.85)

    # ---- MLP
    yc = 12.4
    txt(ax, X0 + 0.4, 15.8, "MLP: output m (tokens × d_model),  × its valve g_MLP", fs=10, weight="bold")
    arrow(ax, bus, 13.6, X0 + 1.35, 13.6, lw=0.9)
    xe, _ = mat(ax, X0 + 1.4, 14.3, 5, 4, cs, kind="data")
    txt(ax, X0 + 1.4, 14.55, "LN(x)", fs=8, color=MUTED, va="bottom")
    arrow(ax, xe + 0.1, 13.6, xe + 0.7, 13.6, lw=0.9)
    we, _ = mat(ax, xe + 0.8, 14.45, 4, 8, 0.2, kind="weight")
    txt(ax, xe + 0.8, 14.65, "W_in", fs=8, color=RED, va="bottom")
    txt(ax, we + 0.5, 13.85, "GELU", fs=8, color=MUTED, ha="center", va="bottom")
    arrow(ax, we + 0.1, 13.6, we + 0.95, 13.6, lw=0.9)
    w2, _ = mat(ax, we + 1.05, 14.4, 8, 4, 0.2, kind="weight")
    txt(ax, we + 1.05, 14.6, "W_out", fs=8, color=RED, va="bottom")
    arrow(ax, w2 + 0.1, 13.6, w2 + 0.75, 13.6, lw=0.9)
    me, _ = mat(ax, w2 + 0.85, 14.3, 5, 4, cs)
    txt(ax, w2 + 0.85, 14.55, "m", fs=8, color=MUTED, va="bottom")
    arrow(ax, me + 0.1, 13.6, me + 0.75, 13.6, lw=0.9)
    valve(ax, me + 1.15, 13.6, "g_MLP")
    arrow(ax, me + 1.55, 13.6, S - 0.32, 13.6, lw=1.0)
    plus(ax, S, 13.6)
    txt(ax, X0 + 1.4, 11.85, "closed MLP: writes 0 (trained) or its mean (GPT-2), exactly like a head", fs=8.3, color=MUTED)


def valuing(ax):
    X0 = 22.9
    txt(ax, X0, 17.4, "c  Valuing a unit (head or MLP)", fs=13, weight="bold")
    steps = [("1  Switch it off", "set its valve g = 0"),
             ("2  Rerun the model", "later layers see the change"),
             ("3  Let the others compensate", "re-fit the read-out W by least\nsquares (trained models);\nGPT-2: re-value after each change"),
             ("4  Its value", "v = loss now − loss before\nclose it if v < κ (upkeep),\nreopen if its gain > 2κ")]
    y = 16.4
    for i, (t, d) in enumerate(steps):
        h = 2.5 if i >= 2 else 1.9
        ax.add_patch(FancyBboxPatch((X0, y - h), 6.6, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white" if i < 3 else "#fff4f4", ec="#888888" if i < 3 else "#e3b0b0", lw=1.0))
        txt(ax, X0 + 0.25, y - 0.25, t, fs=10.5, weight="bold", color=INK if i < 3 else RED)
        txt(ax, X0 + 0.25, y - 0.85, d, fs=9.5, color="#333333")
        if i < 3:
            arrow(ax, X0 + 3.3, y - h - 0.05, X0 + 3.3, y - h - 0.6)
        y -= h + 0.65
    txt(ax, X0, y - 0.1, "Done for every open unit at each check;\nonly the lowest-valued one closes.", fs=9, color=MUTED)


def main():
    fig = plt.figure(figsize=(30 * 0.5, 18 * 0.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 30), ylim=(0, 18)); ax.axis("off")
    link = model_glyph(ax)
    layer_zoom(ax, link)
    valuing(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"valves_explained.{ext}"), facecolor="white")
    print("wrote figures/valves_explained.png / .pdf")


if __name__ == "__main__":
    main()
