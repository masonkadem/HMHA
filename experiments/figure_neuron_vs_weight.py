"""Neuron vs weight vs head, drawn as trapezoids with the matrices beside them.

Every part of the model is a trapezoid whose width is the number of values it carries: a head narrows the residual
stream (d_model -> d_head) and widens back (W_O); an MLP widens it (d_model -> neurons) and narrows back (W_out).
Beside each part are its matrices with tiny sizes, one neuron and one weight highlighted. Real sizes at the bottom.

  python experiments/figure_neuron_vs_weight.py  ->  figures/neuron_vs_weight.png / .pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, RED, HAND, STREAM, BLUE = "#1b1b1b", "#6b6b6b", "#c0262d", "#8a1a7a", "#8aa6c1", "#2f6b9a"
ATT, MLPC = "#dce6f0", "#e6f0dc"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "savefig.dpi": 220})


def fmt(v):
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def grid(ax, x, y, vals, fill, title=None, rows=None, cols=None, cell=0.7, edge="#8a8a8a", tcol=INK, frame=None):
    vals = np.atleast_2d(np.asarray(vals, dtype=float))
    R, C = vals.shape
    for i in range(R):
        for j in range(C):
            ax.add_patch(Rectangle((x + j * cell, y - (i + 1) * cell), cell, cell, fc=fill, ec=edge, lw=0.6))
            ax.text(x + (j + 0.5) * cell, y - (i + 0.5) * cell, fmt(vals[i, j]), ha="center", va="center", fontsize=11, color=tcol)
    if frame:
        ax.add_patch(Rectangle((x, y - R * cell), C * cell, R * cell, fill=False, ec=frame, lw=1.8))
    if title:
        ax.text(x, y + (0.45 if cols else 0.15), title, ha="left", va="bottom", fontsize=10.5, color=INK)
    if rows:
        for i, r in enumerate(rows):
            ax.text(x - 0.12, y - (i + 0.5) * cell, r, ha="right", va="center", fontsize=9, color=MUTED)
    if cols:
        for j, c in enumerate(cols):
            ax.text(x + (j + 0.5) * cell, y + 0.05, c, ha="center", va="bottom", fontsize=9, color=MUTED)
    return x + C * cell, y - R * cell


def hl(ax, x, y, w, h, color=RED, lw=2.6):
    ax.add_patch(Rectangle((x, y - h), w, h, fill=False, ec=color, lw=lw, zorder=5))


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw))


def txt(ax, x, y, s, fs=10, color=INK, ha="left", va="top", weight="normal"):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, linespacing=1.35)


def trap(ax, cx, y0, y1, w0, w1, fc, ec="#555555"):
    """Trapezoid from width w0 at y0 to width w1 at y1, centred on cx."""
    ax.add_patch(Polygon([[cx - w0 / 2, y0], [cx + w0 / 2, y0], [cx + w1 / 2, y1], [cx - w1 / 2, y1]], fc=fc, ec=ec, lw=1.2))


def valve(ax, x, y, r=0.26):
    ax.add_patch(Circle((x, y), r, fc="white", ec=RED, lw=1.5, zorder=6))
    ax.text(x, y, "×", ha="center", va="center", fontsize=10, color=RED, weight="bold", zorder=7)


# tiny model: residual stream of 2 numbers, one head with d_head = 1, an MLP with 3 neurons
x = np.array([[2.0, 1.0]])                                     # one token's residual stream
W_V = np.array([[1.0], [0.0]]); W_O = np.array([[1.0, 0.5]])
W_IN = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]); W_OUT = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])


def model(ax):
    txt(ax, 0.4, 25.6, "a  The model, every part a trapezoid\n    (width = how many numbers it carries)", fs=13, weight="bold")
    S = 3.4
    ax.plot([S, S], [3.4, 22.6], color=STREAM, lw=7, solid_capstyle="butt", zorder=0)
    txt(ax, S - 0.55, 13.0, "residual stream\n(d_model numbers\nper token)", fs=9, color=MUTED, ha="right", va="center")
    trap(ax, S, 1.6, 3.4, 1.0, 2.6, "white")
    txt(ax, S, 2.5, "embed", fs=9.5, ha="center", va="center")
    txt(ax, S, 1.45, "tokens", fs=9, ha="center", color=MUTED)
    trap(ax, S, 22.6, 24.4, 2.6, 1.0, "white")
    txt(ax, S, 23.5, "unembed", fs=9.5, ha="center", va="center")
    # a head: narrows (W_Q, W_K, W_V: d_model -> d_head), then widens (W_O: d_head -> d_model)
    hx = 7.2
    trap(ax, hx, 5.0, 7.0, 2.6, 0.9, ATT); trap(ax, hx, 7.6, 9.6, 0.9, 2.6, ATT)
    valve(ax, hx, 7.3)
    txt(ax, hx + 1.55, 6.0, "W_V\nd_model → d_head", fs=8.5, color=BLUE, va="center")
    txt(ax, hx + 1.55, 8.6, "W_O\nd_head → d_model", fs=8.5, color=BLUE, va="center")
    txt(ax, hx + 0.35, 7.3, "g", fs=9, color=RED, va="center")
    txt(ax, hx, 10.1, "one attention head", fs=10, ha="center", va="bottom", weight="bold", color=BLUE)
    arrow(ax, S, 5.4, hx - 1.15, 5.4); arrow(ax, hx - 1.2, 9.3, S + 0.1, 9.3)
    # an MLP: widens (W_in: d_model -> neurons), then narrows (W_out: neurons -> d_model)
    mx = 7.2
    trap(ax, mx, 12.8, 15.4, 1.6, 4.0, MLPC); trap(ax, mx, 16.0, 18.6, 4.0, 1.6, MLPC)
    for j, xx in enumerate((mx - 1.15, mx, mx + 1.15)):
        valve(ax, xx, 15.7, r=0.24)
    txt(ax, mx + 2.15, 14.0, "W_in\nd_model → neurons", fs=8.5, color="#3d7a2a", va="center")
    txt(ax, mx + 2.15, 17.4, "W_out\nneurons → d_model", fs=8.5, color="#3d7a2a", va="center")
    txt(ax, mx, 19.1, "one MLP (3 neurons)", fs=10, ha="center", va="bottom", weight="bold", color="#3d7a2a")
    arrow(ax, S, 13.2, mx - 1.0, 13.2); arrow(ax, mx - 0.95, 18.3, S + 0.1, 18.3)
    txt(ax, mx - 2.1, 15.7, "neurons\n(valves)", fs=8.5, color=RED, ha="right", va="center")
    txt(ax, 0.4, 0.62, "a head narrows the stream, an MLP widens it; both add back", fs=9, color=MUTED)


def head_panel(ax):
    X0 = 12.6
    txt(ax, X0, 11.4, "c  One head: what it owns  (here d_model = 2, d_head = 1)", fs=13, weight="bold", color=BLUE)
    grid(ax, X0 + 0.9, 9.8, x, "#fbe7a8", "x (one token)", cols=["x1", "x2"])
    grid(ax, X0 + 3.6, 10.15, W_V, "white", "W_V", frame=BLUE)
    txt(ax, X0 + 3.6, 8.55, "2 weights\n(W_Q, W_K\nthe same size)", fs=8.5, color=MUTED)
    v = x @ W_V
    arrow(ax, X0 + 4.5, 9.45, X0 + 5.3, 9.45)
    grid(ax, X0 + 5.45, 9.8, v, ATT, "x · W_V")
    txt(ax, X0 + 5.45, 8.9, "attention mixes\nthis over tokens\n→ z_h, d_head = 1\nnumber per token", fs=8.5, color=MUTED)
    valve(ax, X0 + 7.95, 9.45)
    txt(ax, X0 + 7.95, 10.0, "g_h", fs=9, color=RED, ha="center", va="bottom")
    arrow(ax, X0 + 8.3, 9.45, X0 + 9.0, 9.45)
    grid(ax, X0 + 9.15, 9.8, W_O, "white", "W_O", frame=BLUE)
    txt(ax, X0 + 9.15, 8.9, "2 weights", fs=8.5, color=MUTED)
    out = (x @ W_V) @ W_O
    arrow(ax, X0 + 10.7, 9.45, X0 + 11.4, 9.45)
    grid(ax, X0 + 11.55, 9.8, out, ATT, "added to stream")
    txt(ax, X0 + 0.9, 7.4, "One head owns  W_Q, W_K, W_V (2 × 1 each)  +  W_O (1 × 2)  =  3·2 + 2 = 8 weights.\n"
        "It outputs d_head numbers per token.  One valve g_h switches all 8 off together.", fs=10.5)


def mlp_panel(ax):
    X0 = 12.6
    txt(ax, X0, 25.6, "b  The MLP: what ONE NEURON is, and what ONE WEIGHT is", fs=13, weight="bold", color="#3d7a2a")
    # x (left) x W_in (top) = pre-activation (where they meet)
    grid(ax, X0 + 2.6, 23.4, W_IN, "white", "W_in  (2 × 3)", cols=["n1", "n2", "n3"], frame="#3d7a2a")
    grid(ax, X0 + 0.9, 21.6, x, "#fbe7a8", None)
    txt(ax, X0 + 0.9, 21.75, "x", fs=9.5, va="bottom", color=MUTED)
    pre = x @ W_IN
    grid(ax, X0 + 2.6, 21.6, pre, "#f4f4f4", None)
    txt(ax, X0 + 2.6, 20.75, "x · W_in", fs=9, color=MUTED)
    arrow(ax, X0 + 4.8, 21.25, X0 + 5.7, 21.25)
    txt(ax, X0 + 5.25, 21.4, "ReLU", fs=9, ha="center", va="bottom", color=MUTED)
    hid = np.maximum(pre, 0)
    grid(ax, X0 + 5.85, 21.6, hid, MLPC, "neurons", cols=["n1", "n2", "n3"])
    for j in range(3):
        valve(ax, X0 + 5.85 + (j + 0.5) * 0.7, 20.45, r=0.22)
    txt(ax, X0 + 8.1, 20.45, "valves g1 g2 g3", fs=9, color=RED, va="center")
    # hidden (left) x W_out (top) = output (where they meet)
    grid(ax, X0 + 11.6, 23.95, W_OUT, "white", "W_out  (3 × 2)", rows=["n1", "n2", "n3"], frame="#3d7a2a")
    grid(ax, X0 + 9.2, 21.6, hid, MLPC, None)
    txt(ax, X0 + 9.2, 21.75, "neurons", fs=9, va="bottom", color=MUTED)
    out = hid @ W_OUT
    grid(ax, X0 + 11.6, 21.6, out, MLPC, None)
    txt(ax, X0 + 11.6, 20.75, "added to stream", fs=9, color=MUTED)
    # highlight neuron n1 everywhere, and one single weight
    hl(ax, X0 + 2.6, 23.4, 0.7, 1.4)                      # column n1 of W_in
    hl(ax, X0 + 5.85, 21.6, 0.7, 0.7)                     # n1's activation
    hl(ax, X0 + 9.2, 21.6, 0.7, 0.7)
    hl(ax, X0 + 11.6, 23.95, 1.4, 0.7)                    # row n1 of W_out
    hl(ax, X0 + 3.3, 23.4, 0.7, 0.7, color="#e08a00", lw=2.4)   # one weight: W_in[0, 1]
    txt(ax, X0 + 0.9, 19.2, "red: neuron n1 = column n1 of W_in (2 weights) + a bias + row n1 of W_out (2 weights)  =  5 weights.\n"
        "      It reads the stream, outputs ONE number (here 2), and writes it back through its row of W_out.\n"
        "orange: ONE weight, a single number in one matrix (here −1, how much x1 pushes neuron n2).",
        fs=10.5)
    txt(ax, X0 + 0.9, 16.8, "A valve sits on a whole neuron or head, never on a single weight:\n"
        "closing n1 switches its 5 weights off together.", fs=10.5, color=RED)


def sizes(ax):
    X0 = 12.6
    txt(ax, X0, 5.2, "d  Real sizes in the planted experiment  (d_model = 128, d_head = 32, 64 neurons)", fs=12, weight="bold")
    rows = [("one weight", "1 number", "1", "—"),
            ("one neuron", "1 number per token", "128 + 1 + 128 = 257", "257 κ"),
            ("one head", "32 numbers per token", "4 × 128 × 32 = 16,384", "16,384 κ")]
    cx = [X0 + 0.2, X0 + 3.6, X0 + 8.4, X0 + 14.6]
    for c, h in zip(cx, ["part", "outputs", "weights it owns", "upkeep (κ per weight)"]):
        txt(ax, c, 4.4, h, fs=10, color=MUTED, weight="bold")
    for i, r in enumerate(rows):
        for c, v in zip(cx, r):
            txt(ax, c, 3.7 - i * 0.75, v, fs=10.5)
    txt(ax, X0 + 0.2, 1.15, "One head has about as many weights as 64 neurons, so it pays about 64 times the upkeep, as a wider\n"
        "vessel costs more to keep (Murray).", fs=9.5, color=MUTED)


def main():
    fig = plt.figure(figsize=(32 * 0.47, 26.6 * 0.47))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 32), ylim=(0.3, 26.9)); ax.axis("off")
    model(ax)
    mlp_panel(ax)
    head_panel(ax)
    sizes(ax)
    ax.plot([12.6, 31.5], [12.4, 12.4], color="#dddddd", lw=1); ax.plot([12.6, 31.5], [6.0, 6.0], color="#dddddd", lw=1)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"neuron_vs_weight.{ext}"), facecolor="white")
    print("wrote figures/neuron_vs_weight.png / .pdf")


if __name__ == "__main__":
    main()
