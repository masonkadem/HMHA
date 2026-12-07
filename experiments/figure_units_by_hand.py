"""By hand: how the rule values attention heads and MLP neurons, with real numbers.

a  The model, drawn as a residual stream with an attention block and an MLP block, every unit behind a valve.
b  Heads: h2 copies h1. Removing h2 and re-fitting the read-out loses nothing (value 0); removing it WITHOUT the
   re-fit makes it look valuable. The last head is worth everything it carries.
c  MLP neurons: the target is |c1| and |x| = 2 relu(x) - x. Three neurons, three rounds, one survives.
Every number is computed here, so the figure always matches the math.

  python experiments/figure_units_by_hand.py  ->  figures/units_by_hand.png / .pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, RED, HAND, STREAM = "#1b1b1b", "#6b6b6b", "#c0262d", "#8a1a7a", "#8aa6c1"
FILL = {"data": "#fbe7a8", "weight": "#ffffff", "act": "#dce6f0", "answer": "#ffffff", "off": "#eeeeee"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "savefig.dpi": 220})


def fmt(v):
    if isinstance(v, str):
        return v
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def grid(ax, x, y, vals, kind, title=None, rows=None, cols=None, cell=0.62, fs=10, tcolor=INK):
    vals = np.atleast_2d(np.asarray(vals, dtype=object))
    R, C = vals.shape
    for i in range(R):
        for j in range(C):
            ax.add_patch(Rectangle((x + j * cell, y - (i + 1) * cell), cell, cell, fc=FILL[kind],
                                   ec="#d77" if kind == "weight" else "#8a8a8a", lw=0.6))
            ax.text(x + (j + 0.5) * cell, y - (i + 0.5) * cell, fmt(vals[i, j]), ha="center", va="center",
                    fontsize=fs if len(fmt(vals[i, j])) < 4 else fs - 2,
                    color=HAND if kind == "answer" else ("#999999" if kind == "off" else INK))
    if kind == "weight":
        ax.add_patch(Rectangle((x, y - R * cell), C * cell, R * cell, fill=False, ec=RED, lw=1.6))
    if title:
        ax.text(x, y + (0.42 if cols else 0.12), title, ha="left", va="bottom", fontsize=9.5, color=tcolor)
    if rows:
        for i, r in enumerate(rows):
            ax.text(x - 0.1, y - (i + 0.5) * cell, r, ha="right", va="center", fontsize=8, color=MUTED)
    if cols:
        for j, c in enumerate(cols):
            ax.text(x + (j + 0.5) * cell, y + 0.04, c, ha="center", va="bottom", fontsize=8, color=MUTED)
    return x + C * cell, y - R * cell


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=color, lw=lw))


def txt(ax, x, y, s, fs=9.5, color=INK, ha="left", va="top", weight="normal"):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, linespacing=1.3)


def valve(ax, x, y, on=True, r=0.28):
    ax.add_patch(Circle((x, y), r, fc="white" if on else "#eeeeee", ec=RED if on else "#999999", lw=1.4))
    ax.text(x, y, "×", ha="center", va="center", fontsize=10, color=RED if on else "#999999", weight="bold")


def refit(Fm, y):
    w = np.linalg.lstsq(Fm, y, rcond=None)[0]
    return np.round(w, 6), np.round(Fm @ w, 6), float(np.round(((y - Fm @ w) ** 2).sum(), 6))


# ------------------------------------------------------------------ the numbers
C = np.array([[2, 1], [-2, 1], [1, -1], [-1, -1]], dtype=float)      # the item each head fetches, 4 examples
EX = ["e1", "e2", "e3", "e4"]
W_IN = np.array([[1, -1, 0], [0, 0, 1]], dtype=float)                # n1 reads +c1, n2 reads -c1, n3 reads +c2
PRE = C @ W_IN
NEUR = np.maximum(PRE, 0)
TGT = np.abs(C[:, 0])                                                # |c1|


def panel_model(ax):
    txt(ax, 0.3, 29.6, "a  The model", fs=13, weight="bold")
    sx = 2.2
    ax.plot([sx, sx], [3.4, 25.3], color=STREAM, lw=6, solid_capstyle="butt", zorder=0)
    ax.add_patch(Polygon([[sx - 1.6, 2.0], [sx + 1.6, 2.0], [sx + 1.0, 3.4], [sx - 1.0, 3.4]], fc="white", ec=INK, lw=1.1))
    txt(ax, sx, 2.7, "embed", fs=9, ha="center", va="center")
    txt(ax, sx, 1.6, "tokens", fs=9, ha="center", color=MUTED)
    ax.add_patch(Polygon([[sx - 1.0, 25.3], [sx + 1.0, 25.3], [sx + 1.6, 26.7], [sx - 1.6, 26.7]], fc="#fff4f4", ec=RED, lw=1.3))
    txt(ax, sx, 26.0, "read-out W", fs=9, ha="center", va="center", color=RED)
    txt(ax, sx, 27.4, "re-fitted by least\nsquares when a unit\nis switched off", fs=8.5, ha="center", va="bottom", color=RED)
    txt(ax, sx - 0.45, 14.5, "residual stream", fs=8.5, color=MUTED, ha="right", va="center")
    for (y0, y1, title, units) in ((7.0, 12.0, "attention", ["h1", "h2"]), (15.5, 21.5, "MLP", ["n1", "n2", "n3"])):
        bx = sx + 1.2
        ax.add_patch(FancyBboxPatch((bx, y0), 3.7, y1 - y0, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white", ec="#888888", lw=1.0))
        txt(ax, bx + 0.15, y1 - 0.15, title, fs=9.5, weight="bold")
        arrow(ax, sx, y0 + 0.5, bx - 0.02, y0 + 0.5)
        ax.add_patch(Circle((sx, y1 - 0.6), 0.28, fc="white", ec=INK, lw=1.1))
        txt(ax, sx, y1 - 0.6, "+", fs=11, ha="center", va="center")
        arrow(ax, bx - 0.02, y1 - 0.6, sx + 0.3, y1 - 0.6)
        n = len(units)
        for i, u in enumerate(units):
            yy = y1 - 1.3 - i * ((y1 - y0 - 1.8) / max(1, n - 1) if n > 1 else 0)
            txt(ax, bx + 0.35, yy, u, fs=9, va="center")
            ax.add_patch(Rectangle((bx + 0.9, yy - 0.3), 0.9, 0.6, fc=FILL["act"], ec="#8a8a8a", lw=0.6))
            arrow(ax, bx + 1.85, yy, bx + 2.45, yy, lw=0.8)
            valve(ax, bx + 2.75, yy)
            txt(ax, bx + 3.1, yy, f"g", fs=8.5, va="center", color=RED)
    txt(ax, 0.3, 0.9, "every head and every neuron\npasses through a valve g", fs=8.5, color=MUTED)


def panel_heads(ax):
    X0 = 8.6
    txt(ax, X0, 29.6, "b  Heads, by hand: h2 copies h1  (W_O = identity, to keep the numbers small)", fs=13, weight="bold")
    # step 1: what the heads write
    grid(ax, X0 + 0.6, 27.6, C, "data", "C: the item\nboth heads fetch", rows=EX, cols=["c1", "c2"])
    grid(ax, X0 + 3.6, 27.6, C, "act", "z1 (h1 writes)", cols=["", ""])
    grid(ax, X0 + 5.9, 27.6, C, "act", "z2 (h2 writes)", cols=["", ""])
    r_both = C + C
    grid(ax, X0 + 8.6, 27.6, r_both, "answer", "r = g1 z1 + g2 z2", cols=["", ""])
    txt(ax, X0 + 8.6, 24.85, "g1 = g2 = 1", fs=8.5, color=RED)
    txt(ax, X0 + 0.6, 24.2, "Target: copy the item, y = C.   Loss L = sum of squared errors.   Upkeep κ = 1 per head.",
        fs=9.5, color=INK)

    def block(x, label, r, W, gtxt, off=False):
        """r (left) x W (top) = y_hat (where they meet), then the loss."""
        txt(ax, x, 23.2, label, fs=10, weight="bold")
        txt(ax, x, 22.6, gtxt, fs=8.5, color=RED)
        we, _ = grid(ax, x + 1.75, 21.3, W, "weight", "W", cell=0.55)
        _, rb = grid(ax, x + 0.4, 19.95, r, "off" if off else "act", None, rows=EX, cell=0.55)
        yh = r @ W
        grid(ax, x + 1.75, 19.95, np.round(yh, 3), "answer", None, cell=0.55)
        txt(ax, x + 0.4, 19.95 + 0.12, "r", fs=8.5, va="bottom", color=MUTED)
        txt(ax, x + 1.75, rb - 0.1, "ŷ = r W", fs=8.5, color=MUTED)
        L = float(((C - yh) ** 2).sum())
        return L

    W_half = np.eye(2) / 2
    L0 = block(X0 + 0.0, "1  both open, re-fit", r_both, W_half, "W = ½ I")
    txt(ax, X0 + 0.0, 16.9, f"L = {L0:g}", fs=10, color=HAND)
    r1 = C.copy()
    L1 = block(X0 + 4.2, "2  close h2, re-fit", r1, np.eye(2), "W = I  (h1 takes h2's share)")
    txt(ax, X0 + 4.2, 16.9, f"L = {L1:g}\nvalue of h2 = {L1 - L0:g} < κ:\nclose h2", fs=10, color=HAND)
    L2 = block(X0 + 8.4, "3  close h2, NO re-fit", r1, W_half, "W stays ½ I")
    txt(ax, X0 + 8.4, 16.9, f"L = {L2:g}\nh2 looks worth {L2 - L0:g} > κ:\nkept by mistake", fs=10, color=HAND)
    L3 = block(X0 + 12.6, "4  then close h1, re-fit", np.zeros_like(C), np.zeros((2, 2)), "nothing left to fit with", off=True)
    txt(ax, X0 + 12.6, 16.9, f"L = {L3:g}\nvalue of h1 = {L3 - L1:g} > κ:\nkeep h1", fs=10, color=HAND)
    txt(ax, X0 + 16.9, 21.0, "Re-valued after every change:\nonce h2 is gone, h1 is the\nonly head carrying C, so its\nvalue jumps from 0 to 14.",
        fs=9.5, color=MUTED)


def panel_neurons(ax):
    X0 = 8.6
    txt(ax, X0, 14.6, "c  MLP neurons, by hand: target |c1|,  and |x| = 2·ReLU(x) − x", fs=13, weight="bold")
    # C (left) x W_in (top) = pre-activations, ReLU -> neurons
    grid(ax, X0 + 2.15, 13.0, W_IN, "weight", "W_in", cols=["n1", "n2", "n3"], cell=0.62)
    grid(ax, X0 + 0.6, 11.55, C, "data", None, rows=EX, cell=0.62)
    txt(ax, X0 + 0.6, 11.67, "C", fs=8.5, va="bottom", color=MUTED)
    grid(ax, X0 + 2.15, 11.55, PRE, "answer", None, cell=0.62)
    txt(ax, X0 + 2.15, 8.95, "C · W_in", fs=8.5, color=MUTED)
    arrow(ax, X0 + 4.15, 10.3, X0 + 4.95, 10.3)
    txt(ax, X0 + 4.55, 10.45, "ReLU", fs=8.5, ha="center", va="bottom", color=MUTED)
    grid(ax, X0 + 5.1, 11.55, NEUR, "answer", "neurons N", cols=["n1", "n2", "n3"], cell=0.62)
    for j in range(3):
        valve(ax, X0 + 5.1 + (j + 0.5) * 0.62, 8.55, r=0.24)
    txt(ax, X0 + 5.1, 8.1, "valves g1 g2 g3", fs=8.5, color=RED)
    grid(ax, X0 + 7.9, 11.55, TGT.reshape(-1, 1), "data", "target |c1|", cell=0.62)
    txt(ax, X0 + 0.6, 7.4, "The read-out sees c1 itself (the linear part) plus the open neurons, and is re-fitted each time.\n"
        "Upkeep κ = 0.5 per neuron.", fs=9.5)

    # the rounds, every value from a real re-fit
    def L_of(open_):
        Fm = np.column_stack([C[:, 0]] + [NEUR[:, j] for j in open_])
        return refit(Fm, TGT)[2]
    rounds, S, table = [], [0, 1, 2], []
    while True:
        base = L_of(S)
        vals = {j: L_of([i for i in S if i != j]) - base for j in S}
        row = [f"{vals[j]:g}" if j in S else "—" for j in range(3)]
        jmin = min(S, key=lambda j: (vals[j], j))
        if vals[jmin] < 0.5 and len(S) > 1:
            dec = f"close n{jmin + 1}"
            table.append((row, dec)); S = [i for i in S if i != jmin]
        else:
            table.append((row, "all worth κ: stop")); break
    grid(ax, X0 + 12.3, 13.0, [r for r, _ in table], "answer", "value of each open neuron",
         rows=[f"round {i + 1}" for i in range(len(table))], cols=["n1", "n2", "n3"], cell=0.62)
    for i, (_, dec) in enumerate(table):
        txt(ax, X0 + 14.3, 13.0 - (i + 0.5) * 0.62, dec, fs=9.5, va="center", color=HAND)
    txt(ax, X0 + 12.3, 10.8, "Round 1: n1, n2 and n3 are each replaceable\n(n1 and n2 are copies through the linear part),\n"
        "so all are worth 0. One closes per round.", fs=9, color=MUTED)

    # one re-fit worked out: round 2, remove n2 -> features [c1, n3]
    Fm = np.column_stack([C[:, 0], NEUR[:, 2]])
    w, yh, L = refit(Fm, TGT)
    x = X0 + 12.3
    txt(ax, x, 8.5, "round 2, remove n2: re-fit on [c1, n3]", fs=10, weight="bold")
    grid(ax, x + 1.5, 7.6, w.reshape(-1, 1), "answer", "w", cell=0.55)
    grid(ax, x + 0.2, 6.4, Fm, "data", None, rows=EX, cell=0.55)
    txt(ax, x + 0.2, 6.52, "c1  n3", fs=8, va="bottom", color=MUTED)
    grid(ax, x + 1.5, 6.4, yh.reshape(-1, 1), "answer", None, cell=0.55)
    txt(ax, x + 1.5, 4.05, "ŷ", fs=8.5, color=MUTED)
    grid(ax, x + 2.8, 6.4, TGT.reshape(-1, 1), "data", None, cell=0.55)
    txt(ax, x + 2.8, 4.05, "|c1|", fs=8.5, color=MUTED)
    grid(ax, x + 4.1, 6.4, ((TGT - yh) ** 2).reshape(-1, 1), "answer", None, cell=0.55)
    txt(ax, x + 4.1, 4.05, "err²", fs=8.5, color=MUTED)
    txt(ax, x + 5.2, 5.4, f"L = {L:g}\nvalue of n2 = {L:g}\n(n3 covers half of it)", fs=10, color=HAND)
    txt(ax, X0 + 0.6, 5.9, "Same story as the heads:\n• copies are worth 0\n• a useless unit is worth 0\n"
        "• a partial substitute lowers a\n  value but does not remove it\n• re-valuing after each closure\n  finds the 1 neuron |c1| needs",
        fs=9.5, color=MUTED)


def main():
    fig = plt.figure(figsize=(33 * 0.48, 30.5 * 0.48))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 33), ylim=(0.3, 30.8)); ax.axis("off")
    panel_model(ax)
    panel_heads(ax)
    ax.plot([8.6, 32.5], [15.4, 15.4], color="#dddddd", lw=1)
    panel_neurons(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"units_by_hand.{ext}"), facecolor="white")
    print("wrote figures/units_by_hand.png / .pdf")


if __name__ == "__main__":
    main()
