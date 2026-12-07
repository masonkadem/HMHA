"""One transformer layer by hand: attention (QK^T, mask, softmax, A V, valve, W_O), MLP (W_in, ReLU, valves, W_out),
then the read-out, the re-fit when a unit is switched off, and the value of every unit.

3 tokens, d_model = 2, one head with d_head = 1, 3 ReLU neurons. Softmax is done 'sharp' (1 on the largest
allowed score), which a real softmax approaches when scores are scaled up. Every number is computed here.

  python experiments/figure_layer_by_hand.py  ->  figures/layer_by_hand.png / .pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, RED, HAND, STREAM = "#1b1b1b", "#6b6b6b", "#c0262d", "#8a1a7a", "#8aa6c1"
BLUE, GREEN = "#2f6b9a", "#3d7a2a"
FILL = {"data": "#fbe7a8", "weight": "#ffffff", "act": "#dce6f0", "mlp": "#e3efda", "ans": "#ffffff", "off": "#eeeeee"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "savefig.dpi": 220})
CELL = 0.62
TOK = ["t1", "t2", "t3"]

# ------------------------------------------------------------------ the layer
X = np.array([[1, 0], [0, 1], [1, 1]], float)
W_Q, W_K, W_V = np.array([[1], [1]], float), np.array([[-1], [1]], float), np.array([[-1], [1]], float)
W_O = np.array([[1, 1]], float)
W_IN = np.array([[-1, 0, 1], [-1, 0, 1]], float)
W_OUT = np.array([[-1, -1], [1, 0], [-1, 0]], float)
MASK = np.tril(np.ones((3, 3), bool))
KAPPA = 1.0


def forward(g):
    """g = (g_head, g_n1, g_n2, g_n3)."""
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    S = Q @ K.T
    Sm = np.where(MASK, S, -np.inf)
    A = (Sm == Sm.max(1, keepdims=True)).astype(float)
    z = A @ V
    out = (g[0] * z) @ W_O
    x1 = X + out
    pre = x1 @ W_IN
    H = np.maximum(pre, 0)
    m = (H * np.asarray(g[1:])) @ W_OUT
    return dict(Q=Q, K=K, V=V, S=S, A=A, z=z, out=out, x1=x1, pre=pre, H=H, m=m, x2=x1 + m)


F = forward([1, 1, 1, 1])
W_READ = np.array([[1.0], [1.0]])
Y = F["x2"] @ W_READ                                   # the target: the full model fits it exactly


def refit(x2):
    w = np.linalg.lstsq(x2, Y, rcond=None)[0]
    return np.round(w, 6), np.round(x2 @ w, 6), round(float(((Y - x2 @ w) ** 2).sum()), 6) + 0.0


def fmt(v):
    if isinstance(v, str):
        return v
    v = round(float(v), 4)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def grid(ax, x, y, vals, kind, title=None, rows=None, cols=None, mask=None, frame=None, tcol=None):
    vals = np.atleast_2d(np.asarray(vals, dtype=object))
    R, C = vals.shape
    for i in range(R):
        for j in range(C):
            off = mask is not None and not mask[i, j]
            ax.add_patch(Rectangle((x + j * CELL, y - (i + 1) * CELL), CELL, CELL,
                                   fc=FILL["off"] if off else FILL[kind], ec="#d77" if kind == "weight" else "#8a8a8a", lw=0.6))
            s = "–" if off else fmt(vals[i, j])
            ax.text(x + (j + 0.5) * CELL, y - (i + 0.5) * CELL, s, ha="center", va="center",
                    fontsize=10 if len(s) < 4 else 8.5, color=tcol or (HAND if kind == "ans" else INK))
    if kind == "weight" or frame:
        ax.add_patch(Rectangle((x, y - R * CELL), C * CELL, R * CELL, fill=False, ec=frame or RED, lw=1.6))
    if title:
        ax.text(x, y + (0.4 if cols else 0.1), title, ha="left", va="bottom", fontsize=9.5, color=INK)
    if rows:
        for i, r in enumerate(rows):
            ax.text(x - 0.1, y - (i + 0.5) * CELL, r, ha="right", va="center", fontsize=8, color=MUTED)
    if cols:
        for j, c in enumerate(cols):
            ax.text(x + (j + 0.5) * CELL, y + 0.04, c, ha="center", va="bottom", fontsize=8, color=MUTED)
    return x + C * CELL, y - R * CELL


def mul(ax, x, y, left, top, result, kl, kt, kr, tl=None, tt=None, tr=None, rows=None, tcols=None, mask=None, frame_top=None):
    """Tom Yeh layout: left matrix, top matrix above the result, result where they meet. (x, y) = top-left of left."""
    _, _ = grid(ax, x, y, left, kl, tl, rows=rows)
    rx = x + np.atleast_2d(left).shape[1] * CELL + 0.15
    tr_rows = np.atleast_2d(top).shape[0]
    grid(ax, rx, y + 0.15 + tr_rows * CELL, top, kt, tt, cols=tcols, frame=frame_top)
    grid(ax, rx, y, result, kr, None, mask=mask)
    if tr:
        ax.text(rx, y - np.atleast_2d(result).shape[0] * CELL - 0.12, tr, ha="left", va="top", fontsize=8.5, color=MUTED)
    return rx + np.atleast_2d(result).shape[1] * CELL


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=color, lw=lw))


def txt(ax, x, y, s, fs=9.5, color=INK, ha="left", va="top", weight="normal"):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, linespacing=1.3)


def valve(ax, x, y, label, r=0.25):
    ax.add_patch(Circle((x, y), r, fc="white", ec=RED, lw=1.5, zorder=6))
    ax.text(x, y, "×", ha="center", va="center", fontsize=9, color=RED, weight="bold", zorder=7)
    if label:
        ax.text(x, y - r - 0.08, label, ha="center", va="top", fontsize=8.5, color=RED)


def side_model(ax):
    S = 1.3
    ax.plot([S, S], [2.2, 27.2], color=STREAM, lw=6, solid_capstyle="butt", zorder=0)
    ax.add_patch(Polygon([[S - 0.9, 0.9], [S + 0.9, 0.9], [S + 0.5, 2.2], [S - 0.5, 2.2]], fc="white", ec=INK, lw=1))
    txt(ax, S, 1.55, "X", fs=9, ha="center", va="center")
    ax.add_patch(Polygon([[S - 0.5, 27.2], [S + 0.5, 27.2], [S + 0.9, 28.5], [S - 0.9, 28.5]], fc="#fff4f4", ec=RED, lw=1.2))
    txt(ax, S, 27.85, "w", fs=9, ha="center", va="center", color=RED)
    for (y0, y1, c, f, lab) in ((20.0, 25.4, BLUE, "#dce6f0", "1"), (12.6, 18.0, GREEN, "#e3efda", "2")):
        ax.add_patch(Polygon([[S + 0.4, y0], [S + 1.3, y0], [S + 1.3, y1], [S + 0.4, y1]], fc=f, ec=c, lw=1))
        txt(ax, S + 0.85, (y0 + y1) / 2, lab, fs=11, ha="center", va="center", weight="bold", color=c)
    ax.add_patch(Polygon([[S + 0.4, 2.6], [S + 1.3, 2.6], [S + 1.3, 10.8], [S + 0.4, 10.8]], fc="#fff4f4", ec=RED, lw=1))
    txt(ax, S + 0.85, 6.7, "3", fs=11, ha="center", va="center", weight="bold", color=RED)


def row_attention(ax):
    X0, y = 3.4, 24.6
    txt(ax, X0, 27.6, "1  Attention: one head (d_head = 1)", fs=13, weight="bold", color=BLUE)
    txt(ax, X0, 26.95, "Q, K, V at once: X on the left, [W_Q | W_K | W_V] on top", fs=9, color=MUTED)
    QKV = np.hstack([F["Q"], F["K"], F["V"]])
    e = mul(ax, X0 + 0.5, y, X, np.hstack([W_Q, W_K, W_V]), QKV, "data", "weight", "act",
            tl="X", tt=None, tr="Q   K   V", rows=TOK, tcols=["W_Q", "W_K", "W_V"])
    arrow(ax, e + 0.15, y - 0.9, e + 0.75, y - 0.9)
    e = mul(ax, e + 0.9, y, F["Q"], F["K"].T, F["S"], "act", "act", "ans", tl="Q", tr="scores = Q Kᵀ")
    txt(ax, e - 1.86, y + 0.98, "Kᵀ", fs=9, va="bottom", color=MUTED)
    arrow(ax, e + 0.15, y - 0.9, e + 0.75, y - 0.9)
    txt(ax, e + 0.45, y - 0.75, "mask,\nsoftmax", fs=8, ha="center", va="bottom", color=MUTED)
    x = e + 0.9
    grid(ax, x, y, F["A"], "ans", "A", mask=MASK)
    txt(ax, x, y - 3 * CELL - 0.12, "sharp softmax:\n1 on the largest\nscore allowed", fs=8.5, color=MUTED)
    rx = x + 3 * CELL + 0.15                                 # A (left) x V (top) = z
    grid(ax, rx, y + 0.15 + 3 * CELL, F["V"], "act", None)
    txt(ax, rx, y + 0.3 + 3 * CELL, "V", fs=9, va="bottom", color=MUTED)
    grid(ax, rx, y, F["z"], "ans", None)
    txt(ax, rx, y - 3 * CELL - 0.12, "z = A V", fs=8.5, color=MUTED)
    valve(ax, rx + CELL + 0.55, y - 0.93, "g_h")
    x = rx + CELL + 1.0
    e = mul(ax, x, y, F["z"], W_O, F["out"], "act", "weight", "ans", tl="g_h·z", tr="head out = z W_O")
    txt(ax, e - 2 * CELL, y + 0.3 + CELL, "W_O", fs=9, va="bottom", color=MUTED)
    txt(ax, e + 0.2, y - 0.75, "+ X =", fs=10, va="center")
    grid(ax, e + 1.2, y, F["x1"], "ans", "x1 (stream)", rows=None)


def row_mlp(ax):
    X0, y = 3.4, 16.4
    txt(ax, X0, 19.6, "2  MLP: three neurons, each with its own valve", fs=13, weight="bold", color=GREEN)
    e = mul(ax, X0 + 0.5, y, F["x1"], W_IN, F["pre"], "ans", "weight", "ans", tl="x1", rows=TOK,
            tcols=["n1", "n2", "n3"], tr="x1 W_in")
    txt(ax, e - 3 * CELL, y + 0.45 + 2 * CELL, "W_in", fs=9, va="bottom", color=MUTED)
    arrow(ax, e + 0.15, y - 0.9, e + 0.75, y - 0.9)
    txt(ax, e + 0.45, y - 0.75, "ReLU", fs=8.5, ha="center", va="bottom", color=MUTED)
    x = e + 0.9
    e = mul(ax, x, y, F["H"], W_OUT, F["m"], "mlp", "weight", "ans", tl="neurons H", tr="m = (g·H) W_out")
    txt(ax, x, y - 3 * CELL - 0.12, "n1 n2 n3", fs=8.5, color=MUTED)
    for j in range(3):
        valve(ax, x + (j + 0.5) * CELL, y - 3 * CELL - 0.75, None, r=0.22)
    txt(ax, x + 3 * CELL + 0.1, y - 3 * CELL - 0.75, "g1 g2 g3", fs=8.5, va="center", color=RED)
    txt(ax, e - 2 * CELL, y + 0.3 + 3 * CELL, "W_out", fs=9, va="bottom", color=MUTED)
    txt(ax, e + 0.2, y - 0.75, "+ x1 =", fs=10, va="center")
    grid(ax, e + 1.35, y, F["x2"], "ans", "x2 (stream)")
    txt(ax, e + 3.1, y - 0.2, "n2 is dead: ReLU gives\n0 on every token", fs=9, color=MUTED)


def row_value(ax):
    X0, y = 3.4, 8.9
    txt(ax, X0, 11.9, "3  Read-out, re-fit, and the value of each unit   (loss L = sum of squared errors, upkeep κ = 1)",
        fs=13, weight="bold", color=RED)

    def block(x, title, x2, w, note):
        txt(ax, x, y + 2.35, title, fs=10, weight="bold")
        _, yh, Lv = refit(x2)
        e = mul(ax, x, y, x2, np.round(w, 4), np.round(yh, 4), "ans", "weight", "ans", tl=None, rows=TOK, tr="ŷ = x2 w")
        txt(ax, x, y + 0.12, "x2", fs=8.5, va="bottom", color=MUTED)
        txt(ax, e - CELL, y + 0.3 + 2 * CELL, "w", fs=9, va="bottom", color=MUTED)
        grid(ax, e + 0.25, y, Y, "data", None)
        txt(ax, e + 0.25, y + 0.12, "y", fs=8.5, va="bottom", color=MUTED)
        txt(ax, x, y - 3 * CELL - 0.55, f"L = {Lv:g}\n{note}", fs=9.5, color=HAND)
        return Lv

    L0 = block(X0 + 0.5, "all units on", F["x2"], W_READ, "the read-out w fits y exactly")
    off1 = forward([1, 0, 1, 1]); w1, _, L1 = refit(off1["x2"])
    block(X0 + 5.2, "n1 off (g1 = 0), re-fit", off1["x2"], w1, f"w moves from (1, 1) to ({fmt(w1[0, 0])}, {fmt(w1[1, 0])}):\n"
          f"the stream covers for n1,\nso n1 is worth {L1 - L0:g}")
    off3 = forward([1, 1, 1, 0]); w3, _, L3 = refit(off3["x2"])
    block(X0 + 9.9, "n3 off (g3 = 0), re-fit", off3["x2"], w3, f"no w can fix it:\nn3 is worth {L3 - L0:g}")
    # the value table, then the rounds of the rule
    x = X0 + 14.9
    names = ["head", "n1", "n2", "n3"]
    S, rounds = [0, 1, 2, 3], []
    while True:
        def Lof(open_):
            g = [1.0 if u in open_ else 0.0 for u in range(4)]
            return refit(forward(g)["x2"])[2]
        base = Lof(S)
        v = {u: Lof([s for s in S if s != u]) - base for u in S}
        umin = min(S, key=lambda u: (v[u], u))
        row = [fmt(v[u]) if u in S else "—" for u in range(4)]
        if v[umin] < KAPPA and len(S) > 1:
            rounds.append((row, f"close {names[umin]}")); S = [s for s in S if s != umin]
        else:
            rounds.append((row, "all worth more than κ: stop")); break
    grid(ax, x, y + 1.0, [r for r, _ in rounds], "ans", "value = L(unit off, re-fit) − L(now)",
         rows=[f"round {i + 1}" for i in range(len(rounds))], cols=names)
    for i, (_, d) in enumerate(rounds):
        txt(ax, x + 4 * CELL + 0.15, y + 1.0 - (i + 0.5) * CELL, d, fs=9.5, va="center", color=HAND)
    txt(ax, x, y + 0.8 - len(rounds) * CELL - 0.3,
        "One unit closes per round, then every value\nis computed again. The head and n3 survive:\n"
        "the layer keeps exactly the parts y needs.", fs=9.5, color=MUTED)


def main():
    fig = plt.figure(figsize=(28 * 0.5, 29.2 * 0.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 28), ylim=(0.4, 29.6)); ax.axis("off")
    txt(ax, 0.3, 29.3, "One transformer layer, by hand: where the valves are, and how a unit is valued", fs=15, weight="bold")
    side_model(ax)
    row_attention(ax)
    row_mlp(ax)
    row_value(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"layer_by_hand.{ext}"), facecolor="white")
    print("wrote figures/layer_by_hand.png / .pdf")


if __name__ == "__main__":
    main()
