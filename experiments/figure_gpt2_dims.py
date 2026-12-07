"""GPT-2 small, with its shapes (TransformerLens names), and one head vs one MLP drawn TO SCALE.

Left: the residual stream picture used by Elhage et al. and Nanda: embed, 12 layers of (12 heads + 1 MLP) each adding
into the stream, unembed, every matrix labelled with its shape. Right: the weight matrices of one head and one MLP as
rectangles whose sides are their real dimensions, so the MLP's 24x is visible, plus 24 heads tiled to the same area.

  python experiments/figure_gpt2_dims.py  ->  figures/gpt2_dims.png / .pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, RED, STREAM = "#1b1b1b", "#6b6b6b", "#c0262d", "#8aa6c1"
BLUE, BLUE_F, GREEN, GREEN_F = "#2f6b9a", "#dce6f0", "#3d7a2a", "#e3efda"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "savefig.dpi": 220})
D, DH, DM, NH, NL, V = 768, 64, 3072, 12, 12, 50257
HEAD_W = 4 * D * DH + 3 * DH                     # W_Q, W_K, W_V, W_O slices and their biases
MLP_W = 2 * D * DM + DM + D


def txt(ax, x, y, s, fs=10, color=INK, ha="left", va="top", weight="normal", family=None):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, linespacing=1.35,
            family=family or "sans-serif")


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw))


def trap(ax, cx, y0, y1, w0, w1, fc, ec):
    ax.add_patch(Polygon([[cx - w0 / 2, y0], [cx + w0 / 2, y0], [cx + w1 / 2, y1], [cx - w1 / 2, y1]], fc=fc, ec=ec, lw=1.1))


def plus(ax, x, y):
    ax.add_patch(Circle((x, y), 0.26, fc="white", ec=INK, lw=1.1, zorder=4))
    ax.text(x, y, "+", fontsize=12, ha="center", va="center", color=INK, zorder=6)


def diagram(ax):
    txt(ax, 0.4, 25.5, "a  GPT-2 small, with the shape of every matrix", fs=13, weight="bold")
    S = 2.6
    ax.plot([S, S], [3.0, 21.8], color=STREAM, lw=8, solid_capstyle="butt", zorder=0)
    txt(ax, S - 0.45, 12.4, "residual\nstream\n[pos, d_model]\nd_model = 768", fs=9, color=MUTED, ha="right", va="center")
    # embed / unembed
    trap(ax, S, 1.3, 3.0, 1.0, 2.8, "white", INK)
    txt(ax, S, 2.15, "W_E", fs=10, ha="center", va="center")
    txt(ax, S + 1.7, 2.15, "W_E [d_vocab = 50257, d_model = 768]\n+ W_pos [n_ctx = 1024, 768]", fs=9, va="center")
    txt(ax, S, 0.95, "tokens [pos]", fs=9, ha="center", color=MUTED)
    trap(ax, S, 21.8, 23.5, 2.8, 1.0, "white", INK)
    txt(ax, S, 22.65, "W_U", fs=10, ha="center", va="center")
    txt(ax, S + 1.7, 22.65, "W_U [d_model = 768, d_vocab = 50257]  →  logits [pos, 50257]", fs=9, va="center")
    # one layer
    ax.add_patch(FancyBboxPatch((S + 0.7, 4.3), 8.0, 16.6, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="none", ec="#999999", lw=1.0, ls="--"))
    txt(ax, S + 8.55, 20.75, "one layer, × 12", fs=10, ha="right", color=MUTED, weight="bold")
    # attention: 12 heads in parallel, each an hourglass
    y0 = 5.2
    txt(ax, S + 1.0, y0 + 5.6, "attention: 12 heads side by side", fs=10, weight="bold", color=BLUE)
    for i in range(4):
        cx = S + 1.8 + i * 1.25
        trap(ax, cx, y0 + 0.4, y0 + 2.2, 1.0, 0.3, BLUE_F, BLUE); trap(ax, cx, y0 + 2.5, y0 + 4.3, 0.3, 1.0, BLUE_F, BLUE)
        txt(ax, cx, y0 + 4.5, f"h{i}", fs=8.5, ha="center", va="bottom", color=BLUE)
    txt(ax, S + 6.85, y0 + 2.35, "…  h11", fs=10, va="center", color=BLUE)
    txt(ax, S + 1.0, y0 + 0.05, "each head:  W_Q, W_K, W_V [768, 64]  ·  W_O [64, 768]", fs=8.8, color=BLUE)
    arrow(ax, S, y0 + 0.9, S + 1.25, y0 + 0.9); plus(ax, S, y0 + 4.0); arrow(ax, S + 1.25, y0 + 4.0, S + 0.28, y0 + 4.0)
    # MLP: a diamond
    y1 = 12.6
    txt(ax, S + 1.0, y1 + 7.6, "MLP: one per layer", fs=10, weight="bold", color=GREEN)
    cx = S + 4.0
    trap(ax, cx, y1 + 0.6, y1 + 3.3, 1.6, 6.2, GREEN_F, GREEN); trap(ax, cx, y1 + 3.7, y1 + 6.4, 6.2, 1.6, GREEN_F, GREEN)
    txt(ax, cx, y1 + 1.9, "W_in [768, 3072]", fs=9, ha="center", va="center", color=GREEN)
    txt(ax, cx, y1 + 3.5, "3072 neurons (GELU)", fs=8.5, ha="center", va="center", color=GREEN)
    txt(ax, cx, y1 + 5.1, "W_out [3072, 768]", fs=9, ha="center", va="center", color=GREEN)
    arrow(ax, S, y1 + 0.9, cx - 0.85, y1 + 0.9); plus(ax, S, y1 + 6.1); arrow(ax, cx - 0.85, y1 + 6.1, S + 0.28, y1 + 6.1)
    txt(ax, 0.4, 0.4, "Names as in TransformerLens (Nanda). LayerNorms and biases omitted from the drawing.", fs=8.5, color=MUTED)


def to_scale(ax):
    X0 = 14.6
    txt(ax, X0, 25.5, "b  One head vs one MLP, drawn to scale", fs=13, weight="bold")
    txt(ax, X0, 24.7, "every rectangle is a weight matrix; its sides are its real dimensions (768 = this tall)", fs=9.5, color=MUTED)
    u = 3.0 / D                                            # 768 numbers -> 3.0 units
    h = D * u
    # one head
    y = 23.6
    txt(ax, X0, y - 0.6, "one head", fs=11, weight="bold", color=BLUE)
    for i, nm in enumerate(["W_Q", "W_K", "W_V", "W_Oᵀ"]):
        x = X0 + 2.2 + i * (DH * u + 0.18)
        ax.add_patch(Rectangle((x, y - h), DH * u, h, fc=BLUE_F, ec=BLUE, lw=1.0))
        ax.text(x + DH * u / 2, y + 0.08, nm, fontsize=8.5, ha="center", va="bottom", color=BLUE, rotation=90)
    txt(ax, X0 + 4.0, y - 0.9, f"4 × (768 × 64)\n= {HEAD_W:,} weights", fs=10, color=BLUE)
    txt(ax, X0 + 2.0, y - h / 2, "768", fs=8.5, ha="right", va="center", color=MUTED)
    txt(ax, X0 + 2.2 + DH * u / 2, y - h - 0.1, "64", fs=8.5, ha="center", color=MUTED)
    # one MLP
    y = 19.0
    txt(ax, X0, y + 0.2, "one MLP", fs=11, weight="bold", color=GREEN, va="bottom")
    for j, nm in enumerate(["W_in", "W_outᵀ"]):
        yy = y - j * (h + 0.35)
        ax.add_patch(Rectangle((X0 + 2.2, yy - h), DM * u, h, fc=GREEN_F, ec=GREEN, lw=1.0))
        txt(ax, X0 + 2.0, yy - h / 2, nm, fs=9, ha="right", va="center", color=GREEN)
    nx = X0 + 2.2 + 700 * u                                 # one neuron: one column of W_in, one row of W_out
    for j in range(2):
        yy = y - j * (h + 0.35)
        ax.add_patch(Rectangle((nx, yy - h), 0.06, h, fc=RED, ec=RED, lw=0.6, zorder=5))
    txt(ax, X0 + 2.2 + DM * u / 2, y - 2 * h - 0.45, "3072", fs=8.5, ha="center", color=MUTED)
    txt(ax, X0 + 2.2, y - 2 * h - 0.95, f"2 × (768 × 3072)  =  {MLP_W:,} weights", fs=10, color=GREEN)
    txt(ax, nx + 0.15, y + 0.15, "one neuron (red, drawn wider so it shows): a column of W_in + a row of W_out = 1,537 weights", fs=8.8, color=RED, va="bottom")
    # 24 heads tiled to the same area
    y = 10.3
    txt(ax, X0, y + 0.2, f"24 heads tile exactly the same area:  {MLP_W:,} / {HEAD_W:,} = {MLP_W / HEAD_W:.1f}", fs=11,
        weight="bold", color=INK, va="bottom")
    tile = 4 * DH * u
    for r in range(2):
        for c in range(12):
            x = X0 + 2.2 + c * tile; yy = y - r * (h + 0.35)
            for i in range(4):
                ax.add_patch(Rectangle((x + i * DH * u, yy - h), DH * u, h, fc=BLUE_F, ec=BLUE, lw=0.4))
            ax.add_patch(Rectangle((x, yy - h), tile, h, fill=False, ec=BLUE, lw=1.2))
    txt(ax, X0 + 2.2, y - 2 * h - 0.6,
        "So with one price per weight (Murray: upkeep grows with volume), an MLP pays 24 heads' upkeep,\n"
        "and a head pays as much as 128 neurons. Per layer: 12 heads (2.36M) + 1 MLP (4.72M).\n"
        "12 layers ≈ 85M weights, plus the embeddings ≈ 39M: GPT-2 small's 124M.", fs=10)


def main():
    fig = plt.figure(figsize=(33 * 0.48, 26.2 * 0.48))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 33), ylim=(0, 26.2)); ax.axis("off")
    diagram(ax)
    to_scale(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"gpt2_dims.{ext}"), facecolor="white")
    print("wrote figures/gpt2_dims.png / .pdf")


if __name__ == "__main__":
    main()
