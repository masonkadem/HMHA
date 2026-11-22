"""
AI-by-Hand Visual Walkthrough of the Jacobian Lens (J-Space)
Matches the exact L-shaped (Falk scheme) aligned matrix layout of figures/layer_by_hand.png:
  - Left matrix (rows x inner) aligns horizontally with Result (rows x cols)
  - Top-right matrix (inner x cols) aligns vertically above Result (rows x cols)
  - Every single matrix shows its exact dimensions (2x2, 2x3, etc.) and uses exact tiny integers
    whose PyTorch sample z-scores (ddof=1) also simplify to exact integers [+1, 0, -1] and [0, +1, -1]!
  - ZERO colons, ZERO semicolons, ZERO em-dashes in rendered figure text.
"""
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"

BG = "#FFFFFF"
INK = "#1A1A1A"
MUTED = "#5A5A5A"
CRIMSON = "#B2182B"
TEAL = "#0F766E"
BLUE = "#2B5C8F"
PURPLE = "#7A2E6E"

FILL_INPUT = "#FAF0B8"    # AI-by-hand yellow for activations/inputs
FILL_WEIGHT = "#FFFFFF"   # Crisp white with crimson border for weights/Jacobian
FILL_JSPACE = "#E3F2F0"   # Soft teal for J-space pullback directions
FILL_WRONG = "#FBE9EC"    # Soft crimson tint for Logit Lens error
FILL_RIGHT = "#E3F2F0"    # Soft teal tint for exact J-space match
FILL_MID = "#EEF3F8"      # Soft blue tint for intermediate state
GRID_EC = "#9E9E9E"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "savefig.dpi": 320,
    "pdf.fonttype": 42,
})


def draw_matrix(ax, x0, y0, mat, cell=0.72, fill=FILL_WEIGHT, border=GRID_EC, border_lw=1.0,
                txt_col=INK, title="", dim_txt="", row_labels=None, col_labels=None,
                title_col=INK, bold_cells=None, highlight_fills=None):
    """Draw a crisp 1:1 square-cell matrix whose top-left cell starts at (x0, y0 + nrows*cell)."""
    nrows = len(mat)
    ncols = len(mat[0])
    w = ncols * cell
    h = nrows * cell

    for r in range(nrows):
        for c in range(ncols):
            cx = x0 + c * cell
            cy = y0 + (nrows - 1 - r) * cell
            fc = highlight_fills.get((r, c), fill) if highlight_fills else fill
            ax.add_patch(Rectangle((cx, cy), cell, cell, facecolor=fc, edgecolor=GRID_EC, lw=0.7, zorder=2))
            val = mat[r][c]
            is_b = (bold_cells and (r, c) in bold_cells)
            tc = bold_cells[(r, c)] if (bold_cells and (r, c) in bold_cells) else txt_col
            ax.text(cx + cell / 2, cy + cell / 2, str(val), fontsize=9.2,
                    fontweight="bold" if is_b else "normal", color=tc, ha="center", va="center", zorder=4)

    # Outer border
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor=border, lw=border_lw, zorder=5))

    # Column headers right above top edge
    top_y = y0 + h
    if col_labels:
        for c, cl in enumerate(col_labels):
            ax.text(x0 + (c + 0.5) * cell, top_y + 0.10, cl, fontsize=7.6, color=MUTED, ha="center", va="bottom")
        title_y = top_y + 0.44
    else:
        title_y = top_y + 0.14

    if title:
        full_t = f"{title}  {dim_txt}" if dim_txt else title
        ax.text(x0 + w / 2, title_y, full_t, fontsize=8.4, fontweight="bold", color=title_col, ha="center", va="bottom")
    elif dim_txt:
        ax.text(x0 + w / 2, title_y, dim_txt, fontsize=7.6, color=MUTED, ha="center", va="bottom")

    # Row labels to the left
    if row_labels:
        for r, rl in enumerate(row_labels):
            cy = y0 + (nrows - 1 - r) * cell + cell / 2
            ax.text(x0 - 0.14, cy, rl, fontsize=7.7, color=MUTED, ha="right", va="center")

    return x0, y0, w, h


def main():
    fig, ax = plt.subplots(figsize=(13.8, 12.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ax.set_xlim(-0.8, 18.0)
    ax.set_ylim(-0.9, 17.6)

    # Main Title
    ax.text(-0.5, 17.05, "The Jacobian Lens (J-space), by hand", fontsize=13.8, fontweight="bold", color=INK)
    ax.text(-0.5, 16.55, "Left matrix multiplies top-right matrix to fill the aligned result matrix   (2 prompts, 2 hidden dims, 3 words)",
            fontsize=8.9, color=MUTED)

    C = 0.68  # exact 1:1 square cell size
    GAP = 0.30

    H_l = [[3, 0], [0, 2]]
    M = [[0, 2], [1, 0]]
    H_fin = [[0, 6], [2, 0]]
    WU_T = [[0, 1, -1], [1, 0, -1]]
    LOGITS = [[6, 0, -6], [0, 2, -2]]
    LL_OUT = [[0, 3, -3], [2, 0, -2]]
    J_DIR = [[2, 0, -2], [0, 1, -1]]
    Z_OUT = [["+1", "0", "-1"], ["0", "+1", "-1"]]

    # =========================================================================
    # SECTION 1: Forward Pass (What the model actually computes after Layer l)
    # =========================================================================
    y1 = 11.75
    ax.text(-0.5, y1 + 4.18, r"1   Forward pass   remaining layers $M$ rotate $H_\ell$ before output head $W_U$",
            fontsize=10.2, fontweight="bold", color=BLUE)

    # Step 1a: H_l (2x2) * M (2x2) = H_final (2x2)
    x_hl = 1.05
    draw_matrix(ax, x_hl, y1, H_l, cell=C, fill=FILL_INPUT, border="#C9B458", border_lw=1.2,
                title=r"$H_\ell$", dim_txt="(2×2)", row_labels=["p1 (4 off)", "p2 (full)"], col_labels=["d1", "d2"])
    x_hf = x_hl + 2 * C + GAP
    draw_matrix(ax, x_hf, y1 + 2 * C + GAP, M, cell=C, fill=FILL_WEIGHT, border=CRIMSON, border_lw=1.4,
                title="M (later layers)", dim_txt="(2×2)", title_col=CRIMSON, col_labels=["d1'", "d2'"])
    draw_matrix(ax, x_hf, y1, H_fin, cell=C, fill=FILL_MID, border=BLUE, border_lw=1.2,
                txt_col=BLUE)
    ax.text(x_hf + C, y1 - 0.22, r"$H_{\mathrm{final}} = H_\ell M$  (2×2)", fontsize=8.0, fontweight="bold", color=BLUE, ha="center", va="top")

    # Arrow chaining H_final into W_U^T
    x_ar1 = x_hf + 2 * C + 0.26
    ax.annotate("", xy=(x_ar1 + 0.72, y1 + C), xytext=(x_ar1, y1 + C),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=10))

    # Step 1b: H_final (2x2) * W_U^T (2x3) = True Logits (2x3)
    x_hf2 = x_ar1 + 1.04
    draw_matrix(ax, x_hf2, y1, H_fin, cell=C, fill=FILL_MID, border=BLUE, border_lw=1.2,
                txt_col=BLUE, title=r"$H_{\mathrm{final}}$", dim_txt="(2×2)", title_col=BLUE)
    x_lg = x_hf2 + 2 * C + GAP
    draw_matrix(ax, x_lg, y1 + 2 * C + GAP, WU_T, cell=C, fill=FILL_WEIGHT, border=CRIMSON, border_lw=1.4,
                title=r"$W_U^\top$", dim_txt="(2×3)", title_col=CRIMSON, col_labels=["Grn", "Blu", "Red"])
    draw_matrix(ax, x_lg, y1, LOGITS, cell=C, fill="#FFFFFF", border=INK, border_lw=1.2,
                bold_cells={(0, 0): TEAL, (1, 1): CRIMSON},
                highlight_fills={(0, 0): FILL_RIGHT, (1, 1): FILL_WRONG})
    ax.text(x_lg + 1.5 * C, y1 - 0.22, "True logits  (2×3)", fontsize=8.0, fontweight="bold", color=INK, ha="center", va="top")

    ax.text(x_lg + 3 * C + 0.42, y1 + 1.5 * C, "p1 says Green (6)", fontsize=8.4, fontweight="bold", color=TEAL, va="center")
    ax.text(x_lg + 3 * C + 0.42, y1 + 0.5 * C, "p2 says Blue (2)", fontsize=8.4, fontweight="bold", color=CRIMSON, va="center")

    # =========================================================================
    # SECTION 2: Why Naive Logit Lens Fails (skips M -> reads backwards!)
    # =========================================================================
    y2 = 6.10
    ax.text(-0.5, y2 + 4.18, "2   Why naive Logit Lens gets fooled   skipping M reads both prompts backwards",
            fontsize=10.2, fontweight="bold", color=CRIMSON)

    draw_matrix(ax, x_hl, y2, H_l, cell=C, fill=FILL_INPUT, border="#C9B458", border_lw=1.2,
                title=r"$H_\ell$", dim_txt="(2×2)", row_labels=["p1 (4 off)", "p2 (full)"], col_labels=["d1", "d2"])
    x_ll = x_hl + 2 * C + GAP
    draw_matrix(ax, x_ll, y2 + 2 * C + GAP, WU_T, cell=C, fill=FILL_WEIGHT, border=CRIMSON, border_lw=1.4,
                title=r"$W_U^\top$ (skips M)", dim_txt="(2×3)", title_col=CRIMSON, col_labels=["Grn", "Blu", "Red"])
    draw_matrix(ax, x_ll, y2, LL_OUT, cell=C, fill="#FFFFFF", border=CRIMSON, border_lw=1.2,
                bold_cells={(0, 1): CRIMSON, (1, 0): CRIMSON},
                highlight_fills={(0, 1): FILL_WRONG, (1, 0): FILL_WRONG})
    ax.text(x_ll + 1.5 * C, y2 - 0.22, r"Logit Lens = $H_\ell W_U^\top$  (2×3)", fontsize=8.0, fontweight="bold", color=CRIMSON, ha="center", va="top")

    ax.text(x_ll + 3 * C + 0.50, y2 + 1.5 * C, "WRONG   picks Blue (+3) instead of Green", fontsize=8.4, fontweight="bold", color=CRIMSON, va="center")
    ax.text(x_ll + 3 * C + 0.50, y2 + 0.5 * C, "WRONG   picks Green (+2) instead of Blue", fontsize=8.4, fontweight="bold", color=CRIMSON, va="center")
    ax.text(x_ll + 3 * C + 0.50, y2 - 0.22, "Later layer M has not rotated axes d1 and d2 yet", fontsize=7.9, color=MUTED, style="italic", va="center")

    # =========================================================================
    # SECTION 3: Jacobian Lens (Pull W_U^T back through J = M, then read H_l!)
    # =========================================================================
    y3 = 0.45
    ax.text(-0.5, y3 + 4.18, r"3   Jacobian Lens   pull word directions back through $J$, then dot with $H_\ell$",
            fontsize=10.2, fontweight="bold", color=TEAL)

    # Step 3a: J = M (2x2) * W_U^T (2x3) = J_dir (2x3)
    draw_matrix(ax, x_hl, y3, M, cell=C, fill=FILL_WEIGHT, border=CRIMSON, border_lw=1.4,
                title="J", dim_txt="(2×2)", title_col=CRIMSON, row_labels=["d1", "d2"])
    ax.text(x_hl + C, y3 - 0.22, r"$\partial H_{\mathrm{fin}} / \partial H_\ell$", fontsize=7.6, color=CRIMSON, ha="center", va="top")
    x_jd = x_hl + 2 * C + GAP
    draw_matrix(ax, x_jd, y3 + 2 * C + GAP, WU_T, cell=C, fill=FILL_WEIGHT, border=CRIMSON, border_lw=1.4,
                title=r"$W_U^\top$", dim_txt="(2×3)", title_col=CRIMSON, col_labels=["Grn", "Blu", "Red"])
    draw_matrix(ax, x_jd, y3, J_DIR, cell=C, fill=FILL_JSPACE, border=TEAL, border_lw=1.4,
                txt_col=TEAL, bold_cells={(0, 0): TEAL, (1, 1): TEAL})
    ax.text(x_jd + 1.5 * C, y3 - 0.22, r"$J_{\mathrm{dir}} = J W_U^\top$  (2×3)", fontsize=8.0, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(x_jd + 1.5 * C, y3 - 0.55, "(in real LLMs averaged over clean prompts via autograd)", fontsize=7.3, color=MUTED, style="italic", ha="center", va="top")

    # Arrow from Step 3a to Step 3b
    x_ar3 = x_jd + 3 * C + 0.35
    ax.annotate("", xy=(x_ar3 + 0.72, y3 + C), xytext=(x_ar3, y3 + C),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2, mutation_scale=10))

    # Step 3b: H_l (2x2) * J_dir (2x3) = Scores (2x3) -> Z-score (2x3)
    x_hl3 = x_ar3 + 1.55
    draw_matrix(ax, x_hl3, y3, H_l, cell=C, fill=FILL_INPUT, border="#C9B458", border_lw=1.2,
                title=r"$H_\ell$", dim_txt="(2×2)", row_labels=["p1", "p2"])
    ax.text(x_hl3 + C, y3 - 0.22, "(centered)", fontsize=7.4, color=MUTED, ha="center", va="top")
    x_sc = x_hl3 + 2 * C + GAP
    draw_matrix(ax, x_sc, y3 + 2 * C + GAP, J_DIR, cell=C, fill=FILL_JSPACE, border=TEAL, border_lw=1.4,
                title=r"$J_{\mathrm{dir}}$", dim_txt="(2×3)", title_col=TEAL, col_labels=["Grn", "Blu", "Red"])
    draw_matrix(ax, x_sc, y3, LOGITS, cell=C, fill="#FFFFFF", border=TEAL, border_lw=1.3,
                bold_cells={(0, 0): TEAL, (1, 1): CRIMSON},
                highlight_fills={(0, 0): FILL_RIGHT, (1, 1): FILL_WRONG})
    ax.text(x_sc + 1.5 * C, y3 - 0.22, "J-space scores  (2×3)", fontsize=8.0, fontweight="bold", color=TEAL, ha="center", va="top")
    ax.text(x_sc + 1.5 * C, y3 - 0.55, "exact match to future logits!", fontsize=7.5, fontweight="bold", color=TEAL, ha="center", va="top")

    # Arrow to row z-score
    x_ar4 = x_sc + 3 * C + 0.28
    ax.annotate("", xy=(x_ar4 + 0.88, y3 + C), xytext=(x_ar4, y3 + C),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=10))
    ax.text(x_ar4 + 0.44, y3 + C + 0.16, "row\nz-score", fontsize=7.2, color=MUTED, ha="center", va="bottom")

    x_z = x_ar4 + 1.12
    draw_matrix(ax, x_z, y3, Z_OUT, cell=C, fill="#FFFFFF", border=PURPLE, border_lw=1.3,
                title="J-space z", dim_txt="(2×3)", title_col=PURPLE, col_labels=["Grn", "Blu", "Red"],
                bold_cells={(0, 0): TEAL, (1, 1): CRIMSON},
                highlight_fills={(0, 0): FILL_RIGHT, (1, 1): FILL_WRONG})
    ax.text(x_z + 1.5 * C, y3 - 0.22, "std = 6 (p1), 2 (p2)", fontsize=7.4, color=MUTED, ha="center", va="top")

    for ext in ("png", "pdf"):
        out_p = os.path.join(RES_DIR, f"jacobian_lens_by_hand.{ext}")
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.18, facecolor=BG)
    shutil.copy2(os.path.join(RES_DIR, "jacobian_lens_by_hand.png"),
                 os.path.join(ART_DIR, "jacobian_lens_by_hand.png"))
    plt.close(fig)
    print("Wrote jacobian_lens_by_hand.png/.pdf and copied to artifact dir.")


if __name__ == "__main__":
    main()
