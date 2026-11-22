"""
Simple Color-Coded Trapezoid Architecture Diagram of Where the Jacobian Lens Happens:
Shows 3 identical Transformer trapezoid towers side by side on pure white, matching
jacobian_lens_by_hand.png and figures/layer_by_hand.png colors:
  1. Forward pass (Blue upward arrows through Embed -> Early layers -> H_l -> Later layers M -> Output head W_U)
  2. Naive Logit Lens (Crimson dashed bypass arrow jumping straight from H_l over M to W_U -> reads backwards)
  3. Jacobian Lens / J-space (Teal backward pullback arrow from W_U down through M to create J_dir right at Layer l,
     meeting H_l for an exact match to future logits)
Also marks exactly where our deleted override heads (L13, L17) sit inside Qwen3-1.7B!
ZERO colons, ZERO semicolons, ZERO em-dashes.
"""
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"

BG = "#FFFFFF"
INK = "#1A1A1A"
MUTED = "#5E5E5E"
GRAY_LT = "#F2F2F2"
GRAY_MD = "#BDBDBD"
GRAY_TXT = "#9A9A9A"

BLUE = "#2B5C8F"
BLUE_BG = "#EBF2FA"
CRIMSON = "#B2182B"
CRIMSON_BG = "#FBE9EC"
TEAL = "#0F766E"
TEAL_BG = "#E3F2F0"
AMBER_BG = "#FAF0B8"
AMBER_EC = "#C2A83E"
PURPLE = "#7A2E6E"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "savefig.dpi": 340,
    "pdf.fonttype": 42,
})


def draw_trapezoid(ax, cx, y_bot, h, w_bot, w_top, fc, ec, lw=1.3, ls="-", zorder=3):
    verts = [
        (cx - w_bot / 2, y_bot),
        (cx + w_bot / 2, y_bot),
        (cx + w_top / 2, y_bot + h),
        (cx - w_top / 2, y_bot + h),
        (cx - w_bot / 2, y_bot),
    ]
    codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=fc, edgecolor=ec, lw=lw, ls=ls, zorder=zorder))


def draw_straight_arrow(ax, x0, y0, x1, y1, col, lw=1.8, ls="-", ms=11, zorder=6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=ms), zorder=zorder)


def draw_curved_arrow(ax, p0, p1, col, rad=0.45, lw=1.9, ls="-", ms=11, zorder=7):
    arr = FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>", color=col, lw=lw, linestyle=ls,
                          mutation_scale=ms, zorder=zorder)
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(14.4, 8.1))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ax.set_xlim(-0.8, 18.3)
    ax.set_ylim(-0.7, 9.85)

    # Title
    ax.text(-0.5, 9.42, "Where the Jacobian Lens happens inside a Transformer",
            fontsize=13.4, fontweight="bold", color=INK)
    ax.text(-0.5, 9.00, "Same model stack across all 3 columns   arrows are colored by block and computation path",
            fontsize=8.8, color=MUTED)

    # Vertical block geometry shared across all 3 columns
    Y_EMB = 0.35;  H_EMB = 0.72    # Bottom trapezoid: Embed X (wider bottom -> narrower top)
    Y_EAR = 1.65;  H_EAR = 1.12    # Early layers (L0 to L17)
    Y_HL  = 3.25;  H_HL  = 0.62    # Pause state H_l (yellow bar)
    Y_LAT = 4.45;  H_LAT = 1.35    # Later layers M (L18 to L27)
    Y_WU  = 6.38;  H_WU  = 0.76    # Top inverted trapezoid: Output head W_U (narrow bottom -> wide top)

    cols_x = [1.85, 7.25, 12.95]

    col_meta = [
        (cols_x[0], "1   Forward pass", "Runs all layers up to output", BLUE),
        (cols_x[1], "2   Naive Logit Lens", "Skips later layers M (reads wrong)", CRIMSON),
        (cols_x[2], "3   Jacobian Lens (J-space)", r"Pulls $W_U$ back through M to Layer $\ell$", TEAL),
    ]

    for idx, (cx, ctitle, csub, hcol) in enumerate(col_meta):
        # Column header well clear above top logits
        ax.text(cx - 2.05, 8.42, ctitle, fontsize=10.3, fontweight="bold", color=hcol, ha="left", va="bottom")
        ax.text(cx - 2.05, 8.10, csub, fontsize=7.9, color=MUTED, ha="left", va="bottom")

        # 1. Bottom Embed Trapezoid (wide bottom -> narrow top, matching layer_by_hand.png!)
        e_fc, e_ec = (GRAY_LT, GRAY_MD) if idx == 1 else (BLUE_BG, BLUE) if idx == 0 else (GRAY_LT, "#888888")
        draw_trapezoid(ax, cx, Y_EMB, H_EMB, w_bot=2.55, w_top=1.85, fc=e_fc, ec=e_ec, lw=1.2)
        ax.text(cx, Y_EMB + H_EMB / 2, "Prompt tokens X", fontsize=8.0, fontweight="bold",
                color=INK if idx != 1 else MUTED, ha="center", va="center", zorder=5)

        # 2. Early Layers Trapezoid (L0 to L17 — where our 4 deleted heads sit!)
        ear_fc = BLUE_BG if idx == 0 else GRAY_LT
        ear_ec = BLUE if idx == 0 else "#888888"
        draw_trapezoid(ax, cx, Y_EAR, H_EAR, w_bot=2.15, w_top=2.15, fc=ear_fc, ec=ear_ec, lw=1.25)
        ax.text(cx, Y_EAR + H_EAR * 0.64, "Early layers", fontsize=8.2, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
        ax.text(cx, Y_EAR + H_EAR * 0.30, "L0 to L17 (4 heads off)", fontsize=7.1, color=MUTED, ha="center", va="center", zorder=5)

        # Arrow Embed -> Early
        draw_straight_arrow(ax, cx, Y_EMB + H_EMB, cx, Y_EAR - 0.02, BLUE if idx == 0 else "#777777", lw=1.5)

        # 3. Middle State H_l (Yellow highlight box — the layer we pause & inspect!)
        ax.add_patch(Rectangle((cx - 1.12, Y_HL), 2.24, H_HL, facecolor=AMBER_BG, edgecolor=AMBER_EC, lw=1.4, zorder=4))
        ax.text(cx, Y_HL + H_HL / 2, r"State $H_\ell$  ([3, 0] / [0, 2])",
                fontsize=7.9, fontweight="bold", color=INK, ha="center", va="center", zorder=5)

        # Arrow Early -> H_l
        draw_straight_arrow(ax, cx, Y_EAR + H_EAR, cx, Y_HL - 0.02, BLUE if idx == 0 else "#777777", lw=1.5)

        # 4. Later Layers M Trapezoid (L18 to L27)
        if idx == 0:
            m_fc, m_ec, m_ls, m_tc = BLUE_BG, BLUE, "-", BLUE
        elif idx == 1:
            m_fc, m_ec, m_ls, m_tc = "#F7F7F7", GRAY_MD, "--", GRAY_TXT
        else:
            m_fc, m_ec, m_ls, m_tc = TEAL_BG, TEAL, "-", TEAL
        draw_trapezoid(ax, cx, Y_LAT, H_LAT, w_bot=2.15, w_top=1.78, fc=m_fc, ec=m_ec, lw=1.4, ls=m_ls)
        ax.text(cx, Y_LAT + H_LAT * 0.64, "Later layers M", fontsize=8.3, fontweight="bold", color=m_tc, ha="center", va="center", zorder=5)
        ax.text(cx, Y_LAT + H_LAT * 0.32, "L18 to L27 (rotates axes)" if idx != 1 else "SKIPPED by Logit Lens",
                fontsize=7.0, color=m_tc if idx == 1 else MUTED, style="italic" if idx == 1 else "normal",
                ha="center", va="center", zorder=5)

        # 5. Top Inverted Trapezoid: Output Head W_U (narrow bottom -> wide top, matching layer_by_hand.png!)
        draw_trapezoid(ax, cx, Y_WU, H_WU, w_bot=1.78, w_top=2.55, fc=CRIMSON_BG, ec=CRIMSON, lw=1.4)
        ax.text(cx, Y_WU + H_WU * 0.56, r"Output head $W_U$", fontsize=8.2, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)
        ax.text(cx, Y_WU + H_WU * 0.22, "Grn, Blu, Red", fontsize=7.0, color=MUTED, ha="center", va="center", zorder=5)

        # --- Column-specific colored flow arrows & readouts ---
        if idx == 0:
            draw_straight_arrow(ax, cx, Y_HL + H_HL, cx, Y_LAT - 0.02, BLUE, lw=2.0)
            draw_straight_arrow(ax, cx, Y_LAT + H_LAT, cx, Y_WU - 0.02, BLUE, lw=2.0)
            ax.text(cx + 0.14, Y_LAT + H_LAT + 0.28, r"$H_{\mathrm{final}} = H_\ell M$",
                    fontsize=7.6, fontweight="bold", color=BLUE, ha="left", va="center")
            draw_straight_arrow(ax, cx, Y_WU + H_WU, cx, Y_WU + H_WU + 0.38, BLUE, lw=1.8, ms=10)
            ax.text(cx, Y_WU + H_WU + 0.46, "True logits   Green (6) / Blue (2)",
                    fontsize=7.8, fontweight="bold", color=BLUE, ha="center", va="bottom")

        elif idx == 1:
            draw_curved_arrow(ax, (cx + 1.14, Y_HL + H_HL / 2), (cx + 1.06, Y_WU + H_WU / 2),
                              col=CRIMSON, rad=0.48, lw=2.1, ls="--", ms=12)
            ax.text(cx + 2.15, Y_LAT + H_LAT * 0.52, "jumps over M\ndirectly to W_U",
                    fontsize=7.6, fontweight="bold", color=CRIMSON, ha="left", va="center")
            draw_straight_arrow(ax, cx, Y_WU + H_WU, cx, Y_WU + H_WU + 0.38, CRIMSON, lw=1.8, ms=10)
            ax.text(cx, Y_WU + H_WU + 0.46, "WRONG   Blue (+3) / Green (+2)",
                    fontsize=7.8, fontweight="bold", color=CRIMSON, ha="center", va="bottom")

        else:
            # Teal trapezoid for J_dir sitting cleanly right beside H_l with room for a crisp purple arrow
            j_cx = cx + 2.75
            # Step 1: Bold TEAL downward arrow from right side of W_U through M's Jacobian down into top of J_dir!
            draw_curved_arrow(ax, (cx + 1.15, Y_WU + H_WU * 0.42), (j_cx - 0.05, Y_HL + H_HL + 0.12),
                              col=TEAL, rad=-0.32, lw=2.2, ls="-", ms=12)
            ax.text(cx + 2.76, Y_LAT + H_LAT * 0.80, r"Step 1   pull $W_U$ back",
                    fontsize=7.6, fontweight="bold", color=TEAL, ha="left", va="center")
            ax.text(cx + 2.76, Y_LAT + H_LAT * 0.48, r"through $J = \partial H_{\mathrm{fin}}/\partial H_\ell$",
                    fontsize=7.4, color=TEAL, ha="left", va="center")

            draw_trapezoid(ax, j_cx, Y_HL - 0.05, H_HL + 0.10, w_bot=1.52, w_top=1.78, fc=TEAL_BG, ec=TEAL, lw=1.4)
            ax.text(j_cx, Y_HL + H_HL * 0.62, r"$J_{\mathrm{dir}} = J W_U^\top$",
                    fontsize=7.7, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
            ax.text(j_cx, Y_HL + H_HL * 0.18, "J-space probes", fontsize=6.9, color=MUTED, ha="center", va="center", zorder=5)

            # Step 2: Crisp PURPLE horizontal arrow from H_l -> J_dir right at Layer l
            draw_straight_arrow(ax, cx + 1.16, Y_HL + H_HL / 2, j_cx - 0.88, Y_HL + H_HL / 2, PURPLE, lw=2.1, ms=11)
            ax.text(j_cx, Y_HL - 0.34, r"Step 2   dot at Layer $\ell$", fontsize=7.6, fontweight="bold", color=PURPLE, ha="center", va="center")
            ax.text(j_cx, Y_HL - 0.72, "Exact match\nGreen (6) / Blue (2)\nz = [+1, 0, -1]",
                    fontsize=7.6, fontweight="bold", color=PURPLE, ha="center", va="top")

    # Clean bottom color legend tying blocks to colors
    y_leg = -0.35
    leg_specs = [
        (-0.45, AMBER_BG, AMBER_EC, r"Inspected state $H_\ell$ (yellow)"),
        (3.75, BLUE_BG, BLUE, "Forward pass through layers (blue)"),
        (8.75, CRIMSON_BG, CRIMSON, r"Output head $W_U$ / Logit Lens skip (crimson)"),
        (14.15, TEAL_BG, TEAL, "Jacobian pullback J-space (teal)"),
    ]
    for lx, fc, ec, txt in leg_specs:
        ax.add_patch(Rectangle((lx, y_leg), 0.30, 0.24, facecolor=fc, edgecolor=ec, lw=1.1))
        ax.text(lx + 0.40, y_leg + 0.12, txt, fontsize=7.6, color=INK, va="center")

    for ext in ("png", "pdf"):
        out_p = os.path.join(RES_DIR, f"jacobian_lens_trapezoids.{ext}")
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.16, facecolor=BG)
    shutil.copy2(os.path.join(RES_DIR, "jacobian_lens_trapezoids.png"),
                 os.path.join(ART_DIR, "jacobian_lens_trapezoids.png"))
    plt.close(fig)
    print("Wrote jacobian_lens_trapezoids.png/.pdf and copied to artifact dir.")


if __name__ == "__main__":
    main()
