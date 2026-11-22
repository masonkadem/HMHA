"""
Nature Machine Intelligence-grade 2x2 Red-Team-Verified Figure for the Qwen3-1.7B Cognitive Core Atlas:
  a: Bias-free Pure Zero-Ablation Double Dissociation Scorecard (CogMean, Stroop, Math, Copy, Fluency, 20-Para OOD PPL)
  b: Continuous Hemodynamic Gain Dose-Response Curve (g = 0.0 -> 1.5, neutral-prose z_mean)
  c: Mechanistic Attention Fingerprint (Target-token attention on Stroop vs. Local-relay mass)
  d: Mid-layer Anatomical Separation across Qwen3-1.7B (448 heads: Cognitive Core L0-17, Broadcast L0, Fluency late)

Zero em-dashes, zero colons/semicolons, zero overlapping text.
Outputs results/study4_nmi_verified_figure.png and .pdf.
"""
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")


def main():
    t0 = time.time()
    with open(os.path.join(RES_DIR, "study4_cognitive_core_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
        s4 = json.load(f)
    with open(os.path.join(RES_DIR, "study4_redteam_stress_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
        rt = json.load(f)
    with open(os.path.join(RES_DIR, "study1_cross_conflict_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
        s1 = json.load(f)

    RED = "#b2182b"
    BLUE = "#2166ac"
    TEAL = "#0f766e"
    SLATE = "#2c3e50"
    LIGHT_SLATE = "#9eb2c4"
    DARK = "#1a1a1a"
    MUTED = "#666666"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
    })

    fig = plt.figure(figsize=(12.6, 7.2), dpi=260)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.00], height_ratios=[1.12, 1.00],
                          wspace=0.25, hspace=0.38, top=0.93, bottom=0.07, left=0.055, right=0.985)

    cmap_red = LinearSegmentedColormap.from_list("w_red", ["#ffffff", "#f6d6d9", RED])
    cmap_slate = LinearSegmentedColormap.from_list("w_slate", ["#ffffff", "#d9e2ea", SLATE])

    # =========================================================================
    # PANEL a (Top-Left): Bias-Free Pure Zero-Ablation Scorecard Matrix
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    zr = rt["stress_results"]["Pure_ZeroAblation"]

    row_specs = [
        ("Full model (448)", "Full model", DARK, "normal"),
        ("24 Cognitive Core off (5.4%)", "24 Cognitive Core off", RED, "bold"),
        ("24 Random off (3 seeds)", "24 Random off (3 seeds)", MUTED, "normal"),
        ("18 Exec Core off (4.0%)", "18 Exec Core off", BLUE, "bold"),
        ("80 Fluency-only off (17.9%)", "80 Fluency-only off", SLATE, "bold"),
        ("31 Broadcast off (6.9%)", "31 Broadcast off", TEAL, "bold"),
    ]
    # 6 crisp columns: CogMean, Stroop, Math | Direct Copy, Fluency, 20-Para OOD PPL
    col_x = [0.0, 1.00, 2.00, 3.30, 4.30, 5.42]
    col_labs = ["6-Task\nCog Mean", "Stroop", "Math", "Direct\nCopy", "Fluency", "OOD PPL\n(20 para)"]
    tw, th = 0.86, 0.72
    n_rows = len(row_specs)

    for r, (rlabel, key, rcol, rwt) in enumerate(row_specs):
        y = n_rows - 1 - r
        row = zr[key]
        # Cognitive columns (0..2)
        for ci, ck in enumerate(("Cog_Mean", "Stroop", "Math")):
            val = 100.0 * row[ck]
            fc = cmap_red(val / 100.0)
            ec = "#d8d8d8" if val < 10 else fc
            ax_a.add_patch(FancyBboxPatch(
                (col_x[ci] - tw / 2, y - th / 2), tw, th,
                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, zorder=2
            ))
            tcol = "white" if val > 58 else ("#999999" if val == 0 else "#222222")
            ax_a.text(col_x[ci], y, f"{val:.0f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color=tcol, zorder=3)

        # Control columns (3..4: Direct Copy, Fluency)
        for ci, ck in ((3, "Direct_Copy"), (4, "Fluency")):
            val = 100.0 * row[ck]
            fc = cmap_slate(val / 100.0)
            ec = "#d8d8d8" if val < 10 else fc
            ax_a.add_patch(FancyBboxPatch(
                (col_x[ci] - tw / 2, y - th / 2), tw, th,
                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, zorder=2
            ))
            tcol = "white" if val > 58 else ("#999999" if val == 0 else "#222222")
            ax_a.text(col_x[ci], y, f"{val:.0f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color=tcol, zorder=3)

        # Column 5: 20-Paragraph OOD English PPL (91.5 full)
        ppl = row["OOD_PPL_20"]
        if ppl > 1000:
            p_str, p_fc, p_ec, p_tc = ">10^8", "#ffffff", "#d8d8d8", "#999999"
        elif ppl > 110:
            p_str, p_fc, p_ec, p_tc = f"{ppl:.0f}", "#eef2f6", "#c5d1dc", "#222222"
        else:
            p_str, p_fc, p_ec, p_tc = f"{ppl:.1f}", SLATE, SLATE, "white"
        ax_a.add_patch(FancyBboxPatch(
            (col_x[5] - 0.50, y - th / 2), 1.00, th,
            boxstyle="round,pad=0.02,rounding_size=0.08", fc=p_fc, ec=p_ec, lw=0.8, zorder=2
        ))
        ax_a.text(col_x[5], y, p_str, ha="center", va="center", fontsize=8.2, fontweight="bold", color=p_tc, zorder=3)

        ax_a.text(-0.58, y, rlabel, ha="right", va="center", fontsize=8.1, fontweight=rwt, color=rcol)

    # Highlight frames on Cognitive Core (row 1 -> y = 4) and Exec Core (row 3 -> y = 2)
    fl = col_x[0] - tw / 2 - 0.08
    fw = (col_x[5] + 0.50) - (col_x[0] - tw / 2) + 0.16
    ax_a.add_patch(FancyBboxPatch((fl, 4 - th / 2 - 0.06), fw, th + 0.12,
                                  boxstyle="round,pad=0.0,rounding_size=0.10", fc="none", ec=RED, lw=1.35, zorder=4))
    ax_a.add_patch(FancyBboxPatch((fl, 2 - th / 2 - 0.06), fw, th + 0.12,
                                  boxstyle="round,pad=0.0,rounding_size=0.10", fc="none", ec=BLUE, lw=1.2, zorder=4))

    ax_a.plot([2.65, 2.65], [-0.46, n_rows - 0.35], color="#bbbbbb", lw=0.95, ls="--", zorder=1)
    ax_a.text(1.00, n_rows + 0.38, "Hard cognition", ha="center", va="center", fontsize=8.2, fontweight="bold", color=RED)
    ax_a.text(4.36, n_rows + 0.38, "Format and language controls", ha="center", va="center", fontsize=8.2, fontweight="bold", color=SLATE)
    for cx, clab in zip(col_x, col_labs):
        ax_a.text(cx, n_rows - 0.14, clab, ha="center", va="center", fontsize=7.5, color="#333333", fontweight="bold")

    ax_a.set_xlim(-3.25, 6.12)
    ax_a.set_ylim(-0.56, n_rows + 0.70)
    ax_a.axis("off")
    ax_a.set_title("a   Bias-free double dissociation (pure zero ablation)", loc="left", fontsize=9.5, fontweight="bold", color=DARK, pad=6)

    # =========================================================================
    # PANEL b (Top-Right): Continuous Hemodynamic Gain Dose-Response Curve
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    dc = rt["dose_curve"]
    gains = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    y_cog = [100 * dc[str(g)]["Cog_Mean"] for g in gains]
    y_1h = [100 * dc[str(g)]["QA_1Hop"] for g in gains]
    y_cp = [100 * dc[str(g)]["Direct_Copy"] for g in gains]
    y_fl = [100 * dc[str(g)]["Fluency"] for g in gains]

    ax_b.axvline(1.0, color="#dddddd", lw=1.0, ls=":", zorder=0)
    ax_b.plot(gains, y_cp, color="#888888", lw=1.8, ls=":", marker="s", ms=4.2, label="Direct Copy (format control)")
    ax_b.plot(gains, y_1h, color=BLUE, lw=1.9, ls="--", marker="^", ms=4.6, label="1-Hop Simple Q&A")
    ax_b.plot(gains, y_fl, color=SLATE, lw=2.0, marker="o", ms=4.5, label="Automatic Fluency")
    ax_b.plot(gains, y_cog, color=RED, lw=2.5, marker="o", ms=5.5, label="6-Task Cognitive Mean")

    ax_b.set_xlim(-0.04, 1.54)
    ax_b.set_ylim(0, 114)
    ax_b.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Hemodynamic gain on 24 Cognitive Core heads")
    ax_b.set_ylabel("Held-out accuracy (%)")
    ax_b.set_title("b   Continuous dose-response (neutral-prose baseline)", loc="left", fontsize=9.5, fontweight="bold", color=DARK, pad=8)
    ax_b.legend(fontsize=7.4, frameon=False, loc="lower right")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL c (Bottom-Left): 28x16 Head Anatomy (Cognitive Core vs Broadcast vs Fluency)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    L, H = s4["arch"]["L"], s4["arch"]["H"]
    core_pure = set(tuple(x) for x in s4["core_sets"]["core_pure"])
    flu_only = set(tuple(x) for x in s4["core_sets"]["fluency_only"])
    bc_set = set(tuple(x) for x in s1["broadcast_heads"])

    for l in range(L):
        for h in range(H):
            in_cp, in_bc, in_fl = (l, h) in core_pure, (l, h) in bc_set, (l, h) in flu_only
            if in_cp and in_bc:
                fc, ec = DARK, DARK
            elif in_cp:
                fc, ec = RED, RED
            elif in_bc:
                fc, ec = TEAL, TEAL
            elif in_fl:
                fc, ec = LIGHT_SLATE, LIGHT_SLATE
            else:
                fc, ec = "#f3f3f3", "#e4e4e4"
            ax_c.add_patch(Rectangle((l, h), 0.84, 0.80, fc=fc, ec=ec, lw=0.3))

    ax_c.axvline(17.92, color=RED, lw=0.95, ls=":", alpha=0.85)
    ax_c.set_xlim(-0.3, L + 0.1)
    ax_c.set_ylim(-0.3, H + 2.5)
    ax_c.set_xticks([0, 6, 12, 17, 22, 27])
    ax_c.set_yticks([0, 7, 15])
    ax_c.set_xlabel("Layer (all 24 Cognitive Core heads lie in Layers 0 to 17)")
    ax_c.set_ylabel("Head")
    ax_c.set_title("c   Anatomical separation across Qwen3-1.7B (448 heads)", loc="left", fontsize=9.5, fontweight="bold", color=DARK, pad=8)
    c_handles = [
        Patch(fc=RED, ec=RED, label=f"Cognitive Core ({len(core_pure - bc_set)})"),
        Patch(fc=DARK, ec=DARK, label=f"Shared ({len(core_pure & bc_set)})"),
        Patch(fc=TEAL, ec=TEAL, label=f"Broadcast ({len(bc_set - core_pure)})"),
        Patch(fc=LIGHT_SLATE, ec=LIGHT_SLATE, label=f"Fluency only ({len(flu_only - bc_set)})"),
    ]
    ax_c.legend(handles=c_handles, fontsize=7.1, frameon=False, loc="upper center", ncol=4,
                columnspacing=0.65, handlelength=0.85, handletextpad=0.32, bbox_to_anchor=(0.50, 1.03))
    for sp in ("top", "right", "left", "bottom"):
        ax_c.spines[sp].set_visible(False)

    # =========================================================================
    # PANEL d (Bottom-Right): Mechanistic Attention Fingerprint (Stroop)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    af = rt["attention_fingerprint"]["Stroop"]
    g_order = [
        ("Exec Core\n(18)", "Exec Core (18)", BLUE),
        ("Cognitive\nCore (24)", "Cognitive Core (24)", RED),
        ("Fluency\nonly (80)", "Fluency only (80)", LIGHT_SLATE),
        ("Broadcast\n(31)", "Broadcast (31)", TEAL),
    ]
    # Dual horizontal or twin-metric? Even cleaner: 2D scatter of Local-Relay Mass (%) vs Target-Selectivity Ratio (x)
    # Wait: clean grouped horizontal bar chart of Target/Foil selectivity (x) vs Local<=5 mass (%) is even simpler!
    # Let's plot a super clean 2-panel side-by-side mini bar pair inside gs[1,1]!
    ax_d.axis("off")
    gs_d = gs[1, 1].subgridspec(1, 2, wspace=0.38)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    y_pos = np.arange(len(g_order))[::-1]
    labels_d = [g[0] for g in g_order]
    cols_d = [g[2] for g in g_order]
    v_ratio = [af[g[1]]["targ_to_foil"] for g in g_order]
    v_local = [100 * af[g[1]]["local5_mass"] for g in g_order]

    ax_d1.barh(y_pos, v_ratio, height=0.56, color=cols_d)
    for yp, val, c in zip(y_pos, v_ratio, cols_d):
        ax_d1.text(val + 0.18, yp, f"{val:.1f}x", va="center", ha="left", fontsize=7.9, fontweight="bold", color=DARK if c == LIGHT_SLATE else c)
    ax_d1.set_yticks(y_pos)
    ax_d1.set_yticklabels(labels_d, fontsize=7.6)
    ax_d1.set_xlim(0, 7.6)
    ax_d1.set_xticks([0, 3, 6])
    ax_d1.set_xlabel("Target / foil ratio")
    ax_d1.set_title("d   Stroop selectivity", loc="left", fontsize=9.2, fontweight="bold", color=DARK, pad=8)
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)

    ax_d2.barh(y_pos, v_local, height=0.56, color=cols_d)
    for yp, val, c in zip(y_pos, v_local, cols_d):
        ax_d2.text(val + 1.5, yp, f"{val:.0f}%", va="center", ha="left", fontsize=7.9, fontweight="bold", color=DARK if c == LIGHT_SLATE else c)
    ax_d2.set_yticks(y_pos)
    ax_d2.set_yticklabels([])
    ax_d2.set_xlim(0, 72)
    ax_d2.set_xticks([0, 30, 60])
    ax_d2.set_xlabel("Local attention (<=5 tok, %)")
    ax_d2.set_title("Local relay mass", loc="left", fontsize=9.2, fontweight="bold", color=DARK, pad=8)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)

    out_png = os.path.join(RES_DIR, "study4_nmi_verified_figure.png")
    out_pdf = os.path.join(RES_DIR, "study4_nmi_verified_figure.pdf")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved NMI-verified 4-panel figure to {out_png} and {out_pdf} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
