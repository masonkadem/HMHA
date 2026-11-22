"""
Nature-grade 3-panel figure for Study 4: The Sparse Cognitive Core (Multiple-Demand Network)
in Qwen3-1.7B across 7 zero-shot cognitive neuroscience tasks + unseen OOD English Perplexity.

  Top-Left  (a): Observed vs. 1000-trial null permutation counts of shared heads (>=4/6, >=5/6, 6/6; all p < 0.001)
  Top-Right (b): 28x16 head anatomy showing mid-layer localization of the 24-head Cognitive Core (L0-L17)
                 vs. Fluency-only (80) and Broadcast hubs (31)
  Bottom    (c): Full-width 6-row x 8-column colored double-dissociation scorecard matrix
                 (6 Hard Cognitive Tasks | Automatic Fluency & Unseen English OOD Perplexity)

Zero em-dashes, zero colons/semicolons, zero overlapping text.
Outputs results/study4_cognitive_core_figure.png and .pdf.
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
        d = json.load(f)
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
        "font.size": 8.6,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
    })

    fig = plt.figure(figsize=(12.4, 7.1), dpi=260)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.30], hspace=0.36, top=0.93, bottom=0.06, left=0.055, right=0.985)
    gs_top = outer[0].subgridspec(1, 2, width_ratios=[0.78, 1.45], wspace=0.22)

    # =========================================================================
    # PANEL a: Permutation Enrichment of Shared Cognitive Heads (Observed vs Null)
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    pt = d["permutation_test"]
    cats_a = [">= 4 of 6\ntasks", ">= 5 of 6\ntasks", "All 6 of 6\ntasks"]
    obs_v = [pt["ge4"]["obs"], pt["ge5"]["obs"], pt["eq6"]["obs"]]
    nul_v = [pt["ge4"]["null_mean"], pt["ge5"]["null_mean"], pt["eq6"]["null_mean"]]

    x = np.arange(3)
    w = 0.30
    gap = 0.04
    ax_a.bar(x - w / 2 - gap, nul_v, w, color="#bdbdbd", label="Shuffled null (1000x)")
    ax_a.bar(x + w / 2 + gap, obs_v, w, color=RED, label="Observed (p < 0.001)")

    for xi, (nv, ov) in enumerate(zip(nul_v, obs_v)):
        ax_a.text(xi - w / 2 - gap, nv + 1.5, f"{nv:.1f}", ha="center", va="bottom", fontsize=7.8, color=MUTED, fontweight="bold")
        ax_a.text(xi + w / 2 + gap, ov + 1.5, f"{ov:d}", ha="center", va="bottom", fontsize=8.2, color=RED, fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats_a, fontsize=8.1)
    ax_a.set_ylim(0, 82)
    ax_a.set_yticks([0, 20, 40, 60])
    ax_a.set_ylabel("Number of heads (of 448)")
    ax_a.set_title("a   Shared cognitive heads vs. chance", loc="left", fontsize=9.6, fontweight="bold", color=DARK, pad=8)
    ax_a.legend(fontsize=7.6, frameon=False, loc="upper right")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL b: 28x16 Head Anatomy (Cognitive Core vs Broadcast vs Fluency-only)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    L, H = d["arch"]["L"], d["arch"]["H"]
    core_pure = set(tuple(x) for x in d["core_sets"]["core_pure"])
    flu_only = set(tuple(x) for x in d["core_sets"]["fluency_only"])
    bc_set = set(tuple(x) for x in s1["broadcast_heads"])

    for l in range(L):
        for h in range(H):
            in_cp = (l, h) in core_pure
            in_bc = (l, h) in bc_set
            in_fl = (l, h) in flu_only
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
            ax_b.add_patch(Rectangle((l, h), 0.84, 0.80, fc=fc, ec=ec, lw=0.3))

    # Subtle vertical line marking L17 boundary (all 24 Core_Pure heads sit in L0..L17!)
    ax_b.axvline(17.92, color=RED, lw=0.95, ls=":", alpha=0.8)
    ax_b.set_xlim(-0.3, L + 0.1)
    ax_b.set_ylim(-0.3, H + 2.4)
    ax_b.set_xticks([0, 6, 12, 17, 22, 27])
    ax_b.set_yticks([0, 7, 15])
    ax_b.set_xlabel("Layer (all 24 Cognitive Core heads lie in Layers 0 to 17)")
    ax_b.set_ylabel("Head")
    ax_b.set_title("b   Anatomical separation across Qwen3-1.7B (448 heads)", loc="left", fontsize=9.6, fontweight="bold", color=DARK, pad=8)

    b_handles = [
        Patch(fc=RED, ec=RED, label=f"Cognitive Core ({len(core_pure - bc_set)})"),
        Patch(fc=DARK, ec=DARK, label=f"Core + Broadcast ({len(core_pure & bc_set)})"),
        Patch(fc=TEAL, ec=TEAL, label=f"Broadcast ({len(bc_set - core_pure)})"),
        Patch(fc=LIGHT_SLATE, ec=LIGHT_SLATE, label=f"Fluency only ({len(flu_only - bc_set)})"),
    ]
    ax_b.legend(
        handles=b_handles, fontsize=7.4, frameon=False, loc="upper center",
        ncol=4, columnspacing=0.85, handlelength=0.9, handletextpad=0.35,
        bbox_to_anchor=(0.50, 1.03),
    )
    for sp in ("top", "right", "left", "bottom"):
        ax_b.spines[sp].set_visible(False)

    # =========================================================================
    # PANEL c: Full-Width 6-Row x 8-Column Double Dissociation Scorecard Matrix
    # =========================================================================
    ax_c = fig.add_subplot(outer[1])
    dis = d["dissociation"]

    row_specs = [
        ("Full model (448)", "Full model", DARK, "normal"),
        ("24 Cognitive Core off (5.4%)", "Ablate Core_Pure (\\Flu, 24)", RED, "bold"),
        ("24 Random off (3 seeds)", "Random same-layer (24, 3s)", MUTED, "normal"),
        ("18 Exec Core off (4.0%)", "Ablate Exec_Core (18)", BLUE, "bold"),
        ("80 Fluency-only off (17.9%)", "Ablate Fluency_Only (80)", SLATE, "bold"),
        ("31 Broadcast off (6.9%)", "Ablate Broadcast (31)", TEAL, "bold"),
    ]
    cog_cols = ["A_not_B", "Stroop", "Math", "Logic", "Code", "MultiHop"]
    cog_labels = ["A-not-B", "Stroop", "Math", "Logic", "Code", "Multi-Hop"]

    cmap_red = LinearSegmentedColormap.from_list("w_red", ["#ffffff", "#f6d6d9", RED])
    cmap_slate = LinearSegmentedColormap.from_list("w_slate", ["#ffffff", "#d9e2ea", SLATE])

    # Column x-positions: 6 cognitive tasks | gap | Fluency | OOD PPL
    col_x = [0.0, 1.02, 2.04, 3.06, 4.08, 5.10, 6.46, 7.62]
    tw, th = 0.88, 0.72
    n_rows = len(row_specs)

    for r, (rlabel, key, rcol, rwt) in enumerate(row_specs):
        y = n_rows - 1 - r
        row = dis[key]
        # 6 cognitive tasks (columns 0..5)
        for ci, ck in enumerate(cog_cols):
            val = 100.0 * row[ck]
            fc = cmap_red(val / 100.0)
            ec = "#d8d8d8" if val < 10 else fc
            ax_c.add_patch(FancyBboxPatch(
                (col_x[ci] - tw / 2, y - th / 2), tw, th,
                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, zorder=2
            ))
            tcol = "white" if val > 58 else ("#999999" if val == 0 else "#222222")
            ax_c.text(col_x[ci], y, f"{val:.0f}%", ha="center", va="center",
                      fontsize=8.4, fontweight="bold", color=tcol, zorder=3)

        # Column 6: Automatic Fluency
        fval = 100.0 * row["Fluency"]
        fc = cmap_slate(fval / 100.0)
        ec = "#d8d8d8" if fval < 10 else fc
        ax_c.add_patch(FancyBboxPatch(
            (col_x[6] - tw / 2, y - th / 2), tw, th,
            boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, zorder=2
        ))
        tcol = "white" if fval > 58 else ("#999999" if fval == 0 else "#222222")
        ax_c.text(col_x[6], y, f"{fval:.0f}%", ha="center", va="center",
                  fontsize=8.4, fontweight="bold", color=tcol, zorder=3)

        # Column 7: Unseen English OOD Perplexity (lower is better; ~41 = intact, >60 degraded, >1e6 collapsed)
        ppl = row["OOD_PPL"]
        if ppl > 1000:
            p_str = ">10^6"
            p_fc, p_ec, p_tc = "#ffffff", "#d8d8d8", "#999999"
        elif ppl > 55:
            p_str = f"{ppl:.1f}"
            p_fc, p_ec, p_tc = "#eef2f6", "#c5d1dc", "#222222"
        else:
            p_str = f"{ppl:.1f}"
            p_fc, p_ec, p_tc = SLATE, SLATE, "white"
        ax_c.add_patch(FancyBboxPatch(
            (col_x[7] - 0.52, y - th / 2), 1.04, th,
            boxstyle="round,pad=0.02,rounding_size=0.08", fc=p_fc, ec=p_ec, lw=0.8, zorder=2
        ))
        ax_c.text(col_x[7], y, p_str, ha="center", va="center",
                  fontsize=8.3, fontweight="bold", color=p_tc, zorder=3)

        # Row label on left
        ax_c.text(-0.62, y, rlabel, ha="right", va="center", fontsize=8.4, fontweight=rwt, color=rcol)

    # Highlight frames on Cognitive Core (row 1 -> y = 4) and Exec Core (row 3 -> y = 2)
    full_left = col_x[0] - tw / 2 - 0.08
    full_w = (col_x[7] + 0.52) - (col_x[0] - tw / 2) + 0.16
    ax_c.add_patch(FancyBboxPatch(
        (full_left, 4 - th / 2 - 0.06), full_w, th + 0.12,
        boxstyle="round,pad=0.0,rounding_size=0.10", fc="none", ec=RED, lw=1.4, zorder=4
    ))
    ax_c.add_patch(FancyBboxPatch(
        (full_left, 2 - th / 2 - 0.06), full_w, th + 0.12,
        boxstyle="round,pad=0.0,rounding_size=0.10", fc="none", ec=BLUE, lw=1.25, zorder=4
    ))

    # Crisp dashed vertical divider between Hard Cognitive Tasks and Language Controls
    ax_c.plot([5.78, 5.78], [-0.48, n_rows - 0.40], color="#bbbbbb", lw=1.0, ls="--", zorder=1)
    ax_c.text(2.55, n_rows + 0.36, "Six hard cognitive tasks (zero-shot held-out accuracy)", ha="center", va="center",
              fontsize=8.4, fontweight="bold", color=RED)
    ax_c.text(7.04, n_rows + 0.36, "Language controls", ha="center", va="center",
              fontsize=8.4, fontweight="bold", color=SLATE)

    all_col_labels = cog_labels + ["Fluency", "OOD PPL\n(lower best)"]
    for cx, clab in zip(col_x, all_col_labels):
        ax_c.text(cx, n_rows - 0.14, clab, ha="center", va="center", fontsize=7.9, color="#333333", fontweight="bold")

    ax_c.set_xlim(-3.05, 8.32)
    ax_c.set_ylim(-0.60, n_rows + 0.68)
    ax_c.axis("off")
    ax_c.set_title("c   Causal double dissociation across cognition, executive control, and language fluency", loc="left",
                   fontsize=9.6, fontweight="bold", color=DARK, pad=6)

    out_png = os.path.join(RES_DIR, "study4_cognitive_core_figure.png")
    out_pdf = os.path.join(RES_DIR, "study4_cognitive_core_figure.pdf")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved Study 4 Cognitive Core figure to {out_png} and {out_pdf} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
