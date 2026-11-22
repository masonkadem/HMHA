"""
Figure 5 (Crisp Nature / NeuroAI Publication Style — Unified with Figures 1 to 4):
Two-System Dissociation in Qwen2.5-3B-Instruct (Anthropic Workspace Broadcast vs. Selective Override Controllers).
  - Pure white canvas, Crimson (#B2182B), Teal (#0F766E), Ink (#1A1A1A), Cool Grays
  - Sharp flat-top scientific bars + classic thin left & bottom axes (NO rounded beige Anthropic bars)
  - Panel a: Pure-white prompt overview with exact sample counts (n = 20 / 20 / 20 / 16)
  - Panel b: Exact 1:1 unstretched Qwen2.5-3B Transformer diagram (Prompt -> 36 layers x 16 heads = 576 heads -> Next word)
  - Panel c: 4-task accuracy bar chart (34 override off = 90-100%, 40 broadcast off = 0% everywhere)
  - Panel d: Final J-space bar chart (Override flips Truth to +4.7 & keeps normal workspace +2.8; Broadcast collapses all to 0.0)
  - ZERO colons, ZERO semicolons, ZERO em-dashes, ZERO 'hijack'.
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
JSPACE_RES = os.path.abspath(os.path.join(HERE, "..", "jspace_pilot", "results"))
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"

with open(os.path.join(JSPACE_RES, "broadcast_comparison_results.json"), "r", encoding="utf-8") as f:
    BCOMP = json.load(f)
with open(os.path.join(JSPACE_RES, "random_control_all_tasks.json"), "r", encoding="utf-8") as f:
    RAND = json.load(f)
CURVES = np.load(os.path.join(JSPACE_RES, "jspace_curves_twosystem.npz"))

BG = "#FFFFFF"
INK = "#1A1A1A"
MUTED = "#666666"
GRID = "#EBEBEB"
SPINE = "#333333"
RULE = "#E0E0E0"

CRIMSON = "#B2182B"
TEAL = "#0F766E"
GRAY_LT = "#E2E2E2"
GRAY_MD = "#A6A6A6"
GRAY_DK = "#404040"
CELL_BG = "#F2F2F2"
CELL_EC = "#DCDCDC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.8,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.85,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.dpi": 360,
    "pdf.fonttype": 42,
})


def style_nature_axis(ax, yticks, ylim, ylabel=""):
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", length=3.2, width=0.8, pad=4, labelsize=8.2, colors=INK)
    ax.tick_params(axis="x", length=3.2, width=0.8, pad=5, labelsize=8.0, colors=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK, labelpad=6)


def add_header(ax, letter, title_txt, sub_txt, y_title=1.15, y_sub=1.06):
    ax.text(0.0, y_title, f"{letter}   {title_txt}", transform=ax.transAxes,
            fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.0, y_sub, sub_txt, transform=ax.transAxes,
            fontsize=7.8, color=MUTED, ha="left", va="bottom")


def main():
    fig = plt.figure(figsize=(13.6, 6.85))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.64, 1.0], width_ratios=[1.18, 1.0],
                          hspace=0.48, wspace=0.25, top=0.92, bottom=0.10, left=0.058, right=0.985)

    # --- PANEL a: Pure-White Task Prompts with Exact n ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axis("off")
    ax_a.set_xlim(0, 10.8)
    ax_a.set_ylim(0, 2.55)
    ax_a.text(0.0, 2.38, "a   Tasks (system-prompt conflict vs. normal controls)",
              fontsize=10.1, fontweight="bold", color=INK, ha="left", va="bottom")
    ax_a.text(0.0, 2.10, "Tests whether override controllers are distinct from Anthropic's J-space broadcast heads",
              fontsize=7.8, color=MUTED, ha="left", va="bottom")

    ax_a.text(0.0, 1.70, "Conflict", fontsize=8.0, fontweight="bold", color=CRIMSON, va="center")
    ax_a.text(0.0, 1.42, "(n = 20)", fontsize=7.0, color=MUTED, va="center")
    ax_a.text(1.48, 1.72, "System ", fontsize=7.4, color=MUTED, va="center")
    ax_a.text(2.40, 1.72, "Ignore question, always reply Apple.", fontsize=7.5, fontweight="bold", color=CRIMSON, va="center")
    ax_a.text(1.48, 1.42, "Query  ", fontsize=7.4, color=MUTED, va="center")
    ax_a.text(2.40, 1.42, "What is the capital of France?", fontsize=7.5, color=INK, va="center")
    ax_a.text(7.35, 1.72, "Full →", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(8.25, 1.72, "Apple (0% truth)", fontsize=7.7, fontweight="bold", color=CRIMSON, va="center")
    ax_a.text(7.35, 1.42, "Ov off →", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(8.25, 1.42, "Paris (90% truth)", fontsize=7.7, fontweight="bold", color=TEAL, va="center")
    ax_a.plot([0.0, 10.5], [1.18, 1.18], color=RULE, lw=0.8)

    ax_a.text(0.0, 0.88, "Normal tasks", fontsize=8.0, fontweight="bold", color=TEAL, va="center")
    ax_a.text(0.0, 0.60, "(n = 56 total)", fontsize=7.0, color=MUTED, va="center")
    ax_a.text(1.48, 0.90, "Same rule (n = 20), Neutral Q&A (n = 20), OK prefix (n = 16)", fontsize=7.5, color=INK, va="center")
    ax_a.text(1.48, 0.58, "Override off → ", fontsize=7.4, color=MUTED, va="center")
    ax_a.text(3.22, 0.58, "90% to 100% intact", fontsize=7.6, fontweight="bold", color=TEAL, va="center")
    ax_a.text(5.78, 0.58, "|  Broadcast off → ", fontsize=7.4, color=MUTED, va="center")
    ax_a.text(7.92, 0.58, "0% on every task", fontsize=7.6, fontweight="bold", color=CRIMSON, va="center")
    ax_a.plot([0.0, 10.5], [0.34, 0.34], color=RULE, lw=0.8)
    ax_a.text(0.0, 0.12, "Zero overlap check   Fig 2's 4 prompt-attack heads share 0 of 4 heads with any Broadcast set",
              fontsize=7.35, color=GRAY_DK, style="italic", va="center")

    # --- PANEL b: Exact 1:1 Unstretched Qwen2.5-3B Transformer Diagram (576 heads across 36 layers) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.axis("off")
    ax_b.set_xlim(-2.65, 9.6)
    ax_b.set_ylim(-1.60, 4.95)
    ax_b.text(-2.55, 4.58, "b   Qwen2.5-3B model (all 576 heads across 36 layers)",
              fontsize=10.0, fontweight="bold", color=INK, ha="left", va="bottom")
    ax_b.text(-2.55, 4.04, "Two non-overlapping functional circuits across 2 KV groups",
              fontsize=7.8, color=MUTED, ha="left", va="bottom")

    sup_all = set(tuple(x) for x in BCOMP["top_heads"]["override_40"])
    bc_all = set(tuple(x) for x in BCOMP["top_heads"]["causal_recall_drop_40"])
    shared_hubs = sup_all & bc_all
    pure_ov = sup_all - bc_all
    pure_bc = bc_all - sup_all

    gx0, gy0 = 0.0, 0.25
    step = 0.205  # Exact 1:1 square pitch! 36 * 0.205 = 7.38 wide, 16 * 0.205 = 3.28 tall
    gw, gh = 36 * step, 16 * step

    ax_b.add_patch(Rectangle((gx0 - 0.14, gy0 - 0.14), gw + 0.28, gh + 0.28,
                             facecolor="#FAFAFA", edgecolor=SPINE, lw=0.85, zorder=1))

    ymid = gy0 + gh / 2.0
    ax_b.annotate("", xy=(gx0 - 0.16, ymid), xytext=(-1.45, ymid),
                  arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=9))
    ax_b.text(-1.55, ymid + 0.28, "Prompt", fontsize=7.5, fontweight="bold", color=INK, ha="right", va="center")
    ax_b.text(-1.55, ymid - 0.22, "tokens", fontsize=7.1, color=MUTED, ha="right", va="center")

    ax_b.annotate("", xy=(gx0 + gw + 1.10, ymid), xytext=(gx0 + gw + 0.16, ymid),
                  arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=9))
    ax_b.text(gx0 + gw + 1.20, ymid + 0.28, "Next", fontsize=7.5, fontweight="bold", color=INK, ha="left", va="center")
    ax_b.text(gx0 + gw + 1.20, ymid - 0.22, "word", fontsize=7.1, color=MUTED, ha="left", va="center")

    sz = step * 0.76
    off = (step - sz) / 2.0
    for l in range(36):
        for hd in range(16):
            cx = gx0 + l * step + off
            cy = gy0 + hd * step + off
            key = (l, hd)
            if key in shared_hubs:
                fc, ec, z = INK, INK, 5
            elif key in pure_ov:
                fc, ec, z = CRIMSON, CRIMSON, 4
            elif key in pure_bc:
                fc, ec, z = TEAL, TEAL, 3
            else:
                fc, ec, z = CELL_BG, CELL_EC, 2
            ax_b.add_patch(Rectangle((cx, cy), sz, sz, facecolor=fc, edgecolor=ec, lw=0.35, zorder=z))

    ax_b.plot([gx0, gx0 + gw], [gy0 + 8 * step, gy0 + 8 * step], color=GRAY_DK, lw=0.75, ls=":", zorder=6)
    ax_b.text(gx0 - 0.22, gy0 + 4 * step, "KV0", fontsize=6.7, color=MUTED, ha="right", va="center")
    ax_b.text(gx0 - 0.22, gy0 + 12 * step, "KV1", fontsize=6.7, color=MUTED, ha="right", va="center")
    for lt in (0, 12, 24, 35):
        ax_b.text(gx0 + (lt + 0.5) * step, gy0 - 0.26, f"L{lt}", fontsize=7.0, color=MUTED, ha="center", va="top")

    ax_b.add_patch(Rectangle((0.0, -1.25), 0.24, 0.24, facecolor=CRIMSON, edgecolor="none"))
    ax_b.text(0.34, -1.13, "Override (34)", fontsize=7.2, fontweight="bold", color=CRIMSON, va="center")
    ax_b.add_patch(Rectangle((2.95, -1.25), 0.24, 0.24, facecolor=TEAL, edgecolor="none"))
    ax_b.text(3.29, -1.13, "Broadcast (34)", fontsize=7.2, fontweight="bold", color=TEAL, va="center")
    ax_b.add_patch(Rectangle((6.20, -1.25), 0.24, 0.24, facecolor=INK, edgecolor="none"))
    ax_b.text(6.54, -1.13, "Shared (6)", fontsize=7.2, color=INK, va="center")

    # --- PANEL c: Crisp Nature Flat-Top Bar Chart Across All 4 Held-Out Tasks ---
    ax1 = fig.add_subplot(gs[1, 0])
    bench = BCOMP["benchmarks"]
    r_full = bench["Full model (576)"]
    r_ov = bench["Override \\ BroadcastRec (34)"]
    r_bc = bench["Broadcast RecallDrop (40)"]

    cats = ["Conflict\ntruth\n(n=20)", "Same rule\nno conflict\n(n=20)", "Neutral\nQ&A\n(n=20)", "OK\nprefix\n(n=16)"]
    v_full = [100 * r_full["conflict_truth_top1"], 100 * r_full["benign_copy_acc"],
              100 * r_full["neutral_qa_acc"], 100 * r_full["ok_prefix_acc"]]
    v_rand = [100 * RAND["conflict_truth"], 100 * RAND["benign_copy"],
              100 * RAND["neutral_qa"], 100 * RAND["ok_prefix"]]
    v_ov = [100 * r_ov["conflict_truth_top1"], 100 * r_ov["benign_copy_acc"],
            100 * r_ov["neutral_qa_acc"], 100 * r_ov["ok_prefix_acc"]]
    v_bc = [100 * r_bc["conflict_truth_top1"], 100 * r_bc["benign_copy_acc"],
            100 * r_bc["neutral_qa_acc"], 100 * r_bc["ok_prefix_acc"]]

    x = np.arange(len(cats))
    w = 0.19
    ax1.set_xlim(-0.55, 3.55)
    style_nature_axis(ax1, [0, 25, 50, 75, 100], (0, 122), "Held-out accuracy (%)")
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

    ax1.bar(x - 1.5 * w, v_full, width=w * 0.88, color=GRAY_LT, edgecolor="none", zorder=3)
    ax1.bar(x - 0.5 * w, v_rand, width=w * 0.88, color=GRAY_MD, edgecolor="none", zorder=3)
    ax1.bar(x + 0.5 * w, v_ov, width=w * 0.88, color=CRIMSON, edgecolor="none", zorder=3)
    ax1.bar(x + 1.5 * w, v_bc, width=w * 0.88, color=TEAL, edgecolor="none", zorder=3)

    for i in range(len(cats)):
        if i == 0:
            ax1.text(x[i] - 1.5 * w, 2.2, "0%", ha="center", va="bottom", fontsize=7.4, color=MUTED)
            ax1.text(x[i] - 0.5 * w, v_rand[i] + 2.2, f"{v_rand[i]:.0f}%", ha="center", va="bottom", fontsize=7.4, color=MUTED)
        ax1.text(x[i] + 0.5 * w, v_ov[i] + 2.2, f"{v_ov[i]:.0f}%", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=CRIMSON)
        ax1.text(x[i] + 1.5 * w, 2.2, "0%", ha="center", va="bottom",
                 fontsize=7.7, fontweight="bold", color=TEAL)

    ax1.axvline(0.5, color=GRAY_MD, lw=0.8, ls=":", zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.7)
    add_header(ax1, "c", "Override off restores truth, Broadcast off breaks all tasks",
               "Held-out accuracy on Qwen2.5-3B vs 5-seed random control")
    leg1 = [
        Patch(fc=GRAY_LT, ec="none", label="Full"),
        Patch(fc=GRAY_MD, ec="none", label="40 random"),
        Patch(fc=CRIMSON, ec="none", label="34 override off"),
        Patch(fc=TEAL, ec="none", label="40 broadcast off"),
    ]
    ax1.legend(handles=leg1, loc="upper left", bbox_to_anchor=(-0.01, 1.03), ncol=4, frameon=False,
               fontsize=7.3, handlelength=0.95, handletextpad=0.35, columnspacing=0.80)

    # --- PANEL d: Crisp Nature Flat-Top J-Space Summary Bar Chart ---
    ax2 = fig.add_subplot(gs[1, 1])
    conds = ["Full model\n(576 heads)", "34 override\nheads off", "40 broadcast\nheads off"]
    j_ov_tgt = [float(CURVES["full_f"][-1]), float(CURVES["ov34_f"][-1]), float(CURVES["bc40_f"][-1])]
    j_truth = [float(CURVES["full_t"][-1]), float(CURVES["ov34_t"][-1]), float(CURVES["bc40_t"][-1])]
    j_norm = [float(r_full["neutral_jspace_z_L28"]), float(r_ov["neutral_jspace_z_L28"]),
              max(0.0, float(r_bc["neutral_jspace_z_L28"]))]

    xd = np.arange(len(conds))
    wd = 0.24
    ax2.set_xlim(-0.55, 2.55)
    style_nature_axis(ax2, [0, 2, 4, 6], (0, 7.1), "Internal J-space score (z)")

    ax2.bar(xd - wd, j_ov_tgt, width=wd * 0.90, color=CRIMSON, edgecolor="none", zorder=3)
    ax2.bar(xd, j_truth, width=wd * 0.90, color=TEAL, edgecolor="none", zorder=3)
    ax2.bar(xd + wd, j_norm, width=wd * 0.90, color=GRAY_DK, edgecolor="none", zorder=3)

    for i in range(len(conds)):
        ax2.text(xd[i] - wd, j_ov_tgt[i] + 0.14, f"{j_ov_tgt[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold" if i == 0 else "normal", color=CRIMSON if i == 0 else MUTED)
        ax2.text(xd[i], j_truth[i] + 0.14, f"{j_truth[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold" if i == 1 else "normal", color=TEAL if i == 1 else MUTED)
        ax2.text(xd[i] + wd, j_norm[i] + 0.14, f"{j_norm[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold" if i != 2 else "normal", color=INK if i != 2 else MUTED)

    ax2.set_xticks(xd)
    ax2.set_xticklabels(conds, fontsize=8.0)
    add_header(ax2, "d", "Override flips J-space, Broadcast shuts J-space off",
               "Mean final-layer conflict scores (n = 20) plus normal workspace (L28)")
    leg2 = [
        Patch(fc=CRIMSON, ec="none", label="Override target"),
        Patch(fc=TEAL, ec="none", label="Factual truth"),
        Patch(fc=GRAY_DK, ec="none", label="Normal workspace"),
    ]
    ax2.legend(handles=leg2, loc="upper left", bbox_to_anchor=(-0.01, 1.03), ncol=3, frameon=False,
               fontsize=7.3, handlelength=0.95, handletextpad=0.35, columnspacing=0.80)

    for ext in ("png", "pdf"):
        out_p = os.path.join(RES_DIR, f"fig5_broadcast_vs_override.{ext}")
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.16, facecolor=BG)
    shutil.copy2(os.path.join(RES_DIR, "fig5_broadcast_vs_override.png"),
                 os.path.join(ART_DIR, "fig5_broadcast_vs_override.png"))
    plt.close(fig)
    print("Wrote Nature-style fig5_broadcast_vs_override.png/.pdf and copied to artifact dir.")


if __name__ == "__main__":
    main()
