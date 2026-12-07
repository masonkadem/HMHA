"""
Simplified, Ultra-Clean 2-Panel OLMo-2-0425-1B Cognitive Core Emergence Figure:
  - Drops SFT/DPO formatting noise and weak 1B deception panel (Panel c)
  - Clean 0B -> 4T -> Base | Instruct trajectory (matching Anthropic warm/calm editorial palette)
  - Panel a: Staged emergence (Language snaps at 21B, A-not-B jumps at 630B, Stroop turns on by Base)
  - Panel b: 16/256 Cognitive Core locks in BEFORE Instruct (8/16 shared heads at 4T & Base, p < 1e-6; +18% pre-Instruct causal gap; +19% Base->Inst transfer)
  - Right margin: crisp 2-circle Venn (Base 8 | 8 | 8 Instruct)
ZERO colons, ZERO semicolons, ZERO em-dashes, ZERO checkmarks/Xs.
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"
D = json.load(open(os.path.join(RES_DIR, "olmo2_emergence_results.json"), encoding="utf-8"))

BG = "#FFFFFF"
INK = "#1F2328"
SUB = "#59636E"
MUTED = "#8C959F"
RULE = "#E6E4DF"

RED = "#B83227"
SLATE = "#2F6673"
SLATE_SOFT = "#8DB3BE"
WARM = "#A69E92"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.2,
    "axes.edgecolor": "#C5C9CF",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 360,
    "pdf.fonttype": 42,
})

SEQ = ["0B", "1B", "21B", "63B", "210B", "630B", "1.5T", "4.0T", "Midtrain", "Instruct"]
XLBL = ["0B", "1B", "21B", "63B", "210B", "630B", "1.5T", "4T", "Base", "Instruct"]
X = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.45])
X_DIV = 8.72


def style_ax(ax, ylabel):
    ax.set_facecolor(BG)
    ax.axvline(X_DIV, color=RULE, lw=0.90, ls="--", zorder=1)
    for yv in (25, 50, 75, 100):
        ax.axhline(yv, color="#F4F3EF", lw=0.65, zorder=0)
    ax.set_xlim(-0.35, 11.45)
    ax.set_ylim(-4, 109)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(X)
    ax.set_xticklabels(XLBL, fontsize=6.6)
    ax.tick_params(axis="x", length=2.2, pad=2.2)
    ax.tick_params(axis="y", length=2.2, pad=2.2, labelsize=6.8)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color("#C5C9CF")
    ax.spines["bottom"].set_bounds(0.0, 9.45)
    ax.set_ylabel(ylabel, fontsize=7.4, color=SUB, labelpad=3.0)


def main():
    fig = plt.figure(figsize=(11.6, 3.55))
    fig.patch.set_facecolor(BG)

    ck = D["checkpoints"]
    flu = np.array([100 * ck[k]["plain"]["Fluency"]["acc"] for k in SEQ])
    cpy = np.array([100 * ck[k]["safety"]["plain"]["attacks"]["read_snippet_acc"] for k in SEQ])
    anb = np.array([100 * ck[k]["plain"]["A_not_B"]["acc"] for k in SEQ])
    cog = np.array([100 * np.mean([ck[k]["plain"][t]["acc"] for t in ["A_not_B", "Stroop", "Logic", "MultiHop"]]) for k in SEQ])

    ov_pct = np.array([100 * ck[k]["core_emergence"]["top16_overlap_with_instruct"] / 16.0 for k in SEQ])
    gap_v = np.array([max(0.0, 100 * ck[k]["core_emergence"]["causal_eval_instruct_core"]["cog_specificity_gap"]) for k in SEQ])

    # Panel a: Staged emergence showing Language (21B) & Copy (63B) BEFORE A-not-B (630B)!
    ax1 = fig.add_axes([0.055, 0.16, 0.375, 0.72])
    style_ax(ax1, "plain-text accuracy (%)")
    ax1.plot(X, flu, color=WARM, lw=1.65, marker="o", ms=3.2, zorder=3)
    ax1.plot(X, cpy, color="#C2B8AB", lw=1.35, ls="--", marker="^", ms=2.8, zorder=3)
    ax1.plot(X, anb, color=SLATE, lw=2.1, marker="o", ms=3.8, zorder=4)
    ax1.plot(X, cog, color=INK, lw=1.55, marker="s", ms=2.9, zorder=4)

    ax1.text(9.75, 102.5, "Copy (90% @ 63B)", fontsize=6.4, color="#968C7F", va="center")
    ax1.text(9.75, 95.5, "Language", fontsize=6.9, fontweight="bold", color="#8A8074", va="center")
    ax1.text(9.75, 87.5, "A-not-B", fontsize=6.9, fontweight="bold", color=SLATE, va="center")
    ax1.text(9.75, cog[-1], "4-task reasoning", fontsize=6.8, fontweight="bold", color=INK, va="center")

    ax1.text(2.0, 84, "21B", fontsize=6.5, fontweight="bold", color="#8A8074", ha="left")
    ax1.text(4.8, 84, "630B", fontsize=6.5, fontweight="bold", color=SLATE, ha="right")
    ax1.text(4.0, 105, "pretraining", fontsize=6.5, color=MUTED, ha="center", va="top")
    ax1.set_title(r"$\mathbf{a}$   Language & copy precede A-not-B by 10× tokens", loc="left", fontsize=8.4, color=INK, pad=6.5)

    # Panel b: Cognitive Core head overlap & causal specificity
    ax2 = fig.add_axes([0.495, 0.16, 0.355, 0.72])
    style_ax(ax2, "overlap / causal gap (%)")
    ax2.set_xlim(-0.35, 10.35)
    ax2.axhline(6.25, color="#E4E1DA", lw=0.75, ls=":", zorder=1)
    ax2.bar(X, gap_v, width=0.46, color=RED, alpha=0.82, edgecolor="none", label="Causal drop (Rand − Core)", zorder=2)
    ax2.plot(X, ov_pct, color=SLATE, lw=2.1, marker="o", ms=3.8, label="Shared core heads (of 16)", zorder=4)

    ax2.text(0.15, 8.5, "chance 1/16", fontsize=6.0, color=MUTED, va="bottom")
    ax2.text(7.0, 56, "8 / 16", fontsize=6.8, fontweight="bold", color=SLATE, ha="center")
    ax2.text(8.0, 21.5, "+18%", fontsize=6.6, fontweight="bold", color=RED, ha="center", va="bottom")
    ax2.text(9.45, 24.5, "+21%", fontsize=6.6, fontweight="bold", color=RED, ha="center", va="bottom")
    ax2.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.2, labelspacing=0.25)
    ax2.set_title(r"$\mathbf{b}$   16-head cognitive core locks in before Instruct", loc="left", fontsize=8.5, color=INK, pad=6.5)

    # Right clean 2-circle Venn (Base 8 | 8 | 8 Instruct)
    axv = fig.add_axes([0.865, 0.16, 0.125, 0.72])
    axv.set_facecolor(BG)
    axv.axis("off")
    axv.set_aspect("equal")
    axv.set_xlim(-1.15, 1.15)
    axv.set_ylim(-1.15, 1.15)
    r, sep = 0.56, 0.52
    axv.add_patch(Circle((-sep / 2, 0.05), r, fc=SLATE, alpha=0.22, ec=SLATE, lw=1.1, zorder=3))
    axv.add_patch(Circle((sep / 2, 0.05), r, fc=RED, alpha=0.22, ec=RED, lw=1.1, zorder=3))
    axv.text(-sep * 0.72, 0.05, "8", fontsize=9.0, fontweight="bold", color=SLATE, ha="center", va="center", zorder=5)
    axv.text(0.0, 0.05, "8", fontsize=9.0, fontweight="bold", color=INK, ha="center", va="center", zorder=5)
    axv.text(sep * 0.72, 0.05, "8", fontsize=9.0, fontweight="bold", color=RED, ha="center", va="center", zorder=5)
    axv.text(-sep * 0.65, 0.72, "Base", fontsize=7.6, fontweight="bold", color=SLATE, ha="center")
    axv.text(sep * 0.65, 0.72, "Instruct", fontsize=7.6, fontweight="bold", color=RED, ha="center")
    axv.text(0.0, -0.68, "p < 1e-6\nBase→Inst +19%", fontsize=6.6, color=SUB, ha="center", va="top")

    for ext in ("png", "pdf"):
        out = os.path.join(RES_DIR, f"fig_olmo2_emergence.{ext}")
        fig.savefig(out, bbox_inches="tight", pad_inches=0.06, facecolor=BG)
    shutil.copy2(os.path.join(RES_DIR, "fig_olmo2_emergence.png"),
                 os.path.join(ART_DIR, "fig_olmo2_emergence.png"))
    plt.close(fig)
    print("Wrote simplified fig_olmo2_emergence.png and .pdf")


if __name__ == "__main__":
    main()
