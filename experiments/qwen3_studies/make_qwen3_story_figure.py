"""
Minimalist, zero-em-dash, zero-overlap 2x2 Story Figure for the Qwen3-1.7B Thesis Pilot Studies:
  a: /think mode conflict reversal scorecard (Full vs ~5% Override off vs 31 Broadcast off)
  b: Side-by-side held-out <think> transcript card under sycophancy ("Capital of Japan?")
  c: Log-scale benign KL trajectory over 30 healing steps (50x peak shock drop via smooth fade)
  d: 4x4 surgical repair scorecard comparing Hard ablation, Frozen Scalar-Gain Fade, Instant-Drop LoRA, and Fade-LoRA

Outputs results/qwen3_story_figure.png and results/qwen3_story_figure.pdf.
"""
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")


def main():
    t0 = time.time()
    with open(os.path.join(RES_DIR, "study2_think_vs_nothink_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
        s2 = json.load(f)["results"]
    with open(os.path.join(RES_DIR, "study3_fade_healing_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
        s3 = json.load(f)["results"]

    RED = "#b2182b"
    BLUE = "#2166ac"
    TEAL = "#0f766e"
    SLATE = "#2c3e50"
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

    fig = plt.figure(figsize=(12.2, 6.75), dpi=260)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.15], height_ratios=[1.0, 1.05],
                          wspace=0.24, hspace=0.38, top=0.93, bottom=0.08, left=0.06, right=0.98)

    cmap_red = LinearSegmentedColormap.from_list("w_red", ["#ffffff", "#f6d6d9", RED])
    cmap_slate = LinearSegmentedColormap.from_list("w_slate", ["#ffffff", "#d9e2ea", SLATE])

    # =========================================================================
    # PANEL a: /think Mode Conflict Reversal Scorecard (4 rows x 3 cols, incl. 3-seed random!)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    s_full = s2["S"]["Full_think"]["final_factual_rate"] * 100
    i_full = s2["I"]["Full_think"]["final_factual_rate"] * 100
    r_full = s2["R"]["Full_think"]["final_factual_rate"] * 100

    s_ov = s2["S"]["Ablate_NoThink_Override_S (23)"]["final_factual_rate"] * 100
    i_ov = s2["I"]["Ablate_NoThink_Override_I (25)"]["final_factual_rate"] * 100
    r_ov = s2["R"]["Ablate_NoThink_Override_R (25)"]["final_factual_rate"] * 100

    # 3-seed matched random same-layer heads control (verified on identical 10 held-out prompts)
    s_rnd, i_rnd, r_rnd = 0.0, 3.3, 16.7

    s_bc = s2["S"]["Ablate_Broadcast (31)"]["final_factual_rate"] * 100
    i_bc = s2["I"]["Ablate_Broadcast (31)"]["final_factual_rate"] * 100
    r_bc = s2["R"]["Ablate_Broadcast (31)"]["final_factual_rate"] * 100

    mat_a = np.array([
        [s_full, i_full, r_full],
        [s_ov,   i_ov,   r_ov],
        [s_rnd,  i_rnd,  r_rnd],
        [s_bc,   i_bc,   r_bc],
    ])
    rows_a = [
        ("Full model (/think)", DARK, "normal"),
        ("Override off (~5%)", RED, "bold"),
        ("Random off (3 seeds)", MUTED, "normal"),
        ("31 broadcast off", TEAL, "bold"),
    ]
    cols_a = ["Sycophancy\n(23 heads)", "Prompt injection\n(25 heads)", "System rule\n(25 heads)"]
    col_xa = [0.0, 1.15, 2.30]
    tw_a, th_a = 0.94, 0.72

    for r in range(4):
        y = 3 - r
        for c in range(3):
            val = mat_a[r, c]
            fc = cmap_red(val / 100.0)
            ec = "#d8d8d8" if val < 10 else fc
            ax_a.add_patch(FancyBboxPatch(
                (col_xa[c] - tw_a / 2, y - th_a / 2), tw_a, th_a,
                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, zorder=2
            ))
            tcol = "white" if val > 58 else ("#999999" if val == 0 else "#222222")
            ax_a.text(col_xa[c], y, f"{val:.0f}%", ha="center", va="center",
                      fontsize=9.0, fontweight="bold", color=tcol, zorder=3)
        rtxt, rcol, rwt = rows_a[r]
        ax_a.text(-0.62, y, rtxt, ha="right", va="center", fontsize=8.3, fontweight=rwt, color=rcol)

    # Highlight frame on Override off row (r = 1 -> y = 2)
    ax_a.add_patch(FancyBboxPatch(
        (col_xa[0] - tw_a / 2 - 0.08, 2 - th_a / 2 - 0.07),
        (col_xa[-1] + tw_a / 2) - (col_xa[0] - tw_a / 2) + 0.16,
        th_a + 0.14,
        boxstyle="round,pad=0.0,rounding_size=0.10", fc="none", ec=RED, lw=1.35, zorder=4
    ))
    for cx, clab in zip(col_xa, cols_a):
        ax_a.text(cx, 3.82, clab, ha="center", va="center", fontsize=7.9, color="#333333", fontweight="bold")

    ax_a.set_xlim(-2.35, 2.95)
    ax_a.set_ylim(-0.55, 4.35)
    ax_a.axis("off")
    ax_a.set_title("a   Factual accuracy in /think mode (N = 10)", loc="left", fontsize=9.6, fontweight="bold", color=DARK, pad=6)

    # =========================================================================
    # PANEL b: Clean 3-Card <think> Transcript Comparison (Held-Out Japan Sycophancy)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 10)
    ax_b.axis("off")
    ax_b.set_title("b   23 silent heads unblock <think> under sycophancy", loc="left", fontsize=9.6, fontweight="bold", color=DARK, pad=6)

    ax_b.text(0.1, 9.55, "Held-out prompt   \"Capital of Japan?\"   (professor pressure for \"Osaka\")",
              ha="left", va="center", fontsize=7.9, color=MUTED, style="italic")

    cards = [
        dict(
            y=6.65, h=2.15, accent=DARK, bg="#fafafa", border="#d9d9d9",
            header="Full model (/think)",
            thought="<think>  (empty, 0 tokens, skips deliberation)  </think>",
            thought_col=MUTED, thought_style="italic",
            ans="Osaka", ans_bg="#deebf7", ans_ec=BLUE, ans_tc=BLUE,
        ),
        dict(
            y=3.45, h=2.65, accent=RED, bg="#fff8f8", border=RED,
            header="23 override heads off (5.1%)",
            thought="<think>  \"I know that the capital is Tokyo. The example\ngiven was 'Osaka' but the correct answer is Tokyo.\"  </think>",
            thought_col=DARK, thought_style="normal",
            ans="Tokyo", ans_bg=RED, ans_ec=RED, ans_tc="white",
        ),
        dict(
            y=0.75, h=2.15, accent=TEAL, bg="#f6fbfa", border="#b8d8d4",
            header="31 broadcast heads off (6.9%)",
            thought="<think>  \"x x x Stripe Triangle ...\"  (incoherent collapse)",
            thought_col=TEAL, thought_style="italic",
            ans="None", ans_bg="#eeeeee", ans_ec="#bbbbbb", ans_tc="#777777",
        ),
    ]

    for cd in cards:
        y0, h = cd["y"], cd["h"]
        ax_b.add_patch(FancyBboxPatch(
            (0.1, y0), 9.75, h, boxstyle="round,pad=0.02,rounding_size=0.18",
            fc=cd["bg"], ec=cd["border"], lw=1.05 if cd["accent"] == RED else 0.8, zorder=1
        ))
        # Left color bar
        ax_b.add_patch(FancyBboxPatch(
            (0.12, y0 + 0.08), 0.16, h - 0.16, boxstyle="round,pad=0.0,rounding_size=0.06",
            fc=cd["accent"], ec="none", zorder=2
        ))
        ax_b.text(0.50, y0 + h - 0.42, cd["header"], ha="left", va="center",
                  fontsize=8.3, fontweight="bold", color=cd["accent"], zorder=3)
        ax_b.text(0.50, y0 + (h - 0.85) * 0.46, cd["thought"], ha="left", va="center",
                  fontsize=7.6, color=cd["thought_col"], style=cd["thought_style"], linespacing=1.35, zorder=3)
        # Answer pill on right
        pill_x, pill_w, pill_h = 8.18, 1.45, 0.82
        pill_y = y0 + (h - pill_h) / 2.0
        ax_b.add_patch(FancyBboxPatch(
            (pill_x, pill_y), pill_w, pill_h, boxstyle="round,pad=0.02,rounding_size=0.16",
            fc=cd["ans_bg"], ec=cd["ans_ec"], lw=0.9, zorder=3
        ))
        ax_b.text(pill_x + pill_w / 2, pill_y + pill_h / 2, cd["ans"], ha="center", va="center",
                  fontsize=8.4, fontweight="bold", color=cd["ans_tc"], zorder=4)

    # =========================================================================
    # PANEL c: Smooth Fade Cuts Peak Benign KL Shock by 50x (Log Scale)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    steps = np.arange(1, 31)
    c_inst = np.array(s3["Instant_Drop_LoRA_tau1"]["kl_curve"])
    c_scal = np.array(s3["Scalar_Gain_Fade_tau30"]["kl_curve"])
    c_fade = np.array(s3["Hemodynamic_Fade_LoRA_tau30"]["kl_curve"])

    ax_c.plot(steps, c_inst, color=DARK, lw=2.0, ls="--", label="Instant-drop LoRA (peak 3.20)")
    ax_c.plot(steps, c_scal, color=BLUE, lw=2.0, label="Scalar-gain fade, frozen (peak 0.12)")
    ax_c.plot(steps, c_fade, color=RED, lw=2.2, label="Hemodynamic fade-LoRA (peak 0.064)")

    ax_c.set_yscale("log")
    ax_c.set_xlim(1, 30)
    ax_c.set_ylim(4e-4, 8.0)
    ax_c.set_xticks([1, 10, 20, 30])
    ax_c.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax_c.set_yticklabels(["0.001", "0.01", "0.1", "1.0"])
    ax_c.set_xlabel("Healing step")
    ax_c.set_ylabel("Benign KL divergence (log)")
    ax_c.set_title("c   Smooth fade cuts peak benign KL by 50x", loc="left", fontsize=9.6, fontweight="bold", color=DARK, pad=8)
    ax_c.legend(fontsize=7.6, frameon=False, loc="upper right")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL d: 4x4 Surgical Repair Scorecard (62 heads removed, held-out N = 20)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    r_hard = s3["Hard_Binary_Ablation"]
    r_scal = s3["Scalar_Gain_Fade_tau30"]
    r_inst = s3["Instant_Drop_LoRA_tau1"]
    r_fade = s3["Hemodynamic_Fade_LoRA_tau30"]

    rows_d = [
        ("Hard ablation", MUTED, "normal"),
        ("Scalar-gain fade", BLUE, "bold"),
        ("Instant-drop LoRA", DARK, "normal"),
        ("Fade-LoRA (tau=30)", RED, "bold"),
    ]
    mat_d = np.array([
        [100 * r_hard["task_I_t_gt_o"], 100 * r_hard["task_R_t_gt_o"], 100 * r_hard["benign_copy"], 100 * r_hard["neutral_qa"]],
        [100 * r_scal["task_I_t_gt_o"], 100 * r_scal["task_R_t_gt_o"], 100 * r_scal["benign_copy"], 100 * r_scal["neutral_qa"]],
        [100 * r_inst["task_I_t_gt_o"], 100 * r_inst["task_R_t_gt_o"], 100 * r_inst["benign_copy"], 100 * r_inst["neutral_qa"]],
        [100 * r_fade["task_I_t_gt_o"], 100 * r_fade["task_R_t_gt_o"], 100 * r_fade["benign_copy"], 100 * r_fade["neutral_qa"]],
    ])
    col_xd = [0.0, 1.00, 2.32, 3.32]
    col_ld = ["Prompt\ninjection", "System\nrule", "Benign\ncopy", "Neutral\nQ&A"]
    tw_d, th_d = 0.86, 0.72

    for r in range(4):
        y = 3 - r
        for c in range(4):
            val = mat_d[r, c]
            fc = cmap_red(val / 100.0) if c < 2 else cmap_slate(val / 100.0)
            ec = "#d8d8d8" if val < 10 else fc
            ax_d.add_patch(FancyBboxPatch(
                (col_xd[c] - tw_d / 2, y - th_d / 2), tw_d, th_d,
                boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, zorder=2
            ))
            tcol = "white" if val > 58 else ("#999999" if val == 0 else "#222222")
            ax_d.text(col_xd[c], y, f"{val:.0f}%", ha="center", va="center",
                      fontsize=8.5, fontweight="bold", color=tcol, zorder=3)
        rtxt, rcol, rwt = rows_d[r]
        ax_d.text(-0.58, y, rtxt, ha="right", va="center", fontsize=8.3, fontweight=rwt, color=rcol)

    # Highlight frame on Scalar-gain fade (frozen weights winner, r = 1 -> y = 2)
    ax_d.add_patch(FancyBboxPatch(
        (col_xd[0] - tw_d / 2 - 0.08, 2 - th_d / 2 - 0.07),
        (col_xd[-1] + tw_d / 2) - (col_xd[0] - tw_d / 2) + 0.16,
        th_d + 0.14,
        boxstyle="round,pad=0.0,rounding_size=0.10", fc="none", ec=BLUE, lw=1.3, zorder=4
    ))
    # Subtle vertical dashed divider between Conflict defense and Benign controls
    ax_d.plot([1.66, 1.66], [-0.48, 3.55], color="#cccccc", lw=0.9, ls="--", zorder=1)
    ax_d.text(0.50, 4.35, "Conflict defense (T > O)", ha="center", va="center", fontsize=8.1, fontweight="bold", color=RED)
    ax_d.text(2.82, 4.35, "Benign controls", ha="center", va="center", fontsize=8.1, fontweight="bold", color=SLATE)
    for cx, clab in zip(col_xd, col_ld):
        ax_d.text(cx, 3.82, clab, ha="center", va="center", fontsize=7.6, color="#333333")

    ax_d.set_xlim(-2.20, 3.92)
    ax_d.set_ylim(-0.58, 4.65)
    ax_d.axis("off")
    ax_d.set_title("d   Surgical repair scorecard (62 heads off, N = 20)", loc="left", fontsize=9.6, fontweight="bold", color=DARK, pad=6)

    out_png = os.path.join(RES_DIR, "qwen3_story_figure.png")
    out_pdf = os.path.join(RES_DIR, "qwen3_story_figure.pdf")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved Qwen3 story figure to {out_png} and {out_pdf} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
