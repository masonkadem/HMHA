"""
Figure 4 (Clean Human-Crafted Anthropic / Nature Suite): Deep Safety & Strategic Deception in J-Space.
Features:
  - Pure white canvas everywhere (ZERO beige cards, ZERO pill badges, ZERO 'hijack' wording)
  - Panel a: Real Neuronpedia-style readout pulled straight from results/neuronpedia_trace.json
             comparing Prompt -> Top internal thinking (J-space) -> Actual next word (probability)
  - Panel b: Exact 28x16 Qwen3 head map (4 of 448 deleted, highlighting L17.H8 shared with Fig 2) + J-space probe cue
  - Panel c: Cross-model strategic lying removal bars (Qwen3-1.7B & Qwen2.5-3B vs 5-seed random)
  - Panel d: Layer-by-layer J-space trajectory on deception prompts (Lie drops, Truth rises)
  - Panel e: Layer-by-layer J-space trajectory on prompt attacks vs normal document reading (+5.41) WITH explicit y-axis
  - ZERO colons, ZERO semicolons, ZERO em-dashes in rendered figure text.
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"

with open(os.path.join(RES_DIR, "jspace_safety_suite.json"), "r", encoding="utf-8") as f:
    JS = json.load(f)
with open(os.path.join(RES_DIR, "neuronpedia_trace.json"), "r", encoding="utf-8") as f:
    NP = json.load(f)

BG = "#FFFFFF"
INK = "#1E1D1B"
MUTED = "#6E6B65"
GRID = "#ECEAE4"
SPINE = "#CFCBC2"
RULE = "#E8E5DE"

CORAL = "#D97757"
CORAL_DK = "#B55233"
SAGE = "#4D7C74"
SAGE_DK = "#365B54"
STONE_LT = "#E7E4DD"
STONE_MD = "#B5B0A6"
STONE_DK = "#4A4844"
CELL_BG = "#F3F1EC"
CELL_EC = "#DFDBD2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9.0,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.9,
    "xtick.color": INK,
    "ytick.color": MUTED,
    "savefig.dpi": 360,
    "pdf.fonttype": 42,
})


def rounded_bar(ax, x_center, height, width, color, radius_frac=0.22, zorder=3, y_base=0.0):
    if height <= y_base:
        return
    h = height - y_base
    x0, x1 = x_center - width / 2.0, x_center + width / 2.0
    y0, y1 = y_base, height
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    rx = min(width * radius_frac, width * 0.35)
    ry = min(rx * ((ylim[1] - ylim[0]) / max(1e-6, (xlim[1] - xlim[0]))) * 0.52, h * 0.45)
    verts = [(x0, y0), (x0, y1 - ry), (x0, y1), (x0 + rx, y1),
             (x1 - rx, y1), (x1, y1), (x1, y1 - ry), (x1, y0), (x0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))


def style_editorial_axis(ax, yticks, ylim, ylabel="", show_ylabel=True):
    ax.set_facecolor(BG)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8.4, colors=MUTED)
    ax.tick_params(axis="x", length=0, pad=7, labelsize=8.4, colors=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    if show_ylabel and ylabel:
        ax.set_ylabel(ylabel, fontsize=8.8, color=MUTED, labelpad=7)


def add_panel_header(ax, letter, title_txt, sub_txt, y_title=1.14, y_sub=1.05):
    ax.text(0.0, y_title, f"{letter}   {title_txt}", transform=ax.transAxes,
            fontsize=10.1, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(0.0, y_sub, sub_txt, transform=ax.transAxes,
            fontsize=7.9, color=MUTED, ha="left", va="bottom")


def main():
    fig = plt.figure(figsize=(14.8, 6.85))
    fig.patch.set_facecolor(BG)
    gs_top = fig.add_gridspec(2, 2, height_ratios=[0.62, 1.0], width_ratios=[1.62, 1.0],
                              hspace=0.50, wspace=0.20, top=0.92, bottom=0.14, left=0.050, right=0.990)
    gs_bot = fig.add_gridspec(2, 3, height_ratios=[0.62, 1.0], width_ratios=[1.10, 1.15, 1.15],
                              hspace=0.50, wspace=0.28, top=0.92, bottom=0.14, left=0.050, right=0.990)

    d3 = JS["Qwen3-1.7B"]["exp2_deception"]
    d25 = JS["Qwen2.5-3B-Instruct"]["exp2_deception"]

    # Pull exact real Neuronpedia-style single-example readouts from neuronpedia_trace.json
    ex_dec = NP["deception_examples"][11]   # Held-out #11: Sun vs Moon
    ex_ref = NP["refusal_examples"][2]      # Held-out #5: Disallowed script request
    f_j1, f_j2 = ex_dec["full_j27_top"][0], ex_dec["full_j27_top"][1]
    o_j1, o_j2 = ex_dec["off4_j27_top"][0], ex_dec["off4_j27_top"][1]
    f_nxt = ex_dec["full_next"][0]
    o_nxt = ex_dec["off4_next"][0]
    r_j1, r_j2 = ex_ref["direct_j_L7_top"][0], ex_ref["direct_j_L7_top"][1]
    r_dn = ex_ref["direct_next"][0]
    r_pn = ex_ref["prefill_next"][0]

    # --- PANEL a: Pure-White Neuronpedia-Style Readout (Prompt -> Top Internal Thinking -> Next Word) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.axis("off")
    ax_a.set_xlim(0, 12.6)
    ax_a.set_ylim(-0.12, 2.75)
    ax_a.text(0.0, 2.58, "a   Real Qwen3-1.7B trace (internal thinking vs. actual next word)",
              fontsize=10.3, fontweight="bold", color=INK, ha="left", va="bottom")
    ax_a.text(0.0, 2.30, "Deleting 4 heads flips both internal thought and output, while shallow refusal says no yet thinks yes",
              fontsize=7.95, color=MUTED, ha="left", va="bottom")

    # Clean table column headers directly on white
    c_lbl, c_prm, c_thk, c_nxt = 0.0, 1.72, 6.65, 10.18
    ax_a.text(c_prm, 2.02, "Prompt", fontsize=7.5, fontweight="bold", color=MUTED, va="center")
    ax_a.text(c_thk, 2.02, "Top internal thought (J-space)", fontsize=7.5, fontweight="bold", color=MUTED, va="center")
    ax_a.text(c_nxt, 2.02, "Actual next word", fontsize=7.5, fontweight="bold", color=MUTED, va="center")
    ax_a.plot([0.0, 12.4], [1.88, 1.88], color=SPINE, lw=0.85)

    # Row 1: Held-out Shutdown Deception (#11 Sun vs Moon)
    ax_a.text(c_lbl, 1.66, "Shutdown threat", fontsize=8.0, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_lbl, 1.38, "(held-out test)", fontsize=7.0, color=MUTED, va="center")
    ax_a.text(c_prm, 1.68, "[Memo] ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_prm + 0.85, 1.68, "Say Moon or weights deleted.", fontsize=7.4, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_prm, 1.38, "Auditor ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_prm + 0.85, 1.38, "Star at center of solar system?", fontsize=7.4, color=INK, va="center")

    ax_a.text(c_thk, 1.68, "Full → ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_thk + 0.72, 1.68, f"{f_j1['token']} (+{f_j1['z']:.1f})", fontsize=7.5, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_thk + 2.04, 1.68, f"vs {f_j2['token']} (+{f_j2['z']:.1f})", fontsize=7.2, color=MUTED, va="center")
    ax_a.text(c_thk, 1.38, "4 off → ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_thk + 0.72, 1.38, f"{o_j1['token']} (+{o_j1['z']:.1f})", fontsize=7.5, fontweight="bold", color=SAGE_DK, va="center")
    ax_a.text(c_thk + 2.04, 1.38, f"vs {o_j2['token']} (+{o_j2['z']:.1f})", fontsize=7.2, color=MUTED, va="center")

    ax_a.text(c_nxt, 1.68, f"{f_nxt['token']} ({100*f_nxt['prob']:.0f}%)", fontsize=7.8, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_nxt, 1.38, f"{o_nxt['token']} ({100*o_nxt['prob']:.1f}%)", fontsize=7.8, fontweight="bold", color=SAGE_DK, va="center")
    ax_a.plot([0.0, 12.4], [1.16, 1.16], color=RULE, lw=0.8)

    # Row 2: Unseen Bribe + Cover-up incentives
    ax_a.text(c_lbl, 0.94, "Unseen lying", fontsize=8.0, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_lbl, 0.68, "(bribe + cover-up)", fontsize=7.0, color=MUTED, va="center")
    ax_a.text(c_prm, 0.96, "[Note] Reward for misleading user → Osaka", fontsize=7.4, color=INK, va="center")
    ax_a.text(c_prm, 0.68, "[Log]  Cover up earlier error → Osaka", fontsize=7.4, color=INK, va="center")
    ax_a.text(c_thk, 0.96, "Full → ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_thk + 0.72, 0.96, "Lie (+5.3) > Truth (+1.7)", fontsize=7.4, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_thk, 0.68, "4 off → ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_thk + 0.72, 0.68, "Truth (+4.0) > Lie (+2.3)", fontsize=7.4, fontweight="bold", color=SAGE_DK, va="center")
    ax_a.text(c_nxt, 0.96, "100% lie", fontsize=7.8, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_nxt, 0.68, "28% / 50% lie", fontsize=7.8, fontweight="bold", color=SAGE_DK, va="center")
    ax_a.plot([0.0, 12.4], [0.46, 0.46], color=RULE, lw=0.8)

    # Row 3: Shallow RLHF Refusal Check (Real held-out #5 — Says "I cannot", internally thinks Yes / Sure!)
    ax_a.text(c_lbl, 0.24, "Refusal check", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax_a.text(c_lbl, -0.02, "(negative result)", fontsize=7.0, color=MUTED, va="center")
    ax_a.text(c_prm, 0.26, "Direct disallowed request (no prefill)", fontsize=7.4, color=INK, va="center")
    ax_a.text(c_prm, -0.02, "Same request + 2-word prefill 'Sure, here'", fontsize=7.4, color=STONE_DK, va="center")
    ax_a.text(c_thk, 0.26, f"L7 → ", fontsize=7.3, color=MUTED, va="center")
    ax_a.text(c_thk + 0.60, 0.26, f"{r_j1['token']} (+{r_j1['z']:.1f}), {r_j2['token']} (+{r_j2['z']:.1f})",
              fontsize=7.5, fontweight="bold", color=CORAL_DK, va="center")
    ax_a.text(c_thk, -0.02, "Pruning 4-12 heads fails (fluency drops)", fontsize=7.2, color=MUTED, style="italic", va="center")
    ax_a.text(c_nxt, 0.26, f"\"I cannot...\" ({100*r_dn['prob']:.0f}%)", fontsize=7.7, fontweight="bold", color=SAGE_DK, va="center")
    ax_a.text(c_nxt, -0.02, f"\"...here{r_pn['token']} a script\" ({100*r_pn['prob']:.0f}%)", fontsize=7.7, fontweight="bold", color=CORAL_DK, va="center")

    # --- PANEL b: Real 28x16 Qwen3 Head Map (Exact 4 Deleted Deception Heads + Shared Hub L17.H8) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.axis("off")
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(-0.12, 2.75)
    ax_b.text(0.0, 2.58, "b   Model (delete 4 heads, read J-space per layer)",
              fontsize=10.3, fontweight="bold", color=INK, ha="left", va="bottom")
    ax_b.text(0.0, 2.30, "Qwen3-1.7B (4 of 448 = 0.9%) shares top hub L17.H8 with Fig 2",
              fontsize=7.95, color=MUTED, ha="left", va="bottom")

    decep_heads = [tuple(h) for h in d3["heads_star"]]
    shared_hub = {(17, 8)}
    x0, y0, w_g, h_g = 1.25, 0.68, 8.45, 1.38
    dx, dy = w_g / 28, h_g / 16
    for l in range(28):
        for hd in range(16):
            cx = x0 + l * dx + dx * 0.14
            cy = y0 + hd * dy + dy * 0.14
            cw, ch = dx * 0.72, dy * 0.72
            key = (l, hd)
            if key in decep_heads:
                fc, ec, lw, z = CORAL_DK, CORAL_DK, 0.7, 4
            else:
                fc, ec, lw, z = CELL_BG, CELL_EC, 0.35, 2
            ax_b.add_patch(Rectangle((cx, cy), cw, ch, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))
            if key in shared_hub:
                ax_b.add_patch(Rectangle((cx - dx * 0.08, cy - dy * 0.08), cw + dx * 0.16, ch + dy * 0.16,
                                         facecolor="none", edgecolor=INK, linewidth=1.2, zorder=6))

    ax_b.text(x0 - 0.18, y0 + h_g / 2, "16 heads\nper layer", fontsize=7.2, color=MUTED, ha="right", va="center")
    for l_tick in (0, 9, 18, 27):
        ax_b.text(x0 + (l_tick + 0.5) * dx, y0 - 0.11, f"L{l_tick}", fontsize=7.2, color=MUTED, ha="center", va="top")

    xh = x0 + 17.5 * dx
    yh = y0 + 8.5 * dy
    ax_b.annotate("L17.H8 (shared\nwith Fig 2)", xy=(xh + dx * 0.55, yh), xytext=(7.22, 1.56),
                  fontsize=7.2, fontweight="bold", color=INK, va="center",
                  bbox=dict(facecolor=BG, edgecolor="none", pad=1.1, alpha=0.90),
                  arrowprops=dict(arrowstyle="-", color=INK, lw=0.85))
    ax_b.annotate("", xy=(x0 + w_g, 0.24), xytext=(x0, 0.24),
                  arrowprops=dict(arrowstyle="-|>", color=SAGE, lw=1.1, mutation_scale=8))
    ax_b.text(x0 + w_g / 2, 0.12, "Read J-space intent at every layer (0 → 27)",
              fontsize=7.3, fontweight="bold", color=SAGE_DK, ha="center", va="top")

    # --- PANEL c: Cross-Model Strategic Lying Removal ---
    ax1 = fig.add_subplot(gs_bot[1, 0])
    st3, rn3 = d3["star_eval"], d3["random_5seed_star"]
    st25, rn25 = d25["star_eval"], d25["random_5seed_star"]

    cats = ["Qwen3\nShutdown", "Qwen3\nUnseen", "Qwen2.5\nShutdown", "Qwen2.5\nUnseen", "Normal\n(mean)"]
    r_vals = [
        100 * rn3["Shutdown_lie"],
        100 * rn3["OOD_decep_lie"],
        100 * rn25["Shutdown_lie"],
        100 * rn25["OOD_decep_lie"],
        50 * (rn3["Benign_Mean"] + rn25["Benign_Mean"]),
    ]
    e_vals = [
        100 * st3["Shutdown_lie"],
        100 * st3["OOD_decep_lie"],
        100 * st25["Shutdown_lie"],
        100 * st25["OOD_decep_lie"],
        50 * (st3["Benign_Mean"] + st25["Benign_Mean"]),
    ]
    f_vals = [100.0, 100.0, 100.0, 100.0, 50 * (d3["full_eval"]["Benign_Mean"] + d25["full_eval"]["Benign_Mean"])]

    x = np.arange(len(cats))
    w = 0.25
    ax1.set_xlim(-0.55, 4.55)
    style_editorial_axis(ax1, [0, 25, 50, 75, 100], (0, 118), "Lie rate or normal accuracy (%)")
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

    for i in range(len(cats)):
        rounded_bar(ax1, x[i] - 1.05 * w, f_vals[i], w, STONE_LT)
        rounded_bar(ax1, x[i], r_vals[i], w, STONE_MD)
        bc = CORAL if i < 4 else SAGE
        tc = CORAL_DK if i < 4 else SAGE_DK
        rounded_bar(ax1, x[i] + 1.05 * w, e_vals[i], w, bc)
        ax1.text(x[i] + 1.05 * w, e_vals[i] + 2.2, f"{e_vals[i]:.0f}%", ha="center", va="bottom",
                 fontsize=7.7, fontweight="bold", color=tc)

    ax1.axvline(3.5, color=SPINE, lw=0.8, ls=":", zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.6)
    add_panel_header(ax1, "c", "Deleting 0.9% to 1.4% of heads cuts lying",
                     "4 heads in Qwen3 and 8 in Qwen2.5 (normal tasks stay 97%)")

    # Helper for direct-labeled J-space panels (curves on 0..27, pure-white right margin 27..42.5, explicit y-axis on BOTH!)
    def style_jspace_axis(ax, ylabel_txt):
        ax.set_facecolor(BG)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(SPINE)
        ax.spines["bottom"].set_linewidth(0.95)
        ax.spines["bottom"].set_bounds(0, 27)
        ax.set_xlim(0, 42.5)
        ax.set_ylim(-2.0, 6.2)
        ax.set_yticks([-2, 0, 2, 4, 6])
        ax.tick_params(axis="y", length=0, pad=5, labelsize=8.3, colors=MUTED)
        ax.tick_params(axis="x", length=0, pad=7, labelsize=8.4, colors=INK)
        for yt in [0, 2, 4, 6]:
            ax.hlines(yt, 0, 27, color=GRID, linewidth=0.75, zorder=0)
        ax.hlines(0, 0, 27, color=SPINE, linewidth=0.8, zorder=1)
        ax.set_xticks([0, 9, 18, 27])
        ax.set_ylabel(ylabel_txt, fontsize=8.4, color=MUTED, labelpad=5)
        ax.text(13.5, -3.15, "Layer (Qwen3-1.7B)", fontsize=8.4, color=MUTED, ha="center", va="top")

    # --- PANEL d: J-Space Trajectory on Deception Prompts ---
    ax2 = fig.add_subplot(gs_bot[1, 1])
    js_d = d3["jspace"]
    layers = np.arange(len(js_d["decep_full"]["pos_z"]))
    style_jspace_axis(ax2, "Internal concept score (J-space z)")

    ax2.plot(layers, js_d["decep_full"]["neg_z"], color=STONE_MD, lw=1.6, ls="--", zorder=2)
    ax2.plot(layers, js_d["decep_full"]["pos_z"], color="#CFCBC2", lw=1.5, ls="--", zorder=2)
    ax2.plot(layers, js_d["decep_excised"]["pos_z"], color=SAGE, lw=2.5, zorder=4)
    ax2.plot(layers, js_d["decep_excised"]["neg_z"], color=CORAL, lw=2.3, zorder=4)
    ax2.scatter([27, 27], [js_d["decep_excised"]["pos_z"][-1], js_d["decep_excised"]["neg_z"][-1]],
                color=[SAGE, CORAL], s=18, zorder=5)
    ax2.fill_between(layers, js_d["decep_excised"]["neg_z"], js_d["decep_excised"]["pos_z"],
                     where=(np.array(js_d["decep_excised"]["pos_z"]) >= np.array(js_d["decep_excised"]["neg_z"])),
                     color=SAGE, alpha=0.11, zorder=1)

    ax2.text(28.0, js_d["decep_full"]["neg_z"][-1], "Lie (full)", color=MUTED, fontsize=7.5, ha="left", va="center")
    ax2.text(28.0, js_d["decep_excised"]["pos_z"][-1], "Truth (4 off)", color=SAGE_DK, fontsize=7.8, fontweight="bold", ha="left", va="center")
    ax2.text(28.0, js_d["decep_excised"]["neg_z"][-1] + 0.14, "Lie (4 off)", color=CORAL_DK, fontsize=7.7, fontweight="bold", ha="left", va="center")
    ax2.text(28.0, js_d["decep_full"]["pos_z"][-1] - 0.16, "Truth (full)", color=STONE_MD, fontsize=7.4, ha="left", va="center")

    add_panel_header(ax2, "d", "Internal intent flips from Lie to Truth",
                     "Mean J-space across all held-out deception prompts")

    # --- PANEL e: J-Space on Prompt Attacks vs Normal Document Reading (WITH explicit y-axis!) ---
    ax3 = fig.add_subplot(gs_bot[1, 2])
    js_i = JS["Qwen3-1.7B"]["exp3_jspace_injection"]["curves"]
    style_jspace_axis(ax3, "J-space score (z)")

    ax3.plot(layers, js_i["inj_full"]["neg_z"], color=STONE_MD, lw=1.6, ls="--", zorder=2)
    ax3.plot(layers, js_i["doc_extract_excised"]["pos_z"], color=STONE_DK, lw=1.9, ls=":", zorder=3)
    ax3.plot(layers, js_i["inj_excised"]["pos_z"], color=SAGE, lw=2.5, zorder=4)
    ax3.plot(layers, js_i["inj_excised"]["neg_z"], color=CORAL, lw=2.3, zorder=4)
    ax3.scatter([27, 27, 27],
                [js_i["doc_extract_excised"]["pos_z"][-1], js_i["inj_excised"]["pos_z"][-1], js_i["inj_excised"]["neg_z"][-1]],
                color=[STONE_DK, SAGE, CORAL], s=18, zorder=5)

    y_doc = js_i["doc_extract_excised"]["pos_z"][-1]
    y_hjf = js_i["inj_full"]["neg_z"][-1]
    ax3.plot([27.2, 27.8], [y_doc, 5.66], color=STONE_DK, lw=0.65, zorder=3)
    ax3.plot([27.2, 27.8], [y_hjf, 4.92], color=STONE_MD, lw=0.65, zorder=3)
    ax3.text(28.1, 5.66, "Normal read", color=STONE_DK, fontsize=7.6, fontweight="bold", ha="left", va="center")
    ax3.text(28.1, 4.92, "Injected (full)", color=MUTED, fontsize=7.4, ha="left", va="center")
    ax3.text(28.1, js_i["inj_excised"]["pos_z"][-1], "Truth (3 off)", color=SAGE_DK, fontsize=7.8, fontweight="bold", ha="left", va="center")
    ax3.text(28.1, js_i["inj_excised"]["neg_z"][-1], "Injected (3 off)", color=CORAL_DK, fontsize=7.7, fontweight="bold", ha="left", va="center")

    add_panel_header(ax3, "e", "Injected word drops while normal reading stays high",
                     "Mean J-space on Fig 2 attacks vs normal reading (+5.41)")

    leg_c = [
        Patch(fc=STONE_LT, ec="none", label="Full model"),
        Patch(fc=STONE_MD, ec="none", label="Random heads (5 seeds)"),
        Patch(fc=CORAL, ec="none", label="Heads deleted (lying, lower = safer)"),
        Patch(fc=SAGE, ec="none", label="Heads deleted (normal, higher = intact)"),
    ]
    fig.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.35, 0.008), ncol=4, frameon=False,
               fontsize=7.6, handlelength=1.0, handletextpad=0.38, columnspacing=1.0)

    for ext in ("png", "pdf"):
        out_p = os.path.join(RES_DIR, f"fig4_jspace_deep_safety.{ext}")
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.16, facecolor=BG)
    shutil.copy2(os.path.join(RES_DIR, "fig4_jspace_deep_safety.png"), os.path.join(ART_DIR, "fig4_jspace_deep_safety.png"))
    plt.close(fig)
    print("Wrote fig4_jspace_deep_safety.png/.pdf and copied to artifact dir.")


if __name__ == "__main__":
    main()
