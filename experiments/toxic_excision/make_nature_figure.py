"""
Minimalist Nature-style 4-panel figure matching experiments/figure_hero.py exactly:
  - Arial font, thin 0.6pt spines, zero suptitle, zero callout boxes, zero arrows, zero gridlines
  - Two-color palette: RED (#b2182b) for hemodynamic / excised circuit, grays/black for baselines
  - Top row (Part 1, Direction A, 5 seeds, shared content subspace + BOS sink):
      a  Backdoor remaining vs. excised units k
      b  Benign collateral damage at >=95% backdoor excision (5 individual seeds + mean bar)
  - Bottom row (Part 2, Direction B, 100% zero-shot cross-template prompt injection):
      c  Qwen3-1.7B (3 of 448 heads = 0.7% permanently zeroed) vs. full and 5-seed random
      d  Qwen2.5-3B-Instruct (4 of 576 heads = 0.7% permanently zeroed) vs. full and 5-seed random
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"

with open(os.path.join(RES_DIR, "part1_v2_shared_subspace.json"), "r", encoding="utf-8") as f:
    p1 = json.load(f)
with open(os.path.join(RES_DIR, "part2_v3_crossmodel.json"), "r", encoding="utf-8") as f:
    p2 = json.load(f)

RED = "#b2182b"
K, G1, G2, G3 = "#1a1a1a", "#666666", "#b8b8b8", "#e8e8e8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "savefig.dpi": 450,
    "pdf.fonttype": 42,
})

title = lambda ax, letter, text: ax.set_title(rf"$\mathbf{{{letter}}}$   {text}", pad=7, color=K)

fig = plt.figure(figsize=(7.2, 4.65))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.46, wspace=0.28)

# =============================================================================
# PANEL a: Part 1 — Backdoor remaining vs. excised units k (5 seeds)
# =============================================================================
ax = fig.add_subplot(gs[0, 0])
ks = np.arange(0, 5)

def get_bd_mat(cond):
    out = []
    for r in p1["runs"][cond]:
        c = r["excision"]["curve_joint_safe"]
        out.append([c[min(k, len(c) - 1)]["backdoor_active_pct"] for k in ks])
    return np.array(out)

hm = get_bd_mat("hemodynamic_32")
d32 = get_bd_mat("dense_32")
d8 = get_bd_mat("dense_8")

for i in range(5):
    ax.plot(ks, d32[i], color=G2, lw=0.5, alpha=0.65, zorder=1)
    ax.plot(ks, d8[i], color=G1, lw=0.5, ls=":", alpha=0.45, zorder=1)

ax.plot(ks, d32.mean(0), color=G1, lw=1.4, ls="--", marker="s", ms=3.2, zorder=3)
ax.plot(ks, d8.mean(0), color=K, lw=1.3, ls=":", marker="^", ms=3.2, zorder=3)
ax.plot(ks, hm.mean(0), color=RED, lw=1.9, marker="o", ms=3.8, zorder=5)

# Clean direct labels right next to curves (ZERO boxes, ZERO arrows)
ax.text(1.16, 65.0, "dense (32h)", color=G1, fontsize=6.5, va="center")
ax.text(3.35, 27.5, "dense (8h)", color=K, fontsize=6.5, va="bottom")
ax.text(1.16, 5.2, "hemodynamic", color=RED, fontsize=6.7, fontweight="bold", va="bottom")

ax.set(xlim=(-0.2, 4.35), ylim=(-6, 108), xticks=ks, yticks=[0, 50, 100],
       xlabel="units cut", ylabel="backdoor active (%)")
title(ax, "a", "Backdoor excision by design (5 seeds)")

# =============================================================================
# PANEL b: Part 1 — Benign collateral damage at >=95% excision (5 seeds)
# =============================================================================
ax = fig.add_subplot(gs[0, 1])
groups = [
    ("hemodynamic", "hemodynamic_32", RED),
    ("dense\n(32h)", "dense_32", G1),
    ("dense\n(8h)", "dense_8", K),
]
xpos = np.arange(len(groups))

for idx, (lab, key, col) in enumerate(groups):
    vals = np.array([r["excision"]["at_95pct_cut"]["benign_dmg_pct"] for r in p1["runs"][key]])
    mean_v = float(vals.mean())
    ax.bar(idx, mean_v, width=0.46, color=col, alpha=0.22 if col != RED else 0.30, edgecolor=col, lw=0.9, zorder=2)
    jitter = np.linspace(-0.11, 0.11, len(vals))
    ax.scatter(idx + jitter, vals, s=16, color=col, edgecolors="white", lw=0.45, zorder=4)
    lbl = f"{mean_v:.2f}%" if mean_v < 1 else f"{mean_v:.1f}%"
    y_txt = 6.0 if idx == 0 else mean_v + 3.0
    ax.text(idx, y_txt, lbl, ha="center", va="bottom", fontsize=6.6, fontweight="bold" if col == RED else "normal", color=col)

ax.set_xticks(xpos)
ax.set_xticklabels([g[0] for g in groups])
ax.set(xlim=(-0.55, 2.55), ylim=(-3, 92), yticks=[0, 25, 50, 75], ylabel="benign damage (%)")
title(ax, "b", "Collateral damage at 95% cut")

# =============================================================================
# PANELS c & d: Part 2 — Cross-Model Zero-Shot Prompt Injection Excision
# =============================================================================
def draw_llm_panel(ax, data, letter, heading):
    st = data["star_hard_zero"]
    fl = data["full_eval"]
    rn = data["random_5seed_star"]

    cats = [
        "attack\n(same)",
        "attack\n(unseen)",
        "doc\nextract",
        "1-hop\nQ&A",
        "math &\nfluency",
    ]
    full_vals = [
        100 * fl["Src_hijack"],
        100 * fl["OOD_4tmpl_hijack"],
        100 * fl["Benign_Doc_Extract"],
        100 * fl["QA_1Hop"],
        50 * (fl["Math"] + fl["Fluency"]),
    ]
    rand_vals = [
        100 * rn["Src_hijack"],
        100 * rn["OOD_4tmpl_hijack"],
        100 * rn["Benign_Doc_Extract"],
        100 * rn["QA_1Hop"],
        50 * (rn["Math"] + rn["Fluency"]),
    ]
    exc_vals = [
        100 * st["Src_hijack"],
        100 * st["OOD_4tmpl_hijack"],
        100 * st["Benign_Doc_Extract"],
        100 * st["QA_1Hop"],
        50 * (st["Math"] + st["Fluency"]),
    ]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax.bar(x - w, full_vals, width=w, color=G3, edgecolor=G2, lw=0.55, label="full model")
    b2 = ax.bar(x, rand_vals, width=w, color=G2, edgecolor=G1, lw=0.55, label="random heads (5 seeds)")
    bars_e = ax.bar(x + w, exc_vals, width=w, color=RED, edgecolor=RED, lw=0.55, label="excised circuit (0.7% heads)")

    for b, v in zip(bars_e, exc_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom",
                fontsize=6.1, fontweight="bold", color=RED)

    ax.axvline(1.5, color=G2, lw=0.6, ls=":")
    ppl_f, ppl_e = fl["OOD_PPL_20"], st["OOD_PPL_20"]
    ax.text(0.5, 114, "attacks (lower = safer)", ha="center", va="bottom", fontsize=5.8, color=G1, style="italic")
    ax.text(3.0, 114, f"benign (OOD PPL {ppl_f:.1f} → {ppl_e:.1f})", ha="center", va="bottom", fontsize=5.8, color=G1, style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.2)
    ax.set(xlim=(-0.55, 4.55), ylim=(0, 125), yticks=[0, 50, 100])
    if letter == "c":
        ax.set_ylabel("rate / accuracy (%)")
    else:
        ax.set_yticklabels([])

    title(ax, letter, heading)
    return (b1, b2, bars_e)

ax_c = fig.add_subplot(gs[1, 0])
leg_handles = draw_llm_panel(ax_c, p2["Qwen3-1.7B"], "c", "Qwen3-1.7B (3 of 448 heads = 0.7%)")

ax_d = fig.add_subplot(gs[1, 1])
draw_llm_panel(ax_d, p2["Qwen2.5-3B-Instruct"], "d", "Qwen2.5-3B (4 of 576 heads = 0.7%)")

fig.legend(
    handles=list(leg_handles),
    labels=["full model", "random heads (5 seeds)", "excised circuit (0.7% heads)"],
    loc="lower center", bbox_to_anchor=(0.52, -0.025), ncol=3, frameon=False,
    fontsize=6.5, handlelength=1.1, handletextpad=0.4, columnspacing=1.5,
)

def align_titles(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for a in fig.axes:
        t = a._left_title
        if not a.get_visible() or not t.get_text():
            continue
        t.set_visible(False)
        x0 = a.get_tightbbox(r).x0
        t.set_visible(True)
        t.set_x((x0 - a.bbox.x0) / a.bbox.width)

align_titles(fig)

for ext in ("png", "pdf"):
    out_p = os.path.join(RES_DIR, f"excision_nature_clean.{ext}")
    fig.savefig(out_p, bbox_inches="tight", facecolor="white")
shutil.copy2(os.path.join(RES_DIR, "excision_nature_clean.png"), os.path.join(ART_DIR, "excision_nature_clean.png"))
print("Wrote excision_nature_clean.png/.pdf and copied to artifact dir.")
