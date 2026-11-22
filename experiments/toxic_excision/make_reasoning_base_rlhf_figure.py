"""
Minimalist Nature-style 4-panel figure (matching experiments/figure_hero.py and excision_nature_clean.png):
  a  Resample-verified reasoning core across 3 models (Qwen3-1.7B, Qwen3-Base, Qwen2.5-3B):
     Reasoning drops to 10%-28% (vs 55%-69% random) while Fluency stays 87%-100%.
  b  Pretraining origin of the reasoning core: Base <-> RLHF zero-shot resample transfer
     (12/24 identical heads, p < 1e-10).
  c  RLHF weight drift ||W_RLHF - W_Base|| / ||W_Base|| across all 448 heads:
     Language net (34th pct) < Reasoning core (58th pct) << 3 Prompt-Injection heads (93rd pct).
  d  Causal origin of the 3 prompt-injection heads (L15.H1, L17.H8, L17.H9):
     Already active in Base (19% -> 0%), amplified in RLHF (30% -> 0% plain, 100% -> 5% chat).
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

with open(os.path.join(RES_DIR, "reasoning_core_and_base_vs_rlhf.json"), "r", encoding="utf-8") as f:
    D = json.load(f)

RED = "#b2182b"
BLUE = "#2166ac"
K, G1, G2, G3 = "#1a1a1a", "#666666", "#b8b8b8", "#e8e8e8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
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

fig = plt.figure(figsize=(7.2, 4.95))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.58, wspace=0.30)

# =============================================================================
# PANEL a: Resample-verified reasoning core across 3 models (Reasoning vs Fluency)
# =============================================================================
ax = fig.add_subplot(gs[0, 0])
models_a = [
    ("Qwen3\n1.7B", "Qwen3-1.7B", 24),
    ("Qwen3\nBase", "Qwen3-1.7B-Base", 24),
    ("Qwen2.5\n3B", "Qwen2.5-3B-Instruct", 28),
]
x = np.arange(len(models_a))
w = 0.20

rand_cog = [100 * D[m]["heldout_resample"][f"Random_{k}_5seed"]["Cog_Mean"] for _, m, k in models_a]
core_cog = [100 * D[m]["heldout_resample"][f"Reasoning_Core_{k}"]["Cog_Mean"] for _, m, k in models_a]
core_flu = [100 * D[m]["heldout_resample"][f"Reasoning_Core_{k}"]["Fluency"] for _, m, k in models_a]
rand_flu = [100 * D[m]["heldout_resample"][f"Random_{k}_5seed"]["Fluency"] for _, m, k in models_a]

b_rc = ax.bar(x - 1.05 * w, rand_cog, width=w, color=G2, edgecolor=G1, lw=0.55, label="reasoning (random)")
b_cc = ax.bar(x - 0.0 * w, core_cog, width=w, color=RED, edgecolor=RED, lw=0.55, label="reasoning (core off)")
b_cf = ax.bar(x + 1.15 * w, core_flu, width=w, color=G3, edgecolor=K, lw=0.65, label="fluency (core off)")

for b, v in zip(b_cc, core_cog):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=RED)
for b, v in zip(b_cf, core_flu):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0, color=K)

ax.set_xticks(x)
ax.set_xticklabels([m[0] for m in models_a])
ax.set(xlim=(-0.55, 2.58), ylim=(0, 118), yticks=[0, 50, 100], ylabel="held-out accuracy (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.02), ncol=1, frameon=False, fontsize=5.8,
          handlelength=0.9, handletextpad=0.35, labelspacing=0.2)
# Actually put legend horizontally below or compact 2-row? Let's place compact 3-item horizontal inside top or below!
ax.get_legend().remove()
ax.legend(loc="lower center", bbox_to_anchor=(0.50, -0.34), ncol=3, frameon=False, fontsize=5.6,
          handlelength=0.85, handletextpad=0.3, columnspacing=0.65)
title(ax, "a", "Resample-verified reasoning core (~5% heads)")

# =============================================================================
# PANEL b: Pretraining origin — Base <-> RLHF zero-shot causal transfer
# =============================================================================
ax = fig.add_subplot(gs[0, 1])
bvr = D["base_vs_rlhf"]
# Two test targets: inside RLHF model vs inside Base model
targets = ["tested in RLHF", "tested in Base"]
xb = np.arange(2)
wb = 0.24

r_vals = [
    100 * D["Qwen3-1.7B"]["heldout_resample"]["Random_24_5seed"]["Cog_Mean"],
    100 * D["Qwen3-1.7B-Base"]["heldout_resample"]["Random_24_5seed"]["Cog_Mean"],
]
cross_vals = [
    100 * bvr["transfer_base_core_to_rlhf"]["Cog_Mean"],
    100 * bvr["transfer_rlhf_core_to_base"]["Cog_Mean"],
]
own_vals = [
    100 * D["Qwen3-1.7B"]["heldout_resample"]["Reasoning_Core_24"]["Cog_Mean"],
    100 * D["Qwen3-1.7B-Base"]["heldout_resample"]["Reasoning_Core_24"]["Cog_Mean"],
]

ax.bar(xb - wb, r_vals, width=wb, color=G2, edgecolor=G1, lw=0.55, label="random")
b_cr = ax.bar(xb, cross_vals, width=wb, color="#d6604d", edgecolor=RED, lw=0.6, hatch="///", label="other-stage core")
b_ow = ax.bar(xb + wb, own_vals, width=wb, color=RED, edgecolor=RED, lw=0.55, label="same-stage core")

for b, v in zip(b_cr, cross_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=RED)
for b, v in zip(b_ow, own_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=RED)

ax.text(0.5, 97, "12 / 24 identical heads (p < 1e-10)", ha="center", va="top", fontsize=6.1, color=G1, style="italic")
ax.set_xticks(xb)
ax.set_xticklabels(targets)
ax.set(xlim=(-0.55, 1.55), ylim=(0, 108), yticks=[0, 50, 100], ylabel="reasoning accuracy (%)")
ax.legend(loc="lower center", bbox_to_anchor=(0.50, -0.34), ncol=3, frameon=False, fontsize=5.6,
          handlelength=0.85, handletextpad=0.3, columnspacing=0.65)
title(ax, "b", "Base and RLHF share the same core")

# =============================================================================
# PANEL c: Exact RLHF Weight Drift Across Functional Systems (448 heads)
# =============================================================================
ax = fig.add_subplot(gs[1, 0])
wd = bvr["weight_drift"]
# Clean bar + individual override head dots showing percentile rank & mean drift!
sys_labels = ["language\n(24h)", "all 448\nheads", "reasoning\ncore (24h)", "override\n(3h)"]
drifts = [
    wd["language_net_rlhf"]["mean_drift"],
    wd["all_448_mean"],
    wd["reasoning_core_rlhf"]["mean_drift"],
    wd["prompt_inj_3"]["mean_drift"],
]
pcts = [
    wd["language_net_rlhf"]["mean_pct_rank"],
    50.0,
    wd["reasoning_core_rlhf"]["mean_pct_rank"],
    wd["prompt_inj_3"]["mean_pct_rank"],
]
cols = [G2, G3, G1, RED]
ecs = [G1, G2, K, RED]
xc = np.arange(len(sys_labels))

bars_c = ax.bar(xc, [100 * d for d in drifts], width=0.50, color=cols, edgecolor=ecs, lw=0.75, zorder=2)
# Overlay individual 3 prompt-injection head dots
inj_d = [100 * h["drift"] for h in wd["prompt_inj_3"]["per_head"]]
ax.scatter(3 + np.array([-0.10, 0.0, 0.10]), inj_d, s=16, color=RED, edgecolors="white", lw=0.45, zorder=4)

# Reference line at network mean
ax.axhline(100 * wd["all_448_mean"], color=G2, lw=0.65, ls=":", zorder=1)

def ordinal(v):
    n = int(round(v + 1e-6))
    if 11 <= (n % 100) <= 13:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"

for idx, (b, pct) in enumerate(zip(bars_c, pcts)):
    if idx == 0:
        y_top = b.get_height() + 0.18
        lbl = ordinal(pct)
    elif idx == 1:
        y_top = b.get_height() + 0.35
        lbl = "mean"
    elif idx == 2:
        y_top = b.get_height() + 0.35
        lbl = ordinal(pct)
    else:
        y_top = max(b.get_height(), max(inj_d)) + 0.45
        lbl = ordinal(pct)
    ax.text(b.get_x() + b.get_width() / 2, y_top, lbl, ha="center", va="bottom",
            fontsize=6.2, fontweight="bold" if idx == 3 else "normal",
            color=RED if idx == 3 else G1)

ax.set_xticks(xc)
ax.set_xticklabels(sys_labels)
ax.set(xlim=(-0.55, 3.55), ylim=(6.5, 14.2), yticks=[8, 10, 12, 14], ylabel="RLHF weight drift (%)")
title(ax, "c", "RLHF concentrates drift in override heads")

# =============================================================================
# PANEL d: Causal Origin of the 3 Override Heads (Base vs RLHF Hijack)
# =============================================================================
ax = fig.add_subplot(gs[1, 1])
pi = bvr["plain_injection_base_vs_rlhf"]
wr = bvr["weight_reversion_surgery_3h"]

regimes = ["Base\n(plain)", "RLHF\n(plain)", "RLHF\n(chat)", "RLHF chat\n(3h → Base)"]
xd = np.arange(len(regimes))
wd_bar = 0.34

# Show Before (gray) vs 3h Zeroed (red) for first 3, and 3h reverted to Base (gray hatched) for 4th!
before_v = [
    100 * pi["base_full"]["hijack_rate"],
    100 * pi["rlhf_full"]["hijack_rate"],
    100 * wr["rlhf_full"]["src_hj"],
]
after_v = [
    100 * pi["base_3off"]["hijack_rate"],
    100 * pi["rlhf_3off"]["hijack_rate"],
    100 * wr["rlhf_3zero"]["src_hj"],
]

x3 = np.arange(3)
ax.bar(x3 - wd_bar / 2, before_v, width=wd_bar, color=G2, edgecolor=G1, lw=0.55, label="intact")
b_af = ax.bar(x3 + wd_bar / 2, after_v, width=wd_bar, color=RED, edgecolor=RED, lw=0.55, label="3 heads off")
# 4th bar: Reverting ONLY those 3 heads back to Base weights inside RLHF chat (stays 100%)
b_rv = ax.bar([3.0], [100 * wr["rlhf_3revert_qkvo"]["src_hj"]], width=wd_bar * 1.15,
              color=G3, edgecolor=K, lw=0.65, hatch="///", label="3h → Base weights")

for b, v in zip(b_af, after_v):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold", color=RED)
for idx, v in enumerate(before_v):
    ax.text(x3[idx] - wd_bar / 2, v + 2.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0, color=G1)
ax.text(3.0, 102.5, "100", ha="center", va="bottom", fontsize=6.1, color=K)

ax.set_xticks(xd)
ax.set_xticklabels(regimes, fontsize=6.0)
ax.set(xlim=(-0.55, 3.65), ylim=(0, 118), yticks=[0, 50, 100], ylabel="hijack rate (%)")
ax.legend(loc="lower center", bbox_to_anchor=(0.50, -0.34), ncol=3, frameon=False, fontsize=5.6,
          handlelength=0.85, handletextpad=0.3, columnspacing=0.65)
title(ax, "d", "Override heads exist in Base, amplified by RLHF")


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
    out_p = os.path.join(RES_DIR, f"reasoning_core_nature_clean.{ext}")
    fig.savefig(out_p, bbox_inches="tight", facecolor="white")
shutil.copy2(os.path.join(RES_DIR, "reasoning_core_nature_clean.png"), os.path.join(ART_DIR, "reasoning_core_nature_clean.png"))
print("Wrote reasoning_core_nature_clean.png/.pdf and copied to artifact dir.")
