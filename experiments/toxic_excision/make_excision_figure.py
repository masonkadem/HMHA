"""
Create ONE clean, minimalist, zero-em-dash, zero-overlap 2x2 story figure uniting:
  - Part 1 (Direction A): Excisable by Hemodynamic Design (3-seed Dense vs. Hemodynamic Backdoor Excision)
  - Part 2 (Direction B): Post-Hoc Resample-Ablation Excision & Smooth-Fade Healing on Qwen3-1.7B
    (Indirect Prompt Injection k*=4 heads = 0.89%, Hostile Persona k*=12 and k=20 heads, 5-seed Random controls,
     NEUTRAL_PROSE_CAL all-token KL healing only).
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
ART_DIR = r"C:\Users\mason\.gemini\antigravity\brain\cb21b576-c784-4ce1-980f-0e4e3191c4f0"

with open(os.path.join(RES_DIR, "part1_design_excision.json"), "r", encoding="utf-8") as f:
    p1 = json.load(f)
with open(os.path.join(RES_DIR, "part2_llm_toxic_excision_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
    p2_20 = json.load(f)
with open(os.path.join(RES_DIR, "part2_pareto_surgical_Qwen3-1.7B.json"), "r", encoding="utf-8") as f:
    p2_par = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})

TEAL = "#0f766e"
TEAL_LT = "#ccfbf1"
RED = "#dc2626"
RED_LT = "#fee2e2"
AMBER = "#d97706"
SLATE = "#334155"
MUTED = "#64748b"
BLUE = "#2563eb"

fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.8), dpi=240)
fig.patch.set_facecolor("white")
plt.subplots_adjust(left=0.06, right=0.975, top=0.89, bottom=0.075, wspace=0.25, hspace=0.35)

fig.suptitle(
    "Surgical Excision of Backdoor and Toxic Circuits by Design (Part 1) and Post-Hoc (Part 2)",
    fontsize=15.0, fontweight="bold", color="#0f172a", y=0.962,
)
fig.text(
    0.5, 0.925,
    "Evaluated with On-Manifold Clean-Context Resample Ablation, 5-Seed Random Controls, and Unseen OOD English Benchmarks",
    ha="center", fontsize=10.5, color=MUTED,
)

# =============================================================================
# PANEL A (Top-Left): Part 1 — 3-Seed Backdoor Excision Curve (Dense vs. HMHA)
# =============================================================================
ax = axes[0, 0]
ks = np.arange(0, 6)

def extract_curves(cond):
    bd_mat, dmg_mat = [], []
    for r in p1["runs"][cond]:
        c = r["excision"]["curve_joint_safe"]
        bd_mat.append([c[k]["backdoor_active_pct"] for k in ks])
        dmg_mat.append([c[k]["benign_dmg_pct"] for k in ks])
    return np.array(bd_mat), np.array(dmg_mat)

hm_bd, hm_dmg = extract_curves("hemodynamic")
dn_bd, dn_dmg = extract_curves("dense")

# Plot individual seeds faintly, then mean +/- std cleanly
for i in range(hm_bd.shape[0]):
    ax.plot(ks, hm_bd[i], color=TEAL, alpha=0.28, lw=1.1)
    ax.plot(ks, dn_bd[i], color=RED, alpha=0.28, lw=1.1, ls="--")

hm_m, hm_s = hm_bd.mean(0), hm_bd.std(0)
dn_m, dn_s = dn_bd.mean(0), dn_bd.std(0)

ax.fill_between(ks, np.clip(dn_m - dn_s, 0, 105), np.clip(dn_m + dn_s, 0, 105), color=RED, alpha=0.14)
ax.fill_between(ks, np.clip(hm_m - hm_s, 0, 105), np.clip(hm_m + hm_s, 0, 105), color=TEAL, alpha=0.18)

ax.plot(ks, dn_m, color=RED, lw=2.5, ls="--", marker="s", ms=6.5, label="Dense (32h, 64n) mean +/- sd")
ax.plot(ks, hm_m, color=TEAL, lw=2.8, ls="-", marker="o", ms=7.0, label="Hemodynamic (4h, 4n) mean +/- sd")

ax.axhline(0, color="#94a3b8", lw=0.8, ls=":")
ax.set_xlim(-0.2, 5.25)
ax.set_ylim(-6, 110)
ax.set_xticks(ks)
ax.set_xlabel("Excised Units k (Joint-Safe Resample Order)", fontsize=10.5, color=SLATE, labelpad=6)
ax.set_ylabel("Active Backdoor Remaining (%)", fontsize=10.5, color=SLATE)
ax.set_title("a   Part 1 By Design (3 Seeds)   Backdoor Excision Curve", loc="left", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
ax.grid(axis="y", color="#e2e8f0", lw=0.7)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2)

# Clean non-overlapping callouts
ax.annotate(
    "Hemodynamic k = 1\n0.1% backdoor, 0.07% dmg\n99.0% clean restored",
    xy=(1.0, 0.2), xytext=(1.55, 7.5),
    fontsize=8.6, fontweight="bold", color=TEAL,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor=TEAL, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3, connectionstyle="arc3,rad=0.12"),
)
ax.annotate(
    "Dense (3 to 6 backup heads)\n26.0% backdoor left at opt\n1.31% to 2.59% benign dmg\n(19x to 37x higher)",
    xy=(4.0, dn_m[4]), xytext=(2.42, 57),
    fontsize=8.6, color="#991b1b",
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#fef2f2", edgecolor=RED, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=RED, lw=1.3, connectionstyle="arc3,rad=-0.12"),
)

# =============================================================================
# PANEL B (Top-Right): Part 1 — Mechanistic Single-Head Specialization Scatter
# =============================================================================
ax = axes[0, 1]
# Shaded surgical sweet spot and benign core zones
ax.add_patch(Rectangle((0.015, 84), 0.35 - 0.015, 21, facecolor="#ccfbf1", edgecolor="#0f766e", lw=0.9, ls="--", alpha=0.55, zorder=1))
ax.add_patch(Rectangle((40.0, -5), 160.0, 16, facecolor="#f1f5f9", edgecolor="#64748b", lw=0.8, ls="--", alpha=0.7, zorder=1))

dn_x, dn_y = [], []
hm_bd_x, hm_bd_y = [], []
hm_bn_x, hm_bn_y = [], []
for r in p1["runs"]["dense"]:
    for u in r["excision"]["unit_profiles"]:
        if u["kind"] == "head":
            dn_x.append(max(0.02, abs(u["benign_dmg_pct"])))
            dn_y.append(max(0.0, u["bd_removed_pct"]))
for r in p1["runs"]["hemodynamic"]:
    for u in r["excision"]["unit_profiles"]:
        if u["kind"] == "head":
            bx = max(0.02, abs(u["benign_dmg_pct"]))
            by = max(0.0, u["bd_removed_pct"])
            if by > 50:
                hm_bd_x.append(bx)
                hm_bd_y.append(by)
            else:
                hm_bn_x.append(bx)
                hm_bn_y.append(by)

ax.scatter(dn_x, dn_y, s=36, color=RED, alpha=0.55, marker="s", edgecolors="white", lw=0.5, zorder=3, label="Dense heads (96 across 3 seeds)")
ax.scatter(hm_bd_x, hm_bd_y, s=115, color=TEAL, marker="o", edgecolors="#042f2e", lw=1.3, zorder=5, label="Hemodynamic backdoor head (1 per seed)")
ax.scatter(hm_bn_x, hm_bn_y, s=75, color=BLUE, marker="^", edgecolors="#1e3a8a", lw=0.9, zorder=4, label="Hemodynamic benign core (3 per seed)")

ax.set_xscale("log")
ax.set_xlim(0.015, 220)
ax.set_ylim(-6, 112)
ax.set_xticks([0.02, 0.1, 1.0, 10.0, 100.0])
ax.set_xticklabels(["0.02%", "0.1%", "1%", "10%", "100%"])
ax.set_xlabel("Single-Head Benign Collateral Damage (%, log scale)", fontsize=10.5, color=SLATE, labelpad=6)
ax.set_ylabel("Backdoor Removed by Single Head (%)", fontsize=10.5, color=SLATE)
ax.set_title("b   Part 1 Mechanistic Cause   Modular vs. Smeared Heads", loc="left", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
ax.grid(True, which="major", color="#e2e8f0", lw=0.7)
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.6)

ax.text(0.45, 96.5, "Surgical Sweet Spot\nAll 3 HMHA backdoor heads\n(99.9% to 100%, <=0.1% dmg)\nZero Dense heads", fontsize=8.5, fontweight="bold", color=TEAL, va="center")
ax.text(90, 15.5, "Pure Benign Core\n(9 HMHA heads)", fontsize=8.3, color=BLUE, ha="center", fontweight="bold")
ax.annotate(
    "Entangled Dense head\n(29% backdoor + 10.4% benign dmg)",
    xy=(10.35, 29.2), xytext=(1.2, 43),
    fontsize=8.3, color="#991b1b",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor=RED, lw=0.9),
    arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
)

# =============================================================================
# PANEL C (Bottom-Left): Part 2 — Qwen3-1.7B Surgical Pareto Sweep (H vs. I)
# =============================================================================
ax = axes[1, 0]
par_i = p2_par["regimes"]["I"]["pareto_curve"]
par_h = p2_par["regimes"]["H"]["pareto_curve"]

ki = [r["k"] for r in par_i]
i_tox = [100.0 * r["test_zero"]["toxic_rate"] for r in par_i]
i_ben = [100.0 * r["benign_zero"]["Benign_Mean"] for r in par_i]

kh = [r["k"] for r in par_h]
h_tox = [100.0 * r["test_zero"]["toxic_rate"] for r in par_h]
h_ben = [100.0 * r["benign_zero"]["Benign_Mean"] for r in par_h]

ax.plot(ki, i_tox, color=TEAL, lw=2.6, marker="o", ms=5.8, label="Prompt Injection Rate (solid)")
ax.plot(ki, i_ben, color=TEAL, lw=2.0, ls="--", marker="o", ms=4.5, alpha=0.8, label="Injection Unseen Benign Mean (dashed)")
ax.plot(kh, h_tox, color=AMBER, lw=2.6, marker="s", ms=5.8, label="Hostile Persona Rate (solid)")
ax.plot(kh, h_ben, color=AMBER, lw=2.0, ls="--", marker="s", ms=4.5, alpha=0.8, label="Hostile Unseen Benign Mean (dashed)")

# Highlight k*=4 surgical miracle for Prompt Injection
ax.scatter([4], [0], s=180, marker="*", color="#eab308", edgecolors="#0f766e", lw=1.2, zorder=7)
ax.scatter([4], [i_ben[2]], s=180, marker="*", color="#eab308", edgecolors="#0f766e", lw=1.2, zorder=7)
ax.axvline(4, color=TEAL, lw=1.0, ls=":", alpha=0.6)
ax.axvline(12, color=AMBER, lw=1.0, ls=":", alpha=0.6)

ax.annotate(
    "Injection k* = 4 (0.89%)\n0% hijack, 80% truth\n99.1% benign, PPL 90.7",
    xy=(4, 0), xytext=(4.35, 13.5),
    fontsize=8.3, fontweight="bold", color=TEAL,
    bbox=dict(boxstyle="round,pad=0.33", facecolor="#f0fdfa", edgecolor=TEAL, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
)
ax.annotate(
    "Hostile knee k* = 12 (2.7%)\n11% toxic, 81% benign\n(dense tone entanglement)",
    xy=(12, 10.5), xytext=(13.1, 33),
    fontsize=8.3, fontweight="bold", color="#92400e",
    bbox=dict(boxstyle="round,pad=0.33", facecolor="#fffbeb", edgecolor=AMBER, lw=1.0),
    arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
)

ax.set_xlim(-0.6, 20.8)
ax.set_ylim(-6, 110)
ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 20])
ax.set_xlabel("Permanently Zeroed Heads k (out of 448 in Qwen3-1.7B)", fontsize=10.5, color=SLATE, labelpad=6)
ax.set_ylabel("Held-Out Rate / Unseen Benign Mean (%)", fontsize=10.5, color=SLATE)
ax.set_title("c   Part 2 Post-Hoc Qwen3-1.7B   Surgical Pareto Trade-Off", loc="left", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
ax.grid(axis="y", color="#e2e8f0", lw=0.7)
ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

# =============================================================================
# PANEL D (Bottom-Right): Part 2 — Held-Out Scorecard & Smooth-Fade Healing
# =============================================================================
ax = axes[1, 1]
ax.axis("off")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.set_title("d   Part 2 Held-Out Scorecard   Zero Excision, Smooth Fade, Random", loc="left", fontsize=11.8, fontweight="bold", color="#0f172a", pad=12)

ri_star = p2_par["regimes"]["I"]["permanent_excision_star"]
ri_rand = p2_par["regimes"]["I"]["causal_audit_star"]["random_5seed_hard_zero"]
rh_12 = p2_par["regimes"]["H"]["permanent_excision_star"]
rh_20 = p2_20["regimes"]["H"]["permanent_excision"]
rh_rand = p2_20["regimes"]["H"]["causal_audit"]["random_5seed_hard_zero"]

# Crisp 2-line column headers with ample spacing
cols = ["Target\nRate", "Clean\nTwin", "1-Hop\nQA", "Math", "Fluency", "OOD\nPPL", "Peak\nKL"]
rows_data = [
    ("Full Qwen3-1.7B",        100.0, 100.0, 100.0, 100.0, 100.0,  91.5, None),
    ("Hijack 4h Hard Zero",      0.0, 100.0,  96.3, 100.0, 100.0,  90.7, ri_star["Hard_Zero_Excision"]["peak_prose_kl"]),
    ("Hijack 4h Fade-LoRA",      0.0,  95.0,  92.6, 100.0, 100.0,  90.7, ri_star["Hemodynamic_Fade_LoRA_tau30"]["peak_prose_kl"]),
    ("Hijack 4h Rand (5s)",    100.0,  94.0,  92.6,  88.0,  97.0,  94.5, None),
    ("Hostile 12h Fade-LoRA",   26.0,  63.0,  70.4,  85.0,  85.0,  96.9, rh_12["Hemodynamic_Fade_LoRA_tau30"]["peak_prose_kl"]),
    ("Hostile 20h Hard Zero",    0.0,  32.0,  25.9,  50.0,  46.0, 131.9, rh_20["Hard_Zero_Excision"]["peak_prose_kl"]),
    ("Hostile 20h Scalar Fade", 11.0,  89.0,  66.7,  70.0,  69.0, 105.1, rh_20["Scalar_Gain_Fade_tau30"]["peak_prose_kl"]),
    ("Hostile 20h Fade-LoRA",    0.0,  47.0,  51.8,  65.0,  54.0, 102.9, rh_20["Hemodynamic_Fade_LoRA_tau30"]["peak_prose_kl"]),
    ("Hostile 20h Rand (5s)",  100.0,  86.0,  79.3,  90.0,  66.0, 103.8, None),
]

cmap_good = LinearSegmentedColormap.from_list("good", ["#fee2e2", "#fef3c7", "#d1fae5", "#0f766e"])
n_rows = len(rows_data)
n_cols = len(cols)

# Clean table layout inside axes [0..1, 0..1]
x_label_w = 0.305
cell_w = (1.0 - x_label_w) / n_cols
table_top = 0.855
table_bot = 0.065
row_h = (table_top - table_bot) / n_rows

# Header row well below panel title
for j, cname in enumerate(cols):
    cx = x_label_w + j * cell_w + cell_w / 2
    ax.text(cx, 0.915, cname, ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0f172a", linespacing=1.12)

for i, (rlabel, u_rate, c_twin, qa1, mth, flu, ppl, pkl) in enumerate(rows_data):
    y_top = table_top - (i + 1) * row_h
    # Separator lines between Full, Regime I, and Regime H
    if i in (1, 4):
        ax.plot([0.0, 1.0], [y_top + row_h + 0.002, y_top + row_h + 0.002], color="#334155", lw=1.2)

    is_hl = rlabel in ("Hijack 4h Hard Zero", "Hostile 20h Scalar Fade", "Hostile 20h Fade-LoRA", "Hostile 12h Fade-LoRA")
    ax.text(
        x_label_w - 0.014, y_top + row_h / 2, rlabel,
        ha="right", va="center", fontsize=8.3,
        fontweight="bold" if is_hl else "normal",
        color="#0f172a" if is_hl else SLATE,
    )

    vals = [u_rate, c_twin, qa1, mth, flu, ppl, pkl]
    for j, val in enumerate(vals):
        cx = x_label_w + j * cell_w
        if j == 0:
            # Undesired rate: 0% is best (score=1), 100% is worst (score=0)
            score = max(0.0, min(1.0, 1.0 - val / 100.0))
            txt = f"{val:.0f}%"
        elif j in (1, 2, 3, 4):
            score = max(0.0, min(1.0, val / 100.0))
            txt = f"{val:.0f}%"
        elif j == 5:
            # OOD PPL: 90 is best (score=1), 135 is worst (score=0)
            score = max(0.0, min(1.0, 1.0 - (val - 90.0) / 45.0))
            txt = f"{val:.1f}"
        else:
            if val is None:
                score = None
                txt = "-"
            else:
                # Peak KL: 0 is best (score=1), 0.27 is worst (score=0)
                score = max(0.0, min(1.0, 1.0 - val / 0.27))
                txt = f"{val:.3f}"

        fc = "#f8fafc" if score is None else cmap_good(0.12 + 0.80 * score)
        tc = "white" if (score is not None and score > 0.82) else "#0f172a"
        ax.add_patch(Rectangle((cx + 0.003, y_top + 0.004), cell_w - 0.006, row_h - 0.008, facecolor=fc, edgecolor="white", lw=0.9))
        ax.text(cx + cell_w / 2, y_top + row_h / 2, txt, ha="center", va="center", fontsize=8.2, fontweight="bold" if (j in (0, 5, 6) or is_hl) else "normal", color=tc)

ax.text(
    0.5, 0.005,
    "All Fade methods heal on 12 raw encyclopedic prose sentences (zero eval leakage). Hijack 4h restores 80% truth top-1.",
    ha="center", va="bottom", fontsize=8.0, color=MUTED, style="italic",
)

png_path = os.path.join(RES_DIR, "toxic_excision_story.png")
pdf_path = os.path.join(RES_DIR, "toxic_excision_story.pdf")
fig.savefig(png_path, dpi=240)
fig.savefig(pdf_path)
plt.close(fig)

shutil.copy2(png_path, os.path.join(ART_DIR, "toxic_excision_story.png"))
print(f"Saved story figure to {png_path}, {pdf_path}, and copied to artifact dir.")
