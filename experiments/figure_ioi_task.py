"""The indirect-object (IOI) task as a small panel, in the style of the induction task panel (illustration of one
prompt from the templates of Wang et al. 2023): the subject (S) is repeated, and the model should predict the
other name, the indirect object (IO).

  python experiments/figure_ioi_task.py  ->  figures/fig_ioi_task.pdf (and .png)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, K, G1, G2, G3 = "#b2182b", "#111111", "#6b6b6b", "#a8a8a8", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.titlesize": 7, "axes.titlelocation": "left", "savefig.dpi": 450,
                     "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.bf": "Arial:bold"})

LINES = [["When", "Mary", "and", "John", "went", "to", "the", "store,"],
         ["John", "gave", "a", "drink", "to"]]
ROLE = {(0, 1): "IO", (0, 3): "S", (1, 0): "S"}
fig, ax = plt.subplots(figsize=(2.7, 1.35))
ax.axis("off")
pos = {}
for r, words in enumerate(LINES):
    x, y = 0.0, -1.35 * r
    for i, w in enumerate(words):
        wd = 0.25 + 0.17 * len(w)
        role = ROLE.get((r, i))
        ax.add_patch(Rectangle((x, y - 0.3), wd, 0.6, fc=G3 if role else "white", ec=K if role else G2, lw=0.5))
        ax.text(x + wd / 2, y, w, ha="center", va="center", fontsize=5.6, color=K if role else G1)
        if role:
            ax.text(x + wd / 2, y - 0.38, role, ha="center", va="top", fontsize=5.2, color=RED if role == "IO" else G1)
        pos[r, i] = (x + wd / 2, y)
        x += wd + 0.07
    end = x
xa = end + 0.35                                     # the answer box, after the arrow
ax.annotate("", xy=(xa - 0.04, -1.35), xytext=(end, -1.35),
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))
ax.add_patch(Rectangle((xa, -1.65), 0.95, 0.6, fc="white", ec=RED, lw=1.0))
ax.text(xa + 0.475, -1.35, "Mary", ha="center", va="center", fontsize=5.6, color=RED, fontweight="bold")
ax.text(xa + 1.1, -1.35, "predict the other\nname, Mary", ha="left", va="center", fontsize=5.4, color=RED)
ax.text(0, 0.75, "the subject (S) repeats, so the answer is the indirect object (IO)", fontsize=5.4, color=G1,
        va="center")
ax.set(xlim=(-0.05, 7.6), ylim=(-2.2, 1.05))
ax.set_title(r"$\mathbf{a}$   Indirect object task", pad=4)
out = os.path.join(ROOT, "figures", "fig_ioi_task")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out)
