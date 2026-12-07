"""Starting-size invariance: heads and neurons kept vs the number the model started with (results/start_size).

The task needs 4 heads and 4 neurons. A rule that kept a fixed fraction would follow the diagonal; a rule whose size
is set by the task stays flat at the need, whatever the start.
  python experiments/figure_start_size.py  ->  figures/start_size.png / .pdf
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED, GREY, INK = "#c0262d", "#9a9a9a", "#1b1b1b"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
runs = [json.load(open(p)) for p in glob.glob(os.path.join(ROOT, "results", "start_size", "*.json"))]
solved = sum(r["rel_loss"] < 0.02 and r["abs_mse_per_coord"] < 0.02 for r in runs)
print(f"{len(runs)} runs, {solved} solved, exact (4, 4): {sum(r['heads'] == 4 and r['neurons'] == 4 for r in runs)}")

fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.3))
for ax, start_key, kept_key, need, label in ((axes[0], "H_init", "heads", 4, "heads"),
                                             (axes[1], "NN_init", "neurons", 4, "neurons")):
    starts = sorted({r[start_key] for r in runs})
    xs = np.array(starts, float)
    ax.plot(xs, xs, color=GREY, lw=0.9, ls="--")
    ax.text(xs[-1] * 0.92, xs[-1] * 0.92, "keep all", color=GREY, fontsize=7.5, ha="right", va="bottom", rotation=0)
    ax.axhline(need, color=INK, lw=0.6, ls=":")
    ax.text(xs[0], need * 1.12, f"task needs {need}", fontsize=7.5, color=INK, va="bottom")
    for s in starts:
        ks = [r[kept_key] for r in runs if r[start_key] == s]
        jit = np.linspace(-0.06, 0.06, len(ks))
        ax.scatter(s * np.exp(jit), ks, s=22, facecolor="white", edgecolor=RED, lw=1.1, zorder=3)
    ax.set(xscale="log", yscale="log", xticks=starts, xticklabels=[str(s) for s in starts], yticks=[1, 4, 16, 64],
           yticklabels=["1", "4", "16", "64"], xlim=(xs[0] / 1.4, xs[-1] * 1.4), ylim=(1.5, xs[-1] * 1.5),
           xlabel=f"{label} at the start", ylabel=f"{label} kept")
    ax.minorticks_off()
exact = sum(r["heads"] == 4 and r["neurons"] == 4 for r in runs)
fig.suptitle(f"Final size vs starting size: exactly 4 heads and 4 neurons in {exact} of {len(runs)} runs "
             f"({solved} of {len(runs)} solved)", fontsize=9, y=1.0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(ROOT, "figures", f"start_size.{ext}"), bbox_inches="tight")
print("wrote figures/start_size.png / .pdf")
