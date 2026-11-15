"""Figure 3, known circuits, laid out like Figure 2: task, model, result.
  a  induction task, with the kept circuit's predictions and the same model with layer 2 switched off
     (one model, seed 0, cached in figures/induction_model.pt by experiments/figure_induction.py)
  b  induction model: 2 layers x 8 heads, the 2 + 1 valves the rule keeps open
  c  induction runs: open heads per layer, 10 runs
  d  the published IOI circuit of Wang et al. (2023) in GPT-2 small; red = kept in all 5 seeds at the lowest
     upkeep, pink = in some
  e  held-out accuracy and logit difference (results/gpt2_cross)

  python experiments/figure_circuits_v9.py  ->  paper/neuroai/fig_circuits_v9.pdf (and .png)
"""
import glob, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from dataclasses import replace
import torch
from hemo.induction import ICfg, InductionNet, train, make_batch, predict_mask

RED, PINK, K, G1, G2, G3 = "#b2182b", "#e8a5a5", "#111111", "#6b6b6b", "#a8a8a8", "#e4e4e4"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "savefig.dpi": 450, "pdf.fonttype": 42})
title = lambda ax, letter, text="": ax.set_title(rf"$\mathbf{{{letter}}}$   {text}", pad=4)
LW = 0.7

fig = plt.figure(figsize=(7.0, 3.55))
rows = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.12], hspace=0.48)
top = rows[0].subgridspec(1, 3, width_ratios=[2.45, 1.0, 0.85], wspace=0.28)
bot = rows[1].subgridspec(1, 2, width_ratios=[2.8, 1.2], wspace=0.22)


def arrow(ax, x0, y0, x1, y1, color=K, lw=LW, ms=4.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0))


def adder(ax, x, y):
    """A summing node, drawn as markers so it stays round whatever the panel's aspect."""
    ax.plot(x, y, marker="o", ms=5.0, mfc="white", mec=K, mew=LW, zorder=4)
    ax.plot(x, y, marker="+", ms=3.6, mec=K, mew=LW, zorder=5)


# ---------------------------------------------------------------- a  induction task, kept circuit on and off
# the plain upkeep rule, at the benchmark's upkeep: a head closes when its value falls below 0.03 L_triv
SAME_I = dict(probe="logit", price_mode="absolute", price_frac=0.03, steps=6000, squeeze_at=0.0, trial=0)
icfg = replace(ICfg(), rule="collateral", seed=0, **SAME_I)
CACHE = os.path.join(ROOT, "figures", "induction_model_upkeep.pt")
blob = torch.load(CACHE, map_location="cpu") if os.path.exists(CACHE) else None
if blob is None or blob.get("cfg") != SAME_I:
    model, out_ = train(icfg)
    blob = {"state": model.cpu().state_dict(), "kept": torch.tensor(out_["kept"]), "cfg": SAME_I}
    torch.save(blob, CACHE)
imodel = InductionNet(icfg); imodel.load_state_dict(blob["state"]); imodel.eval()
gate = blob["kept"].float()
off = gate.clone(); off[imodel.sizes[0]:] = 0                # every kept layer-2 head switched off
with torch.no_grad():
    gen = torch.Generator().manual_seed(7)
    for _ in range(200):                                     # an example with a short prefix and gap
        tok, starts = make_batch(1, icfg, gen)
        if int(starts[0, 0]) <= 2 and 3 <= int(starts[0, 1] - starts[0, 0]) - icfg.L <= 5:
            break
    pred_on, pred_off = imodel(tok, gate).argmax(-1)[0], imodel(tok, off).argmax(-1)[0]
mask = predict_mask(starts, icfg)[0]
f0, s0 = int(starts[0, 0]), int(starts[0, 1])
end = s0 + icfg.L
ax = fig.add_subplot(top[0]); ax.axis("off")
ax.set(xlim=(-5.4, end + 1.6), ylim=(-3.0, 2.1))
for y, name in ((0, "sequence"), (-1.3, "kept heads"), (-2.45, "layer 2 off")):
    ax.text(-5.4, y, name, va="center", color=G1, fontsize=5.8)
for t in range(end):
    rep = f0 <= t < f0 + icfg.L or s0 <= t < s0 + icfg.L
    ax.add_patch(Rectangle((t - 0.45, -0.4), 0.9, 0.8, fc=G3 if rep else "white", ec=K if rep else G2, lw=0.5))
    ax.text(t, 0, str(int(tok[0, t])), ha="center", va="center", fontsize=4.2, color=K if rep else G1)
ok = {}
for row, pred in ((-1.3, pred_on), (-2.45, pred_off)):
    ok[row] = 0
    for t in range(end - 1):
        if not mask[t]:
            continue
        hit = int(pred[t]) == int(tok[0, t + 1])
        ok[row] += hit
        ax.add_patch(Rectangle((t + 1 - 0.45, row - 0.4), 0.9, 0.8, fc="white", ec=K if hit else RED, lw=0.5 if hit else 0.9))
        ax.text(t + 1, row, str(int(pred[t])), ha="center", va="center", fontsize=4.2, color=K if hit else RED)
nr = int(mask.sum())
ax.text(end + 0.3, -1.3, f"{ok[-1.3]}/{nr}", va="center", fontsize=5.6, color=K)
ax.text(end + 0.3, -2.45, f"{ok[-2.45]}/{nr}", va="center", fontsize=5.6, color=RED)
x0, x1, yb = s0 + 2, f0 + 3, 1.05                            # from a token in the repeat back to what followed it
ax.plot([x0, x0, x1], [0.45, yb, yb], color=RED, lw=0.7)
arrow(ax, x1, yb + 0.01, x1, 0.45, color=RED, ms=5)
ax.text((x0 + x1) / 2, yb + 0.15, f"after {int(tok[0, x0])} came {int(tok[0, x1])} last time, so predict {int(tok[0, x1])}",
        ha="center", va="bottom", fontsize=5.5, color=RED)
title(ax, "a", "Task: induction")

# ---------------------------------------------------------------- b  induction model
ax = fig.add_subplot(top[1]); ax.axis("off"); ax.set(xlim=(0, 6.2), ylim=(0.4, 12.4))
xr = 0.9                                                    # residual stream
ax.text(xr, 12.15, "tokens", ha="center", va="center", fontsize=5.4)
arrow(ax, xr, 11.8, xr, 11.25)
ax.add_patch(Polygon([(xr - 0.45, 11.25), (xr + 0.45, 11.25), (xr + 0.8, 10.45), (xr - 0.8, 10.45)], closed=True,
                     fc="white", ec=K, lw=LW, zorder=3))
ax.plot([xr, xr], [10.45, 1.6], color=K, lw=2.0, solid_capstyle="butt", zorder=1)
hx = [1.95 + 0.55 * i for i in range(8)]


def layer(yb, open_set, name):
    ax.plot([xr, hx[-1]], [yb, yb], color=K, lw=LW)
    for i, x in enumerate(hx):
        on = i in open_set
        arrow(ax, x, yb, x, yb - 0.35, ms=3.5)
        ax.add_patch(Rectangle((x - 0.17, yb - 1.55), 0.34, 1.2, fc="white", ec=K if on else G2, lw=LW,
                               ls="-" if on else (0, (2, 1.5)), zorder=3))
        ax.plot([x, x], [yb - 1.55, yb - 1.75], color=K if on else G2, lw=LW)
        ax.add_patch(Rectangle((x - 0.12, yb - 2.1), 0.24, 0.35, fc=RED if on else "white",
                               ec=RED if on else G2, lw=0.6, zorder=3))
        ax.plot([x, x], [yb - 2.1, yb - 2.4], color=K if on else G2, lw=LW)
    ax.plot([xr, hx[-1]], [yb - 2.4, yb - 2.4], color=K, lw=LW)
    arrow(ax, hx[0], yb - 2.4, xr + 0.3, yb - 2.4, ms=3.5)
    adder(ax, xr, yb - 2.4)
    ax.text(hx[0] - 0.15, yb + 0.18, name, fontsize=5.2, va="bottom")


kept_i = [int(x) for x in blob["kept"]]                     # the heads panel a's model kept
layer(9.8, {i for i in range(8) if kept_i[i]}, "layer 1: 8 heads")
layer(6.2, {i for i in range(8) if kept_i[8 + i]}, "layer 2: 8 heads")
ax.add_patch(Rectangle((xr - 0.6, 1.6), 1.2, 0.85, fc="white", ec=K, lw=LW, zorder=3))
arrow(ax, xr, 1.6, xr, 1.0)
ax.text(xr - 0.7, 0.55, "next token", ha="left", va="center", fontsize=5.4)
title(ax, "b", "Model: two layers")

# ---------------------------------------------------------------- c  induction runs
RUNS = [r for r in (pickle.load(open(p, "rb")) for p in glob.glob(os.path.join(ROOT, "results", "induction_upkeep", "*.pkl")))
        if isinstance(r, dict) and "cfg" in r]
SAME = dict(probe="logit", price_mode="absolute", price_frac=0.03, steps=6000, squeeze_at=0.0, trial=0, start_frac=0.25,
            rule="collateral")
base = ICfg()
rs = [r for r in RUNS if all(r["cfg"].get(k, getattr(base, k)) == v for k, v in SAME.items()) and tuple(r["sizes"]) == (8, 8)]
ax = fig.add_subplot(top[2])
for r in rs:
    led = np.asarray(r["hist"]["ledger"]) > 0
    for cols, color, label in ((slice(0, 8), RED, "layer 1"), (slice(8, None), K, "layer 2")):
        ax.plot(led[:, cols].sum(1), color=color, lw=0.8, alpha=0.6, label=label if r["cfg"]["seed"] == 0 else None)
ax.axhline(1, color=G2, lw=0.7, ls="--", zorder=0)
ax.set(xlim=(0, 6000), ylim=(0, 8.6), yticks=[0, 1, 2, 4, 8], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
       xlabel="training step", ylabel="open heads")
ax.legend(loc="upper right", handlelength=1.0, handletextpad=0.4, borderaxespad=0, fontsize=5.6)
title(ax, "c", f"Result: closes to 2 + 1 ({len(rs)} runs)")

# ---------------------------------------------------------------- GPT-2 results shared by d and e
WANG = {
    "name movers": [(9, 6), (9, 9), (10, 0)],
    "backup name movers": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
    "negative name movers": [(10, 7), (11, 10)],
    "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
    "duplicate token": [(0, 1), (0, 10), (3, 0)],
    "previous token": [(2, 2), (4, 11)],
}
role = {h: r for r, hs in WANG.items() for h in hs}
R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
times = {}
for r in R:
    for h in map(tuple, r["kept"]):
        times[h] = times.get(h, 0) + 1
kept = {h for h, c in times.items() if c == len(R)}
some = {h for h, c in times.items() if c < len(R)}
outside = sorted(h for h in kept if h not in role)
CR = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_cross", f"cross_s{s}.pkl"), "rb")) for s in range(5)]
nk = [len(r["kept"]) for r in R]

# ---------------------------------------------------------------- d  the published circuit
ax = fig.add_subplot(bot[0]); ax.axis("off"); ax.set(xlim=(-0.05, 11.0), ylim=(0.2, 6.3))
ax.text(0.0, 6.12, "Then, Mary and John went to the store. John gave a drink to → Mary", fontsize=5.6,
        color=G1, va="center")
CW, CH, GAP = 0.8, 0.5, 0.1


def box(x, y, w, name, heads, per_row):
    nrow = int(np.ceil(len(heads) / per_row))
    h = 0.55 + nrow * (CH + GAP) + 0.12
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc="#f7f7f7", ec=G2, lw=0.6))
    ax.text(x + w / 2, y + h - 0.28, name, ha="center", va="center", fontsize=5.6)
    for i, hd in enumerate(sorted(heads)):
        r, c = divmod(i, per_row)
        m = min(per_row, len(heads) - r * per_row)
        x0 = x + (w - m * CW - (m - 1) * GAP) / 2 + c * (CW + GAP)
        y0 = y + h - 0.6 - (r + 1) * (CH + GAP) + GAP
        on = hd in kept
        ax.add_patch(FancyBboxPatch((x0, y0), CW, CH, boxstyle="round,pad=0,rounding_size=0.07",
                                    fc=RED if on else PINK if hd in some else "white",
                                    ec="none" if (on or hd in some) else G2, lw=0.6))
        ax.text(x0 + CW / 2, y0 + CH / 2, f"{hd[0]}.{hd[1]}", ha="center", va="center", fontsize=5.8,
                color="white" if on else G1)
    return dict(l=x, r=x + w, b=y, t=y + h, m=y + h / 2)


P = box(0.0, 3.55, 2.1, "previous token", WANG["previous token"], 2)
D = box(0.0, 1.05, 2.1, "duplicate token", WANG["duplicate token"], 2)
I = box(2.65, 3.0, 2.0, "induction", WANG["induction"], 2)
S = box(5.3, 2.15, 2.0, "S-inhibition", WANG["S-inhibition"], 2)
N = box(7.95, 4.6, 3.0, "name movers", WANG["name movers"], 3)
B = box(7.95, 1.65, 3.0, "backup name movers", WANG["backup name movers"], 3)
M = box(7.95, 0.3, 3.0, "negative name movers", WANG["negative name movers"], 3)
arrow(ax, P["r"], P["m"], I["l"], P["m"])
arrow(ax, I["r"], I["m"], S["l"], S["m"] + 0.3)
arrow(ax, D["r"], D["m"], S["l"], S["m"] - 0.3)
for T in (N, B, M):
    arrow(ax, S["r"], S["m"], T["l"], T["m"])
ax.add_patch(Rectangle((0.0, 0.53), 0.26, 0.2, fc=RED, ec="none"))
ax.text(0.36, 0.63, "kept in all 5 seeds", fontsize=5.6, va="center")
ax.add_patch(Rectangle((2.75, 0.53), 0.26, 0.2, fc=PINK, ec="none"))
ax.text(3.11, 0.63, "in some", fontsize=5.6, va="center")
ax.add_patch(Rectangle((4.15, 0.53), 0.26, 0.2, fc="white", ec=G2, lw=0.6))
ax.text(4.51, 0.63, "never" + (f"    also kept: {', '.join(f'{l}.{h}' for l, h in outside)}" if outside else ""),
        fontsize=5.6, va="center")

title(ax, "d", "Result: GPT-2 small, frozen, kept heads on the hand-mapped circuit")

# ---------------------------------------------------------------- e  held-out results, same number of heads
ld = lambda key: [(c["ld"][key]["0.01"] if isinstance(c["ld"][key], dict) else c["ld"][key]) / c["ld"]["full"] for c in CR]
ROWS = [(f"ours ({min(nk)}–{max(nk)})", [c["acc"]["rule"]["0.01"] for c in CR], ld("rule"), RED),
        ("published (26)", [c["acc"]["published"] for c in CR], ld("published"), G2),
        ("full (144)", [c["acc"]["full"] for c in CR], [1.0] * len(CR), K),
        ("ranked once", [c["acc"]["once"]["0.01"] for c in CR], ld("once"), "#cfcfcf")]
# a small table of numbers: range over the 5 seeds, as in the text
ia = fig.add_subplot(bot[1]); ia.axis("off"); ia.set(xlim=(0, 1.12), ylim=(0, 1))
num_ = lambda x: f"−{-x}" if x < 0 else f"{x}"
rng_ = lambda v: (lambda lo, hi: num_(lo) if lo == hi else (f"{num_(lo)} to {num_(hi)}" if lo < 0 else f"{lo}–{hi}"))(
    round(100 * min(v)), round(100 * max(v)))
xs_ = (0.0, 0.66, 1.12)
ia.text(xs_[1], 0.86, "correct\nname (%)", ha="right", va="bottom", fontsize=5.6, color=G1)
ia.text(xs_[2], 0.86, "logit diff.\n(% of full)", ha="right", va="bottom", fontsize=5.6, color=G1)
ia.plot([0, 1.12], [0.84, 0.84], color=K, lw=0.6)
for i, (name, acc, ldv, c) in enumerate(ROWS):
    y = 0.72 - 0.17 * i
    col = RED if i == 0 else K
    ia.text(xs_[0], y, name, va="center", fontsize=6.0, color=col, fontweight="bold" if i == 0 else "normal")
    ia.text(xs_[1], y, rng_(acc), va="center", ha="right", fontsize=6.0, color=col)
    ia.text(xs_[2], y, rng_(ldv), va="center", ha="right", fontsize=6.0, color=col)
ia.plot([0, 1.12], [0.72 - 0.17 * 3.6] * 2, color=K, lw=0.6)
ia.text(0, 0.72 - 0.17 * 3.6 - 0.05, "Held out, 5 seeds. Ranked once: same\nnumber of heads, one removal each.",
        va="top", fontsize=5.0, color=G1)
title(ia, "e", "Result: held out")

def align_titles(fig):
    """Start every panel title (and its letter) at the panel's left edge, axis labels included, so panel
    letters line up down the figure."""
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

out = os.path.join(ROOT, "paper", "neuroai", "fig_circuits_v9")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white")
print("wrote", out, "| kept in all seeds:", len(kept), "in some:", len(some), "outside circuit:", outside)
