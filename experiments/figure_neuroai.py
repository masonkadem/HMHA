"""Results figure for the NeuroAI workshop paper (AAAI-27 two-column, full width).

  (a) open heads during training, k* = 2, 4, 8 (seed 0)
  (b) every method on the same 30 runs: exact count and never broke
  (c) heads kept against the upkeep, in units of the value of one needed head (L_triv / R)
  (d) demand rises from 2 to 4 offsets and falls back to 2

Every number is read from the result pickles.

  python experiments/figure_neuroai.py  ->  paper/neuroai/fig_neuroai.pdf (and .png)
"""
import glob, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from hemo.config import Cfg

RED, PINK = "#b2182b", "#e8a5a5"
K, G1, G2, G3 = "#111111", "#6b6b6b", "#a8a8a8", "#e4e4e4"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "lines.linewidth": 1.0, "legend.frameon": False,
    "savefig.dpi": 450, "pdf.fonttype": 42})


def load(dirs):
    out, seen = [], set()
    for d in dirs:
        for p in glob.glob(os.path.join(ROOT, d, "*.pkl")):
            if os.path.basename(p) in seen:          # the same run saved in two folders counts once
                continue
            seen.add(os.path.basename(p))
            r = pickle.load(open(p, "rb"))
            if isinstance(r, dict) and "hist" in r and "cfg" in r and "ledger" in r["hist"]:
                out.append(r)
    return out


RUNS = load(("results", "results/proposal", "results/confirm", "results/l0", "results/review",
             "results/equal", "results/instant", "results/breakpoint"))
SWITCH = load(("results/switch",))
DEFAULT = Cfg()
PINNED = dict(task="multi_relation", steps=4000, d_k=32, demand="outnorm_ema", kappa_end=1.5,
              target_frac=0.02, delay=0, pool_beta=0.0, leak=0.0, n_territories=8,
              stall_gate=0.0, autoreg_gain=0.003, precondition=0.0, flow_exponent=4.0,
              price_frac=0.01, probe_every=25, taper=0, budget_hold_frac=0.25, prune_stop=1,
              conserve=1, local_value="refit", plant_copies=0, head_dropout=0.0, probe_masks=32,
              copy_noise=0.0, oneshot=0, trial=0, l0_lambda=0.01, phases="", sprout=0)
get = lambda r, k: r["cfg"].get(k, getattr(DEFAULT, k))
runs = lambda **w: [r for r in RUNS if all(get(r, k) == v for k, v in {**PINNED, **w}.items())]


def kept(r):
    on = (r["hist"]["ledger"] > 0).sum(1)
    return float(np.median(on[int((get(r, "budget_hold_frac") + get(r, "budget_anneal_frac")) * len(on)):]))


def stayed_solved(r):
    ls, bar = r["hist"]["val_loss"], 0.02 * r["trivial"]
    first = next((i for i, l in enumerate(ls) if l < bar), None)
    return first is not None and max(ls[first:]) <= bar


RULE = dict(supply="local", price_frac=0.03, taper=100, budget_hold_frac=0.1, conserve=0)
EQUAL = (2, 4, 8)


def score(kw):
    rs = [x for k in EQUAL for x in runs(**kw, n_rel=k) if get(x, "seed") < 10]
    return sum(kept(x) == get(x, "n_rel") for x in rs), sum(stayed_solved(x) for x in rs), len(rs)


SIMPLE = "--simple" in sys.argv          # column width: heads closing and upkeep collapse only
DFG = "--dfg" in sys.argv                # closing, upkeep and backups only (for figures/fig_glance)
ROW = "--row" in sys.argv or DFG         # full width, second row of Figure 2: panels d, e, f, g
COL3 = "--col3" in sys.argv or ROW       # the methods panel in its COL3 form (weak and strong L0 rows)
SG = SL = None
if DFG:
    fig = plt.figure(figsize=(4.4, 1.28))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.75, 0.85, 0.8], wspace=0.95)
    SA, SB, SC, SD, SG = gs[0], None, gs[1], None, gs[2]
elif ROW and '--g' in sys.argv:           # with the backups panel (supplement)
    fig = plt.figure(figsize=(7.0, 1.28))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.75, 1.2, 0.85, 0.8], wspace=0.95)
    SA, SB, SC, SD, SG = gs[0], gs[1], gs[2], None, gs[3]
elif ROW:                                 # the paper: closing, the same 30 runs, upkeep
    fig = plt.figure(figsize=(7.0, 1.28))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.7)
    SL, SA, SB, SC, SD = gs[0], gs[1], None, gs[2], None   # loss law, closing, upkeep (methods are in Table 1)
elif COL3:
    fig = plt.figure(figsize=(3.35, 3.25))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.95, wspace=0.55)
    SA, SB, SC, SD = gs[0, 0], gs[1, :], gs[0, 1], None
elif SIMPLE:
    fig = plt.figure(figsize=(3.35, 1.55))
    gs = fig.add_gridspec(1, 2, wspace=0.55)
    SA, SB, SC, SD = gs[0], None, gs[1], None
else:
    fig = plt.figure(figsize=(7.0, 1.95))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1.1, 1, 1.1], wspace=0.85)
    SA, SB, SC, SD = gs[0], gs[1], gs[2], gs[3]

# ---------------------------------------------------------------- a  heads closing
ax = fig.add_subplot(SA)
for k, shade in zip(EQUAL, (PINK, "#d6604d", RED)):
    r = sorted(runs(**RULE, n_rel=k), key=lambda r: get(r, "seed"))[0]
    on = (r["hist"]["ledger"] > 0).sum(1)
    ax.plot(np.arange(len(on)), on, color=shade, lw=1.2 if ROW else 1.0, drawstyle="steps-post", label=f"$k^*={k}$")
    ax.axhline(k, color=G2, lw=0.6, ls=":")
# in the row figure the axis stops at 2.5k: the counts are settled by about 1.3k and flat to the end (4k)
ax.set(yscale="log", ylim=(1.5, 45), yticks=[2, 4, 8, 16, 32], yticklabels=["2", "4", "8", "16", "32"],
       xlim=(0, 2500 if ROW else 4000), xticks=[0, 1000, 2000] if ROW else [0, 2000, 4000],
       xticklabels=["0", "1k", "2k"] if ROW else ["0", "2k", "4k"], xlabel="training step", ylabel="open heads")
ax.minorticks_off()
if ROW:
    ax.text(0.98, 0.86, "no target\nsize given", transform=ax.transAxes, ha="right", va="center",
            fontsize=6.5, color=K)
else:
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0)
ax.set_title(r"$\mathbf{d}$   Result: closing" if ROW else r"$\mathbf{a}$   Heads closing", pad=4)

if SL is not None:
    # ---------------------------------------------------------------- c  each head adds one answer (from figure_setup)
    ax = fig.add_subplot(SL)
    E1 = pickle.load(open(os.path.join(ROOT, "results", "proposal", "equations.pkl"), "rb"))
    ax.plot([0, 4], [E1["trivial"], 0], color=G2, lw=0.8, ls="--", zorder=1, label="$1 - k/4$")
    plain = [r for r in E1["rows"] if len(set(r["heads"])) == len(r["heads"])]
    copies = [r for r in E1["rows"] if len(set(r["heads"])) < len(r["heads"])]
    ax.plot([r["different"] for r in plain], [r["loss"] for r in plain], "o", color=K, ms=3.5, label="$k$ heads on")
    ax.plot([r["different"] for r in copies], [r["loss"] for r in copies], "o", mfc="none", mec=RED, ms=6.5, mew=0.8,
            label="with copies")
    ax.set(xlabel="$k$ = different heads on", ylabel="loss", xticks=range(5), xlim=(-0.2, 4.3), ylim=(-0.05, 1.1),
           yticks=[0, 0.5, 1.0])
    ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0, labelspacing=0.3, fontsize=5.5)
    ax.set_title(r"$\mathbf{c}$   Each head adds one answer", pad=4)

if not SIMPLE and not DFG and SB is not None:
    # ---------------------------------------------------------------- b  methods
    gates = {lam: score(dict(supply="l0", budget_hold_frac=0.1, l0_lambda=lam)) for lam in (0.05, 0.2, 1.0)}
    best = max(gates, key=lambda lam: gates[lam][0] + gates[lam][1])
    rows = [("Ours", score(RULE)),
            ("ZipLM-style", score({**RULE, "oneshot": 1, "budget_hold_frac": 0.3})),
            ("Michel et al.", score(dict(supply="prune"))),
            *(((("$L_0$ weak" if ROW else "$L_0$, weak penalty"), gates[0.05]),
                (("$L_0$ strong" if ROW else "$L_0$, strong penalty"), gates[1.0])) if COL3
              else (("Voita et al.", gates[best]),)),
            ("no fade", score({**RULE, "taper": 0})),
            ("no re-fit", score({**RULE, "local_value": "ablate"})),
            ("random head", score({**RULE, "local_value": "random"}))]
    print("panel b:", rows)
    ax = fig.add_subplot(SB)
    y = np.arange(len(rows))
    for i, (name, (ex, ok, n)) in enumerate(rows):
        ours = i == 0
        ax.barh(i - 0.19, ex / n, height=0.36, color=RED if ours else K, lw=0)
        ax.barh(i + 0.19, ok / n, height=0.36, color=PINK if ours else G2, lw=0)
        if COL3:
            ax.text(1.03, i, f"{ex}  {ok}", va="center", fontsize=5.6, color=RED if ours else K)
        else:
            ax.text(1.03, i - 0.19, f"{ex}", va="center", fontsize=5.3, color=RED if ours else K)
            ax.text(1.03, i + 0.19, f"{ok}", va="center", fontsize=5.3, color=RED if ours else G1)
    ax.axhline(4.5 if COL3 else 3.5, color=G3, lw=0.5)
    ax.set(yticks=y, xlim=(0, 1), xticks=[0, 0.5, 1], xticklabels=["0", "15", "30"], ylim=(len(rows) - 0.4, -0.6))
    ax.set_yticklabels([r[0] for r in rows])
    ax.get_yticklabels()[0].set_color(RED)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=K, label="exact count"), Patch(color=G2, label="stayed solved" if COL3 else "never broke")],
              loc="lower left", bbox_to_anchor=(0.34, 1.0) if ROW else (0.42, 1.0) if COL3 else (0.12, 1.0), ncol=2, handlelength=0.8,
              columnspacing=0.8, borderaxespad=0.1)
    ax.set_title(r"$\mathbf{e}$   Result: same 30 runs" if ROW else r"$\mathbf{c}$   Same 30 runs" if COL3 else r"$\mathbf{b}$",
                 pad=4, x=-0.5 if ROW else -0.42 if COL3 else -0.5)
    ax.set_xlabel("runs (of 30)")

# ---------------------------------------------------------------- c  upkeep breakpoint
ax = fig.add_subplot(SC)
for k, shade, mk in zip(EQUAL, (PINK, "#d6604d", RED), ("o", "s", "D")):
    pts = {}
    same = {a: v for a, v in {**PINNED, **RULE, "n_rel": k}.items() if a != "price_frac"}
    for r in [r for r in RUNS if all(get(r, a) == v for a, v in same.items())]:
        x = get(r, "price_frac") * k
        pts.setdefault(round(x, 4), []).append(kept(r))
    xs = sorted(pts)
    ax.plot(xs, [np.mean(pts[x]) for x in xs], color=shade, lw=0.8, marker=mk, ms=2.8, label=f"$k^*={k}$")
    print(f"panel c k*={k}:", {x: pts[x] for x in xs})
ax.axvline(1.0, color=G2, lw=0.6, ls="--")
ax.set(xscale="log", yscale="log", ylim=(0.8, 12), yticks=[1, 2, 4, 8], yticklabels=["1", "2", "4", "8"],
       xlabel="upkeep / value of\none needed head", ylabel="heads kept")
ax.minorticks_off()
ax.text(0.85, 1.25, "predicted\ncollapse", fontsize=5.5, color=G1, va="center", ha="right")
ax.set_title(r"$\mathbf{e}$   Result: upkeep" if ROW else r"$\mathbf{b}$   Upkeep" if (SIMPLE or COL3) else r"$\mathbf{c}$   Upkeep", pad=4)

if ROW and SG is not None:
    # ---------------------------------------------------------------- g  backups under failure, pre-registered runs
    from collections import Counter
    from math import comb
    value = lambda B, R, p: (1 - p) * sum(comb(B - 1, a) * (1 - p) ** a * p ** (B - 1 - a)
                                          for a in range(min(R - 1, B - 1) + 1)) / R
    predict = lambda R, p, price: max(B for B in range(1, 33) if value(B, R, p) >= price)
    BRULE = dict(task="multi_relation", supply="local", taper=100, budget_hold_frac=0.1, conserve=0,
                 local_value="refit", oneshot=0, trial=0, plant_copies=0, probe_masks=32, steps=4000,
                 phases="", sprout=0)
    BACK = [r for r in load(("results/backup",)) if all(get(r, k) == v for k, v in BRULE.items())
            and get(r, "head_dropout") > 0]          # the 100 runs predicted in results/backup/predictions.md
    pts = [(predict(get(r, "n_rel"), get(r, "head_dropout"), get(r, "price_frac")), kept(r)) for r in BACK]
    exact = sum(pr == m for pr, m in pts)
    within = sum(abs(pr - m) <= 1 for pr, m in pts)
    print(f"panel g: {len(pts)} runs, {exact} exact, {within} within one head")
    ax = fig.add_subplot(SG)
    lo, hi = 1.5, 13.5
    ax.plot([lo, hi], [lo, hi], color=G2, lw=0.6, ls="--", zorder=0)
    jit = np.random.default_rng(0)                   # one equal dot per run, spread so overlapping runs show
    for pr, m in pts:
        ax.scatter(pr + jit.uniform(-0.35, 0.35), m + jit.uniform(-0.25, 0.25), s=3.5,
                   color=RED if pr == m else K, alpha=0.7, lw=0)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=[4, 8, 12], yticks=[4, 8, 12],
           xlabel="predicted heads", ylabel="heads kept")
    ax.text(0.04, 0.98, f"{within}/{len(pts)}\nwithin 1\n{exact} exact", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.6, color=RED, linespacing=1.1)
    ax.set_title(r"$\mathbf{g}$   Backups", pad=4)

if not (SIMPLE or COL3 or ROW):
    # ---------------------------------------------------------------- d  changing demand
    ax = fig.add_subplot(gs[3])
    total = None
    for r in sorted(SWITCH, key=lambda r: (get(r, "sprout"), get(r, "seed"))):
        on = (r["hist"]["ledger"] > 0).sum(1)
        total = len(on)
        sp = get(r, "sprout") > 0
        ax.plot(np.arange(len(on)), on, color=RED if sp else K, lw=0.8 if sp else 0.7, alpha=0.8,
                drawstyle="steps-post")
    if total:
        ph = [int(c) for c in get(SWITCH[0], "phases")]
        edges = np.linspace(0, total, len(ph) + 1)
        for a, b, need in zip(edges[:-1], edges[1:], ph):
            ax.plot([a, b], [need, need], color=G2, lw=0.6, ls=":")
        ax.set(xlim=(0, total), xticks=edges, xticklabels=[f"{e / 1000:g}k" for e in edges])
    ax.plot([], [], color=K, label="reopen only")
    ax.plot([], [], color=RED, label="with sprouting")
    ax.set(yscale="log", ylim=(1.5, 45), yticks=[2, 4, 8, 16, 32], yticklabels=["2", "4", "8", "16", "32"],
           xlabel="training step", ylabel="open heads")
    ax.minorticks_off()
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0)
    ax.set_title(r"$\mathbf{d}$   Demand 2$\to$4$\to$2", pad=4)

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
if ROW and SG is None:  # Figure 2 bottom row: record where the panel letters start, so the top row can match
    import json
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    xs = sorted(a._left_title.get_window_extent(r).x0 / fig.bbox.width for a in fig.axes if a._left_title.get_text())
    json.dump(xs, open(os.path.join(ROOT, "paper", "neuroai", "fig2_letters.json"), "w"))
if ROW:  # white marks at both edges, so the tight crop keeps the full 7 inches and both rows scale alike
    for x in (0.0, 0.999):
        fig.add_artist(plt.Line2D([x, x + 0.001], [0.5, 0.5], transform=fig.transFigure, color="white", lw=0.1))

out = os.path.join(ROOT, "figures") if DFG else os.path.join(ROOT, "paper", "neuroai")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, f"fig_neuroai{'_dfg' if DFG else '_row' if ROW else '_col3' if COL3 else '_col' if SIMPLE else ''}.{ext}"), bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(out, "fig_neuroai.pdf"))
