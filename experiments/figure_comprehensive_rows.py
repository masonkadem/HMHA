"""One full-page figure: every experiment in one visual language. Every model is drawn as in the circuits papers, at
one common scale so heads are the same size in every model: tokens embedded at the top, a residual stream, each layer's
heads with their valves (red: open), outputs added back to the stream, MLPs as an expanding then contracting block, and
the unembedding at the bottom. Data come from the same result files as the paper's figures.
  retrieval  (figure_neuroai.py loaders, results/proposal)
  induction  (results/induction_upkeep, figures/induction_model_upkeep.pt)
  GPT-2      (results/gpt2_ioi_wang, results/gpt2_cross, results/gpt2_core incl. greater_published.pkl)
  language model (results/lm_sizing)
  python experiments/gpt2_greater_published.py ; python experiments/figure_comprehensive.py
      ->  paper/neuroai/fig_comprehensive.pdf (and .png)
"""
import glob, json, os, pickle
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(HERE))
exec(src)                      # retrieval runs and helpers: RUNS, runs, get, kept, RULE, EQUAL, PINNED, colors
import torch
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon
from hemo.induction import ICfg, InductionNet, make_batch, predict_mask

plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 5.6, "axes.titlepad": 3})
MID = "#d6604d"
FS = 6.0
LW = 0.6
FW, FH = 7.0, 9.0
fig = plt.figure(figsize=(FW, FH))
LET = iter("abcdefghijklmnopqrstuvwxyz")


def arrow(ax, x0, y0, x1, y1, color=K, lw=LW, ms=4):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0))


def adder(ax, x, y, ms=4.4):
    ax.plot(x, y, marker="o", ms=ms, mfc="white", mec=K, mew=LW, zorder=4)
    ax.plot(x, y, marker="+", ms=ms * 0.72, mec=K, mew=LW, zorder=5)


def title(ax, text):
    ax.set_title(rf"$\mathbf{{{next(LET)}}}$   {text}", loc="left")


# ---------------------------------------------------------------- models, all at one scale
PITCH, BW, X0 = 0.55, 0.34, 1.75                        # head spacing, head width, first head (drawing units)
LH, GAP, DOTS, MH = 1.8, 0.55, 0.9, 1.15                 # a layer, the gap after it, a row of dots, an MLP
ARCH = []


def arch(ax, layers, top_label, bottom_label, note="", dots=None, mlp=False):
    """Queue a model drawing. layers: (name, states) per drawn layer, first layer first, or None for layers not drawn.
    states: 1 open, 0.5 open in some seeds, 0 closed, None neutral. dots: index after which '...' stands for heads
    not drawn. All drawings are made together at the end, at the largest scale at which every one fits."""
    ax.axis("off")
    nH = max(len(l[1]) for l in layers if l)
    slots = nH + (1 if dots is not None else 0)
    gap = 0.6 if mlp else 1.0                       # room for the next layer's name
    step = lambda l: DOTS if l is None else LH + (MH if mlp else 0) + gap
    need_w = X0 + slots * PITCH + 0.2
    need_h = 2.55 + sum(step(l) for l in layers) - gap + 2.2
    ARCH.append(dict(ax=ax, layers=layers, top=top_label, bottom=bottom_label, note=note, dots=dots, mlp=mlp,
                     nH=nH, step=step, gap=gap, need_w=need_w, need_h=need_h))


def mlp_block(ax, xr, ytop):
    """An MLP as a side branch of the residual stream: read from the stream, widen then narrow, add back."""
    xc, h, w0, w1 = xr + 1.15, 0.45, 0.22, 0.5
    ax.plot([xr, xc], [ytop, ytop], color=K, lw=LW)
    arrow(ax, xc, ytop, xc, ytop - 0.15, ms=3)
    t = ytop - 0.15
    ax.add_patch(Polygon([(xc - w0, t), (xc + w0, t), (xc + w1, t - h / 2), (xc + w0, t - h), (xc - w0, t - h),
                          (xc - w1, t - h / 2)], closed=True, fc="white", ec=K, lw=LW, zorder=4))
    ax.text(xc + w1 + 0.12, t - h / 2, "MLP", va="center", fontsize=FS - 1.4, color=G1)
    ya = t - h - 0.2
    ax.plot([xc, xc], [t - h, ya], color=K, lw=LW)
    arrow(ax, xc, ya, xr + 0.25, ya, ms=3)
    adder(ax, xr, ya)


def draw_arch(d, U):
    ax = d["ax"]
    p = ax.get_position()
    W, H = p.width * FW / U, p.height * FH / U
    ax.set(xlim=(0, W), ylim=(0, H))
    xr = 0.75
    xs, k = [], 0
    for i in range(d["nH"]):
        xs.append(X0 + PITCH * (k + 0.5)); k += 1
        if d["dots"] is not None and i == d["dots"]:
            k += 1
    y = H - 0.1 - max(0.0, (H - d["need_h"]) / 2)      # centred in its panel
    ax.text(xr - 0.6, y, d["top"], ha="left", va="top", fontsize=FS - 0.8)
    arrow(ax, xr, y - 0.5, xr, y - 0.95)
    y -= 0.95
    ax.add_patch(Polygon([(xr - 0.4, y), (xr + 0.4, y), (xr + 0.7, y - 0.75), (xr - 0.7, y - 0.75)], closed=True,
                         fc="white", ec=K, lw=LW, zorder=3))
    y -= 0.75
    stream_top = y
    y -= 0.75
    for l in d["layers"]:
        if l is None:
            yd = y - DOTS / 2 + d["gap"] / 2
            ax.plot([xs[-1] + 0.45] * 3, [yd + 0.25, yd, yd - 0.25], "o", color=G1, ms=1.1)
            y -= DOTS
            continue
        name, states = l
        yb = y
        ax.plot([xr, xs[-1]], [yb, yb], color=K, lw=LW)
        for i, x in enumerate(xs):
            st = states[i]
            on = st is None or st > 0
            col = K if on else G2
            arrow(ax, x, yb, x, yb - 0.3, ms=3, color=col)
            ax.add_patch(Rectangle((x - BW / 2, yb - 1.15), BW, 0.85, fc="white", ec=col, lw=LW * 0.9,
                                   ls="-" if on else (0, (2, 1.5)), zorder=3))
            ax.plot([x, x], [yb - 1.15, yb - 1.28], color=col, lw=LW)
            if st is None:
                vfc, vec = G3, G2
            elif st:
                vfc = vec = RED if st == 1 else PINK
            else:
                vfc, vec = "white", G2
            ax.add_patch(Rectangle((x - BW * 0.36, yb - 1.56), BW * 0.72, 0.28, fc=vfc, ec=vec, lw=0.5, zorder=3))
            ax.plot([x, x], [yb - 1.56, yb - 1.8], color=col, lw=LW)
        if d["dots"] is not None:
            ax.text((xs[d["dots"]] + xs[d["dots"] + 1]) / 2, yb - 0.72, "···", ha="center", va="center", fontsize=FS,
                    color=G1)
        ax.plot([xr, xs[-1]], [yb - 1.8, yb - 1.8], color=K, lw=LW)
        arrow(ax, xs[0], yb - 1.8, xr + 0.25, yb - 1.8, ms=3)
        adder(ax, xr, yb - 1.8)
        ax.text(xs[0] - BW / 2, yb + 0.12, name, fontsize=FS - 1.2, va="bottom")
        if d["mlp"]:
            mlp_block(ax, xr, yb - 2.1)
        y -= d["step"](l)
    y += d["gap"] - 0.6
    ax.plot([xr, xr], [stream_top, y], color=K, lw=1.8, solid_capstyle="butt", zorder=1)
    ax.add_patch(Polygon([(xr - 0.7, y), (xr + 0.7, y), (xr + 0.4, y - 0.75), (xr - 0.4, y - 0.75)], closed=True,
                         fc="white", ec=K, lw=LW, zorder=3))
    arrow(ax, xr, y - 0.75, xr, y - 1.2)
    ax.text(xr - 0.6, y - 1.25, d["bottom"], ha="left", va="top", fontsize=FS - 0.8)
    if d["note"]:
        ax.text(X0, y - 0.4, d["note"], ha="left", va="center", fontsize=FS - 1.0, color=G1)


def finish_arch():
    U = min(min(d["ax"].get_position().width * FW / d["need_w"], d["ax"].get_position().height * FH / d["need_h"])
            for d in ARCH)
    for d in ARCH:
        draw_arch(d, U)


# ---------------------------------------------------------------- layout: one row per task, read left to right
# columns: task | model | four result slots (aligned across rows)
G = fig.add_gridspec(5, 6, height_ratios=[1.0, 1.4, 1.75, 1.16, 1.16], width_ratios=[1.15, 1.45, 1, 1, 1, 1],
                     hspace=0.85, wspace=0.75, left=0.0, right=1.0, top=0.97, bottom=0.05)


def task_panel(spec, name, lines):
    """The task as a small text panel: name, then lines of (text, colour, bold) pieces."""
    ax = fig.add_subplot(spec); ax.axis("off"); ax.set(xlim=(0, 1), ylim=(0, 1))
    title(ax, "Task: " + name)
    r = fig.canvas.get_renderer()
    bb = ax.get_window_extent(r)
    y = 0.88
    for line in lines:
        x = 0.0
        for txt, c, bold in line:
            t = ax.text(x, y, txt, fontsize=FS + 0.2, color=c, va="top", fontweight="bold" if bold else "normal",
                        transform=ax.transAxes)
            x += t.get_window_extent(r).width / bb.width
        y -= 0.2
    return ax


def eight(states, dots_at=5):
    if len(states) <= 8:
        return list(states), None
    return list(states[:dots_at + 1]) + list(states[-(7 - dots_at - 1):]), dots_at


def compare(ax, rows, metric2):
    for i, (name, acc, m2, c) in enumerate(rows):
        acc, m2 = 100 * np.asarray(acc), 100 * np.asarray(m2)
        ax.plot(acc.mean(), i, "o", color=c, ms=3.4)
        ax.plot(m2.mean(), i, "D", mfc="white", mec=c, ms=3.2, mew=0.9)
    ax.axvline(100, color=G3, lw=0.6, zorder=0)
    ax.set(yticks=range(len(rows)), ylim=(len(rows) - 0.5, -0.5), xlim=(75, 130), xticks=[80, 100, 120])
    ax.set_yticklabels([r[0] for r in rows], fontsize=FS - 0.4)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(RED if r[3] == RED else K)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"dot: accuracy (%)\ndiamond: {metric2} (% of full)", fontsize=FS - 1.0)


def circuit_box(ax, x, y, w, name, heads, per_row, times, n, CW=0.8, CH=0.5, GAP_=0.1, fs=FS - 0.4):
    nrow = int(np.ceil(len(heads) / per_row))
    h = 0.55 + nrow * (CH + GAP_) + 0.12
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc="#f7f7f7", ec=G2, lw=0.6))
    ax.text(x + w / 2, y + h - 0.28, name, ha="center", va="center", fontsize=fs)
    for i, hd in enumerate(sorted(heads)):
        r_, c_ = divmod(i, per_row)
        m = min(per_row, len(heads) - r_ * per_row)
        x0 = x + (w - m * CW - (m - 1) * GAP_) / 2 + c_ * (CW + GAP_)
        y0 = y + h - 0.6 - (r_ + 1) * (CH + GAP_) + GAP_
        tk = times.get(hd, 0)
        fc = RED if tk == n else PINK if tk else "white"
        ax.add_patch(FancyBboxPatch((x0, y0), CW, CH, boxstyle="round,pad=0,rounding_size=0.07", fc=fc,
                                    ec="none" if tk else G2, lw=0.6))
        ax.text(x0 + CW / 2, y0 + CH / 2, f"{hd[0]}.{hd[1]}", ha="center", va="center", fontsize=fs,
                color="white" if tk == n else G1)
    return dict(l=x, r=x + w, b=y, t=y + h, m=y + h / 2)


HELD_H = 0.62


def held_ax(spec):
    ax = fig.add_subplot(spec)
    p = ax.get_position()
    h = HELD_H / FH
    ax.set_position([p.x0, p.y1 - h, p.width, h])
    return ax


# ================================================================= retrieval
task_panel(G[0, 0], "retrieval", [[("query ", K, False), ("$p$", K, False)],
                                  [("→ items at", K, False)],
                                  [("$p$+1, $p$+5, $p$+9, $p$+13", RED, True)],
                                  [("so 4 heads are needed", G1, False)]])
ax = fig.add_subplot(G[0, 1]); title(ax, "Model: one layer")
st, dt = eight([1, 0, 1, 1, 0, 0] + [0] * 24 + [0, 1])
arch(ax, [("32 heads", st)], "query, memory", "4 answers", dots=dt)
ax = fig.add_subplot(G[0, 2:4])
for k, shade in zip(EQUAL, (PINK, MID, RED)):
    r = sorted(runs(**RULE, n_rel=k), key=lambda r: get(r, "seed"))[0]
    on = (r["hist"]["ledger"] > 0).sum(1)
    ax.plot(np.arange(len(on)), on, color=shade, lw=1.0, drawstyle="steps-post")
    ax.axhline(k, color=G2, lw=0.5, ls=":")
ax.set(yscale="log", ylim=(1.5, 45), yticks=[2, 4, 8, 16, 32], yticklabels=["2", "4", "8", "16", "32"],
       xlim=(0, 2500), xticks=[0, 1000, 2000], xticklabels=["0", "1000", "2000"], xlabel="training step",
       ylabel="open heads"); ax.minorticks_off()
title(ax, "Result: sizes itself to $k^*$")
ax = fig.add_subplot(G[0, 4:6])
for k, shade, mk in zip(EQUAL, (PINK, MID, RED), ("o", "s", "D")):
    pts = {}
    same = {a: v for a, v in {**PINNED, **RULE, "n_rel": k}.items() if a != "price_frac"}
    for r in [r for r in RUNS if all(get(r, a) == v for a, v in same.items())]:
        pts.setdefault(round(get(r, "price_frac") * k, 4), []).append(kept(r))
    xs = sorted(pts)
    ax.plot(xs, [np.mean(pts[x]) for x in xs], color=shade, lw=0.8, marker=mk, ms=2.2)
ax.axvline(1.0, color=G2, lw=0.6, ls="--")
ax.set(xscale="log", yscale="log", ylim=(0.8, 12), yticks=[1, 2, 4, 8], yticklabels=["1", "2", "4", "8"],
       xlabel="upkeep / value of one needed head", ylabel="heads kept"); ax.minorticks_off()
title(ax, "Result: not set by upkeep")

# ================================================================= induction
SAME_I = dict(probe="logit", price_mode="absolute", price_frac=0.03, steps=6000, squeeze_at=0.0, trial=0)
blob = torch.load(os.path.join(ROOT, "figures", "induction_model_upkeep.pt"), map_location="cpu")
assert blob["cfg"] == SAME_I
ik = blob["kept"].float(); h1 = 8
task_panel(G[1, 0], "induction", [[("… 45 26 38 57", K, False)], [("… 45 26 38  →  ", K, False), ("57", RED, True)],
                                  [("copy what followed", G1, False)], [("the token last time", G1, False)]])
ax = fig.add_subplot(G[1, 1]); title(ax, "Model: two layers")
arch(ax, [("layer 1: 8 heads", [int(x) for x in ik[:h1]]), ("layer 2: 8 heads", [int(x) for x in ik[h1:]])],
     "tokens", "next token")
ax = fig.add_subplot(G[1, 2:4])
IR = [r for r in (pickle.load(open(p, "rb")) for p in glob.glob(os.path.join(ROOT, "results", "induction_upkeep", "*.pkl")))
      if isinstance(r, dict) and "cfg" in r]
SAME2 = {**SAME_I, "start_frac": 0.25, "rule": "collateral"}
base = ICfg()
irs = [r for r in IR if all(r["cfg"].get(k, getattr(base, k)) == v for k, v in SAME2.items()) and tuple(r["sizes"]) == (8, 8)]
n21 = 0
for r in irs:
    led = np.asarray(r["hist"]["ledger"]) > 0
    n21 += int(led[-1, :8].sum() == 2 and led[-1, 8:].sum() == 1)
    for cols, color, label in ((slice(0, 8), RED, "layer 1"), (slice(8, None), K, "layer 2")):
        ax.plot(led[:, cols].sum(1), color=color, lw=0.7, alpha=0.6, label=label if r["cfg"]["seed"] == 0 else None)
ax.set(xlim=(0, 6000), ylim=(0, 8.6), yticks=[0, 1, 2, 4, 8], xticks=[0, 3000, 6000],
       xticklabels=["0", "3000", "6000"], xlabel="training step", ylabel="open heads")
ax.legend(loc="upper right", handlelength=0.9, borderaxespad=0, labelspacing=0.15, fontsize=5.2)
title(ax, f"Result: 2 + 1 heads ({n21}/{len(irs)} seeds)")

# ================================================================= GPT-2 small: indirect object, greater-than
WANG = {"name movers": [(9, 6), (9, 9), (10, 0)],
        "backup name movers": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
        "negative name movers": [(10, 7), (11, 10)], "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
        "induction": [(5, 5), (5, 8), (5, 9), (6, 9)], "duplicate token": [(0, 1), (0, 10), (3, 0)],
        "previous token": [(2, 2), (4, 11)]}
CIRC = {h for v in WANG.values() for h in v}
HANNA = [(5, 1), (5, 5), (6, 9), (7, 10), (8, 8), (8, 11), (9, 1)]
IOI = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
CR = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_cross", f"cross_s{s}.pkl"), "rb")) for s in range(5)]
GT = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", f"greater_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
GP = pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", "greater_published.pkl"), "rb"))


def times_kept(R):
    t = {}
    for r in R:
        for h in map(tuple, r["kept"]):
            t[h] = t.get(h, 0) + 1
    return t


ti, tg = times_kept(IOI), times_kept(GT)
nk = sorted(len(r["kept"]) for r in IOI)
inc = sorted(len(set(map(tuple, r["kept"])) & CIRC) for r in IOI)
keptg = [tuple(x) for x in GT[0]["kept"]]

task_panel(G[2, 0], "indirect object", [[("When ", K, False), ("Mary", RED, True), (" and ", K, False), ("John", K, True)],
                                        [("went to the store,", K, False)],
                                        [("John", K, True), (" gave a drink to", K, False)],
                                        [("→  ", K, False), ("Mary", RED, True)]])
ax = fig.add_subplot(G[2, 1]); title(ax, "Model: GPT-2 small")
st, dt = eight([None] * 12)
arch(ax, [("12 layers × 12 heads", st)], "tokens", "logits", dots=dt, mlp=True)
ax = fig.add_subplot(G[2, 2:5]); ax.axis("off"); ax.set(xlim=(-0.05, 11.0), ylim=(-0.45, 6.3))
P = circuit_box(ax, 0.0, 3.55, 2.1, "previous token", WANG["previous token"], 2, ti, 5)
D = circuit_box(ax, 0.0, 1.05, 2.1, "duplicate token", WANG["duplicate token"], 2, ti, 5)
I = circuit_box(ax, 2.65, 3.0, 2.0, "induction", WANG["induction"], 2, ti, 5)
S = circuit_box(ax, 5.3, 2.15, 2.0, "S-inhibition", WANG["S-inhibition"], 2, ti, 5)
N = circuit_box(ax, 7.95, 4.6, 3.0, "name movers", WANG["name movers"], 3, ti, 5)
B = circuit_box(ax, 7.95, 1.65, 3.0, "backup name movers", WANG["backup name movers"], 3, ti, 5)
M = circuit_box(ax, 7.95, 0.3, 3.0, "negative name movers", WANG["negative name movers"], 3, ti, 5)
arrow(ax, P["r"], P["m"], I["l"], P["m"])
arrow(ax, I["r"], I["m"], S["l"], S["m"] + 0.3)
arrow(ax, D["r"], D["m"], S["l"], S["m"] - 0.3)
for T in (N, B, M):
    arrow(ax, S["r"], S["m"], T["l"], T["m"])
outside = sorted(h for h, c in ti.items() if c == 5 and h not in CIRC)
x = 0.0
for fc, ec, lab in ((RED, "none", "kept in all 5 seeds"), (PINK, "none", "in some"), ("white", G2, "never"),
                    (None, None, "ours only: " + ", ".join(f"{l}.{h}" for l, h in outside))):
    if fc:
        ax.add_patch(Rectangle((x, -0.35), 0.26, 0.2, fc=fc, ec=ec, lw=0.6)); x += 0.36
    ax.text(x, -0.25, lab, fontsize=FS - 0.5, va="center"); x += 0.105 * len(lab) + 0.5
title(ax, f"Result: {nk[0]}–{nk[-1]} heads, {inc[0]} in the circuit found by hand (Wang et al. 2023)")
ld = lambda key: [(c["ld"][key]["0.01"] if isinstance(c["ld"][key], dict) else c["ld"][key]) / c["ld"]["full"] for c in CR]
ax = held_ax(G[2, 5])
compare(ax, [("full (144)", [c["acc"]["full"] for c in CR], [1.0] * 5, K),
             ("by hand (26)", [c["acc"]["published"] for c in CR], ld("published"), G1),
             (f"ours ({nk[0]}–{nk[-1]})", [c["acc"]["rule"]["0.01"] for c in CR], ld("rule"), RED)], "logit diff.")
title(ax, "Result: accuracy kept")

task_panel(G[3, 0], "greater-than", [[("The war lasted from", K, False)], [("17", K, False), ("32", RED, True),
                                     (" to 17  →  ", K, False), ("33 … 99", RED, True)]])
ax = fig.add_subplot(G[3, 1]); title(ax, "Model: same GPT-2")
arch(ax, [("12 layers × 12 heads", st)], "tokens", "logits", dots=dt, mlp=True)
ax = fig.add_subplot(G[3, 2:5]); ax.axis("off"); ax.set(xlim=(-0.05, 11.0), ylim=(-0.3, 2.0))
A = circuit_box(ax, 0.0, 0.25, 3.0, "layers 5–6", [(5, 1), (5, 5), (6, 9)], 3, tg, 5)
Bx = circuit_box(ax, 3.6, 0.25, 3.9, "layers 7–9", [(7, 10), (8, 8), (8, 11), (9, 1)], 4, tg, 5)
arrow(ax, A["r"], A["m"], Bx["l"], Bx["m"])
extra = sorted(h for h, c in tg.items() if c == 5 and h not in HANNA)
ax.text(7.9, A["m"], "ours only: " + ", ".join(f"{l}.{h}" for l, h in extra), fontsize=FS - 0.5, va="center")
title(ax, f"Result: {len(keptg)} heads match the published 7 (Hanna et al. 2023)")
ax = held_ax(G[3, 5])
pfull = [GP[s]["full"]["pdiff"] for s in range(5)]
compare(ax, [("full (144)", [GP[s]["full"]["acc"] for s in range(5)], [1.0] * 5, K),
             ("published (7)", [GP[s]["published"]["acc"] for s in range(5)],
              [GP[s]["published"]["pdiff"] / pfull[s] for s in range(5)], G1),
             (f"ours ({len(keptg)})", [GP[s]["ours"]["acc"] for s in range(5)],
              [GP[s]["ours"]["pdiff"] / pfull[s] for s in range(5)], RED)], "prob. diff.")
title(ax, "Result: as published")

# ================================================================= next character
LM = {s: json.load(open(os.path.join(ROOT, "results", "lm_sizing", f"rule_0.01_s{s}.json"))) for s in range(3)}
DN = {s: json.load(open(os.path.join(ROOT, "results", "lm_sizing", f"dense_all_s{s}.json"))) for s in range(3)}
task_panel(G[4, 0], "next character", [[("… through yonder", K, False)], [("windo  →  ", K, False), ("w", RED, True)],
                                       [("tiny Shakespeare,", G1, False)], [("no known size", G1, False)]])
ax = fig.add_subplot(G[4, 1]); title(ax, "Model: four layers")
op = LM[0]["open"]
arch(ax, [("4 layers × 8 heads", op[0:8])], "characters", "next character", mlp=True)
ax = fig.add_subplot(G[4, 2:4])
LC = ("#f1b6b6", PINK, MID, RED)
for s in range(3):
    open_ = np.ones(32, bool); t_, per = [0], [[8] * 4]
    for st_, act, hd in LM[s]["events"]:
        open_[hd] = act == "reopen"
        t_.append(st_); per.append([int(open_[l * 8:(l + 1) * 8].sum()) for l in range(4)])
    t_.append(6000); per.append(per[-1])
    per = np.array(per)
    for l in range(4):
        ax.plot(t_, per[:, l], color=LC[l], lw=0.7, alpha=0.8, drawstyle="steps-post",
                label=f"L{l + 1}" if s == 0 else None)
ax.legend(loc="lower left", handlelength=0.7, borderaxespad=0, labelspacing=0.1, ncol=2, columnspacing=0.5,
          fontsize=5.0, handletextpad=0.3)
ax.set(xlim=(0, 6000), ylim=(0, 8.6), yticks=[0, 4, 8], xticks=[0, 3000, 6000],
       xticklabels=["0", "3000", "6000"], xlabel="training step", ylabel="open per layer")
lo_, hi_ = min(LM[s]["heads"] for s in LM), max(LM[s]["heads"] for s in LM)
title(ax, f"Result: {lo_}–{hi_} of 32 kept")
ax = fig.add_subplot(G[4, 4:6])
for s in range(3):
    ax.plot(DN[s]["log"]["step"], DN[s]["log"]["val"], color=K, lw=0.7, alpha=0.7, label="dense" if s == 0 else None)
    ax.plot(LM[s]["log"]["step"], LM[s]["log"]["val"], color=RED, lw=0.8, alpha=0.8, label="ours" if s == 0 else None)
ax.set(xlim=(0, 6000), ylim=(1.5, 2.0), yticks=[1.6, 1.8, 2.0], xticks=[0, 3000, 6000],
       xticklabels=["0", "3000", "6000"], xlabel="training step", ylabel="held-out loss")
ax.legend(loc="upper right", handlelength=0.9, borderaxespad=0, labelspacing=0.15, fontsize=5.2)
title(ax, "Result: same best loss")

finish_arch()
out = os.path.join(ROOT, "paper", "neuroai", "fig_comprehensive_rows")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.03)
print("wrote", out + ".pdf")
