"""Scorecard: one row per task, read left to right: task | model (red: heads kept) | two result panels.
Lines are told apart by style as well as colour, so the figure reads in grey and for colour-blind readers.
Data come from the same result files as the paper's other figures.
  python experiments/figure_scorecard4.py  ->  paper/neuroai/fig_scorecard4.pdf (and .png)
"""
import glob, json, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(HERE))
exec(src)                      # retrieval runs and helpers: RUNS, runs, get, RULE, EQUAL, colors, rcParams
import torch
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from matplotlib.transforms import blended_transform_factory
from hemo.induction import ICfg

FS = 6.3
PITCH = 0.05
W = 7.0
X_TASK, X_MODEL, X_R1, X_R2 = 0.0, 1.45, 2.75, 4.95
plt.rcParams.update({"font.size": 6.3, "axes.labelsize": 6.0, "xtick.labelsize": 5.6, "ytick.labelsize": 5.6,
                     "axes.titlesize": 6.3, "legend.fontsize": 5.2})
STY = ("-", (0, (3, 1.5)), (0, (4, 1.2, 1, 1.2)), (0, (1, 1.2)))      # solid, dashed, dash-dot, dotted

# ---------------------------------------------------------------- data
SAME_I = dict(probe="logit", price_mode="absolute", price_frac=0.03, steps=6000, squeeze_at=0.0, trial=0)
blob = torch.load(os.path.join(ROOT, "figures", "induction_model_upkeep.pt"), map_location="cpu")
ik = [int(x) for x in blob["kept"]]
base = ICfg()
IR = [r for r in (pickle.load(open(p, "rb")) for p in glob.glob(os.path.join(ROOT, "results", "induction_upkeep", "*.pkl")))
      if isinstance(r, dict) and "cfg" in r]
SAME2 = {**SAME_I, "start_frac": 0.25, "rule": "collateral"}
irs = [r for r in IR if all(r["cfg"].get(k, getattr(base, k)) == v for k, v in SAME2.items()) and tuple(r["sizes"]) == (8, 8)]
n21 = sum(int((np.asarray(r["hist"]["ledger"][-1])[:8] > 0).sum() == 2 and (np.asarray(r["hist"]["ledger"][-1])[8:] > 0).sum() == 1)
          for r in irs)
IND = [r for r in (pickle.load(open(p, "rb")) for p in glob.glob(os.path.join(ROOT, "results", "induction", "*.pkl")))
       if isinstance(r, dict) and "cfg" in r]


def dense_runs(heads):
    return [r for r in IND if r["cfg"].get("rule", base.rule) == "dense" and r["cfg"].get("steps", base.steps) == 6000
            and tuple(r["sizes"]) == heads]


WANGR = {"name movers": [(9, 6), (9, 9), (10, 0)],
         "backup name movers": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
         "negative name movers": [(10, 7), (11, 10)], "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
         "induction": [(5, 5), (5, 8), (5, 9), (6, 9)], "duplicate token": [(0, 1), (0, 10), (3, 0)],
         "previous token": [(2, 2), (4, 11)]}
WANG = [h for v in WANGR.values() for h in v]
HANNA = [(5, 1), (5, 5), (6, 9), (7, 10), (8, 8), (8, 11), (9, 1)]
IOI = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
CR = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_cross", f"cross_s{s}.pkl"), "rb")) for s in range(5)]
GT = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", f"greater_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
GP = pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", "greater_published.pkl"), "rb"))
LM = {s: json.load(open(os.path.join(ROOT, "results", "lm_sizing", f"rule_0.01_s{s}.json"))) for s in range(3)}
DN = {s: json.load(open(os.path.join(ROOT, "results", "lm_sizing", f"dense_all_s{s}.json"))) for s in range(3)}


def times(R):
    t = {}
    for r in R:
        for h in map(tuple, r["kept"]):
            t[h] = t.get(h, 0) + 1
    return t


def gstates(t, n):
    return [[1 if t.get((l, h), 0) == n else 0.5 if t.get((l, h), 0) else 0 for h in range(12)] for l in range(12)]


pc = lambda v: int(100 * v + 0.5)
rng = lambda v: (lambda lo, hi: f"{lo}" if lo == hi else f"{lo}–{hi}")(pc(min(v)), pc(max(v)))
ti, tg = times(IOI), times(GT)
nk = sorted(len(r["kept"]) for r in IOI)
inc = sorted(len(set(map(tuple, r["kept"])) & set(WANG)) for r in IOI)
keptg = [tuple(x) for x in GT[0]["kept"]]
ing = sum(h in HANNA for h in keptg)
op = LM[0]["open"]
lo_, hi_ = min(LM[s]["heads"] for s in LM), max(LM[s]["heads"] for s in LM)
ld = lambda key: [(c["ld"][key]["0.01"] if isinstance(c["ld"][key], dict) else c["ld"][key]) / c["ld"]["full"] for c in CR]

# ---------------------------------------------------------------- frame
HEIGHTS = [1.2, 1.42, 1.35, 1.5, 1.58]
HEAD = 0.3
H = HEAD + sum(HEIGHTS) + 0.1
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set(xlim=(0, W), ylim=(0, H))


def text(x, y, s, **kw):
    kw.setdefault("fontsize", FS); kw.setdefault("va", "center")
    return ax.text(x, y, s, **kw)


def rich(x, y, pieces, fs=FS):
    r = fig.canvas.get_renderer()
    for s, c, b in pieces:
        t = ax.text(x, y, s, fontsize=fs, color=c, va="center", fontweight="bold" if b else "normal")
        x += t.get_window_extent(r).width / fig.dpi


def model(x, yc, states, outline=(), one_layer=False, span=0.95):
    R, C = len(states), max(len(r) for r in states)
    gh = R * PITCH
    top, bot = yc + gh / 2, yc - gh / 2
    ext = max(0.0, (span - gh) / 2 - 0.17)          # extra stream above and below the heads
    xs = x + 0.1
    ax.add_patch(Polygon([(xs - 0.07, top + ext + 0.19), (xs + 0.07, top + ext + 0.19), (xs + 0.12, top + ext + 0.08),
                          (xs - 0.12, top + ext + 0.08)], closed=True, fc="white", ec=K, lw=0.6))
    ax.add_patch(Polygon([(xs - 0.12, bot - ext - 0.08), (xs + 0.12, bot - ext - 0.08), (xs + 0.07, bot - ext - 0.19),
                          (xs - 0.07, bot - ext - 0.19)], closed=True, fc="white", ec=K, lw=0.6))
    ax.plot([xs, xs], [top + ext + 0.08, bot - ext - 0.08], color=K, lw=1.3, solid_capstyle="butt")
    x0 = xs + 0.12
    for i, row in enumerate(states):
        yrow = top - (i + 0.5) * PITCH
        ax.plot([xs, x0 - 0.01], [yrow, yrow], color=G2, lw=0.3)
        for j, s in enumerate(row):
            fc = RED if s == 1 else PINK if s == 0.5 else "white"
            ax.add_patch(Rectangle((x0 + j * PITCH, yrow - PITCH * 0.4), PITCH * 0.8, PITCH * 0.8, fc=fc,
                                   ec=fc if s else G2, lw=0.35))
            if (i, j) in outline:
                ax.add_patch(Rectangle((x0 + j * PITCH - 0.007, yrow - PITCH * 0.4 - 0.007), PITCH * 0.8 + 0.014,
                                       PITCH * 0.8 + 0.014, fc="none", ec=K, lw=0.55))
    if one_layer:
        ax.add_patch(Rectangle((x0 - 0.02, bot - 0.02), C * PITCH + 0.02, gh + 0.03, fc="none", ec=G1, lw=0.5,
                               ls=(0, (2, 1.5))))


def inset(x, yc, w, h):
    a = fig.add_axes([x / W, (yc - h / 2) / H, w / W, h / H])
    a.tick_params(length=2, pad=1)
    return a


LETTERS = []                                       # (letter, axes or None, title y in figure units)


def head_title(a, s, letter=""):
    """Title at the axes' left; its panel letter is drawn later at the column's left edge, same size for all."""
    t = a.set_title(s, loc="left", fontsize=FS)
    if letter:
        LETTERS.append((letter, a, t))


def draw_letters():
    """Every panel letter at one of two left edges (one per result column), on its title's baseline."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pos = {}
    for letter, a, t in LETTERS:
        bb = t.get_window_extent(r)
        col_x = X_R1 - 0.14 if bb.x0 / fig.dpi < X_R2 else X_R2 + 0.12
        pos[letter] = [col_x, (bb.y0 + bb.height * 0.22) / fig.bbox.height]
    for l1, l2 in ("ab", "cd", "ef", "gh", "ij"):          # the two letters of a row share the higher baseline
        y = max(pos[l1][1], pos[l2][1])
        pos[l1][1] = pos[l2][1] = y
    for letter, (col_x, y) in pos.items():
        fig.text(col_x / W, y, letter, fontsize=FS + 0.8, fontweight="bold", va="baseline", ha="left")


for x, name in ((X_TASK, "Task"), (X_MODEL, "Model (red: heads kept)"), (X_R1, "Result")):
    text(x, H - 0.12, name, fontweight="bold", fontsize=FS + 0.3)
ax.plot([0, W], [H - 0.23, H - 0.23], color=K, lw=0.6)
centres, y_top = [], H - HEAD
for h in HEIGHTS:
    centres.append(y_top - h / 2)
    y_top -= h
for i in range(len(HEIGHTS) - 1):
    yl = H - HEAD - sum(HEIGHTS[:i + 1])
    ax.plot([0, W], [yl, yl], color=G3, lw=0.5)
PW = 0.95

# ================================================================= retrieval
yc = centres[0]; ph = HEIGHTS[0] - 0.6
rich(X_TASK, yc + 0.2, [("Retrieval", K, True)])
rich(X_TASK, yc + 0.03, [("query ", G1, False), ("$p$", G1, False), ("  →  items at", G1, False)])
rich(X_TASK, yc - 0.14, [("$p$+1, $p$+5, $p$+9, $p$+13", RED, True)])
rich(X_TASK, yc - 0.31, [("$k^*$ = 4", K, True), (": heads the task needs", G1, False)])
rich(X_TASK, yc - 0.48, [("new task (this paper)", G2, False)], fs=FS - 1.2)
model(X_MODEL, yc, [[int(i in (6, 11, 26, 31)) for i in range(r * 16, r * 16 + 16)] for r in range(2)], one_layer=True,
      span=ph + 0.1)
a = inset(X_R1 + 0.4, yc + 0.02, PW, ph)
for k, st in zip(EQUAL, STY[2::-1]):
    r = sorted(runs(**RULE, n_rel=k), key=lambda r: get(r, "seed"))[0]
    on = (r["hist"]["ledger"] > 0).sum(1)
    a.plot(np.arange(len(on)), on, color=RED, lw=1.0, ls=st, drawstyle="steps-post")
    a.text(2550, k, f"$k^*$={k}", fontsize=FS - 1.3, color=K, va="center")
a.set(yscale="log", ylim=(1.5, 45), yticks=[2, 4, 8, 32], yticklabels=["2", "4", "8", "32"], xlim=(0, 2500),
      xticks=[0, 1000, 2000], xticklabels=["0", "1k", "2k"], xlabel="training step", ylabel="open heads")
a.minorticks_off()
head_title(a, "sizes itself to $k^*$", "a")
a = inset(X_R2 + 0.45, yc + 0.02, PW, ph)
for k, st, mk in zip(EQUAL, STY[2::-1], ("o", "s", "D")):
    pts = {}
    same = {a_: v for a_, v in {**PINNED, **RULE, "n_rel": k}.items() if a_ != "price_frac"}
    for r in [r for r in RUNS if all(get(r, a_) == v for a_, v in same.items())]:
        pts.setdefault(round(get(r, "price_frac") * k, 4), []).append(kept(r))
    xs = sorted(pts)
    a.plot(xs, [np.mean(pts[x]) for x in xs], color=RED, lw=0.9, ls=st, marker=mk, ms=2.4, mfc="white", mew=0.7)
    a.text(xs[0] * 0.8, k, f"$k^*$={k}", fontsize=FS - 1.4, ha="right", va="center")
a.axvline(1.0, color=G2, lw=0.6)
a.set(xscale="log", yscale="log", ylim=(0.8, 12), yticks=[1, 2, 4, 8], yticklabels=["1", "2", "4", "8"], xlim=(0.006, 2.5),
      xlabel="upkeep / value of one head", ylabel="heads kept")
a.minorticks_off()
head_title(a, "not set by the upkeep", "b")

# ================================================================= induction
yc = centres[1]; ph = HEIGHTS[1] - 0.62
rich(X_TASK, yc + 0.2, [("Induction", K, True)])
rich(X_TASK, yc + 0.03, [("… 45 26 38 57", G1, False)])
rich(X_TASK, yc - 0.14, [("… 45 26 38 → ", G1, False), ("57", RED, True)])
rich(X_TASK, yc - 0.31, [("known circuit: 1 + 1 heads", G1, False)])
rich(X_TASK, yc - 0.48, [("task from Olsson et al. (2022)", G2, False)], fs=FS - 1.2)
model(X_MODEL, yc, [ik[:8], ik[8:]], span=ph + 0.1)
a = inset(X_R1 + 0.4, yc + 0.02, PW, ph)
for r in irs:
    led = np.asarray(r["hist"]["ledger"]) > 0
    for cols, color, st, label in ((slice(0, 8), RED, STY[0], "layer 1"), (slice(8, None), K, STY[1], "layer 2")):
        a.plot(led[:, cols].sum(1), color=color, lw=0.7, ls=st, alpha=0.6, label=label if r["cfg"]["seed"] == 0 else None)
a.set(xlim=(0, 6000), ylim=(0, 8.6), yticks=[0, 1, 2, 4, 8], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
      xlabel="training step", ylabel="open heads")
a.legend(loc="upper right", handlelength=1.6, borderaxespad=0, labelspacing=0.1, fontsize=5.0)
head_title(a, f"closes to 2 + 1 ({n21}/{len(irs)} seeds)", "c")
a = inset(X_R2 + 0.45, yc + 0.02, PW, ph)
r_ = np.random.default_rng(2)
groups = (((1, 0), "1"), ((8, 0), "8"), ((1, 1), "1 + 1"), ((2, 1), "2 + 1"))
for i, (heads, name) in enumerate(groups):
    rs = dense_runs(heads)
    loss = np.array([r["final_loss"] for r in rs])
    okn = int((loss <= rs[0]["bar"]).sum())
    two = heads[1] > 0
    a.plot(i + r_.uniform(-0.15, 0.15, len(loss)), loss, "o", ms=3.0, mec=RED if two else K, mew=0.7,
           mfc=(0.698, 0.094, 0.169, 0.25) if two else "white", ls="none")
    a.text(i, 25, f"{okn}/{len(rs)}", ha="center", va="center", fontsize=FS - 1.2, color=RED if two else K)
a.axhline(rs[0]["bar"], color=G2, lw=0.5)
a.set(yscale="log", ylim=(1e-4, 100), xlim=(-0.5, 3.5), xticks=range(4), yticks=[1e-4, 1e-2, 1], ylabel="final loss")
a.set_xticklabels([g[1] for g in groups])
under = blended_transform_factory(a.transData, a.transAxes)
for x, t_ in ((0.5, "1 layer"), (2.5, "2 layers")):
    a.text(x, -0.27, t_, transform=under, ha="center", va="top", fontsize=FS - 1.0)
a.minorticks_off()
head_title(a, "1 + 1 heads suffice (10 seeds each)", "d")


# ================================================================= GPT-2 small
def role_box(a, x, y, w, name, heads, per_row, t, n, fs=FS - 1.2):
    """A role of the circuit with its heads as plain numbers: bold red kept in every seed, red in some, grey never."""
    nrow = int(np.ceil(len(heads) / per_row))
    h = 0.8 + nrow * 0.55
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=K, lw=0.45))
    a.text(x + w / 2, y + h - 0.32, name, ha="center", va="center", fontsize=fs - 0.3, color=G1)
    for i_, hd in enumerate(sorted(heads)):
        r_, c_ = divmod(i_, per_row)
        m = min(per_row, len(heads) - r_ * per_row)
        xx = x + w / 2 + (c_ - (m - 1) / 2) * (w / per_row)
        yy = y + h - 0.95 - r_ * 0.55
        tk = t.get(hd, 0)
        a.text(xx, yy, f"{hd[0]}.{hd[1]}", ha="center", va="center", fontsize=fs + 0.3,
               color=RED if tk else G2, fontweight="bold" if tk == n else "normal")
    return dict(l=x, r=x + w, m=y + h / 2)


def arrow(a, p0, p1):
    a.annotate("", xy=p1, xytext=p0,
               arrowprops=dict(arrowstyle="-|>", color=G1, lw=0.6,
                               mutation_scale=4.5, shrinkA=1.0, shrinkB=1.0))


def double_bars(a, rows, labels):
    for i_, (name, a_, b_, c) in enumerate(rows):
        for j, (v, hatch) in enumerate(((a_, None), (b_, "////"))):
            v = 100 * np.asarray(v)
            yy = i_ + (j - 0.5) * 0.38
            a.barh(yy, v.mean(), height=0.34, color=c if j == 0 else "white", edgecolor=c, hatch=hatch, lw=0.6)
            a.text(v.mean() + 2, yy, rng(v / 100), va="center", fontsize=FS - 1.6, color=RED if c == RED else K)
    a.set(yticks=range(len(rows)), ylim=(len(rows) - 0.45, -0.6), xlim=(0, 145), xticks=[0, 50, 100])
    a.set_yticklabels([r[0] for r in rows], fontsize=FS - 1.0); a.tick_params(axis="y", length=0)
    for t_, r_ in zip(a.get_yticklabels(), rows):
        t_.set_color(RED if r_[3] == RED else K)
    a.set_xlabel("%")
    a.tick_params(length=2, pad=1)


def key(a, y):
    """Which style means what, written in the styles themselves."""
    x = 0.0
    r = fig.canvas.get_renderer()
    for txt, c, b in (("bold red", RED, True), (": kept in all 5 seeds     ", K, False), ("red", RED, False),
                      (": in some     ", K, False), ("grey", G2, False), (": closed", K, False)):
        t = a.text(x, y, txt, fontsize=FS - 1.0, color=c, fontweight="bold" if b else "normal", va="center")
        bb = t.get_window_extent(r)
        x += (a.transData.inverted().transform((bb.x1, 0))[0] - a.transData.inverted().transform((bb.x0, 0))[0])


yc = centres[3]; ph = HEIGHTS[3] - 0.38
rich(X_TASK, yc + 0.25, [("Indirect object", K, True)])
rich(X_TASK, yc + 0.08, [("When ", G1, False), ("Mary", RED, True), (" and John went", G1, False)])
rich(X_TASK, yc - 0.09, [("to the store, John gave", G1, False)])
rich(X_TASK, yc - 0.26, [("a drink to → ", G1, False), ("Mary", RED, True)])
rich(X_TASK, yc - 0.43, [("templates from Wang et al. (2023)", G2, False)], fs=FS - 1.2)
model(X_MODEL, yc, gstates(ti, 5), outline=set(WANG))
a = fig.add_axes([X_R1 / W, (yc - ph / 2 - 0.06) / H, 2.45 / W, (ph + 0.05) / H]); a.axis("off")
a.set(xlim=(-0.05, 13.55), ylim=(-0.95, 6.35))
P = role_box(a, 0.0, 3.55, 3.00, "previous token", WANGR["previous token"], 2, ti, 5)
D = role_box(a, 0.0, 0.45, 3.00, "duplicate token", WANGR["duplicate token"], 2, ti, 5)
I = role_box(a, 3.62, 3.275, 2.00, "induction", WANGR["induction"], 2, ti, 5)
S = role_box(a, 6.25, 1.8625, 2.25, "S-inhibition", WANGR["S-inhibition"], 2, ti, 5)
N = role_box(a, 9.25, 4.3875, 4.25, "name movers", WANGR["name movers"], 3, ti, 5)
B = role_box(a, 9.25, 1.5875, 4.25, "backup name movers", WANGR["backup name movers"], 3, ti, 5)
M = role_box(a, 9.25, -0.1125, 4.25, "negative name movers", WANGR["negative name movers"], 3, ti, 5)
arrow(a, (P["r"], P["m"]), (I["l"], I["m"]))
arrow(a, (I["r"], I["m"]), (S["l"], S["m"] + 0.22))
arrow(a, (D["r"], D["m"]), (S["l"], S["m"] - 0.22))
for T in (N, B, M):
    arrow(a, (S["r"], S["m"]), (T["l"], T["m"]))
key(a, -0.75)
head_title(a, f"keeps {inc[0]} of the 26 heads found by hand (5 seeds)", "g")
a = inset(X_R2 + 0.85, yc + 0.08, 0.8, ph - 0.4)
double_bars(a, [("full (144)", [c["acc"]["full"] for c in CR], [1.0] * 5, K),
                ("by hand (26)", [c["acc"]["published"] for c in CR], ld("published"), G1),
                (f"ours ({nk[0]}–{nk[-1]})", [c["acc"]["rule"]["0.01"] for c in CR], ld("rule"), RED)],
            ["correct name", "logit diff."])
head_title(a, "accuracy kept", "h")

yc = centres[4]; ph = HEIGHTS[4] - 0.38
rich(X_TASK, yc + 0.2, [("Greater-than", K, True)])
rich(X_TASK, yc + 0.03, [("The war lasted from", G1, False)])
rich(X_TASK, yc - 0.14, [("1732 to 17 → ", G1, False), ("33 … 99", RED, True)])
rich(X_TASK, yc - 0.31, [("any later year is right", G1, False)])
rich(X_TASK, yc - 0.48, [("prompts from Hanna et al. (2023)", G2, False)], fs=FS - 1.2)
model(X_MODEL, yc, gstates(tg, 5), outline=set(HANNA))
HM = pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", "greater_heatmaps.pkl"), "rb"))
hw = 0.82
for k_, (key_, lab) in enumerate((("full", "full model, 144 heads"), ("ours", f"ours, {len(keptg)} heads"))):
    a = inset(X_R1 + 0.3 + k_ * (hw + 0.28), yc - 0.04, hw, ph - 0.16)
    a.imshow(HM[key_], origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=0.05,
             extent=(-0.5, 99.5, 1.5, 98.5), interpolation="nearest")
    a.plot([0, 99], [0, 99], color=RED, lw=0.6, ls=STY[1])
    a.set(xticks=[0, 50, 99], yticks=[2, 50, 98], xlabel="predicted year", ylabel="start year YY" if k_ == 0 else None)
    if k_:
        a.set_yticklabels([])
    a.set_title(lab, fontsize=FS - 0.8, loc="left", color=RED if k_ else K)
LETTERS.append(("i", None, fig.text((X_R1 + 0.3) / W, (yc + (ph - 0.16) / 2 + 0.16) / H,
                                    f"same pattern with {len(keptg)} heads (5 seeds)",
                                    fontsize=FS, va="bottom")))
pfull = [GP[s_]["full"]["pdiff"] for s_ in range(5)]
a = inset(X_R2 + 0.85, yc + 0.08, 0.8, ph - 0.3)
double_bars(a, [("full (144)", [GP[s_]["full"]["acc"] for s_ in range(5)], [1.0] * 5, K),
                ("published (7)", [GP[s_]["published"]["acc"] for s_ in range(5)],
                 [GP[s_]["published"]["pdiff"] / pfull[s_] for s_ in range(5)], G1),
                (f"ours ({len(keptg)})", [GP[s_]["ours"]["acc"] for s_ in range(5)],
                 [GP[s_]["ours"]["pdiff"] / pfull[s_] for s_ in range(5)], RED)], ["later year", "prob. diff."])
head_title(a, "as accurate, 1 head fewer", "j")

# ================================================================= next character
yc = centres[2]; ph = HEIGHTS[2] - 0.6
rich(X_TASK, yc + 0.2, [("Next character", K, True)])
rich(X_TASK, yc + 0.03, [("… through yonder", G1, False)])
rich(X_TASK, yc - 0.14, [("windo → ", G1, False), ("w", RED, True)])
rich(X_TASK, yc - 0.31, [("no known circuit", G1, False)])
rich(X_TASK, yc - 0.48, [("tiny Shakespeare (Karpathy 2015)", G2, False)], fs=FS - 1.2)
model(X_MODEL, yc, [op[l * 8:(l + 1) * 8] for l in range(4)], span=ph + 0.1)
a = inset(X_R1 + 0.4, yc + 0.02, PW, ph)
for s_ in range(3):
    a.plot(LM[s_]["log"]["step"], LM[s_]["log"]["heads"], color=RED, lw=0.9, ls=STY[s_], drawstyle="steps-post",
           label=f"seed {s_ + 1}")
a.legend(loc="lower left", handlelength=1.8, borderaxespad=0, labelspacing=0.05, fontsize=4.8)
a.set(xlim=(0, 6000), ylim=(0, 34), yticks=[0, 16, 32], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
      xlabel="training step", ylabel="open heads")
head_title(a, f"closes to {lo_}–{hi_} of 32 (3 seeds)", "e")
a = inset(X_R2 + 0.45, yc + 0.02, PW, ph)
for s in range(3):
    a.plot(DN[s]["log"]["step"], DN[s]["log"]["val"], color=K, lw=0.8, ls=STY[1], label="dense, 32 heads" if s == 0 else None)
    a.plot(LM[s]["log"]["step"], LM[s]["log"]["val"], color=RED, lw=0.9, ls=STY[0], label="ours" if s == 0 else None)
a.set(xlim=(0, 6000), ylim=(1.5, 2.0), yticks=[1.6, 1.8, 2.0], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
      xlabel="training step", ylabel="held-out loss")
a.legend(loc="upper right", handlelength=1.8, borderaxespad=0, labelspacing=0.1, fontsize=5.0)
head_title(a, "same best loss (3 seeds)", "f")

draw_letters()
out = os.path.join(ROOT, "paper", "neuroai", "fig_scorecard4")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.03)
print("wrote", out + ".pdf")
