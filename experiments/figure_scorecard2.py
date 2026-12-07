"""Scorecard with result plots: one row per task, the same columns every time.
  task | model (embedding, residual stream, heads by layer, red: kept, unembedding) | heads kept | result
The GPT-2 result has three variants (--ioi A|B|C):
  A  kept heads on the circuit found by hand, by role
  B  held-out accuracy against the number of heads: ours, the full model, the published circuit, the same number of
     heads ranked once, and random sets of that size
  C  accuracy and logit (probability) difference as bars, against the full model and the published circuit
  python experiments/figure_scorecard2.py --ioi B  ->  paper/neuroai/fig_scorecard2_B.pdf (and .png)
"""
import glob, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(HERE))
exec(src)                      # retrieval runs and helpers: RUNS, runs, get, RULE, score, EQUAL, colors, rcParams
import torch
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from hemo.induction import ICfg

VAR = sys.argv[sys.argv.index("--ioi") + 1] if "--ioi" in sys.argv else "B"
MID = "#d6604d"
FS = 6.3
PITCH = 0.05
W = 7.0
COL = dict(task=0.0, model=1.62, kept=2.82, result=3.95)
plt.rcParams.update({"font.size": 6.3, "axes.labelsize": 6.0, "xtick.labelsize": 5.6, "ytick.labelsize": 5.6,
                     "axes.titlesize": 6.3, "legend.fontsize": 5.4})

# ---------------------------------------------------------------- data
kept_r = [6, 11, 26, 31]
ex, ok, n_ = score(RULE)
SAME_I = dict(probe="logit", price_mode="absolute", price_frac=0.03, steps=6000, squeeze_at=0.0, trial=0)
blob = torch.load(os.path.join(ROOT, "figures", "induction_model_upkeep.pt"), map_location="cpu")
ik = [int(x) for x in blob["kept"]]
IR = [r for r in (pickle.load(open(p, "rb")) for p in glob.glob(os.path.join(ROOT, "results", "induction_upkeep", "*.pkl")))
      if isinstance(r, dict) and "cfg" in r]
SAME2 = {**SAME_I, "start_frac": 0.25, "rule": "collateral"}
base = ICfg()
irs = [r for r in IR if all(r["cfg"].get(k, getattr(base, k)) == v for k, v in SAME2.items()) and tuple(r["sizes"]) == (8, 8)]
n21 = sum(int((np.asarray(r["hist"]["ledger"][-1])[:8] > 0).sum() == 2 and (np.asarray(r["hist"]["ledger"][-1])[8:] > 0).sum() == 1)
          for r in irs)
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

# ---------------------------------------------------------------- figure frame
HEIGHTS = [1.0, 1.0, 1.25, 1.1, 1.0]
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


def model(x, yc, states, outline=(), one_layer=False):
    R, C = len(states), max(len(r) for r in states)
    gh = R * PITCH
    top, bot = yc + gh / 2, yc - gh / 2
    xs = x + 0.1
    ax.add_patch(Polygon([(xs - 0.06, top + 0.17), (xs + 0.06, top + 0.17), (xs + 0.1, top + 0.08),
                          (xs - 0.1, top + 0.08)], closed=True, fc="white", ec=K, lw=0.5))
    ax.add_patch(Polygon([(xs - 0.1, bot - 0.08), (xs + 0.1, bot - 0.08), (xs + 0.06, bot - 0.17),
                          (xs - 0.06, bot - 0.17)], closed=True, fc="white", ec=K, lw=0.5))
    ax.plot([xs, xs], [top + 0.08, bot - 0.08], color=K, lw=1.2, solid_capstyle="butt")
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


def kept_cell(yc, label, shares, note):
    text(COL["kept"], yc + 0.13, label, fontweight="bold", color=RED, fontsize=FS + 0.4)
    bw = 0.85
    ax.add_patch(Rectangle((COL["kept"], yc - 0.05), bw, 0.07, fc="white", ec=G2, lw=0.4))
    ax.add_patch(Rectangle((COL["kept"], yc - 0.05), bw * max(shares), 0.07, fc=RED, ec="none"))
    sh = f"{pc(min(shares))}–{pc(max(shares))}%" if pc(min(shares)) != pc(max(shares)) else f"{pc(shares[0])}%"
    text(COL["kept"], yc - 0.17, f"{sh} of heads", color=G1, fontsize=FS - 0.6)
    text(COL["kept"], yc - 0.32, note, color=G1, fontsize=FS - 0.6)


def inset(x, y0, w, h):
    """A plot inside a row, position in inches from the bottom left."""
    return fig.add_axes([x / W, y0 / H, w / W, h / H])


def clean(a):
    a.tick_params(length=2, pad=1)
    a.minorticks_off()


def notes(x, yc, lines):
    for j, (s, c) in enumerate(lines):
        text(x, yc + 0.2 - 0.17 * j, s, color=c, fontsize=FS - 0.3)


for key, name in (("task", "Task"), ("model", "Model (red: kept)"), ("kept", "Heads kept"), ("result", "Result")):
    text(COL[key], H - 0.12, name, fontweight="bold", fontsize=FS + 0.3)
ax.plot([0, W], [H - 0.23, H - 0.23], color=K, lw=0.6)
y_top = H - HEAD
centres = []
for h in HEIGHTS:
    centres.append(y_top - h / 2)
    y_top -= h
for i in range(len(HEIGHTS) - 1):
    yl = H - HEAD - sum(HEIGHTS[:i + 1])
    ax.plot([0, W], [yl, yl], color=G3, lw=0.5)
PW, PH = 1.15, 0.62                                  # one result plot, inches

# ================================================================= retrieval
yc = centres[0]
rich(COL["task"], yc + 0.2, [("Retrieval", K, True)])
rich(COL["task"], yc + 0.03, [("query ", G1, False), ("$p$", G1, False), ("  →  items at", G1, False)])
rich(COL["task"], yc - 0.14, [("$p$+1, $p$+5, $p$+9, $p$+13", RED, True)])
rich(COL["task"], yc - 0.31, [("needs ", G1, False), ("$k^*$ = 4", K, True), (" heads", G1, False)])
model(COL["model"], yc, [[int(i in kept_r) for i in range(r * 16, r * 16 + 16)] for r in range(2)], one_layer=True)
kept_cell(yc, "4 of 32", [4 / 32], "one layer, 32 heads")
a = inset(COL["result"] + 0.3, yc - PH / 2 + 0.02, PW, PH)
for k, shade in zip(EQUAL, (PINK, MID, RED)):
    r = sorted(runs(**RULE, n_rel=k), key=lambda r: get(r, "seed"))[0]
    on = (r["hist"]["ledger"] > 0).sum(1)
    a.plot(np.arange(len(on)), on, color=shade, lw=1.0, drawstyle="steps-post")
    a.axhline(k, color=G2, lw=0.5, ls=":")
    a.text(2550, k, f"$k^*$={k}", fontsize=FS - 1.4, color=shade, va="center")
a.set(yscale="log", ylim=(1.5, 45), yticks=[2, 4, 8, 32], yticklabels=["2", "4", "8", "32"], xlim=(0, 2500),
      xticks=[0, 1000, 2000], xticklabels=["0", "1k", "2k"], ylabel="open heads"); clean(a)
a.set_title("sizes itself to $k^*$", loc="left", fontsize=FS)
notes(COL["result"] + 1.95, yc, [(f"exact $k^*$ in {ex}/{n_} runs", K), (f"task stayed solved ({ok}/{n_})", K),
                                 ("same count over 10× upkeep", G1)])

# ================================================================= induction
yc = centres[1]
rich(COL["task"], yc + 0.2, [("Induction", K, True)])
rich(COL["task"], yc + 0.03, [("… 45 26 38 57", G1, False)])
rich(COL["task"], yc - 0.14, [("… 45 26 38 → ", G1, False), ("57", RED, True)])
rich(COL["task"], yc - 0.31, [("known circuit: 1 + 1 heads", G1, False)])
model(COL["model"], yc, [ik[:8], ik[8:]])
kept_cell(yc, "2 + 1 of 16", [3 / 16], "two layers, 16 heads")
a = inset(COL["result"] + 0.3, yc - PH / 2 + 0.02, PW, PH)
for r in irs:
    led = np.asarray(r["hist"]["ledger"]) > 0
    for cols, color, label in ((slice(0, 8), RED, "layer 1"), (slice(8, None), K, "layer 2")):
        a.plot(led[:, cols].sum(1), color=color, lw=0.7, alpha=0.55, label=label if r["cfg"]["seed"] == 0 else None)
a.set(xlim=(0, 6000), ylim=(0, 8.6), yticks=[0, 1, 2, 8], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
      ylabel="open heads"); clean(a)
a.legend(loc="upper right", handlelength=0.8, borderaxespad=0, labelspacing=0.1, fontsize=5.0)
a.set_title(f"2 + 1 heads in {n21}/{len(irs)} seeds", loc="left", fontsize=FS)
notes(COL["result"] + 1.95, yc, [("both circuit heads kept", K), ("layer 2 off: 99.9% → 1.9%", K),
                                 ("extra layer-1 head: a backup", G1)])


# ================================================================= GPT-2 results, three variants
def acc_vs_heads(a, pts, ours_n, metric):
    """Held-out accuracy against heads used (log x). pts: (label, heads, acc values, colour)."""
    for name, nh, v, c in pts:
        v = 100 * np.asarray(v)
        mk, ms = ("o", 5) if c == RED else ("s", 3.6)
        a.plot([nh] * 2, [v.min(), v.max()], color=c, lw=1.4, alpha=0.6)
        a.plot(nh, v.mean(), mk, color=c, ms=ms, zorder=6 if c == RED else 5, label=name,
               mec="white" if c == RED else c, mew=0.4)
    a.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), handletextpad=0.2, borderaxespad=0, labelspacing=0.15,
             fontsize=4.9, frameon=False)
    a.set(xscale="log", xlim=(3.5, 230), ylim=(0, 108), yticks=[0, 50, 100], xticks=[5, 10, 20, 50, 144],
          xticklabels=["5", "10", "20", "50", "144"], xlabel="heads used", ylabel=f"{metric} (%)"); clean(a)


def circuit_box(a, x, y, w, name, heads, per_row, t, n, CW=0.8, CH=0.5, GAP_=0.1, fs=FS - 1.3):
    nrow = int(np.ceil(len(heads) / per_row))
    h = 0.55 + nrow * (CH + GAP_) + 0.12
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc="#f7f7f7", ec=G2, lw=0.5))
    a.text(x + w / 2, y + h - 0.28, name, ha="center", va="center", fontsize=fs)
    for i_, hd in enumerate(sorted(heads)):
        r_, c_ = divmod(i_, per_row)
        m = min(per_row, len(heads) - r_ * per_row)
        x0 = x + (w - m * CW - (m - 1) * GAP_) / 2 + c_ * (CW + GAP_)
        y0 = y + h - 0.6 - (r_ + 1) * (CH + GAP_) + GAP_
        tk = t.get(hd, 0)
        fc = RED if tk == n else PINK if tk else "white"
        a.add_patch(FancyBboxPatch((x0, y0), CW, CH, boxstyle="round,pad=0,rounding_size=0.07", fc=fc,
                                   ec="none" if tk else G2, lw=0.5))
        a.text(x0 + CW / 2, y0 + CH / 2, f"{hd[0]}.{hd[1]}", ha="center", va="center", fontsize=fs,
               color="white" if tk == n else G1)
    return dict(l=x, r=x + w, m=y + h / 2)


def double_bars(a, rows, labels):
    for i_, (name, a_, b_, c) in enumerate(rows):
        for j, (v, alpha) in enumerate(((a_, 1.0), (b_, 0.45))):
            v = 100 * np.asarray(v)
            yy = i_ + (j - 0.5) * 0.38
            a.barh(yy, v.mean(), height=0.34, color=c, alpha=alpha, lw=0)
            lab = rng(np.asarray(v) / 100)
            a.text(v.mean() + 2, yy, lab, va="center", fontsize=FS - 1.6, color=RED if c == RED else K)
    a.set(yticks=range(len(rows)), ylim=(len(rows) - 0.45, -0.6), xlim=(0, 145), xticks=[0, 50, 100])
    a.set_yticklabels([r[0] for r in rows], fontsize=FS - 1.0); a.tick_params(axis="y", length=0); clean(a)
    for t_, r_ in zip(a.get_yticklabels(), rows):
        t_.set_color(RED if r_[3] == RED else K)
    a.set_xlabel(f"dark: {labels[0]} (%), light: {labels[1]} (% of full)", fontsize=FS - 1.4)


ld = lambda key: [(c["ld"][key]["0.01"] if isinstance(c["ld"][key], dict) else c["ld"][key]) / c["ld"]["full"] for c in CR]

# ---------------------------------------------------------------- indirect object
yc = centres[2]
rich(COL["task"], yc + 0.25, [("Indirect object", K, True)])
rich(COL["task"], yc + 0.08, [("When ", G1, False), ("Mary", RED, True), (" and John went", G1, False)])
rich(COL["task"], yc - 0.09, [("to the store, John gave", G1, False)])
rich(COL["task"], yc - 0.26, [("a drink to → ", G1, False), ("Mary", RED, True)])
model(COL["model"], yc, gstates(ti, 5), outline=set(WANG))
kept_cell(yc, f"{nk[0]}–{nk[-1]} of 144", [n / 144 for n in nk], "GPT-2 small, frozen")
ph = HEIGHTS[2] - 0.42
if VAR == "A":
    a = inset(COL["result"] + 0.02, yc - ph / 2, 2.0, ph + 0.05); a.axis("off"); a.set(xlim=(-0.05, 11.0), ylim=(0.2, 6.3))
    P = circuit_box(a, 0.0, 3.55, 2.1, "prev. token", WANGR["previous token"], 2, ti, 5)
    D = circuit_box(a, 0.0, 1.05, 2.1, "dup. token", WANGR["duplicate token"], 2, ti, 5)
    I = circuit_box(a, 2.65, 3.0, 2.0, "induction", WANGR["induction"], 2, ti, 5)
    S = circuit_box(a, 5.3, 2.15, 2.0, "S-inhibition", WANGR["S-inhibition"], 2, ti, 5)
    N = circuit_box(a, 7.95, 4.6, 3.0, "name movers", WANGR["name movers"], 3, ti, 5)
    B = circuit_box(a, 7.95, 1.65, 3.0, "backup movers", WANGR["backup name movers"], 3, ti, 5)
    M = circuit_box(a, 7.95, 0.3, 3.0, "negative movers", WANGR["negative name movers"], 3, ti, 5)
    for (p0, p1, dy) in ((P, I, 0), (I, S, 0.3), (D, S, -0.3)):
        a.annotate("", xy=(p1["l"], p1["m"] + dy if p1 is S else p0["m"]), xytext=(p0["r"], p0["m"]),
                   arrowprops=dict(arrowstyle="-|>", color=K, lw=0.5, mutation_scale=3))
    for T in (N, B, M):
        a.annotate("", xy=(T["l"], T["m"]), xytext=(S["r"], S["m"]),
                   arrowprops=dict(arrowstyle="-|>", color=K, lw=0.5, mutation_scale=3))
    a.set_title(f"{inc[0]} of the 26 heads found by hand", loc="left", fontsize=FS)
elif VAR == "B":
    a = inset(COL["result"] + 0.3, yc - ph / 2 + 0.12, PW + 0.4, ph - 0.1)
    acc_vs_heads(a, [("full model", 144, [c["acc"]["full"] for c in CR], K),
                     ("by hand", 26, [c["acc"]["published"] for c in CR], G1),
                     ("ours", np.mean(nk), [c["acc"]["rule"]["0.01"] for c in CR], RED),
                     ("ranked once", np.mean(nk) * 0.97, [c["acc"]["once"]["0.01"] for c in CR], G2),
                     ("random", np.mean(nk) * 1.03, [float(np.mean(r["random_test"][1])) for r in IOI], G3)],
                 np.mean(nk), "correct name")
    a.set_title("full accuracy with 14% of heads", loc="left", fontsize=FS)
else:
    a = inset(COL["result"] + 0.75, yc - ph / 2 + 0.12, PW, ph - 0.1)
    double_bars(a, [("full (144)", [c["acc"]["full"] for c in CR], [1.0] * 5, K),
                    ("by hand (26)", [c["acc"]["published"] for c in CR], ld("published"), G1),
                    (f"ours ({nk[0]}–{nk[-1]})", [c["acc"]["rule"]["0.01"] for c in CR], ld("rule"), RED)],
                ["correct name", "logit diff."])
    a.set_title("as accurate, larger logit diff.", loc="left", fontsize=FS)
notes(COL["result"] + 2.15, yc, [(f"{inc[0]} of the 26 heads found by hand", K),
                                 (f"{inc[0]} of our {nk[0]}–{nk[-1]} are in the circuit", K),
                                 (f"logit diff. {rng(ld('rule'))}% of full", K),
                                 ("outlined: circuit by hand", G1)])

# ---------------------------------------------------------------- greater-than
yc = centres[3]
rich(COL["task"], yc + 0.2, [("Greater-than", K, True)])
rich(COL["task"], yc + 0.03, [("The war lasted from", G1, False)])
rich(COL["task"], yc - 0.14, [("1732 to 17 → ", G1, False), ("33 … 99", RED, True)])
rich(COL["task"], yc - 0.31, [("any later year is right", G1, False)])
model(COL["model"], yc, gstates(tg, 5), outline=set(HANNA))
kept_cell(yc, f"{len(keptg)} of 144", [len(keptg) / 144], "same GPT-2 small")
ph = HEIGHTS[3] - 0.42
pfull = [GP[s]["full"]["pdiff"] for s in range(5)]
if VAR == "A":
    a = inset(COL["result"] + 0.02, yc - ph / 2, 2.0, ph); a.axis("off"); a.set(xlim=(-0.05, 7.7), ylim=(0.0, 2.0))
    A_ = circuit_box(a, 0.0, 0.3, 3.0, "layers 5–6", [(5, 1), (5, 5), (6, 9)], 3, tg, 5)
    B_ = circuit_box(a, 3.6, 0.3, 3.9, "layers 7–9", [(7, 10), (8, 8), (8, 11), (9, 1)], 4, tg, 5)
    a.annotate("", xy=(B_["l"], B_["m"]), xytext=(A_["r"], A_["m"]),
               arrowprops=dict(arrowstyle="-|>", color=K, lw=0.5, mutation_scale=3))
    a.set_title(f"{ing} of the published 7 heads", loc="left", fontsize=FS)
elif VAR == "B":
    a = inset(COL["result"] + 0.3, yc - ph / 2 + 0.12, PW + 0.4, ph - 0.1)
    acc_vs_heads(a, [("full model", 144, [GP[s]["full"]["acc"] for s in range(5)], K),
                     ("published", 7.6, [GP[s]["published"]["acc"] for s in range(5)], G1),
                     ("ours", 6, [GP[s]["ours"]["acc"] for s in range(5)], RED),
                     ("ranked once", 5.6, [r["oneshot_test"][1] for r in GT], G2),
                     ("random", 6.4, [float(np.mean(r["random_test"][1])) for r in GT], G3)], 6, "later year")
    a.set_title("full accuracy with 4% of heads", loc="left", fontsize=FS)
else:
    a = inset(COL["result"] + 0.75, yc - ph / 2 + 0.12, PW, ph - 0.1)
    double_bars(a, [("full (144)", [GP[s]["full"]["acc"] for s in range(5)], [1.0] * 5, K),
                    ("published (7)", [GP[s]["published"]["acc"] for s in range(5)],
                     [GP[s]["published"]["pdiff"] / pfull[s] for s in range(5)], G1),
                    (f"ours ({len(keptg)})", [GP[s]["ours"]["acc"] for s in range(5)],
                     [GP[s]["ours"]["pdiff"] / pfull[s] for s in range(5)], RED)], ["later year", "prob. diff."])
    a.set_title("as accurate as published", loc="left", fontsize=FS)
notes(COL["result"] + 2.15, yc, [(f"{ing} of the published 7 heads", K), (f"{ing} of our {len(keptg)} are in it", K),
                                 (f"published 7: {rng([GP[s]['published']['acc'] for s in range(5)])}% correct", K),
                                 ("outlined: published circuit", G1)])

# ================================================================= next character
yc = centres[4]
rich(COL["task"], yc + 0.2, [("Next character", K, True)])
rich(COL["task"], yc + 0.03, [("… through yonder", G1, False)])
rich(COL["task"], yc - 0.14, [("windo → ", G1, False), ("w", RED, True)])
rich(COL["task"], yc - 0.31, [("no known circuit", G1, False)])
model(COL["model"], yc, [op[l * 8:(l + 1) * 8] for l in range(4)])
kept_cell(yc, f"{lo_}–{hi_} of 32", [lo_ / 32, hi_ / 32], "four layers, 32 heads")
a = inset(COL["result"] + 0.3, yc - PH / 2 + 0.02, PW, PH)
LC = ("#f1b6b6", PINK, MID, RED)
for s in range(3):
    open_ = np.ones(32, bool); t_, per = [0], [[8] * 4]
    for st_, act, hd in LM[s]["events"]:
        open_[hd] = act == "reopen"
        t_.append(st_); per.append([int(open_[l * 8:(l + 1) * 8].sum()) for l in range(4)])
    t_.append(6000); per.append(per[-1])
    per = np.array(per)
    for l in range(4):
        a.plot(t_, per[:, l], color=LC[l], lw=0.7, alpha=0.8, drawstyle="steps-post",
               label=f"L{l + 1}" if s == 0 else None)
a.legend(loc="lower left", handlelength=0.6, borderaxespad=0, labelspacing=0.05, ncol=2, columnspacing=0.4,
         fontsize=4.8, handletextpad=0.25)
a.set(xlim=(0, 6000), ylim=(0, 8.6), yticks=[0, 4, 8], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
      ylabel="open per layer"); clean(a)
a.set_title(f"{lo_}–{hi_} of 32 kept", loc="left", fontsize=FS)
a = inset(COL["result"] + 1.95, yc - PH / 2 + 0.02, PW, PH)
for s in range(3):
    a.plot(DN[s]["log"]["step"], DN[s]["log"]["val"], color=K, lw=0.7, alpha=0.7, label="dense" if s == 0 else None)
    a.plot(LM[s]["log"]["step"], LM[s]["log"]["val"], color=RED, lw=0.8, alpha=0.8, label="ours" if s == 0 else None)
a.set(xlim=(0, 6000), ylim=(1.5, 2.0), yticks=[1.6, 1.8, 2.0], xticks=[0, 3000, 6000], xticklabels=["0", "3k", "6k"],
      ylabel="held-out loss"); clean(a)
a.legend(loc="upper right", handlelength=0.8, borderaxespad=0, labelspacing=0.1, fontsize=5.0)
a.set_title("same best loss (3 seeds)", loc="left", fontsize=FS)

out = os.path.join(ROOT, "paper", "neuroai", f"fig_scorecard2_{VAR}")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.03)
print("wrote", out + ".pdf")
