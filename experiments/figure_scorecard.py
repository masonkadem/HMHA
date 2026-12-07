"""The rule on five tasks, as a scorecard: one slim row per task with the same columns every time.
  task | model (embedding, residual stream, one row of heads per layer, red: kept, unembedding) |
  heads kept (count and share) | the known circuit (how much the rule recovers, and how much of what it kept is in it) | result
Data come from the same result files as the paper's other figures.
  python experiments/figure_scorecard.py  ->  paper/neuroai/fig_scorecard.pdf (and .png)
"""
import glob, json, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "figure_neuroai.py"), encoding="utf-8").read().split("SIMPLE = ")[0]
src = src.replace("os.path.dirname(os.path.abspath(__file__))", repr(HERE))
exec(src)                      # retrieval runs and helpers: RUNS, runs, get, RULE, score, colors, rcParams
import torch
from matplotlib.patches import Rectangle, Polygon
from hemo.induction import ICfg

FS = 6.3
PITCH = 0.05                   # one head, inches
W = 7.0
COL = dict(task=0.0, model=2.0, kept=3.35, known=4.55, result=5.85)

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
WANG = [(9, 6), (9, 9), (10, 0), (9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9), (10, 7), (11, 10),
        (7, 3), (7, 9), (8, 6), (8, 10), (5, 5), (5, 8), (5, 9), (6, 9), (0, 1), (0, 10), (3, 0), (2, 2), (4, 11)]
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


rng = lambda v: (lambda lo, hi: f"{lo}" if lo == hi else f"{lo}–{hi}")(round(100 * min(v)), round(100 * max(v)))
ti, tg = times(IOI), times(GT)
nk = sorted(len(r["kept"]) for r in IOI)
inc = sorted(len(set(map(tuple, r["kept"])) & set(WANG)) for r in IOI)
keptg = [tuple(x) for x in GT[0]["kept"]]
ing = sum(h in HANNA for h in keptg)
op = LM[0]["open"]
lo_, hi_ = min(LM[s]["heads"] for s in LM), max(LM[s]["heads"] for s in LM)
br = [min(LM[s]["log"]["val"]) for s in range(3)]; bd = [min(DN[s]["log"]["val"]) for s in range(3)]

# rows: (task pieces line 1, line 2, model name, model note, grid, outline, kept text, kept share, known lines, result lines)
ROWS = [
    ([("Retrieval  ", K, True), ("query ", G1, False), ("$p$", G1, False)],
     [("→ items ", G1, False), ("$p$+1, +5, +9, +13", RED, True)],
     "one layer, 32 heads", "trained with the rule",
     [[int(i in kept_r) for i in range(r * 16, r * 16 + 16)] for r in range(2)], (),
     "4 of 32", [4 / 32],
     [("needed: 4, by design", K), ("kept exactly those 4", G1)],
     [(f"exact count in {ex}/{n_} runs", K), (f"task stayed solved ({ok}/{n_})", K), ("same count over 10× upkeep", G1)]),
    ([("Induction  ", K, True), ("… 45 26 38 57", G1, False)],
     [("… 45 26 38 → ", G1, False), ("57", RED, True)],
     "two layers, 16 heads", "trained with the rule",
     [ik[:8], ik[8:]], (),
     "2 + 1 of 16", [3 / 16],
     [("known circuit: 1 + 1", K), ("both kept, + 1 backup", G1)],
     [(f"2 + 1 heads in {n21}/{len(irs)} seeds", K), ("layer 2 off: 99.9% → 1.9%", K), ("extra head is a backup", G1)]),
    ([("Indirect object", K, True)],
     [("When ", G1, False), ("Mary", RED, True), (" and John went to the store,", G1, False), ("|", G1, False),
      ("John gave a drink to → ", G1, False), ("Mary", RED, True)],
     "GPT-2 small, 144 heads", "frozen, MLPs kept",
     gstates(ti, 5), set(WANG),
     f"{nk[0]}–{nk[-1]} of 144", [n / 144 for n in nk],
     [(f"{inc[0]} of the 26 found by hand", K), (f"{inc[0]} of our {nk[0]}–{nk[-1]} are in it", G1)],
     [(f"{rng([c['acc']['rule']['0.01'] for c in CR])}% correct (full {rng([c['acc']['full'] for c in CR])}%)", K),
      (f"logit diff. {rng([c['ld']['rule']['0.01'] / c['ld']['full'] for c in CR])}% of full", K),
      ("5 seeds, held out", G1)]),
    ([("Greater-than  ", K, True), ("The war lasted", G1, False)],
     [("from 1732 to 17 → ", G1, False), ("33 … 99", RED, True)],
     "same GPT-2 small", "frozen, MLPs kept",
     gstates(tg, 5), set(HANNA),
     f"{len(keptg)} of 144", [len(keptg) / 144],
     [(f"{ing} of the published 7", K), (f"{ing} of our {len(keptg)} are in it", G1)],
     [(f"{rng([GP[s]['ours']['acc'] for s in range(5)])}% correct", K),
      (f"published 7: {rng([GP[s]['published']['acc'] for s in range(5)])}%", K), ("5 seeds, held out", G1)]),
    ([("Next character  ", K, True), ("… through", G1, False)],
     [("yonder windo → ", G1, False), ("w", RED, True)],
     "four layers, 32 heads", "trained with the rule",
     [op[l * 8:(l + 1) * 8] for l in range(4)], (),
     f"{lo_}–{hi_} of 32", [lo_ / 32, hi_ / 32],
     [("no known circuit", G1)],
     [("same best held-out loss", K), (f"{min(br):.3f}–{max(br):.3f} vs dense {min(bd):.3f}–{max(bd):.3f}", K),
      ("nats per character, 3 seeds", G1)]),
]
heights = [max(0.62, len(r[4]) * PITCH + 0.42) for r in ROWS]
HEAD = 0.3
H = HEAD + sum(heights) + 0.05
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


def arrow(x0, y0, x1, y1, lw=0.5, ms=3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=K, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0))


def model(x, yc, states, outline):
    """Embedding trapezoid, residual stream, one row of heads per layer (red: kept), unembedding trapezoid."""
    R, C = len(states), max(len(r) for r in states)
    gh = R * PITCH
    top, bot = yc + gh / 2, yc - gh / 2
    xs = x + 0.1                                   # residual stream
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


# ---------------------------------------------------------------- header
for key, name in (("task", "Task"), ("model", "Model (red: heads kept)"), ("kept", "Heads kept"),
                  ("known", "Known circuit"), ("result", "Result")):
    text(COL[key], H - 0.12, name, fontweight="bold", fontsize=FS + 0.3)
ax.plot([0, W], [H - 0.23, H - 0.23], color=K, lw=0.6)

y_top = H - HEAD
for i, (t1, t2, mname, mnote, states, outline, ktext, kshare, known, result) in enumerate(ROWS):
    h = heights[i]
    yc = y_top - h / 2
    if any(p_[0] == "|" for p_ in t2):              # a task written on three lines
        k_ = [p_[0] for p_ in t2].index("|")
        rich(COL["task"], yc + 0.17, t1)
        rich(COL["task"], yc, t2[:k_])
        rich(COL["task"], yc - 0.17, t2[k_ + 1:])
    else:
        rich(COL["task"], yc + 0.1, t1)
        rich(COL["task"], yc - 0.1, t2)
    model(COL["model"], yc, states, outline)
    if i == 0:                                     # retrieval: one layer of 32 heads, drawn as two rows of 16
        x0_ = COL["model"] + 0.22
        ax.add_patch(Rectangle((x0_ - 0.025, yc - PITCH - 0.025), 16 * PITCH + 0.03, 2 * PITCH + 0.05, fc="none",
                               ec=G1, lw=0.5, ls=(0, (2, 1.5))))
        text(x0_ + 16 * PITCH + 0.05, yc, "one\nlayer", color=G1, fontsize=FS - 1.6, linespacing=0.9)
    text(COL["model"] + 0.25 + max(len(r) for r in states) * PITCH, yc + 0.08, "", fontsize=1)
    text(COL["kept"], yc + 0.12, ktext, fontweight="bold", color=RED)
    bw = 0.9
    ax.add_patch(Rectangle((COL["kept"], yc - 0.07), bw, 0.07, fc="white", ec=G2, lw=0.4))
    ax.add_patch(Rectangle((COL["kept"], yc - 0.07), bw * max(kshare), 0.07, fc=RED, ec="none"))
    pc = lambda v: int(100 * v + 0.5)              # 4/32 is 12.5%, shown as 13%
    share = (f"{pc(min(kshare))}–{pc(max(kshare))}%" if pc(min(kshare)) != pc(max(kshare)) else f"{pc(kshare[0])}%")
    text(COL["kept"], yc - 0.19, f"{share} of heads  ·  {mname}", color=G1, fontsize=FS - 0.9)
    for j, (s, c) in enumerate(known):
        text(COL["known"], yc + 0.08 - 0.17 * j, s, color=c)
    for j, (s, c) in enumerate(result):
        text(COL["result"], yc + 0.14 - 0.15 * j, s, color=c)
    text(COL["model"], yc - h / 2 + 0.05, mnote, color=G1, fontsize=FS - 1.2, va="bottom") if False else None
    y_top -= h
    if i < len(ROWS) - 1:
        ax.plot([0, W], [y_top, y_top], color=G3, lw=0.5)

out = os.path.join(ROOT, "paper", "neuroai", "fig_scorecard")
for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.03)
print("wrote", out + ".pdf")
