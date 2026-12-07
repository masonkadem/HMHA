"""One schematic for explaining the paper: the loop shared by every task (top), then one row per task with the
same columns, so the differences stand out: input -> model -> output -> loss -> how a head is switched off and
how the others compensate -> result.

  python experiments/figure_task_schematics.py   ->  figures/task_schematics.png / .pdf
"""
import math
import os
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, LINE = "#1b1b1b", "#666666", "#b9b9b9"
HEAD_FILL, HEAD_EDGE = "#dce6f0", "#4a6a8a"
HILITE, TARGET, COPY2 = "#3d3d3d", "#c0262d", "#fbe7a8"
BOX = {"train": "#eef4ea", "frozen": "#f1f1f1"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "savefig.dpi": 220})

W = 36.0
COLS = {"task": (0.3, 3.7), "input": (4.0, 10.4), "model": (10.7, 17.3), "output": (17.6, 21.6),
        "loss": (21.9, 25.9), "off": (26.2, 31.5), "result": (31.8, 35.7)}
HEADERS = {"task": "Task", "input": "Input", "model": "Model  (□ = one head with its valve g)",
           "output": "Output  (target)", "loss": "Loss  ·  upkeep π", "off": "Head off  ·  how others compensate",
           "result": "Result"}
RH, TOP_LOOP, HEADER = 5.0, 5.0, 1.0
H = 1.3 + TOP_LOOP + HEADER + 5 * RH + 0.4


def box(ax, x0, y0, x1, y1, fc, ec=LINE, lw=0.9, r=0.18):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def text(ax, x, y, s, fs=9.5, color=INK, width=None, ha="left", va="top", weight="normal", style="normal"):
    if width:
        s = "\n".join(textwrap.fill(p, width) for p in s.split("\n"))
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, style=style, linespacing=1.3)


def strip(ax, x, y, cells, cell=0.42, fills=None, fs=8):
    """A row of token cells, top-left at (x, y)."""
    for i, c in enumerate(cells):
        fc = (fills or {}).get(i, "white")
        ax.add_patch(Rectangle((x + i * cell, y - cell), cell, cell, fc=fc, ec="#888888", lw=0.6))
        if c:
            ax.text(x + (i + 0.5) * cell, y - cell / 2, c, fontsize=fs, ha="center", va="center",
                    color="white" if fc == HILITE else INK)


def model_grid(ax, x0, y0, x1, y1, layers, heads, mlp, title):
    """Layers as rows of head squares, layer 1 at the bottom (the residual stream flows up)."""
    text(ax, (x0 + x1) / 2, y1 - 0.15, title, fs=9.5, ha="center")
    per_row = min(heads, 16)
    sub = math.ceil(heads / per_row)
    rows = layers * sub
    aw, ah = (x1 - x0) - 1.6 - (0.9 if mlp else 0), (y1 - y0) - 1.0
    cell = min(aw / per_row, ah / (rows + (layers - 1) * 0.35), 0.42)
    gw = per_row * cell
    gx = x0 + 0.9 + (aw - gw) / 2
    gap = cell * 0.35
    total_h = rows * cell + (layers - 1) * gap
    base = y0 + 0.25 + (ah - total_h) / 2
    for l in range(layers):
        ly = base + l * (sub * cell + gap)
        for s in range(sub):
            for j in range(per_row):
                ax.add_patch(Rectangle((gx + j * cell, ly + s * cell), cell * 0.86, cell * 0.86,
                                       fc=HEAD_FILL, ec=HEAD_EDGE, lw=0.5))
        if layers <= 4 or l in (0, layers - 1):
            ax.text(gx - 0.15, ly + sub * cell / 2, f"L{l + 1}", fontsize=7.5, color=MUTED, ha="right", va="center")
        if mlp:
            ax.add_patch(Rectangle((gx + gw + 0.15, ly), 0.6, sub * cell * 0.86, fc="#eeeeee", ec="#999999", lw=0.5))
    if mlp:
        ax.text(gx + gw + 0.45, base - 0.08, "MLP", fontsize=7, color=MUTED, ha="center", va="top")
    ax.annotate("", xy=(gx - 0.55, base + total_h), xytext=(gx - 0.55, base),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=8))


TASKS = [
    dict(name="Retrieval\nbenchmark", kind="train", sub="ours · answer known: R heads",
         inp="Memory of 16 slots, each a random item. A query names a slot p; return the items R fixed steps after p.",
         model=(1, 32, False, "1 attention layer · 32 heads"),
         out="The R items after p\n(R × 16 numbers)",
         loss="Mean squared error\n\nπ = 3% of L_triv\n(L_triv: predict the mean)",
         off="Valve g = 0.\nExact least-squares re-fit of the read-out (one matrix inverse).",
         res="Exactly R heads\n29 of 30 runs,\ntask stayed solved"),
    dict(name="Induction", kind="train", sub="answer known: prev-token + induction head",
         inp="40 tokens from a vocabulary of 64. A random segment appears, then repeats.",
         model=(2, 8, False, "2 attention layers · 8 + 8 heads"),
         out="Next token in the\n2nd copy:  A → B",
         loss="Cross-entropy on the\n7 copied positions\n\nπ = 3% of L_triv\n(L_triv = ln 64)",
         off="Valve g = 0, rerun the model.\nRe-fit a linear read-out on the final residual stream.",
         res="2 + 1 heads\n10 of 10 runs\n(1 extra = backup)"),
    dict(name="Character\nlanguage model", kind="train", sub="tiny Shakespeare · answer unknown",
         inp="128 characters of Shakespeare:\n“To be, or not to b”",
         model=(4, 8, True, "4 layers · 8 heads each + MLPs"),
         out="Next character:\n“e”",
         loss="Cross-entropy\n(nats per character)\n\nπ = 1% of L_triv\n(L_triv: letter frequencies)",
         off="Valve g = 0, rerun the model.\nRe-fit a linear read-out to the current logits.",
         res="15–17 of 32 heads\nsame best loss\n(≈ 1.58 nats/char)"),
    dict(name="GPT-2 small\nIOI", kind="frozen", sub="frozen · circuit mapped by hand (Wang et al.)",
         inp="“When Mary and John went to the store, John gave a drink to”",
         model=(12, 12, True, "12 layers · 12 heads = 144 · frozen"),
         out="“ Mary”\n(not “ John”)",
         loss="Cross-entropy of “ Mary”\n\nπ = 1% of the gap between all heads off and all on",
         off="Head outputs its mean on 3-name prompts (no repeated name).\nNo re-fit: re-value after every closure.",
         res="20–21 heads, ≥ 98%\n19 in the published\n26-head circuit"),
    dict(name="GPT-2 small\ngreater-than", kind="frozen", sub="frozen · circuit mapped by hand (Hanna et al.)",
         inp="“The war lasted from the year 1732 to the year 17”",
         model=(12, 12, True, "12 layers · 12 heads = 144 · frozen"),
         out="A year after 32:\n33 … 99",
         loss="−log P(year > 32)\nover the 100 two-digit years\n\nπ = 1% of the gap",
         off="Head outputs its mean on prompts with the year 01.\nNo re-fit: re-value after every closure.",
         res="6 heads, 99–100%\n5 of the 7 published\ncircuit heads"),
]


def loop(ax, ytop):
    text(ax, 0.3, ytop, "The loop, the same for every task (Algorithm 1)", fs=13, weight="bold")
    y0, y1 = ytop - 3.2, ytop - 0.8
    steps = [("1  Train", "one gradient step on all weights;\neach head's output × its valve g"),
             ("2  Value every open head", "v_h = how much the loss rises without h,\nwhen the other heads may compensate"),
             ("3  Decide", "close the lowest head if v_h < π (upkeep)\nreopen the best closed head if gain > 2π"),
             ("4  Fade", "a closed head's valve falls 1 → 0\nover 100 steps, so the others take over")]
    bw, gap = 6.9, 1.1
    xs = [0.6 + i * (bw + gap) for i in range(4)]
    for i, (x, (t, d)) in enumerate(zip(xs, steps)):
        box(ax, x, y0, x + bw, y1, "#ffffff", ec="#888888", lw=1.0)
        text(ax, x + 0.3, y1 - 0.3, t, fs=11, weight="bold")
        text(ax, x + 0.3, y1 - 1.15, d, fs=9.5, color="#333333")
        if i < 3:
            arrow(ax, x + bw + 0.1, (y0 + y1) / 2, x + bw + gap - 0.1, (y0 + y1) / 2)
    yb = y0 - 0.45
    ax.plot([xs[3] + bw / 2, xs[3] + bw / 2, xs[0] + bw / 2], [y0, yb, yb], color=INK, lw=1.1)
    arrow(ax, xs[0] + bw / 2, yb, xs[0] + bw / 2, y0 - 0.02)
    text(ax, xs[0] + bw / 2 + 0.3, yb - 0.15, "step 1 every training step;  steps 2–3 every 25 steps after a warm-up;  "
         "GPT-2 is frozen, so there steps 2–3 simply repeat until nothing changes", fs=9, color=MUTED)
    text(ax, xs[3] + bw + 0.35, y1 - 0.05, "stops when every\nopen head is worth\nmore than its upkeep:\n"
         "loss + π · (#heads)\ncan't go lower", fs=9, color=TARGET)


def main():
    fig = plt.figure(figsize=(W * 0.45, H * 0.45))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    text(ax, W / 2, H - 0.3, "Self-sizing transformers: how each task works", fs=17, ha="center")
    loop(ax, H - 1.4)

    yh = H - 1.3 - TOP_LOOP
    for k, (x0, x1) in COLS.items():
        text(ax, x0 + 0.1, yh, HEADERS[k], fs=10, color=MUTED, weight="bold")
    ax.plot([0.3, W - 0.3], [yh - 0.55, yh - 0.55], color=LINE, lw=0.8)

    for r, t in enumerate(TASKS):
        top = yh - HEADER - r * RH
        y0, y1 = top - RH + 0.3, top
        mid = (y0 + y1) / 2
        x0, x1 = COLS["task"]
        box(ax, x0, y0, x1, y1, BOX[t["kind"]], ec="none")
        text(ax, x0 + 0.2, y1 - 0.25, t["name"], fs=12, weight="bold")
        text(ax, x0 + 0.2, y1 - 1.75, ("trained with the rule\n" if t["kind"] == "train" else "") + t["sub"],
             fs=8.5, color=MUTED, width=24)
        for k in ("input", "model", "output", "loss", "off", "result"):
            a, b = COLS[k]
            box(ax, a, y0, b, y1, "#ffffff" if k != "result" else "#fff4f4",
                ec=LINE if k != "result" else "#e3b0b0")
        # input
        a, b = COLS["input"]
        if r == 0:
            text(ax, a + 0.25, y1 - 0.25, t["inp"], fs=9.5, width=46)
            fills = {3: HILITE, 4: TARGET, 7: TARGET, 10: TARGET, 13: TARGET}
            strip(ax, a + 0.35, y0 + 1.5, [""] * 3 + ["p"] + [""] * 12, cell=0.36, fills=fills)
            text(ax, a + 0.35, y0 + 0.85, "■ dark: slot p     ■ red: the R = 4 items to return", fs=8, color=MUTED)
        elif r == 1:
            text(ax, a + 0.25, y1 - 0.25, t["inp"], fs=9.5, width=46)
            toks = ["x", "q", "A", "B", "C", "D", "m", "k", "A", "B", "C", "D"]
            strip(ax, a + 0.35, y0 + 1.6, toks, cell=0.48, fills={i: COPY2 for i in range(8, 12)}, fs=9)
            text(ax, a + 0.35, y0 + 0.85, "yellow: 2nd copy, where the next token is known", fs=8, color=MUTED)
        else:
            text(ax, a + 0.25, y1 - 0.25, t["inp"], fs=10.5, width=36)
        # model
        a, b = COLS["model"]
        model_grid(ax, a, y0, b, y1, *t["model"])
        # the rest
        text(ax, COLS["output"][0] + 0.25, y1 - 0.25, t["out"], fs=10.5, width=26)
        text(ax, COLS["loss"][0] + 0.25, y1 - 0.25, t["loss"], fs=9.5, width=26)
        text(ax, COLS["off"][0] + 0.25, y1 - 0.25, t["off"], fs=9.5, width=38)
        text(ax, COLS["result"][0] + 0.25, y1 - 0.25, t["res"], fs=10.5, color=TARGET, width=24, weight="bold")
        for k1, k2 in (("input", "model"), ("model", "output"), ("output", "loss")):
            arrow(ax, COLS[k1][1] + 0.02, mid, COLS[k2][0] - 0.02, mid, color=MUTED, lw=0.9)

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"task_schematics.{ext}"), facecolor="white")
    print("wrote figures/task_schematics.png / .pdf")


if __name__ == "__main__":
    main()
