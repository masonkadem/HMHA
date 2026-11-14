"""One-figure overview of the project on a common grid, built from figure files drawn by the project's own scripts
(no data is redrawn here). Columns line up across rows: task, model, then results.
  row 1  retrieval task, one-layer model (figure_setup.py --ab), heads closing, upkeep, backups (figure_neuroai.py --dfg)
  row 2  induction task, two-layer model, closes to 2 + 1 (fig_circuits_v9 top), minimal circuit (fig_induction c)
  row 3  IOI task (figure_ioi_task.py), kept heads on the hand-mapped circuit, held-out results (fig_circuits_v9 bottom)
Panels are cut from the vector PDFs, scaled to their cells and relettered a, b, c, ... in reading order.

  python experiments/figure_setup.py --ab ; python experiments/figure_neuroai.py --dfg ;
  python experiments/figure_induction.py ; python experiments/figure_ioi_task.py
  python experiments/figure_glance.py  ->  figures/fig_glance.pdf (and .png)
"""
import os
import pymupdf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
W = 10.0 * 72                                      # page width, points (an overview for slides and posters)
GAP_X, GAP_Y = 10, 12
N_COLS = 5


def letters(page):
    """Bold one-letter panel labels, as a list of (letter, x0, y0, x1, y1, size)."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                t = s["text"].strip()
                if len(t) == 1 and t.isalpha() and t.islower() and "Bold" in s["font"]:
                    out.append((t, *s["bbox"], s["size"]))
    return out


def left_of_label(page, text, after, fallback):
    """x where a panel begins: the left edge of its axis label `text` found right of x = after."""
    xs = [r.x0 for r in page.search_for(text) if r.x0 > after]
    return min(xs) - 2 if xs else fallback


def doc(path):
    return pymupdf.open(os.path.join(ROOT, path))


ab, dfg, circ, ind, ioi = (doc(p) for p in ("figures/fig_task_ab.pdf", "figures/fig_neuroai_dfg.pdf",
                                            "paper/neuroai/fig_circuits_v9.pdf", "figures/fig_induction.pdf",
                                            "figures/fig_ioi_task.pdf"))
pa, pd, pc, pi = ab[0], dfg[0], circ[0], ind[0]
La, Ld, Lc, Li = ({l[0]: l[1:] for l in letters(p)} for p in (pa, pd, pc, pi))
R = pymupdf.Rect
hk = sorted(r.x0 for r in pd.search_for("heads kept"))
f0, g0 = (hk[0] - 2, hk[1] - 2) if len(hk) >= 2 else (Ld["f"][0] - 30, Ld["g"][0] - 30)
c0 = left_of_label(pc, "open heads", Lc["b"][0] + 40, Lc["c"][0] - 30)
ic0 = left_of_label(pi, "final loss", Li["b"][0] + 40, Li["c"][0] - 30)
dy = Lc["d"][1] - 4                                          # where the GPT-2 row starts in fig_circuits_v9

# (document, clip, first column, number of columns spanned)
GRID = [
    [(ab, R(0, 0, La["b"][0] - 3, pa.rect.height), 0, 1), (ab, R(La["b"][0] - 3, 0, pa.rect.width, pa.rect.height), 1, 1),
     (dfg, R(0, 0, f0, pd.rect.height), 2, 1), (dfg, R(f0, 0, g0, pd.rect.height), 3, 1),
     (dfg, R(g0, 0, pd.rect.width, pd.rect.height), 4, 1)],
    [(circ, R(0, 0, Lc["b"][0] - 3, dy), 0, 1), (circ, R(Lc["b"][0] - 3, 0, c0, dy), 1, 1),
     (circ, R(c0, 0, pc.rect.width, dy), 2, 1), (ind, R(ic0, 0, pi.rect.width, pi.rect.height), 3, 2)],
    [(ioi, ioi[0].rect, 0, 1), (circ, R(0, dy, Lc["e"][0] - 3, pc.rect.height), 1, 3),
     (circ, R(Lc["e"][0] - 3, dy, pc.rect.width, pc.rect.height), 4, 1)],
]

# column widths in source units: each column as wide as its widest single-column panel, widened where a
# spanning panel needs more; then one scale for every panel, so all text keeps the same size
col = [0.0] * N_COLS
for row in GRID:
    for _, clip, c, span in row:
        if span == 1:
            col[c] = max(col[c], clip.width)
for row in GRID:
    for _, clip, c, span in row:
        if span > 1 and sum(col[c:c + span]) < clip.width:
            col[c + span - 1] += clip.width - sum(col[c:c + span])
scale = (W - GAP_X * (N_COLS - 1)) / sum(col)
col_x = [scale * sum(col[:i]) + GAP_X * i for i in range(N_COLS)]
layout, y = [], 0
for row in GRID:
    placed = [(d, clip, R(col_x[c], y, col_x[c] + clip.width * scale, y + clip.height * scale)) for d, clip, c, _ in row]
    layout += placed
    y += max(r.height for _, _, r in placed) + GAP_Y

out = pymupdf.open()
page = out.new_page(width=W, height=y - GAP_Y)
for d, clip, rect in layout:
    page.show_pdf_page(rect, d, 0, clip=clip)

old = sorted((l[1:] for l in letters(page)), key=lambda v: (round(v[1] / 60), v[0]))
for x0, y0, x1, y1, _ in old:
    page.add_redact_annot(R(x0, y0, x1, y1), fill=(1, 1, 1))
page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
for i, (x0, y0, x1, y1, size) in enumerate(old):
    page.insert_text((x0, y1 - 0.18 * (y1 - y0)), "abcdefghijklmnop"[i], fontname="hebo", fontsize=size)

dst = os.path.join(ROOT, "figures", "fig_glance")
out.save(dst + ".pdf")
page.get_pixmap(dpi=300).save(dst + ".png")
print("wrote", dst + ".pdf", "| panels:", len(old), "| size (in):", round(W / 72, 2), "x", round((y - GAP_Y) / 72, 2),
      "| cuts:", round(f0), round(g0), round(c0), round(ic0))
