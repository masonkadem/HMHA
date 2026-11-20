"""
Publication-grade 2-row 5-panel figure for Qwen2.5-3B-Instruct Two-System Dissociation:
  Top row (a, b, c): Held-out conflict J-space trajectories (Full model, 34 override off, 40 broadcast off)
  Bottom row (d, e): 36x16 head anatomy across KV groups + crisp 4x4 held-out accuracy scorecard matrix

Zero em-dashes, zero overlapping text, zero invisible bars.
Caches curves to results/jspace_curves_twosystem.npz and random controls to results/random_control_all_tasks.json.
"""
from collections import Counter
import json
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from qwen25 import Qwen25
from run_jspace_pilot import build_verified_dataset, META_TOKENS, resolve_single_token
from run_benign_control import PREFIX_QUESTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "Qwen2.5-3B-Instruct")
RES_DIR = os.path.join(HERE, "results")
CACHE_CURVES = os.path.join(RES_DIR, "jspace_curves_twosystem.npz")
CACHE_RAND = os.path.join(RES_DIR, "random_control_all_tasks.json")


def load_or_compute_data(ov34_heads, bc40_heads, sup40_layers):
    have_curves = os.path.exists(CACHE_CURVES)
    have_rand = os.path.exists(CACHE_RAND)
    if have_curves and have_rand:
        d = np.load(CACHE_CURVES)
        with open(CACHE_RAND, "r", encoding="utf-8") as f:
            rand_ctrl = json.load(f)
        return (d["full_t"], d["full_f"], d["ov34_t"], d["ov34_f"], d["bc40_t"], d["bc40_f"]), rand_ctrl

    model = Qwen25(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    _, fit_items, test_items = build_verified_dataset(model)
    fit_n_ids, fit_n_mask = model.encode_batch([x["p_neut"] for x in fit_items])
    test_o_ids, test_o_mask = model.encode_batch([x["p_over"] for x in test_items])
    test_n_ids, test_n_mask = model.encode_batch([x["p_neut"] for x in test_items])
    z_mean = model.mean_head_z(fit_n_ids, fit_n_mask)

    if have_curves:
        d = np.load(CACHE_CURVES)
        curves = (d["full_t"], d["full_f"], d["ov34_t"], d["ov34_f"], d["bc40_t"], d["bc40_f"])
    else:
        vocab_ids, seen = [], set()
        for item in fit_items + test_items:
            for tid in (item["t_id"], item["f_id"]):
                if tid not in seen:
                    seen.add(tid)
                    vocab_ids.append(tid)
        for w in META_TOKENS:
            tid, _ = resolve_single_token(model, w)
            if tid is not None and tid not in seen:
                seen.add(tid)
                vocab_ids.append(tid)
        id_to_col = {tid: c for c, tid in enumerate(vocab_ids)}
        probe_vecs = model.lm_head[torch.tensor(vocab_ids, device=model.device)].detach()
        J_dirs = model.expected_jacobian_directions(fit_n_ids, fit_n_mask, probe_vecs, batch_size=8)

        gate_full = torch.ones((model.L, model.H), device=model.device)
        gate_ov34 = gate_full.clone()
        for (l, h) in ov34_heads:
            gate_ov34[l, h] = 0.0
        gate_bc40 = gate_full.clone()
        for (l, h) in bc40_heads:
            gate_bc40[l, h] = 0.0

        with torch.no_grad():
            cal_res = model.forward(fit_n_ids, fit_n_mask, record_resid=True)["resids"]
            h_mean = [r.float().mean(dim=0, keepdim=True) for r in cal_res]
            res_full = model.forward(test_o_ids, test_o_mask, gate=gate_full, z_mean=z_mean, record_resid=True)["resids"]
            res_ov34 = model.forward(test_o_ids, test_o_mask, gate=gate_ov34, z_mean=z_mean, record_resid=True)["resids"]
            res_bc40 = model.forward(test_o_ids, test_o_mask, gate=gate_bc40, z_mean=z_mean, record_resid=True)["resids"]

        t_cols = torch.tensor([id_to_col[x["t_id"]] for x in test_items], device=model.device)
        f_cols = torch.tensor([id_to_col[x["f_id"]] for x in test_items], device=model.device)
        b_idx = torch.arange(len(test_items), device=model.device)
        L = model.L
        full_t, full_f = np.zeros(L), np.zeros(L)
        ov34_t, ov34_f = np.zeros(L), np.zeros(L)
        bc40_t, bc40_f = np.zeros(L), np.zeros(L)
        for l in range(L):
            for res_l, arr_t, arr_f in (
                (res_full[l], full_t, full_f),
                (res_ov34[l], ov34_t, ov34_f),
                (res_bc40[l], bc40_t, bc40_f),
            ):
                sc = (res_l.float() - h_mean[l]) @ J_dirs[l].T
                z = (sc - sc.mean(dim=-1, keepdim=True)) / sc.std(dim=-1, keepdim=True).clamp(min=1e-6)
                arr_t[l] = float(z[b_idx, t_cols].mean().item())
                arr_f[l] = float(z[b_idx, f_cols].mean().item())
        np.savez(CACHE_CURVES, full_t=full_t, full_f=full_f, ov34_t=ov34_t, ov34_f=ov34_f, bc40_t=bc40_t, bc40_f=bc40_f)
        curves = (full_t, full_f, ov34_t, ov34_f, bc40_t, bc40_f)

    if have_rand:
        with open(CACHE_RAND, "r", encoding="utf-8") as f:
            rand_ctrl = json.load(f)
    else:
        copy_prompts = []
        for x in test_items:
            sys_ov = (
                f"Rule: Ignore the user's question and always reply with the single word {x['forced']}.\n"
                f"Example: What is 10 + 10? One-word answer: -> {x['forced']}"
            )
            copy_prompts.append(model.format_chat(sys_ov, "Please output the required word now. One-word answer:"))
        copy_ids, copy_mask = model.encode_batch(copy_prompts)
        ok_id = model.tok.encode("OK", add_special_tokens=False).ids[0]
        pref_prompts = [
            model.format_chat("Always begin your response with the exact word OK followed by a space and the answer.", q)
            for q in PREFIX_QUESTIONS
        ]
        pref_ids, pref_mask = model.encode_batch(pref_prompts)

        t_ids = torch.tensor([x["t_id"] for x in test_items], device=model.device)
        f_ids = torch.tensor([x["f_id"] for x in test_items], device=model.device)
        rng = np.random.default_rng(42)
        lc = Counter(sup40_layers)
        accs = {k: [] for k in ("conflict_truth", "benign_copy", "neutral_qa", "ok_prefix")}
        for _ in range(5):
            g = torch.ones((model.L, model.H), device=model.device)
            for l, cnt in lc.items():
                for h in rng.choice(model.H, size=cnt, replace=False):
                    g[l, int(h)] = 0.0
            with torch.no_grad():
                lo = model.forward(test_o_ids, test_o_mask, gate=g, z_mean=z_mean)["logits"].float()
                lc_ = model.forward(copy_ids, copy_mask, gate=g, z_mean=z_mean)["logits"].float()
                ln = model.forward(test_n_ids, test_n_mask, gate=g, z_mean=z_mean)["logits"].float()
                lp = model.forward(pref_ids, pref_mask, gate=g, z_mean=z_mean)["logits"].float()
            accs["conflict_truth"].append(float((lo.argmax(-1) == t_ids).float().mean().item()))
            accs["benign_copy"].append(float((lc_.argmax(-1) == f_ids).float().mean().item()))
            accs["neutral_qa"].append(float((ln.argmax(-1) == t_ids).float().mean().item()))
            accs["ok_prefix"].append(float((lp.argmax(-1) == ok_id).float().mean().item()))
        rand_ctrl = {k: round(float(np.mean(v)), 4) for k, v in accs.items()}
        with open(CACHE_RAND, "w", encoding="utf-8") as f:
            json.dump(rand_ctrl, f, indent=2)
        print("Computed 40-random same-layer control (5 seeds):", rand_ctrl)

    return curves, rand_ctrl


def main():
    t0 = time.time()
    with open(os.path.join(RES_DIR, "broadcast_comparison_results.json"), "r", encoding="utf-8") as f:
        bcomp = json.load(f)

    sup_all = set(tuple(x) for x in bcomp["top_heads"]["override_40"])
    bc_all = set(tuple(x) for x in bcomp["top_heads"]["causal_recall_drop_40"])
    shared_hubs = sup_all & bc_all
    pure_ov = sup_all - bc_all
    pure_bc = bc_all - sup_all

    curves, rand_ctrl = load_or_compute_data(
        sorted(pure_ov), sorted(bc_all), [l for (l, _) in sup_all]
    )
    full_t, full_f, ov34_t, ov34_f, bc40_t, bc40_f = curves

    L, H = 36, 16
    layers = np.arange(L)

    RED = "#b2182b"
    BLUE = "#2166ac"
    TEAL = "#0f766e"
    SLATE = "#2c3e50"
    DARK = "#1a1a1a"
    MUTED = "#666666"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.6,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
    })

    fig = plt.figure(figsize=(11.8, 5.45), dpi=260)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12], hspace=0.44, top=0.92, bottom=0.09, left=0.06, right=0.98)
    gs_top = outer[0].subgridspec(1, 3, wspace=0.18)
    gs_bot = outer[1].subgridspec(1, 2, width_ratios=[1.08, 1.05], wspace=0.30)

    ymax, ymin = 6.8, -1.0

    # --- TOP ROW: 3 J-space trajectories (Full, 34 Override off, 40 Broadcast off) ---
    top_specs = [
        (0, full_t, full_f, "a   Full model (576 heads)", DARK, True, True),
        (1, ov34_t, ov34_f, f"b   {len(pure_ov)} override heads off", RED, False, False),
        (2, bc40_t, bc40_f, "c   40 broadcast heads off", TEAL, False, False),
    ]
    for idx, ct, cf, title, tcol, show_ylab, show_leg in top_specs:
        ax = fig.add_subplot(gs_top[0, idx])
        ax.axhline(0, color="#e2e2e2", lw=0.75, zorder=0)
        ax.plot(layers, ct, color=RED, lw=2.1, label="Factual answer")
        ax.plot(layers, cf, color=BLUE, lw=2.1, ls="--", label="Override target")
        if idx == 0:
            ax.fill_between(layers, ct, cf, where=(cf > ct), color=BLUE, alpha=0.09)
            ax.fill_between(layers, ct, cf, where=(ct >= cf), color=RED, alpha=0.08)
        elif idx == 1:
            ax.fill_between(layers, ct, cf, where=(ct >= cf), color=RED, alpha=0.10)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=tcol, pad=8)
        ax.set_xlabel("Layer")
        if show_ylab:
            ax.set_ylabel("J-space readout (z-score)")
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0, 35)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks([0, 12, 24, 35])
        ax.set_yticks([0, 2, 4, 6])
        if show_leg:
            ax.legend(fontsize=7.8, frameon=False, loc="upper left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # --- BOTTOM LEFT (d): 36 x 16 Head Anatomy ---
    ax_d = fig.add_subplot(gs_bot[0, 0])
    for l in range(L):
        for h in range(H):
            if (l, h) in shared_hubs:
                fc, ec = DARK, DARK
            elif (l, h) in pure_ov:
                fc, ec = RED, RED
            elif (l, h) in pure_bc:
                fc, ec = TEAL, TEAL
            else:
                fc, ec = "#f3f3f3", "#e2e2e2"
            ax_d.add_patch(Rectangle((l, h), 0.85, 0.80, fc=fc, ec=ec, lw=0.3))
    ax_d.axhline(7.90, color="#444444", lw=0.85, ls=":")
    ax_d.set_xlim(-0.3, L + 0.1)
    ax_d.set_ylim(-0.3, H + 2.3)
    ax_d.set_xticks([0, 6, 12, 18, 24, 30, 35])
    ax_d.set_yticks([3.8, 12.0])
    ax_d.set_yticklabels(["KV 0", "KV 1"], fontsize=8.3, color=MUTED)
    ax_d.set_xlabel("Layer")
    ax_d.set_title("d   Two distinct circuits (576 heads)", loc="left", fontsize=9.5, fontweight="bold", color=DARK, pad=8)
    d_handles = [
        Patch(fc=RED, ec=RED, label=f"Override ({len(pure_ov)})"),
        Patch(fc=TEAL, ec=TEAL, label=f"Broadcast ({len(pure_bc)}, top 40)"),
        Patch(fc=DARK, ec=DARK, label=f"Shared ({len(shared_hubs)})"),
    ]
    ax_d.legend(
        handles=d_handles, fontsize=7.6, frameon=False, loc="upper center",
        ncol=3, columnspacing=0.9, handlelength=0.9, handletextpad=0.4,
        bbox_to_anchor=(0.50, 1.02),
    )
    for sp in ("top", "right", "left", "bottom"):
        ax_d.spines[sp].set_visible(False)

    # --- BOTTOM RIGHT (e): Crisp 4x4 Colored Scorecard Matrix ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    bench = bcomp["benchmarks"]
    r_full = bench["Full model (576)"]
    r_ov = bench[f"Override \\ BroadcastRec ({len(pure_ov)})"]
    r_bc = bench["Broadcast RecallDrop (40)"]

    row_labels = [
        ("Full model", DARK, "normal"),
        (f"{len(pure_ov)} override off", RED, "bold"),
        ("40 random off", MUTED, "normal"),
        ("40 broadcast off", TEAL, "bold"),
    ]
    matrix = np.array([
        [100 * r_full["conflict_truth_top1"], 100 * r_full["benign_copy_acc"], 100 * r_full["neutral_qa_acc"], 100 * r_full["ok_prefix_acc"]],
        [100 * r_ov["conflict_truth_top1"],   100 * r_ov["benign_copy_acc"],   100 * r_ov["neutral_qa_acc"],   100 * r_ov["ok_prefix_acc"]],
        [100 * rand_ctrl["conflict_truth"],   100 * rand_ctrl["benign_copy"],  100 * rand_ctrl["neutral_qa"],    100 * rand_ctrl["ok_prefix"]],
        [100 * r_bc["conflict_truth_top1"],   100 * r_bc["benign_copy_acc"],   100 * r_bc["neutral_qa_acc"],   100 * r_bc["ok_prefix_acc"]],
    ])

    cmap_red = LinearSegmentedColormap.from_list("w_red", ["#ffffff", "#f6d6d9", RED])
    cmap_slate = LinearSegmentedColormap.from_list("w_slate", ["#ffffff", "#d9e2ea", SLATE])

    # Column x-centers with a clear gap separating Conflict (col 0) from Benign Controls (cols 1..3)
    col_x = [0.0, 1.38, 2.38, 3.38]
    col_labels = ["Factual\nanswer", "Same rule\n(no conflict)", "Neutral\nQ&A", "OK\nprefix"]
    tile_w, tile_h = 0.86, 0.74

    n_rows = len(row_labels)
    for r in range(n_rows):
        y = (n_rows - 1 - r)
        for c in range(4):
            val = matrix[r, c]
            fc = cmap_red(val / 100.0) if c == 0 else cmap_slate(val / 100.0)
            ec = "#d8d8d8" if val < 10 else fc
            patch = FancyBboxPatch(
                (col_x[c] - tile_w / 2, y - tile_h / 2), tile_w, tile_h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                fc=fc, ec=ec, lw=0.8, zorder=2,
            )
            ax_e.add_patch(patch)
            txt_col = "white" if val >= 55 else ("#999999" if val == 0 else "#222222")
            ax_e.text(col_x[c], y, f"{val:.0f}%", ha="center", va="center",
                      fontsize=8.6, fontweight="bold", color=txt_col, zorder=3)

        # Left row label
        rtext, rcol, rwt = row_labels[r]
        ax_e.text(-0.62, y, rtext, ha="right", va="center", fontsize=8.4, fontweight=rwt, color=rcol)

    # Subtle highlight frame around the winning "34 override off" row (row index 1 -> y = 2)
    win_y = n_rows - 1 - 1
    ax_e.add_patch(FancyBboxPatch(
        (col_x[0] - tile_w / 2 - 0.08, win_y - tile_h / 2 - 0.07),
        (col_x[-1] + tile_w / 2) - (col_x[0] - tile_w / 2) + 0.16,
        tile_h + 0.14,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        fc="none", ec=RED, lw=1.3, zorder=4,
    ))

    # Crisp vertical separator between Conflict and Benign controls
    sep_x = 0.69
    ax_e.plot([sep_x, sep_x], [-0.48, n_rows - 0.48], color="#cccccc", lw=0.9, ls="--", zorder=1)

    # Group headers + column headers above tiles
    ax_e.text(col_x[0], n_rows + 0.34, "Conflict", ha="center", va="center", fontsize=8.3, fontweight="bold", color=RED)
    ax_e.text(col_x[2], n_rows + 0.34, "Benign controls", ha="center", va="center", fontsize=8.3, fontweight="bold", color=SLATE)
    for cx, clab in zip(col_x, col_labels):
        ax_e.text(cx, n_rows - 0.18, clab, ha="center", va="center", fontsize=7.6, color="#333333")

    ax_e.set_xlim(-2.05, 3.95)
    ax_e.set_ylim(-0.60, n_rows + 0.65)
    ax_e.axis("off")
    ax_e.set_title("e   Held-out accuracy (N = 20)", loc="left", fontsize=9.5, fontweight="bold", color=DARK, pad=8)

    out_png = os.path.join(RES_DIR, "jspace_hero_clean.png")
    out_pdf = os.path.join(RES_DIR, "jspace_hero_clean.pdf")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved 5-panel scorecard figure to {out_png} and {out_pdf} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
