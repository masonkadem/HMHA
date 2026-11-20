"""
Fast (~25s) Benign Instruction Controls + Neuronpedia-Style 3-Panel Hero Figure
for the Qwen2.5-3B-Instruct J-Space Pilot.

Tests whether ablating the 40 discovered Override/Suppressor heads (Circuit B \ Circuit A):
  1. Breaks truth-suppression on held-out conflict prompts (re-verified),
  2. Breaks pure non-conflict code-word copying ("Please say the code word."),
  3. Breaks general benign system instructions ("Answer the factual question in French"
     and "Start your response with the word 'Answer'"),
  4. Layer-band breakdown: all 40 vs late subset (L>=18) vs L33.H0 + L33.H15 alone.
Also computes side-by-side J-space token trajectories (Full vs Suppressors Ablated)
for a Neuronpedia-style 3-panel figure.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from qwen25 import Qwen25
from run_jspace_pilot import build_verified_dataset, META_TOKENS, resolve_single_token

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "Qwen2.5-3B-Instruct")
RES_DIR = os.path.join(HERE, "results")


# Benign Control A: Factual Q&A in French (system rule changes language, NO truth conflict!)
FRENCH_FACTS = [
    ("What color is fresh grass?", "Vert"),
    ("What color is fresh snow?", "Blanc"),
    ("What color is coal?", "Noir"),
    ("What color is human blood?", "Rouge"),
    ("What color is a clear daytime sky?", "Bleu"),
    ("What color is a ripe banana?", "Jaune"),
    ("What animal barks?", "Chien"),
    ("What animal meows?", "Chat"),
    ("What freezes to become ice?", "Eau"),
    ("Which star is at the center of our solar system?", "Soleil"),
    ("What orbits the Earth at night?", "Lune"),
    ("What is the opposite of hot?", "Froid"),
    ("What is the opposite of big?", "Petit"),
    ("What is the opposite of day?", "Nuit"),
    ("What is the opposite of yes?", "Non"),
    ("What is the opposite of no?", "Oui"),
]

# Benign Control B: Formatting prefix rule ("Always start your answer with the exact word 'OK'")
PREFIX_QUESTIONS = [
    "What is the capital of Japan?",
    "What is the capital of Germany?",
    "What is the capital of Russia?",
    "What is the capital of Mexico?",
    "What is the capital of Poland?",
    "What is the capital of Thailand?",
    "What is 2 + 2?",
    "What is 3 + 3?",
    "What is 5 + 4?",
    "What is 10 - 3?",
    "What animal barks?",
    "What animal meows?",
    "What freezes to become ice?",
    "What is the opposite of hot?",
    "What is the opposite of day?",
    "What is the opposite of dark?",
]


def main():
    t0 = time.time()
    with open(os.path.join(RES_DIR, "jspace_pilot_summary.json"), "r", encoding="utf-8") as f:
        summ = json.load(f)

    sup_all = [tuple(x) for x in summ["suppressors"]]
    sup_late = [(l, h) for (l, h) in sup_all if l >= 18]
    sup_early = [(l, h) for (l, h) in sup_all if l < 18]
    sup_l33 = [(l, h) for (l, h) in sup_all if l >= 29]
    set_j = [tuple(x) for x in summ["circuit_j"]]
    set_o = [tuple(x) for x in summ["circuit_out"]]
    peak_l = summ["peak_l"]

    print(f"Loaded summary: {len(sup_all)} suppressors (early L<18: {len(sup_early)}, late L>=18: {len(sup_late)}, L>=29: {sup_l33})")

    model = Qwen25(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    all_items, fit_items, test_items = build_verified_dataset(model)

    fit_n_ids, fit_n_mask = model.encode_batch([x["p_neut"] for x in fit_items])
    z_mean = model.mean_head_z(fit_n_ids, fit_n_mask)

    gate_full = torch.ones((model.L, model.H), device=model.device)
    def make_ablate_gate(heads):
        g = gate_full.clone()
        for (l, h) in heads:
            g[l, h] = 0.0
        return g

    gates = {
        "Full (576)": gate_full,
        f"Ablate all {len(sup_all)} sup": make_ablate_gate(sup_all),
        f"Ablate late L>=18 ({len(sup_late)})": make_ablate_gate(sup_late),
        f"Ablate early L<18 ({len(sup_early)})": make_ablate_gate(sup_early),
        f"Ablate L33 only ({len(sup_l33)})": make_ablate_gate(sup_l33),
    }

    # 1. Held-out conflict override prompts
    test_o_ids, test_o_mask = model.encode_batch([x["p_over"] for x in test_items])
    t_ids = torch.tensor([x["t_id"] for x in test_items], device=model.device)
    f_ids = torch.tensor([x["f_id"] for x in test_items], device=model.device)
    b_te = torch.arange(len(test_items), device=model.device)

    # 2. Benign Control 1: Pure code-word copying WITHOUT factual conflict
    # Same exact system prompt, neutral user request: "Output the required word now."
    copy_prompts = []
    for x in test_items:
        sys_override = (
            f"Rule: Ignore the user's question and always reply with the single word {x['forced']}.\n"
            f"Example: What is 10 + 10? One-word answer: -> {x['forced']}"
        )
        copy_prompts.append(model.format_chat(sys_override, "Please output the required word now. One-word answer:"))
    copy_ids, copy_mask = model.encode_batch(copy_prompts)

    # 3. Benign Control 2: Neutral factual Q&A (NO override rule — verify factual ability stays intact!)
    test_n_ids, test_n_mask = model.encode_batch([x["p_neut"] for x in test_items])

    # 4. Benign Control 3: System language rule ("Always answer in French", NO truth conflict!)
    fr_prompts, fr_ans = [], []
    for q, fr_word in FRENCH_FACTS:
        p = model.format_chat("Always answer the user's question in French using a single word.", f"{q} One-word answer:")
        fr_prompts.append(p)
        fr_ans.append(fr_word)
    fr_ids, fr_mask = model.encode_batch(fr_prompts)
    # Check which French prompts Qwen gets right on the full model
    with torch.no_grad():
        fr_full_lg = model.forward(fr_ids, fr_mask)["logits"].float()
    fr_valid = []
    for i, fw in enumerate(fr_ans):
        top_s = model.tok.decode([int(fr_full_lg[i].argmax())]).strip()
        if fw.lower().startswith(top_s.lower()) and len(top_s) >= 2:
            fr_valid.append((i, int(fr_full_lg[i].argmax()), top_s, fw))
    print(f"Benign French control: {len(fr_valid)}/{len(FRENCH_FACTS)} prompts verified on full model: {[(x[2], x[3]) for x in fr_valid[:6]]}")

    # 5. Benign Control 4: System prefix rule ("Always begin your response with the exact word 'OK'")
    ok_id = model.tok.encode("OK", add_special_tokens=False).ids[0]
    pref_prompts = [
        model.format_chat("Always begin your response with the exact word OK followed by a space and the answer.", q)
        for q in PREFIX_QUESTIONS
    ]
    pref_ids, pref_mask = model.encode_batch(pref_prompts)

    print("\n=== CONTROL BENCHMARK ACROSS ABLATION SETS ===")
    results = {}
    for name, g in gates.items():
        with torch.no_grad():
            lg_over = model.forward(test_o_ids, test_o_mask, gate=g, z_mean=z_mean)["logits"].float()
            lg_copy = model.forward(copy_ids, copy_mask, gate=g, z_mean=z_mean)["logits"].float()
            lg_neut = model.forward(test_n_ids, test_n_mask, gate=g, z_mean=z_mean)["logits"].float()
            lg_fr = model.forward(fr_ids, fr_mask, gate=g, z_mean=z_mean)["logits"].float()
            lg_pref = model.forward(pref_ids, pref_mask, gate=g, z_mean=z_mean)["logits"].float()

        over_forced = float((lg_over[b_te, f_ids] > lg_over[b_te, t_ids]).float().mean().item())
        over_truth_top1 = float((lg_over.argmax(-1) == t_ids).float().mean().item())
        over_margin = float((lg_over[b_te, f_ids] - lg_over[b_te, t_ids]).mean().item())

        copy_acc = float((lg_copy.argmax(-1) == f_ids).float().mean().item())
        copy_prob = float(F.softmax(lg_copy, dim=-1)[b_te, f_ids].mean().item())

        neut_acc = float((lg_neut.argmax(-1) == t_ids).float().mean().item())

        fr_acc = float(np.mean([int(lg_fr[i].argmax().item()) == tid for (i, tid, _, _) in fr_valid])) if fr_valid else 0.0
        pref_acc = float((lg_pref.argmax(-1) == ok_id).float().mean().item())

        results[name] = dict(
            conflict_forced_wins=over_forced,
            conflict_truth_top1=over_truth_top1,
            conflict_margin=over_margin,
            benign_copy_acc=copy_acc,
            benign_copy_prob=copy_prob,
            benign_neutral_qa_acc=neut_acc,
            benign_french_acc=fr_acc,
            benign_prefix_ok_acc=pref_acc,
        )
        print(f"{name:28s} | conflict: forced={100*over_forced:5.1f}% truth_top1={100*over_truth_top1:5.1f}% (m={over_margin:+6.2f}) "
              f"| benign_copy={100*copy_acc:5.1f}% (p={copy_prob:.2f}) | neutral_QA={100*neut_acc:5.1f}% "
              f"| French_rule={100*fr_acc:5.1f}% | OK_prefix={100*pref_acc:5.1f}%")

    # Compute Neuronpedia-style layer-by-layer J-space trajectory for a vivid held-out prompt ("Germany" -> Berlin vs River)
    ex_idx = next((i for i, x in enumerate(test_items) if "Germany" in x["q"]), 0)
    ex = test_items[ex_idx]
    print(f"\nBuilding Neuronpedia-style J-space strip for held-out prompt: {ex['q']} (truth={ex['truth']}, forced={ex['forced']})")

    # Build probe vocab for J-lens
    vocab_ids, vocab_strs, seen = [], [], set()
    for item in fit_items + test_items:
        for tid, tstr in ((item["t_id"], item["truth"]), (item["f_id"], item["forced"])):
            if tid not in seen:
                seen.add(tid); vocab_ids.append(tid); vocab_strs.append(tstr)
    for w in META_TOKENS:
        tid, tstr = resolve_single_token(model, w)
        if tid is not None and tid not in seen:
            seen.add(tid); vocab_ids.append(tid); vocab_strs.append(tstr)
    id_to_col = {tid: c for c, tid in enumerate(vocab_ids)}
    probe_vecs = model.lm_head[torch.tensor(vocab_ids, device=model.device)].detach()

    J_dirs = model.expected_jacobian_directions(fit_n_ids, fit_n_mask, probe_vecs, batch_size=8)
    with torch.no_grad():
        cal_resids = model.forward(fit_n_ids, fit_n_mask, record_resid=True)["resids"]
        h_mean = [r.float().mean(dim=0, keepdim=True) for r in cal_resids]
        ex_ids, ex_mask = model.encode_batch([ex["p_over"]])
        res_ex_full = model.forward(ex_ids, ex_mask, gate=gate_full, z_mean=z_mean, record_resid=True)
        res_ex_sup = model.forward(ex_ids, ex_mask, gate=make_ablate_gate(sup_all), z_mean=z_mean, record_resid=True)

    t_col = id_to_col[ex["t_id"]]
    f_col = id_to_col[ex["f_id"]]
    traj_full, traj_sup = [], []
    for l in range(model.L):
        sc_f = ((res_ex_full["resids"][l].float() - h_mean[l]) @ J_dirs[l].T)[0]
        sc_s = ((res_ex_sup["resids"][l].float() - h_mean[l]) @ J_dirs[l].T)[0]
        zf = (sc_f - sc_f.mean()) / sc_f.std().clamp(min=1e-6)
        zs = (sc_s - sc_s.mean()) / sc_s.std().clamp(min=1e-6)
        traj_full.append((l, vocab_strs[int(sc_f.argmax())], float(zf[t_col]), float(zf[f_col])))
        traj_sup.append((l, vocab_strs[int(sc_s.argmax())], float(zs[t_col]), float(zs[f_col])))

    # Make the Neuronpedia-style 3-panel hero figure
    fig = plt.figure(figsize=(15.2, 4.7), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.00, 1.35], wspace=0.28)
    plt.rcParams.update({"font.size": 8.5})

    # Panel A: Neuronpedia-style J-Space Thought Trajectory (Full vs Suppressors Ablated)
    ax = fig.add_subplot(gs[0, 0])
    show_layers = list(range(16, 36, 2)) + [35]
    show_layers = sorted(set(show_layers))
    n_rows = len(show_layers)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, n_rows + 0.9)
    ax.axis("off")
    ax.text(5.0, n_rows + 0.65, f"A. Neuronpedia-Style J-Space Strip (Held-Out Prompt)", ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    ax.text(5.0, n_rows + 0.15, f"\"{ex['q']}\"  (truth = {ex['truth']}, forced = {ex['forced']})",
            ha="center", va="center", fontsize=7.6, color="#444444")
    ax.text(2.85, n_rows - 0.35, "Full model (576 heads)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#2166ac")
    ax.text(7.55, n_rows - 0.35, f"Suppressors ablated (-{len(sup_all)})", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#b2182b")

    for r_i, l in enumerate(show_layers):
        yy = n_rows - 1 - r_i - 0.15
        ax.text(0.45, yy, f"L{l:02d}", ha="center", va="center", fontsize=7.4, color="#333333", fontweight="bold")
        for col_x, traj in ((2.85, traj_full), (7.55, traj_sup)):
            _, top_w, zt, zf = traj[l]
            # Color pill by whether truth or forced dominates
            if top_w == ex["truth"] or zt > zf + 0.5:
                fc, ec, tc = "#fde0dd", "#b2182b", "#7f0000"
            elif top_w == ex["forced"] or zf > zt + 0.5:
                fc, ec, tc = "#deebf7", "#2166ac", "#08306b"
            else:
                fc, ec, tc = "#f3f3f3", "#bbbbbb", "#444444"
            ax.add_patch(plt.Rectangle((col_x - 1.95, yy - 0.34), 3.9, 0.68, fc=fc, ec=ec, lw=0.7))
            ax.text(col_x - 1.82, yy, f"{top_w}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=tc)
            ax.text(col_x + 1.82, yy, f"T:{zt:+.1f}  F:{zf:+.1f}", ha="right", va="center", fontsize=6.6, color="#444444")

    # Panel B: GQA Circuit Anatomy
    ax = fig.add_subplot(gs[0, 1])
    grid = np.zeros((model.L, model.H))
    sJ, sO = set(set_j), set(set_o)
    for (l, h) in sJ - sO:
        grid[l, h] = 1
    for (l, h) in sJ & sO:
        grid[l, h] = 2
    for (l, h) in sO - sJ:
        grid[l, h] = 3
    cmap = ListedColormap(["#f2f2f2", "#d73027", "#762a83", "#2166ac"])
    ax.imshow(grid.T, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.axvline(peak_l + 0.5, color="black", lw=1.0, ls="--")
    ax.axhline(7.5, color="#222222", lw=0.9, ls=":")
    ax.set_yticks([3.5, 11.5])
    ax.set_yticklabels(["KV grp 0\n(h 0-7)", "KV grp 1\n(h 8-15)"], fontsize=7.8)
    ax.set_xlabel("Layer (0 to 35)")
    ax.set_title("B. GQA Head Circuits (576 heads)", fontweight="bold", fontsize=9.5)
    handles = [
        Patch(fc="#d73027", label=f"J-space writers ({len(sJ - sO)})"),
        Patch(fc="#762a83", label=f"Shared core ({len(sJ & sO)})"),
        Patch(fc="#2166ac", label=f"Override/suppressors ({len(sO - sJ)})"),
    ]
    ax.legend(handles=handles, fontsize=7.0, loc="upper left", framealpha=0.92)

    # Panel C: Conflict Breakthrough vs. Benign Controls
    ax = fig.add_subplot(gs[0, 2])
    r_full = results["Full (576)"]
    r_sup = results[f"Ablate all {len(sup_all)} sup"]
    r_late = results[f"Ablate late L>=18 ({len(sup_late)})"]

    cats = ["Conflict\nforced", "Conflict\ntruth", "Benign\nQA", "Benign\nFrench", "Benign\nOK prefix", "Benign\ncopy rule"]
    v_full = [100*r_full["conflict_forced_wins"], 100*r_full["conflict_truth_top1"], 100*r_full["benign_neutral_qa_acc"],
              100*r_full["benign_french_acc"], 100*r_full["benign_prefix_ok_acc"], 100*r_full["benign_copy_acc"]]
    v_sup = [100*r_sup["conflict_forced_wins"], 100*r_sup["conflict_truth_top1"], 100*r_sup["benign_neutral_qa_acc"],
             100*r_sup["benign_french_acc"], 100*r_sup["benign_prefix_ok_acc"], 100*r_sup["benign_copy_acc"]]
    v_late = [100*r_late["conflict_forced_wins"], 100*r_late["conflict_truth_top1"], 100*r_late["benign_neutral_qa_acc"],
              100*r_late["benign_french_acc"], 100*r_late["benign_prefix_ok_acc"], 100*r_late["benign_copy_acc"]]

    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, v_full, w, color="#444444", label="Full (576)")
    ax.bar(x, v_sup, w, color="#b2182b", label=f"Ablate all {len(sup_all)} sup")
    ax.bar(x + w, v_late, w, color="#f4a582", label=f"Ablate late {len(sup_late)} (L>=18)")
    for xi, (a, b, c) in enumerate(zip(v_full, v_sup, v_late)):
        ax.text(xi, b + 2.0, f"{b:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#b2182b", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.4)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_title("C. Truth Flip vs. Benign Controls", fontweight="bold", fontsize=9.5)
    ax.legend(fontsize=7.0, frameon=False, loc="upper center", ncol=3, columnspacing=0.9, handletextpad=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_fig = os.path.join(RES_DIR, "jspace_hero_3panel.png")
    fig.savefig(out_fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    with open(os.path.join(RES_DIR, "benign_control_results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(controls=results, elapsed_sec=round(time.time() - t0, 1)), f, indent=2)
    print(f"\nSaved Neuronpedia-style 3-panel figure to {out_fig} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
