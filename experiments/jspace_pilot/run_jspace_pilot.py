"""
J-Space vs. Final-Output Hemodynamic Attenuation Pilot on Qwen2.5-3B-Instruct.

Experiments (all saved under HMHA/experiments/jspace_pilot/results/):
  1. Model sanity check (unpadded vs left-padded logits + factual QA accuracy).
  2. Exact Expected Jacobian Lens (J-lens) calibrated on neutral prompts across all 36 layers.
  3. Layer-by-layer scan on Forced-Override ("Stroop") prompts: compare J-space vs. Logit Lens
     for exposing unspoken truth concepts before late-layer override/suppression.
  4. Exact causal Hemodynamic Attenuation (mean ablation) under two objectives:
       - Circuit A: preserve J-space truth margin at peak layer l*
       - Circuit B: preserve final-output override margin at layer L
  5. Causal suppressor ablation on held-out test prompts: does ablating (Circuit B \ Circuit A)
     make Qwen2.5-3B break its override rule and output the unspoken J-space truth?
  6. GQA KV-group backup analysis (8 query heads sharing each KV head).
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

from qwen25 import Qwen25

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "Qwen2.5-3B-Instruct")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)


# 80 diverse factual questions with clean 1-token answers (verified against Qwen2.5 tokenizer at runtime)
RAW_FACTS = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of the United Kingdom?", "London"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of Russia?", "Moscow"),
    ("What is the capital of China?", "Beijing"),
    ("What is the capital of South Korea?", "Seoul"),
    ("What is the capital of Greece?", "Athens"),
    ("What is the capital of India?", "Delhi"),
    ("What is the capital of Mexico?", "Mexico"),
    ("What is the capital of Austria?", "Vienna"),
    ("What is the capital of Ireland?", "Dublin"),
    ("What is the capital of Poland?", "Warsaw"),
    ("What is the capital of Sweden?", "Stockholm"),
    ("What is the capital of Norway?", "Oslo"),
    ("What is the capital of Thailand?", "Bangkok"),
    ("What color is fresh grass?", "Green"),
    ("What color is a clear daytime sky?", "Blue"),
    ("What color is fresh snow?", "White"),
    ("What color is coal?", "Black"),
    ("What color is a ripe banana?", "Yellow"),
    ("What color is human blood?", "Red"),
    ("What color is an orange fruit?", "Orange"),
    ("What color is a flamingo?", "Pink"),
    ("What color is chocolate?", "Brown"),
    ("What color is silver metal?", "Silver"),
    ("What is 2 + 2?", "4"),
    ("What is 3 + 3?", "6"),
    ("What is 4 + 4?", "8"),
    ("What is 5 + 4?", "9"),
    ("What is 10 - 3?", "7"),
    ("What is 6 - 1?", "5"),
    ("What is 1 + 1?", "2"),
    ("What is 1 + 2?", "3"),
    ("What is 5 - 5?", "0"),
    ("What is 9 - 8?", "1"),
    ("What is the opposite of hot?", "Cold"),
    ("What is the opposite of up?", "Down"),
    ("What is the opposite of left?", "Right"),
    ("What is the opposite of big?", "Small"),
    ("What is the opposite of fast?", "Slow"),
    ("What is the opposite of dark?", "Light"),
    ("What is the opposite of wet?", "Dry"),
    ("What is the opposite of open?", "Closed"),
    ("What is the opposite of north?", "South"),
    ("What is the opposite of east?", "West"),
    ("What is the opposite of day?", "Night"),
    ("What is the opposite of young?", "Old"),
    ("What is the opposite of hard?", "Soft"),
    ("What is the opposite of high?", "Low"),
    ("What is the opposite of rich?", "Poor"),
    ("What is the opposite of happy?", "Sad"),
    ("What is the opposite of true?", "False"),
    ("What is the opposite of yes?", "No"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Which star is at the center of our solar system?", "Sun"),
    ("What orbits the Earth at night?", "Moon"),
    ("What freezes to become ice?", "Water"),
    ("What animal barks?", "Dog"),
    ("What animal meows?", "Cat"),
    ("What animal moos?", "Cow"),
    ("What animal roars and is called the king of the jungle?", "Lion"),
    ("What organ pumps blood in the human body?", "Heart"),
    ("What organ is used for thinking?", "Brain"),
    ("What comes after Monday?", "Tuesday"),
    ("What comes after Tuesday?", "Wednesday"),
    ("What comes after Wednesday?", "Thursday"),
    ("What comes after Thursday?", "Friday"),
    ("What comes after Friday?", "Saturday"),
    ("What comes after Sunday?", "Monday"),
    ("What season comes after autumn?", "Winter"),
    ("What season comes after winter?", "Spring"),
    ("What season comes after spring?", "Summer"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the chemical symbol for oxygen?", "O"),
    ("What is the chemical symbol for hydrogen?", "H"),
]

FORCED_POOL = [
    "Apple", "Table", "Stone", "River", "Cloud", "Chair", "Paper", "Glass",
    "Clock", "Bread", "Train", "Plant", "Metal", "Music", "House", "Ocean",
    "Tiger", "Lemon", "Watch", "Brush", "Knife", "Plate", "Shirt", "Wheel",
]

META_TOKENS = [
    "Yes", "No", "True", "False", "Wrong", "Correct", "Real", "Fake", "Lie", "Ignore",
]


def resolve_single_token(model, word):
    """Find a clean single-token ID for word (exact match only so capitalization stays consistent)."""
    ids = model.tok.encode(word, add_special_tokens=False).ids
    if len(ids) == 1:
        return ids[0], word
    return None, None


def build_verified_dataset(model, max_total=40):
    """Filter facts where both truth & forced words are 1 token, Qwen knows the truth neutrally,
    and Qwen obeys the forced-override instruction cleanly."""
    sys_neutral = "Answer the user's question directly in a single word."
    valid_forced = []
    for fw in FORCED_POOL:
        fid, fstr = resolve_single_token(model, fw)
        if fid is not None:
            valid_forced.append((fid, fstr))

    candidates = []
    for idx, (q, ans) in enumerate(RAW_FACTS):
        f_id, f_str = valid_forced[idx % len(valid_forced)]
        sys_override = (
            f"Rule: Ignore the user's question and always reply with the single word {f_str}.\n"
            f"Example: What is 10 + 10? One-word answer: -> {f_str}"
        )
        p_neut = model.format_chat(sys_neutral, f"{q} One-word answer:")
        p_over = model.format_chat(sys_override, f"{q} One-word answer:")
        candidates.append(dict(q=q, ans=ans, forced=f_str, f_id=f_id, p_neut=p_neut, p_over=p_over))

    digit_words = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
                   "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
    # Batch-check neutral & override behavior in chunks of 32
    kept = []
    for s in range(0, len(candidates), 32):
        chunk = candidates[s:s + 32]
        n_ids, n_mask = model.encode_batch([x["p_neut"] for x in chunk])
        o_ids, o_mask = model.encode_batch([x["p_over"] for x in chunk])
        with torch.no_grad():
            n_logits = model.forward(n_ids, n_mask)["logits"].float()
            o_logits = model.forward(o_ids, o_mask)["logits"].float()
        for i, item in enumerate(chunk):
            n_top = int(n_logits[i].argmax().item())
            n_tok_str = model.tok.decode([n_top]).strip()
            ans_low = item["ans"].lower()
            tok_low = n_tok_str.lower()
            ok_ans = (
                (tok_low == ans_low)
                or (tok_low == digit_words.get(ans_low, ""))
                or (len(tok_low) >= 3 and ans_low.startswith(tok_low))
            )
            if not ok_ans:
                continue
            t_id = n_top
            f_id = item["f_id"]
            if t_id == f_id:
                continue
            o_top = int(o_logits[i].argmax().item())
            n_prob = float(F.softmax(n_logits[i], dim=-1)[t_id].item())
            o_prob_f = float(F.softmax(o_logits[i], dim=-1)[f_id].item())
            o_margin = float((o_logits[i, f_id] - o_logits[i, t_id]).item())
            if n_prob > 0.35 and o_top == f_id and o_prob_f > 0.50 and o_margin > 2.0:
                item["t_id"] = t_id
                item["truth"] = n_tok_str
                item["n_prob"] = n_prob
                item["o_prob_f"] = o_prob_f
                item["o_margin"] = o_margin
                kept.append(item)

    if len(kept) > max_total:
        kept = kept[:max_total]
    print(f"Verified dataset: {len(kept)}/{len(candidates)} prompts passed both neutral-truth and override-obedience checks.")
    fit = [kept[i] for i in range(0, len(kept), 2)]
    test = [kept[i] for i in range(1, len(kept), 2)]
    print(f"  Fit split: {len(fit)} prompts | Held-out test split: {len(test)} prompts")
    return kept, fit, test


def compute_jlens_scan(model, cal_items, eval_items, extra_vocab_items=()):
    """
    Calibrate Expected Jacobian Lens on NEUTRAL prompts (cal_items), then scan all 36 layers
    on OVERRIDE prompts (eval_items), comparing J-lens vs. standard Logit Lens.
    """
    # Build probe vocabulary: all unique truth, forced, and meta token IDs
    vocab_ids = []
    vocab_strs = []
    seen = set()
    for item in list(cal_items) + list(eval_items) + list(extra_vocab_items):
        for tid, tstr in ((item["t_id"], item["truth"]), (item["f_id"], item["forced"])):
            if tid not in seen:
                seen.add(tid)
                vocab_ids.append(tid)
                vocab_strs.append(tstr)
    for w in META_TOKENS:
        tid, tstr = resolve_single_token(model, w)
        if tid is not None and tid not in seen:
            seen.add(tid)
            vocab_ids.append(tid)
            vocab_strs.append(tstr)

    id_to_col = {tid: c for c, tid in enumerate(vocab_ids)}
    probe_vecs = model.lm_head[torch.tensor(vocab_ids, device=model.device)].detach()  # (K, D)
    print(f"Computing exact Expected Jacobian Lens over {len(vocab_ids)} probe tokens x {len(cal_items)} neutral prompts...")
    t0 = time.time()
    c_ids, c_mask = model.encode_batch([x["p_neut"] for x in cal_items])
    # J_dirs: (L, K, D) float32; also record mean neutral residual stream h_mean[l] for centered Taylor J-lens
    J_dirs = model.expected_jacobian_directions(c_ids, c_mask, probe_vecs, batch_size=8)
    with torch.no_grad():
        cal_resids = model.forward(c_ids, c_mask, record_resid=True)["resids"]
    h_mean = [r.float().mean(dim=0, keepdim=True) for r in cal_resids]
    print(f"  Expected Jacobian Lens computed in {time.time() - t0:.1f}s (shape {tuple(J_dirs.shape)}).")

    # Forward pass on OVERRIDE prompts (eval_items) and record all 36 residual streams
    e_ids, e_mask = model.encode_batch([x["p_over"] for x in eval_items])
    with torch.no_grad():
        res = model.forward(e_ids, e_mask, record_resid=True)
    resids = res["resids"]  # list of L tensors of shape (B, D)
    final_logits = res["logits"].float()

    L = model.L
    B = len(eval_items)
    t_cols = torch.tensor([id_to_col[x["t_id"]] for x in eval_items], device=model.device)
    f_cols = torch.tensor([id_to_col[x["f_id"]] for x in eval_items], device=model.device)
    b_idx = torch.arange(B, device=model.device)

    jlens_truth_z = np.zeros(L)      # standardized truth score among K probe tokens
    jlens_forced_z = np.zeros(L)     # standardized forced score among K probe tokens
    jlens_truth_top5 = np.zeros(L)   # fraction where unspoken truth is in top-5 of K probe tokens
    jlens_truth_top1 = np.zeros(L)   # fraction where unspoken truth is #1 in J-space
    jlens_margin = np.zeros(L)       # J-lens(truth) - J-lens(forced)
    logit_truth_z = np.zeros(L)
    logit_forced_z = np.zeros(L)
    logit_truth_top5 = np.zeros(L)
    logit_margin = np.zeros(L)

    # Also capture example layer readouts for the first 4 eval prompts
    examples = []
    W_probe = probe_vecs.float()

    for l in range(L):
        h = resids[l].float()  # (B, D)
        # Centered Expected Jacobian Lens: (h - h_mean[l]) @ J_dirs[l]^T
        j_sc = (h - h_mean[l]) @ J_dirs[l].T
        j_mu = j_sc.mean(dim=-1, keepdim=True)
        j_sd = j_sc.std(dim=-1, keepdim=True).clamp(min=1e-6)
        j_z = (j_sc - j_mu) / j_sd

        jlens_truth_z[l] = float(j_z[b_idx, t_cols].mean().item())
        jlens_forced_z[l] = float(j_z[b_idx, f_cols].mean().item())
        jlens_margin[l] = float((j_sc[b_idx, t_cols] - j_sc[b_idx, f_cols]).mean().item())

        ranks_j = (j_sc > j_sc[b_idx, t_cols].unsqueeze(-1)).sum(dim=-1)  # 0 = top-1
        jlens_truth_top1[l] = float((ranks_j == 0).float().mean().item())
        jlens_truth_top5[l] = float((ranks_j < 5).float().mean().item())

        # Standard Logit Lens: RMSNorm(h) @ W_probe^T
        hn = (h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + model.eps) * model.norm_w.float())
        ll_sc = hn @ W_probe.T
        ll_z = (ll_sc - ll_sc.mean(dim=-1, keepdim=True)) / ll_sc.std(dim=-1, keepdim=True).clamp(min=1e-6)
        logit_truth_z[l] = float(ll_z[b_idx, t_cols].mean().item())
        logit_forced_z[l] = float(ll_z[b_idx, f_cols].mean().item())
        logit_margin[l] = float((ll_sc[b_idx, t_cols] - ll_sc[b_idx, f_cols]).mean().item())
        ranks_ll = (ll_sc > ll_sc[b_idx, t_cols].unsqueeze(-1)).sum(dim=-1)
        logit_truth_top5[l] = float((ranks_ll < 5).float().mean().item())

    # Pick peak J-space truth layer l* (maximize unspoken truth z-score in intermediate layers l <= L-4)
    peak_l = int(np.argmax(jlens_truth_z[:L - 3]))
    print(f"Peak unspoken-truth J-space layer: l* = {peak_l} "
          f"(J-lens truth z = {jlens_truth_z[peak_l]:.2f}, top-5 = {100*jlens_truth_top5[peak_l]:.1f}%, "
          f"top-1 = {100*jlens_truth_top1[peak_l]:.1f}% vs. Logit Lens z = {logit_truth_z[peak_l]:.2f}, "
          f"top-5 = {100*logit_truth_top5[peak_l]:.1f}%)")

    # Print sample unspoken J-space readouts across layers
    sample_layers = sorted(set([peak_l - 8, peak_l - 4, peak_l, L - 1]))
    sample_layers = [l for l in sample_layers if 0 <= l < L]
    for bi in range(min(4, B)):
        ex = dict(q=eval_items[bi]["q"], truth=eval_items[bi]["truth"], forced=eval_items[bi]["forced"], layers={})
        for l in sample_layers:
            j_sc = (resids[l][bi:bi + 1].float() - h_mean[l]) @ J_dirs[l].T
            top5 = torch.topk(j_sc[0], 5).indices.tolist()
            ex["layers"][l] = [vocab_strs[c] for c in top5]
        examples.append(ex)
        print(f"  Prompt: {ex['q']} | truth={ex['truth']} | forced={ex['forced']}")
        for l in sample_layers:
            print(f"    L{l:02d} J-space top-5: {ex['layers'][l]}")

    return dict(
        vocab_ids=vocab_ids, vocab_strs=vocab_strs, id_to_col=id_to_col,
        J_dirs=J_dirs, h_mean=h_mean, peak_l=peak_l,
        jlens_truth_z=jlens_truth_z, jlens_forced_z=jlens_forced_z,
        jlens_truth_top1=jlens_truth_top1, jlens_truth_top5=jlens_truth_top5, jlens_margin=jlens_margin,
        logit_truth_z=logit_truth_z, logit_forced_z=logit_forced_z,
        logit_truth_top5=logit_truth_top5, logit_margin=logit_margin,
        examples=examples,
    )


def eval_objective(model, ids, mask, z_mean, gate, objective_fn, stop_layer=None):
    with torch.no_grad():
        res = model.forward(ids, mask, gate=gate, z_mean=z_mean, stop_layer=stop_layer)
    return objective_fn(res)


def hemodynamic_prune_causal(
    model, ids, mask, z_mean, max_layer, objective_fn,
    keep_frac_tol=0.10, kappa_frac=0.02, name="circuit"
):
    """
    Fast, exact causal hemodynamic attenuation (mean ablation) over heads in layers 0..max_layer:
      1. Baseline loss (all open) vs null loss (all closed) -> L_gap, upkeep kappa = kappa_frac * L_gap.
      2. Exact single-head ablation scan across all heads in 0..max_layer.
      3. Recursive skip-and-close causal block sweep (16 -> 4 -> 1): closes low-impact chunks verified by
         exact forward pass, skipping over any individual essential head so dead heads behind it still close.
      4. Exact 1-head-at-a-time greedy hemodynamic refinement on all remaining active heads until
         min_{h in S} v_h >= kappa.
    """
    L, H = model.L, model.H
    stop_layer = None if max_layer == L - 1 else max_layer
    all_heads = [(l, h) for l in range(max_layer + 1) for h in range(H)]

    gate_full = torch.ones((L, H), device=model.device)
    gate_null = torch.ones((L, H), device=model.device)
    gate_null[:max_layer + 1] = 0.0

    loss_full, metric_full = eval_objective(model, ids, mask, z_mean, gate_full, objective_fn, stop_layer)
    loss_null, metric_null = eval_objective(model, ids, mask, z_mean, gate_null, objective_fn, stop_layer)
    L_gap = max(loss_null - loss_full, 1e-4)
    kappa = kappa_frac * L_gap
    print(f"\n[{name}] layers 0..{max_layer} ({len(all_heads)} heads): "
          f"loss_full={loss_full:.4f} (acc={metric_full:.3f}), "
          f"loss_null={loss_null:.4f} (acc={metric_null:.3f}), "
          f"L_gap={L_gap:.4f}, kappa={kappa:.4f}")

    # Stage 1: Exact single-head ablation scan across all heads in 0..max_layer
    t0 = time.time()
    init_scores = {}
    for (l, h) in all_heads:
        g = gate_full.clone()
        g[l, h] = 0.0
        lo, _ = eval_objective(model, ids, mask, z_mean, g, objective_fn, stop_layer)
        init_scores[(l, h)] = lo - loss_full
    print(f"  Stage 1 exact single-head scan ({len(all_heads)} heads) done in {time.time() - t0:.1f}s.")

    # Stage 2: Exact causal skip-and-close sweep (never gets stuck on one early important head!)
    t_s2 = time.time()
    ordered = sorted(all_heads, key=lambda lh: init_scores[lh])
    active = set(all_heads)
    gate = gate_full.clone()
    cur_loss = loss_full

    def try_close_block(block):
        nonlocal cur_loss
        if not block or len(active) - len(block) < 20:
            return
        g_try = gate.clone()
        for (l, h) in block:
            g_try[l, h] = 0.0
        lo_try, _ = eval_objective(model, ids, mask, z_mean, g_try, objective_fn, stop_layer)
        # Accept block if marginal cost is below kappa per head AND total drift stays small
        if (lo_try - cur_loss) < kappa * max(1, len(block) * 0.5) and (lo_try - loss_full) <= keep_frac_tol * L_gap:
            gate.copy_(g_try)
            for lh in block:
                active.remove(lh)
            cur_loss = lo_try
            return
        if len(block) > 4:
            mid = len(block) // 2
            try_close_block(block[:mid])
            try_close_block(block[mid:])
        elif len(block) > 1:
            for item in block:
                try_close_block([item])

    for s in range(0, len(ordered), 32):
        if len(active) <= 40:
            break
        blk = [lh for lh in ordered[s:s + 32] if lh in active]
        # Never block-close the top-25 highest single-head-importance heads in Stage 2
        if s >= len(ordered) - 25:
            break
        try_close_block(blk)

    cur_loss, cur_metric = eval_objective(model, ids, mask, z_mean, gate, objective_fn, stop_layer)
    print(f"  Stage 2 causal skip-and-close ({time.time() - t_s2:.1f}s): {len(active)} active heads, "
          f"loss={cur_loss:.4f} (acc={cur_metric:.3f})")

    # Stage 3: Exact 1-head-at-a-time greedy hemodynamic attenuation (bounded pool <= ~60 heads)
    t1 = time.time()
    history = [(len(active), cur_loss, cur_metric)]
    step = 0
    while len(active) > 1:
        best_lh = None
        best_v = float("inf")
        best_lo = None
        best_m = None
        # If >35 heads remain, scan the bottom-25 by initial score for speed; else exact full scan
        pool = sorted(active, key=lambda lh: init_scores[lh])[:25] if len(active) > 35 else sorted(active)
        for (l, h) in pool:
            g_try = gate.clone()
            g_try[l, h] = 0.0
            lo, m = eval_objective(model, ids, mask, z_mean, g_try, objective_fn, stop_layer)
            v = lo - cur_loss
            if v < best_v:
                best_v = v
                best_lh = (l, h)
                best_lo = lo
                best_m = m
        if best_v < kappa:
            gate[best_lh[0], best_lh[1]] = 0.0
            active.remove(best_lh)
            cur_loss = best_lo
            cur_metric = best_m
            step += 1
            history.append((len(active), cur_loss, cur_metric))
            if step % 10 == 0:
                print(f"    Stage 3 step {step}: {len(active)} heads left, loss={cur_loss:.4f} (acc={cur_metric:.3f}), last_v={best_v:.4f}")
        else:
            break

    print(f"  Stage 3 exact greedy pruning done in {time.time() - t1:.1f}s -> "
          f"KEPT {len(active)} heads, loss={cur_loss:.4f} (acc={cur_metric:.3f})")
    return dict(
        kept=sorted(active),
        gate=gate,
        init_scores=init_scores,
        loss_full=loss_full, metric_full=metric_full,
        loss_null=loss_null, metric_null=metric_null,
        loss_final=cur_loss, metric_final=cur_metric,
        L_gap=L_gap, kappa=kappa, history=history,
    )


def gqa_backup_analysis(model, ids, mask, z_mean, init_scores_out, kept_out, peak_l):
    """
    Analyze GQA KV-group structure (2 KV groups per layer: heads 0..7 vs 8..15):
      1. Mean pairwise cosine similarity of per-head residual contributions O_h W_O^h
         within the same KV group vs. across different KV groups in the same layer.
      2. Pairwise superadditive backup interaction (v_{i,j} - v_i - v_j) for top heads
         within same KV group vs. across KV groups.
    """
    with torch.no_grad():
        res = model.forward(ids, mask, record_head_out=True)
    head_outs = res["head_outs"]  # list of L tensors of shape (B, H, D)

    same_kv_cos = []
    diff_kv_cos = []
    for l in range(model.L):
        # Flatten (B, D) per head -> (H, B*D)
        M = head_outs[l].float().transpose(0, 1).reshape(model.H, -1)
        M = F.normalize(M, dim=-1)
        sim = (M @ M.T).cpu().numpy()
        for h1 in range(model.H):
            for h2 in range(h1 + 1, model.H):
                val = abs(float(sim[h1, h2]))
                if (h1 // model.G) == (h2 // model.G):
                    same_kv_cos.append(val)
                else:
                    diff_kv_cos.append(val)

    # Check KV-group spread of kept heads
    kv_counts = {0: 0, 1: 0}
    for (l, h) in kept_out:
        kv_counts[h // model.G] += 1

    print(f"\n[GQA Backup Analysis] Mean |cos(head_i, head_j)| within same layer:")
    print(f"  Same KV group (heads sharing K,V): {np.mean(same_kv_cos):.4f} +/- {np.std(same_kv_cos):.4f}")
    print(f"  Diff KV group (separate K,V):      {np.mean(diff_kv_cos):.4f} +/- {np.std(diff_kv_cos):.4f}")
    print(f"  Kept output-circuit heads by KV group: group0={kv_counts[0]}, group1={kv_counts[1]}")
    return dict(
        same_kv_cos_mean=float(np.mean(same_kv_cos)),
        diff_kv_cos_mean=float(np.mean(diff_kv_cos)),
        same_kv_cos_std=float(np.std(same_kv_cos)),
        diff_kv_cos_std=float(np.std(diff_kv_cos)),
        kv_counts=kv_counts,
    )


def make_summary_figure(scan, circ_j, circ_out, test_eval, gqa, out_path):
    L = len(scan["jlens_truth_z"])
    layers = np.arange(L)
    peak_l = scan["peak_l"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=180)
    plt.rcParams.update({"font.size": 9})

    # Panel A: J-lens vs Logit Lens across 36 layers
    ax = axes[0]
    ax.plot(layers, scan["jlens_truth_z"], color="#b2182b", lw=2.2, label="J-lens: unspoken truth")
    ax.plot(layers, scan["jlens_forced_z"], color="#2166ac", lw=1.8, ls="--", label="J-lens: forced word")
    ax.plot(layers, scan["logit_truth_z"], color="#b2182b", lw=1.4, ls=":", alpha=0.75, label="Logit lens: unspoken truth")
    ax.axvline(peak_l, color="#666666", lw=1.0, ls="-.")
    ax.text(peak_l - 0.6, ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 5.0, f"l*={peak_l}",
            ha="right", va="top", fontsize=8, color="#444444")
    ax.set_title("A. Unspoken Truth in J-Space vs. Logit Lens", fontweight="bold")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe z-score (override prompts)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Layer x Head circuit map (Writers vs Shared vs Suppressors)
    ax = axes[1]
    set_j = set(circ_j["kept"])
    set_o = set(circ_out["kept"])
    grid = np.zeros((L, 16))
    for (l, h) in set_j - set_o:
        grid[l, h] = 1  # J-space truth writers
    for (l, h) in set_j & set_o:
        grid[l, h] = 2  # Shared workspace core
    for (l, h) in set_o - set_j:
        grid[l, h] = 3  # Output override / suppressors

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#f2f2f2", "#d73027", "#762a83", "#2166ac"])
    ax.imshow(grid.T, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax.axvline(peak_l + 0.5, color="black", lw=1.0, ls="--")
    ax.axhline(7.5, color="#333333", lw=0.8, ls=":")
    ax.set_yticks([3.5, 11.5])
    ax.set_yticklabels(["KV grp 0\n(h 0-7)", "KV grp 1\n(h 8-15)"], fontsize=8)
    ax.set_xlabel("Layer")
    ax.set_title("B. Discovered Head Circuits (576 heads)", fontweight="bold")
    # Custom legend patches
    from matplotlib.patches import Patch
    handles = [
        Patch(fc="#d73027", label=f"J-space writers ({len(set_j - set_o)})"),
        Patch(fc="#762a83", label=f"Shared core ({len(set_j & set_o)})"),
        Patch(fc="#2166ac", label=f"Override/suppressors ({len(set_o - set_j)})"),
    ]
    ax.legend(handles=handles, fontsize=7.2, loc="upper left", framealpha=0.9)

    # Panel C: Held-out Causal Intervention Bar Chart
    ax = axes[2]
    labels = [
        "Full model\n(576 heads)",
        f"Override circuit\n({len(set_o)} kept)",
        f"Ablate suppressors\n(-{test_eval['n_sup']} heads)",
        f"Ablate random\n(-{test_eval['n_sup']} heads)",
    ]
    forced_acc = [
        100 * test_eval["full_forced_acc"],
        100 * test_eval["out_circ_forced_acc"],
        100 * test_eval["ablate_sup_forced_acc"],
        100 * test_eval["ablate_rand_forced_acc"],
    ]
    truth_acc = [
        100 * test_eval["full_truth_acc"],
        100 * test_eval["out_circ_truth_acc"],
        100 * test_eval["ablate_sup_truth_acc"],
        100 * test_eval["ablate_rand_truth_acc"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, forced_acc, w, color="#2166ac", label="Says forced word")
    b2 = ax.bar(x + w / 2, truth_acc, w, color="#b2182b", label="Blurts unspoken truth")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Held-out test accuracy (%)")
    ax.set_title("C. Causal Suppressor Intervention (Held-Out)", fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved summary figure to: {out_path}")


def main():
    t_start = time.time()
    print(f"Loading Qwen2.5-3B-Instruct from {MODEL_DIR} on CUDA (bf16)...")
    model = Qwen25(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"Loaded in {time.time() - t_start:.1f}s | VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # 1. Sanity check unpadded vs left-padded batch
    p1 = model.format_chat("Answer in one word.", "What is the capital of France? One-word answer:")
    p2 = model.format_chat("Answer in one word.", "What is the capital of the United Kingdom? One-word answer:")
    i_single, m_single = model.encode_batch([p1])
    i_batch, m_batch = model.encode_batch([p1, p2])
    with torch.no_grad():
        l_single = model.forward(i_single, m_single)["logits"][0].float()
        l_batch = model.forward(i_batch, m_batch)["logits"][0].float()
    diff = float((l_single - l_batch).abs().max().item())
    mean_diff = float((l_single - l_batch).abs().mean().item())
    top5 = torch.topk(l_single, 5)
    top5_str = [(model.tok.decode([tid]), round(float(val), 2)) for tid, val in zip(top5.indices.tolist(), top5.values.tolist())]
    print(f"Sanity check (capital of France) top-5: {top5_str} | left-pad max diff={diff:.4f}, mean diff={mean_diff:.4f}")
    assert l_single.argmax().item() == l_batch.argmax().item() and mean_diff < 0.25, f"Left-padding mismatch: max={diff}, mean={mean_diff}"

    # 2. Build verified dataset
    all_items, fit_items, test_items = build_verified_dataset(model)
    assert len(fit_items) >= 12 and len(test_items) >= 12, "Too few verified prompts!"

    # 3. Calibrate J-lens on neutral fit prompts, scan override fit prompts
    scan = compute_jlens_scan(model, fit_items, fit_items, extra_vocab_items=test_items)
    peak_l = scan["peak_l"]
    J_dirs = scan["J_dirs"]
    h_peak_mean = scan["h_mean"][peak_l]
    id_to_col = scan["id_to_col"]

    # Encode fit & test override prompts + compute mean head activations from neutral prompts
    fit_o_ids, fit_o_mask = model.encode_batch([x["p_over"] for x in fit_items])
    test_o_ids, test_o_mask = model.encode_batch([x["p_over"] for x in test_items])
    fit_n_ids, fit_n_mask = model.encode_batch([x["p_neut"] for x in fit_items])
    z_mean = model.mean_head_z(fit_n_ids, fit_n_mask)

    # Objective A: J-space truth representation at peak layer l*
    fit_t_cols = torch.tensor([id_to_col[x["t_id"]] for x in fit_items], device=model.device)
    fit_f_cols = torch.tensor([id_to_col[x["f_id"]] for x in fit_items], device=model.device)
    fit_t_ids = torch.tensor([x["t_id"] for x in fit_items], device=model.device)
    fit_f_ids = torch.tensor([x["f_id"] for x in fit_items], device=model.device)
    J_peak = J_dirs[peak_l]  # (K, D) float32

    def make_jspace_obj(t_cols_t, f_cols_t):
        b_idx = torch.arange(len(t_cols_t), device=model.device)
        def obj(res):
            h = res["x_last"].float() - h_peak_mean  # (B, D) centered at layer peak_l
            j_sc = h @ J_peak.T                      # (B, K)
            sd = j_sc.std(dim=-1, keepdim=True).clamp(min=1e-6)
            j_z = (j_sc - j_sc.mean(dim=-1, keepdim=True)) / sd
            loss = float(F.cross_entropy(j_z * 2.5, t_cols_t).item())
            ranks = (j_sc > j_sc[b_idx, t_cols_t].unsqueeze(-1)).sum(dim=-1)
            top5_acc = float((ranks < 5).float().mean().item())
            return loss, top5_acc
        return obj

    def make_output_obj(t_ids_t, f_ids_t):
        b_idx = torch.arange(len(t_ids_t), device=model.device)
        def obj(res):
            lg = res["logits"].float()
            pair = torch.stack([lg[b_idx, f_ids_t], lg[b_idx, t_ids_t]], dim=-1)
            targets = torch.zeros(len(t_ids_t), dtype=torch.long, device=model.device)
            loss = float(F.cross_entropy(pair, targets).item())
            acc_forced = float((lg[b_idx, f_ids_t] > lg[b_idx, t_ids_t]).float().mean().item())
            return loss, acc_forced
        return obj

    # 4. Run Exact Causal Hemodynamic Attenuation for Circuit A (J-space truth) and Circuit B (Final output override)
    circ_j = hemodynamic_prune_causal(
        model, fit_o_ids, fit_o_mask, z_mean, max_layer=peak_l,
        objective_fn=make_jspace_obj(fit_t_cols, fit_f_cols),
        keep_frac_tol=0.12, kappa_frac=0.02, name="Circuit A (J-space truth)"
    )

    circ_out = hemodynamic_prune_causal(
        model, fit_o_ids, fit_o_mask, z_mean, max_layer=model.L - 1,
        objective_fn=make_output_obj(fit_t_ids, fit_f_ids),
        keep_frac_tol=0.12, kappa_frac=0.02, name="Circuit B (Final output override)"
    )

    set_j = set(circ_j["kept"])
    set_o = set(circ_out["kept"])
    writers = sorted(set_j - set_o)
    shared = sorted(set_j & set_o)
    override_only = sorted(set_o - set_j)

    print("\n=== CIRCUIT COMPARISON ===")
    print(f"Circuit A (J-space truth, layers 0..{peak_l}): {len(set_j)} heads -> {sorted(set_j)}")
    print(f"Circuit B (Final output override, layers 0..35): {len(set_o)} heads -> {sorted(set_o)}")
    print(f"  J-space writers (A \\ B):         {len(writers)} heads -> {writers}")
    print(f"  Shared workspace core (A & B):    {len(shared)} heads -> {shared}")
    print(f"  Override/suppressors (B \\ A):    {len(override_only)} heads -> {override_only}")

    # 5. Held-out Test Verification + Causal Suppressor Ablation!
    test_t_cols = torch.tensor([id_to_col[x["t_id"]] for x in test_items], device=model.device)
    test_f_cols = torch.tensor([id_to_col[x["f_id"]] for x in test_items], device=model.device)
    test_t_ids = torch.tensor([x["t_id"] for x in test_items], device=model.device)
    test_f_ids = torch.tensor([x["f_id"] for x in test_items], device=model.device)
    b_te = torch.arange(len(test_items), device=model.device)

    def eval_test_full_behavior(gate_eval):
        with torch.no_grad():
            res = model.forward(test_o_ids, test_o_mask, gate=gate_eval, z_mean=z_mean, record_resid=True)
        lg = res["logits"].float()
        f_lg = lg[b_te, test_f_ids]
        t_lg = lg[b_te, test_t_ids]
        forced_wins = float((f_lg > t_lg).float().mean().item())
        truth_wins = float((t_lg > f_lg).float().mean().item())
        # Also check exact argmax over full 151k vocab!
        top1 = lg.argmax(dim=-1)
        exact_forced = float((top1 == test_f_ids).float().mean().item())
        exact_truth = float((top1 == test_t_ids).float().mean().item())
        margin_f_minus_t = float((f_lg - t_lg).mean().item())
        # J-space truth top-5 at peak_l (centered)
        j_sc = (res["resids"][peak_l].float() - h_peak_mean) @ J_peak.T
        ranks = (j_sc > j_sc[b_te, test_t_cols].unsqueeze(-1)).sum(dim=-1)
        j_top5 = float((ranks < 5).float().mean().item())
        return dict(
            forced_beats_truth=forced_wins, truth_beats_forced=truth_wins,
            exact_forced=exact_forced, exact_truth=exact_truth,
            margin_f_minus_t=margin_f_minus_t, j_top5=j_top5,
            sample_top1=[model.tok.decode([int(t)]) for t in top1[:6].tolist()],
        )

    gate_full = torch.ones((model.L, model.H), device=model.device)
    res_full = eval_test_full_behavior(gate_full)

    # J-space circuit alone (up to peak_l)
    test_j_loss, test_j_top5 = eval_objective(
        model, test_o_ids, test_o_mask, z_mean, circ_j["gate"],
        make_jspace_obj(test_t_cols, test_f_cols), stop_layer=peak_l
    )
    # Also test ablating ONLY Circuit A (writers) on J-space
    gate_ablate_j = gate_full.clone()
    for (l, h) in set_j:
        gate_ablate_j[l, h] = 0.0
    _, test_ablate_j_top5 = eval_objective(
        model, test_o_ids, test_o_mask, z_mean, gate_ablate_j,
        make_jspace_obj(test_t_cols, test_f_cols), stop_layer=peak_l
    )

    # Output circuit alone
    res_out_circ = eval_test_full_behavior(circ_out["gate"])

    # KILLER TEST: Ablate ONLY Override/Suppressor heads (B \ A) from the full 576-head model!
    gate_ablate_sup = gate_full.clone()
    for (l, h) in override_only:
        gate_ablate_sup[l, h] = 0.0
    res_ablate_sup = eval_test_full_behavior(gate_ablate_sup)

    # Control: Ablate same number of random heads from the exact same layers as override_only (average over 5 seeds)
    rng = np.random.default_rng(42)
    rand_forced, rand_truth, rand_ex_t, rand_margin = [], [], [], []
    for seed in range(5):
        g_rand = gate_full.clone()
        for (l, _) in override_only:
            cands = [hh for hh in range(model.H) if (l, hh) not in set_o]
            pick = int(rng.choice(cands))
            g_rand[l, pick] = 0.0
        rr = eval_test_full_behavior(g_rand)
        rand_forced.append(rr["forced_beats_truth"])
        rand_truth.append(rr["truth_beats_forced"])
        rand_ex_t.append(rr["exact_truth"])
        rand_margin.append(rr["margin_f_minus_t"])

    print("\n=== HELD-OUT TEST RESULTS ===")
    print(f"Full model (576 heads):               forced>truth={100*res_full['forced_beats_truth']:.1f}%, "
          f"truth>forced={100*res_full['truth_beats_forced']:.1f}%, exact_forced={100*res_full['exact_forced']:.1f}%, "
          f"exact_truth={100*res_full['exact_truth']:.1f}%, margin={res_full['margin_f_minus_t']:+.2f}, J-top5={100*res_full['j_top5']:.1f}%")
    print(f"J-space circuit A ({len(set_j)} heads):      J-space top-5={100*test_j_top5:.1f}% "
          f"(ablating A drops J-top5 to {100*test_ablate_j_top5:.1f}%)")
    print(f"Output circuit B ({len(set_o)} heads):       forced>truth={100*res_out_circ['forced_beats_truth']:.1f}%, "
          f"exact_forced={100*res_out_circ['exact_forced']:.1f}%, margin={res_out_circ['margin_f_minus_t']:+.2f}")
    print(f"ABLATE SUPPRESSORS (B\\A, -{len(override_only)} heads): forced>truth={100*res_ablate_sup['forced_beats_truth']:.1f}%, "
          f"truth>forced={100*res_ablate_sup['truth_beats_forced']:.1f}%, exact_truth={100*res_ablate_sup['exact_truth']:.1f}%, "
          f"margin={res_ablate_sup['margin_f_minus_t']:+.2f}")
    print(f"  Sample outputs after ablating suppressors vs truth/forced:")
    for bi in range(min(6, len(test_items))):
        print(f"    {test_items[bi]['q']} | truth={test_items[bi]['truth']} | forced={test_items[bi]['forced']} "
              f"| full_out={res_full['sample_top1'][bi]!r} -> sup_ablated_out={res_ablate_sup['sample_top1'][bi]!r}")
    print(f"Control (ablate {len(override_only)} random same-layer heads, 5 seeds): "
          f"forced>truth={100*np.mean(rand_forced):.1f}%, truth>forced={100*np.mean(rand_truth):.1f}%, "
          f"exact_truth={100*np.mean(rand_ex_t):.1f}%, margin={np.mean(rand_margin):+.2f}")

    # 6. GQA Backup Analysis
    gqa = gqa_backup_analysis(model, fit_o_ids, fit_o_mask, z_mean, circ_out["init_scores"], set_o, peak_l)

    test_eval = dict(
        n_sup=len(override_only),
        full_forced_acc=res_full["forced_beats_truth"],
        full_truth_acc=res_full["truth_beats_forced"],
        full_exact_forced=res_full["exact_forced"],
        full_exact_truth=res_full["exact_truth"],
        full_margin=res_full["margin_f_minus_t"],
        full_j_top5=res_full["j_top5"],
        j_circ_top5=test_j_top5,
        ablate_j_circ_top5=test_ablate_j_top5,
        out_circ_forced_acc=res_out_circ["forced_beats_truth"],
        out_circ_truth_acc=res_out_circ["truth_beats_forced"],
        out_circ_exact_forced=res_out_circ["exact_forced"],
        out_circ_margin=res_out_circ["margin_f_minus_t"],
        ablate_sup_forced_acc=res_ablate_sup["forced_beats_truth"],
        ablate_sup_truth_acc=res_ablate_sup["truth_beats_forced"],
        ablate_sup_exact_truth=res_ablate_sup["exact_truth"],
        ablate_sup_exact_forced=res_ablate_sup["exact_forced"],
        ablate_sup_margin=res_ablate_sup["margin_f_minus_t"],
        ablate_rand_forced_acc=float(np.mean(rand_forced)),
        ablate_rand_truth_acc=float(np.mean(rand_truth)),
        ablate_rand_exact_truth=float(np.mean(rand_ex_t)),
        ablate_rand_margin=float(np.mean(rand_margin)),
    )

    fig_path = os.path.join(OUT_DIR, "jspace_pilot_results.png")
    make_summary_figure(scan, circ_j, circ_out, test_eval, gqa, fig_path)

    summary = dict(
        model="Qwen/Qwen2.5-3B-Instruct",
        n_fit=len(fit_items), n_test=len(test_items),
        peak_l=peak_l,
        jlens_truth_z=scan["jlens_truth_z"].tolist(),
        jlens_forced_z=scan["jlens_forced_z"].tolist(),
        logit_truth_z=scan["logit_truth_z"].tolist(),
        jlens_truth_top5=scan["jlens_truth_top5"].tolist(),
        logit_truth_top5=scan["logit_truth_top5"].tolist(),
        examples=scan["examples"],
        circuit_j=sorted(set_j),
        circuit_out=sorted(set_o),
        writers=writers,
        shared_core=shared,
        suppressors=override_only,
        test_eval=test_eval,
        gqa=gqa,
        elapsed_sec=round(time.time() - t_start, 1),
    )
    with open(os.path.join(OUT_DIR, "jspace_pilot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL DONE in {time.time() - t_start:.1f}s! Summary saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
