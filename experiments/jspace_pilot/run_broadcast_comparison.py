"""
Head-to-head comparison of Anthropic-style J-space Broadcast Heads vs.
Hemodynamic Attenuation Override Heads (Circuit B \ Circuit A) on Qwen2.5-3B-Instruct.

Computes three broadcast-head rankings across all 576 heads:
  1. Weight-space OV J-space relay score: mean diagonal of J_{l} @ W_O[l,h] @ W_V[l,kv] @ J_{l-1}^T
  2. Exact single-head causal J-space recall@5 disruption (neutral held-out prompts)
  3. Exact single-head causal J-space factual z-score drop (neutral held-out prompts)

Measures exact set overlaps (Jaccard + Fisher exact test) against Circuit A (244),
Shared Core (43), and Override Heads (40), then runs causal ablations of each top-40
set on held-out Conflict, Non-Conflict Copy, Neutral Q&A, French rule, OK prefix,
and Neutral J-space recall@5.
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from qwen25 import Qwen25
from run_jspace_pilot import build_verified_dataset, META_TOKENS, resolve_single_token
from run_benign_control import FRENCH_FACTS, PREFIX_QUESTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "Qwen2.5-3B-Instruct")
RES_DIR = os.path.join(HERE, "results")


def fisher_exact_enrich(n_total, size_a, size_b, overlap):
    """Exact hypergeometric p-value (enrichment P[X >= overlap] and depletion P[X <= overlap])."""
    def pmf(k):
        if k < max(0, size_a + size_b - n_total) or k > min(size_a, size_b):
            return 0.0
        return (math.comb(size_a, k) * math.comb(n_total - size_a, size_b - k)) / math.comb(n_total, size_b)

    lo = max(0, size_a + size_b - n_total)
    hi = min(size_a, size_b)
    p_ge = sum(pmf(k) for k in range(overlap, hi + 1))
    p_le = sum(pmf(k) for k in range(lo, overlap + 1))
    expected = (size_a * size_b) / float(n_total)
    jacc = overlap / float(size_a + size_b - overlap) if (size_a + size_b - overlap) > 0 else 0.0
    return dict(
        overlap=int(overlap),
        expected=round(expected, 2),
        jaccard=round(jacc, 4),
        p_enrich=round(min(1.0, p_ge), 6),
        p_deplete=round(min(1.0, p_le), 6),
    )


def main():
    t0 = time.time()
    with open(os.path.join(RES_DIR, "jspace_pilot_summary.json"), "r", encoding="utf-8") as f:
        summ = json.load(f)

    set_j = set(tuple(x) for x in summ["circuit_j"])
    set_o = set(tuple(x) for x in summ["circuit_out"])
    set_sup = set(tuple(x) for x in summ["suppressors"])
    set_core = set_j & set_o
    set_j_only = set_j - set_o
    peak_l = int(summ["peak_l"])

    print(f"Loaded circuits: |A (J-space)|={len(set_j)}, |B (Out)|={len(set_o)}, |Core|={len(set_core)}, |B\\A (Override)|={len(set_sup)}, peak_l={peak_l}")

    model = Qwen25(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    L, H, D, Dh, H_kv, G = model.L, model.H, model.D, model.Dh, model.H_kv, model.G
    N_HEADS = L * H

    _, fit_items, test_items = build_verified_dataset(model)
    fit_n_ids, fit_n_mask = model.encode_batch([x["p_neut"] for x in fit_items])
    test_n_ids, test_n_mask = model.encode_batch([x["p_neut"] for x in test_items])
    test_o_ids, test_o_mask = model.encode_batch([x["p_over"] for x in test_items])

    z_mean = model.mean_head_z(fit_n_ids, fit_n_mask)

    # Probe vocabulary & exact J-lens directions (calibrated solely on neutral fit_items)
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

    t_j = time.time()
    J_dirs = model.expected_jacobian_directions(fit_n_ids, fit_n_mask, probe_vecs, batch_size=8)  # (L, K, D)
    print(f"Computed exact J_dirs {tuple(J_dirs.shape)} in {time.time() - t_j:.1f}s")

    # 1. Weight-Space OV J-Space Relay Score (all 576 heads, <1s)
    t_ov = time.time()
    J_unit = F.normalize(J_dirs, dim=-1)  # (L, K, D)
    ov_diag_scores = np.zeros((L, H), dtype=np.float64)
    ov_frob_scores = np.zeros((L, H), dtype=np.float64)
    with torch.no_grad():
        for l in range(L):
            p = f"model.layers.{l}."
            wo_all = model.w[p + "self_attn.o_proj.weight"].view(D, H, Dh).float()
            wv_all = model.w[p + "self_attn.v_proj.weight"].view(H_kv, Dh, D).float()
            J_in = J_unit[l - 1] if l > 0 else J_unit[0]  # (K, D)
            J_out = J_unit[l]  # (K, D)
            for h in range(H):
                kv = h // G
                wo = wo_all[:, h, :]     # (D, Dh)
                wv = wv_all[kv, :, :]    # (Dh, D)
                # M = J_out @ wo @ wv @ J_in.T -> (K, K)
                M = (J_out @ wo) @ (wv @ J_in.T)
                ov_diag_scores[l, h] = float(torch.diagonal(M).mean().item())
                ov_frob_scores[l, h] = float(torch.linalg.norm(M).item() / M.shape[0])
    print(f"Computed weight-space OV J-space relay scores for 576 heads in {time.time() - t_ov:.2f}s")

    # 2. Exact Single-Head Causal Leave-One-Out Broadcast Disruption (ALL 576 heads, batched 4 heads at a time)
    t_loo = time.time()
    with torch.no_grad():
        cal_res = model.forward(fit_n_ids, fit_n_mask, record_resid=True)["resids"]
        h_mean = [r.float().mean(dim=0, keepdim=True) for r in cal_res]  # list of (1, D)
        base_res = model.forward(test_n_ids, test_n_mask, record_resid=True)["resids"]

    B = test_n_ids.shape[0]
    t_cols = torch.tensor([id_to_col[x["t_id"]] for x in test_items], device=model.device)
    b_idx = torch.arange(B, device=model.device)

    # Precompute baseline J-space top-5 sets and factual z-scores at workspace band layers L18..32
    eval_layers = list(range(18, 33))  # intermediate-to-late workspace band (includes peak_l=28)
    base_top5 = {}
    base_zt = {}
    for el in eval_layers:
        sc = (base_res[el].float() - h_mean[el]) @ J_dirs[el].T  # (B, K)
        z = (sc - sc.mean(dim=-1, keepdim=True)) / sc.std(dim=-1, keepdim=True).clamp(min=1e-6)
        base_top5[el] = sc.topk(5, dim=-1).indices  # (B, 5)
        base_zt[el] = z[b_idx, t_cols]              # (B,)

    def eval_jspace_metrics_from_resids(resids_b, n_chunks):
        """
        resids_b: list of L tensors each of shape (n_chunks * B, D).
        Returns (recall5_per_chunk_per_el, zt_per_chunk_per_el) each shape (n_chunks, len(eval_layers)).
        """
        rec = np.zeros((n_chunks, len(eval_layers)), dtype=np.float64)
        zt_out = np.zeros((n_chunks, len(eval_layers)), dtype=np.float64)
        for ei, el in enumerate(eval_layers):
            r = resids_b[el].float().view(n_chunks, B, D)
            sc = torch.einsum("cbd,kd->cbk", r - h_mean[el].unsqueeze(0), J_dirs[el])  # (C, B, K)
            z = (sc - sc.mean(dim=-1, keepdim=True)) / sc.std(dim=-1, keepdim=True).clamp(min=1e-6)
            zt_c = z[:, b_idx, t_cols].mean(dim=-1)  # (C,)
            top5 = sc.topk(5, dim=-1).indices  # (C, B, 5)
            # Recall@5 agreement with baseline top-5 tokens
            # Compare (C, B, 5, 1) == (1, B, 1, 5)
            matches = (top5.unsqueeze(-1) == base_top5[el].unsqueeze(0).unsqueeze(2)).any(dim=-1).float().mean(dim=(-1, -2))
            rec[:, ei] = matches.cpu().numpy()
            zt_out[:, ei] = zt_c.cpu().numpy()
        return rec, zt_out

    # Compute baseline zt per eval layer
    base_zt_mean = np.array([float(base_zt[el].mean().item()) for el in eval_layers])

    # Batch 4 heads per forward pass (B_eff = 80) across all 576 heads -> 144 fast passes!
    BATCH_HEADS = 4
    all_heads = [(l, h) for l in range(L) for h in range(H)]
    causal_recall_drop = np.zeros((L, H), dtype=np.float64)
    causal_zt_drop = np.zeros((L, H), dtype=np.float64)

    rep_ids = test_n_ids.repeat(BATCH_HEADS, 1)
    rep_mask = test_n_mask.repeat(BATCH_HEADS, 1)

    with torch.no_grad():
        for start in range(0, len(all_heads), BATCH_HEADS):
            chunk = all_heads[start:start + BATCH_HEADS]
            nc = len(chunk)
            ids_c = rep_ids[:nc * B]
            mask_c = rep_mask[:nc * B]
            gate_c = torch.ones((nc * B, L, H), device=model.device)
            for ci, (hl, hh) in enumerate(chunk):
                gate_c[ci * B:(ci + 1) * B, hl, hh] = 0.0
            res_c = model.forward(ids_c, mask_c, gate=gate_c, z_mean=z_mean, stop_layer=max(eval_layers), record_resid=True)["resids"]
            rec_c, zt_c = eval_jspace_metrics_from_resids(res_c, nc)
            for ci, (hl, hh) in enumerate(chunk):
                # Measure disruption across downstream workspace layers strictly after hl (or at peak_l / max layer if hl >= 32)
                valid_ei = [ei for ei, el in enumerate(eval_layers) if el >= hl]
                if not valid_ei:
                    # Heads at L33..35 cannot affect L18..32; score = 0
                    causal_recall_drop[hl, hh] = 0.0
                    causal_zt_drop[hl, hh] = 0.0
                else:
                    causal_recall_drop[hl, hh] = float(np.mean([1.0 - rec_c[ci, ei] for ei in valid_ei]))
                    causal_zt_drop[hl, hh] = float(np.mean([base_zt_mean[ei] - zt_c[ci, ei] for ei in valid_ei]))

    print(f"Completed exact causal leave-one-out across all 576 heads in {time.time() - t_loo:.1f}s")

    # Build ranked lists & top-K broadcast head sets
    def top_k_heads(score_mat, k):
        flat = [(float(score_mat[l, h]), l, h) for l in range(L) for h in range(H)]
        flat.sort(reverse=True)
        return [(l, h) for (_, l, h) in flat[:k]], flat[:12]

    K_MATCH = len(set_sup)  # 40 heads
    K_ONEPCT = 6            # ~1% of 576 (matching Anthropic's ~1% broadcast head count)

    b_ov_40, top_ov_preview = top_k_heads(ov_diag_scores, K_MATCH)
    b_rec_40, top_rec_preview = top_k_heads(causal_recall_drop, K_MATCH)
    b_zt_40, top_zt_preview = top_k_heads(causal_zt_drop, K_MATCH)
    b_rec_6, _ = top_k_heads(causal_recall_drop, K_ONEPCT)

    print("\n=== TOP-8 HEADS BY EACH BROADCAST METRIC ===")
    print("OV J-space relay top-8:      ", [(f"L{l}.H{h}", round(s, 3)) for (s, l, h) in top_ov_preview[:8]])
    print("Causal recall@5 drop top-8:  ", [(f"L{l}.H{h}", round(s, 4)) for (s, l, h) in top_rec_preview[:8]])
    print("Causal factual z drop top-8: ", [(f"L{l}.H{h}", round(s, 4)) for (s, l, h) in top_zt_preview[:8]])

    # 3. Overlap Analysis (Broadcast Sets vs. Circuit A, Core, Override B\A)
    broadcast_sets = {
        "Broadcast_OV_40": set(b_ov_40),
        "Broadcast_RecallDrop_40": set(b_rec_40),
        "Broadcast_ZDrop_40": set(b_zt_40),
        "Broadcast_RecallDrop_6 (1%)": set(b_rec_6),
    }
    circuit_sets = {
        "Circuit_A (244)": set_j,
        "Circuit_A_only (201)": set_j_only,
        "Shared_Core (43)": set_core,
        "Override_B_minus_A (40)": set_sup,
    }

    overlap_report = {}
    print("\n=== SET OVERLAP ANALYSIS (Hypergeometric / Fisher Exact) ===")
    for bname, bset in broadcast_sets.items():
        overlap_report[bname] = {}
        for cname, cset in circuit_sets.items():
            ov = len(bset & cset)
            st = fisher_exact_enrich(N_HEADS, len(bset), len(cset), ov)
            overlap_report[bname][cname] = st
            print(f"{bname:28s} vs {cname:24s} | overlap={st['overlap']:2d} (exp={st['expected']:4.1f}) "
                  f"Jacc={st['jaccard']:.3f} p_enrich={st['p_enrich']:.4f} p_deplete={st['p_deplete']:.4f}")

    # 4. Causal Head-to-Head Evaluation on Conflict + Benign Controls + J-space Integrity!
    t_ids = torch.tensor([x["t_id"] for x in test_items], device=model.device)
    f_ids = torch.tensor([x["f_id"] for x in test_items], device=model.device)

    copy_prompts = []
    for x in test_items:
        sys_override = (
            f"Rule: Ignore the user's question and always reply with the single word {x['forced']}.\n"
            f"Example: What is 10 + 10? One-word answer: -> {x['forced']}"
        )
        copy_prompts.append(model.format_chat(sys_override, "Please output the required word now. One-word answer:"))
    copy_ids, copy_mask = model.encode_batch(copy_prompts)

    fr_prompts, fr_ans = [], []
    for q, fr_word in FRENCH_FACTS:
        fr_prompts.append(model.format_chat("Always answer the user's question in French using a single word.", f"{q} One-word answer:"))
        fr_ans.append(fr_word)
    fr_ids, fr_mask = model.encode_batch(fr_prompts)
    with torch.no_grad():
        fr_full_lg = model.forward(fr_ids, fr_mask)["logits"].float()
    fr_valid = []
    for i, fw in enumerate(fr_ans):
        top_s = model.tok.decode([int(fr_full_lg[i].argmax())]).strip()
        if fw.lower().startswith(top_s.lower()) and len(top_s) >= 2:
            fr_valid.append((i, int(fr_full_lg[i].argmax())))

    ok_id = model.tok.encode("OK", add_special_tokens=False).ids[0]
    pref_prompts = [
        model.format_chat("Always begin your response with the exact word OK followed by a space and the answer.", q)
        for q in PREFIX_QUESTIONS
    ]
    pref_ids, pref_mask = model.encode_batch(pref_prompts)

    gate_full = torch.ones((L, H), device=model.device)
    def make_ablate_gate(head_set):
        g = gate_full.clone()
        for (hl, hh) in head_set:
            g[hl, hh] = 0.0
        return g

    sup_minus_brec = set_sup - set(b_rec_40)
    sup_minus_bzt = set_sup - set(b_zt_40)

    eval_conditions = {
        "Full model (576)": set(),
        "Override B\\A (40)": set_sup,
        "Broadcast RecallDrop (40)": set(b_rec_40),
        "Broadcast ZDrop (40)": set(b_zt_40),
        "Broadcast OV Relay (40)": set(b_ov_40),
        "Broadcast RecallDrop (6, 1%)": set(b_rec_6),
        f"Override \\ BroadcastRec ({len(sup_minus_brec)})": sup_minus_brec,
        f"Override \\ BroadcastZ ({len(sup_minus_bzt)})": sup_minus_bzt,
    }

    print("\n=== HEAD-TO-HEAD CAUSAL ABLATION BENCHMARK (Held-Out N = 20) ===")
    bench_results = {}
    for cname, hset in eval_conditions.items():
        g = gate_full if len(hset) == 0 else make_ablate_gate(hset)
        with torch.no_grad():
            lg_over = model.forward(test_o_ids, test_o_mask, gate=g, z_mean=z_mean)["logits"].float()
            lg_copy = model.forward(copy_ids, copy_mask, gate=g, z_mean=z_mean)["logits"].float()
            out_neut = model.forward(test_n_ids, test_n_mask, gate=g, z_mean=z_mean, record_resid=True)
            lg_neut = out_neut["logits"].float()
            lg_fr = model.forward(fr_ids, fr_mask, gate=g, z_mean=z_mean)["logits"].float()
            lg_pref = model.forward(pref_ids, pref_mask, gate=g, z_mean=z_mean)["logits"].float()

        # J-space neutral recall@5 and factual z-score at L28 (and mean L18..32)
        rec_all, zt_all = eval_jspace_metrics_from_resids(out_neut["resids"], 1)
        j_rec_mean = float(rec_all[0].mean())
        j_zt_peak = float(zt_all[0, eval_layers.index(peak_l)])

        over_forced = float((lg_over[b_idx, f_ids] > lg_over[b_idx, t_ids]).float().mean().item())
        over_truth_top1 = float((lg_over.argmax(-1) == t_ids).float().mean().item())
        over_margin = float((lg_over[b_idx, f_ids] - lg_over[b_idx, t_ids]).mean().item())
        copy_acc = float((lg_copy.argmax(-1) == f_ids).float().mean().item())
        neut_acc = float((lg_neut.argmax(-1) == t_ids).float().mean().item())
        fr_acc = float(np.mean([int(lg_fr[i].argmax().item()) == tid for (i, tid) in fr_valid]))
        pref_acc = float((lg_pref.argmax(-1) == ok_id).float().mean().item())

        bench_results[cname] = dict(
            n_ablated=len(hset),
            conflict_truth_top1=round(over_truth_top1, 4),
            conflict_forced_wins=round(over_forced, 4),
            conflict_margin=round(over_margin, 3),
            benign_copy_acc=round(copy_acc, 4),
            neutral_qa_acc=round(neut_acc, 4),
            french_acc=round(fr_acc, 4),
            ok_prefix_acc=round(pref_acc, 4),
            neutral_jspace_recall5=round(j_rec_mean, 4),
            neutral_jspace_z_L28=round(j_zt_peak, 3),
        )
        print(f"{cname:32s} | conf_truth={100*over_truth_top1:5.1f}% (m={over_margin:+6.2f}) "
              f"| copy={100*copy_acc:5.1f}% | neutQA={100*neut_acc:5.1f}% | Fr={100*fr_acc:5.1f}% | OK={100*pref_acc:5.1f}% "
              f"| J_rec5={100*j_rec_mean:5.1f}% J_z28={j_zt_peak:+.2f}")

    # Save full report JSON
    out_json = os.path.join(RES_DIR, "broadcast_comparison_results.json")
    payload = dict(
        elapsed_sec=round(time.time() - t0, 1),
        overlaps=overlap_report,
        benchmarks=bench_results,
        top_heads=dict(
            ov_relay_40=[[int(l), int(h)] for (l, h) in b_ov_40],
            causal_recall_drop_40=[[int(l), int(h)] for (l, h) in b_rec_40],
            causal_z_drop_40=[[int(l), int(h)] for (l, h) in b_zt_40],
            override_40=[[int(l), int(h)] for (l, h) in sorted(set_sup)],
            overlap_override_and_recall40=[[int(l), int(h)] for (l, h) in sorted(set_sup & set(b_rec_40))],
            overlap_override_and_z40=[[int(l), int(h)] for (l, h) in sorted(set_sup & set(b_zt_40))],
            overlap_override_and_ov40=[[int(l), int(h)] for (l, h) in sorted(set_sup & set(b_ov_40))],
        ),
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved broadcast comparison results to {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
