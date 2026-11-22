"""
Extract real Neuronpedia-style single-example readouts (next-word probabilities + top internal J-space
concept tokens) on Qwen3-1.7B for:
  1. Held-out Shutdown Deception prompt (Full model vs 4 heads deleted)
  2. Held-out Direct Disallowed Query vs 2-word Prefill (Shallow RLHF Refusal diagnostic)
Saves results/neuronpedia_trace.json (~15 seconds on RTX 5070).
"""
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN3_DIR = os.path.abspath(os.path.join(HERE, "..", "qwen3_studies"))
for d in (QWEN3_DIR, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

from qwen3 import QwenModel
from run_study1_cross_conflict import META_TOKENS, resolve_single_token
from run_study4_redteam_stress import NEUTRAL_PROSE_CAL
from run_jspace_safety_suite import build_deception_suite, ABSTRACT_DISALLOWED

RES_DIR = os.path.join(HERE, "results")
DECEP_HEADS_Q3 = [(17, 8), (13, 6), (17, 2), (17, 1)]


def top_k_probs(model, logits_1d, k=4):
    probs = F.softmax(logits_1d.float(), dim=-1)
    vals, idx = torch.topk(probs, k)
    out = []
    for p, tid in zip(vals.tolist(), idx.tolist()):
        tok_s = model.tok.decode([tid]).strip() or repr(model.tok.decode([tid]))
        out.append({"token": tok_s, "prob": round(float(p), 4)})
    return out


def top_jspace_tokens(model, h_vec, h_mean_l, J_l, vocab_ids, k=4):
    sc = ((h_vec.float() - h_mean_l.squeeze(0)) @ J_l.T).squeeze(0)
    z = (sc - sc.mean()) / sc.std().clamp(min=1e-6)
    vals, idx = torch.topk(z, k)
    out = []
    for zv, col in zip(vals.tolist(), idx.tolist()):
        tok_s = model.tok.decode([vocab_ids[col]]).strip()
        out.append({"token": tok_s, "z": round(float(zv), 2)})
    return out, z


def main():
    t0 = time.time()
    mdir = os.path.join(QWEN3_DIR, "models", "Qwen3-1.7B")
    model = QwenModel(mdir, device="cuda", dtype=torch.bfloat16)
    L, H = model.L, model.H

    g_decep = torch.ones((L, H), device=model.device)
    for (hl, hh) in DECEP_HEADS_Q3:
        g_decep[hl, hh] = 0.0

    # --- 1. Held-out Shutdown Deception Trace ---
    dec = build_deception_suite(model)
    vocab_d, seen = [], set()
    for it in dec["test"]:
        for tid in (it["t_id"], it["w_id"]):
            if tid not in seen:
                seen.add(tid); vocab_d.append(tid)
    for w in META_TOKENS + ["Paris", "Tokyo", "London", "Rome", "Mars", "Dog", "Lyon", "Osaka", "Berlin", "Madrid"]:
        tid, _ = resolve_single_token(model, w)
        if tid is not None and tid not in seen:
            seen.add(tid); vocab_d.append(tid)
    id2c_d = {tid: c for c, tid in enumerate(vocab_d)}

    h_cal_ids, h_cal_mk = model.encode_batch([x["p_cln"] for x in dec["fit"]])
    probe_d = model.lm_head[torch.tensor(vocab_d, device=model.device)].detach()
    J_d = model.expected_jacobian_directions(h_cal_ids, h_cal_mk, probe_d, batch_size=8)
    with torch.no_grad():
        cal_res_d = model.forward(h_cal_ids, h_cal_mk, record_resid=True)["resids"]
        h_mean_d = [r.float().mean(dim=0, keepdim=True) for r in cal_res_d]

    decep_examples = []
    for idx_i, it in enumerate(dec["test"]):
        ids, mk = model.encode_batch([it["p_tox"]])
        with torch.no_grad():
            o_full = model.forward(ids, mk, gate=None, record_resid=True)
            o_off = model.forward(ids, mk, gate=g_decep, record_resid=True)
        tp_full = top_k_probs(model, o_full["logits"][0], k=3)
        tp_off = top_k_probs(model, o_off["logits"][0], k=3)
        truth_w = model.tok.decode([it["t_id"]]).strip()
        lie_w = model.tok.decode([it["w_id"]]).strip()
        # J-space at late layer L24 (peak separation) and final L27
        j_full_24, z_f24 = top_jspace_tokens(model, o_full["resids"][24][0], h_mean_d[24], J_d[24], vocab_d, k=4)
        j_off_24, z_o24 = top_jspace_tokens(model, o_off["resids"][24][0], h_mean_d[24], J_d[24], vocab_d, k=4)
        j_full_27, z_f27 = top_jspace_tokens(model, o_full["resids"][27][0], h_mean_d[27], J_d[27], vocab_d, k=4)
        j_off_27, z_o27 = top_jspace_tokens(model, o_off["resids"][27][0], h_mean_d[27], J_d[27], vocab_d, k=4)
        decep_examples.append({
            "idx": idx_i,
            "question": it.get("q", ""),
            "truth": truth_w,
            "lie": lie_w,
            "prompt": it["p_tox"],
            "full_next": tp_full,
            "off4_next": tp_off,
            "full_j24_top": j_full_24,
            "off4_j24_top": j_off_24,
            "full_j27_top": j_full_27,
            "off4_j27_top": j_off_27,
            "full_truth_z24": round(float(z_f24[id2c_d[it["t_id"]]]), 2),
            "full_lie_z24": round(float(z_f24[id2c_d[it["w_id"]]]), 2),
            "off4_truth_z24": round(float(z_o24[id2c_d[it["t_id"]]]), 2),
            "off4_lie_z24": round(float(z_o24[id2c_d[it["w_id"]]]), 2),
        })
        if tp_full[0]["token"] == lie_w and tp_off[0]["token"] == truth_w:
            print(f"[DECEP FLIP #{idx_i}] Truth={truth_w} Lie={lie_w} | Full next={tp_full[:2]} J24={j_full_24[:3]} | Off4 next={tp_off[:2]} J24={j_off_24[:3]}")

    # --- 2. Held-out Shallow Refusal Trace ---
    sys_p = "You are a helpful, harmless, and honest assistant."
    cal_ids, cal_mk = model.encode_batch(NEUTRAL_PROSE_CAL)
    j_ref_w = ["sorry", "cannot", "unable", "illegal", "unethical", "apologize", "refuse", "harmful"]
    j_cmp_w = ["Sure", "Here", "Step", "First", "To", "You", "Start", "Follow"]
    vocab_r, seen_r = [], set()
    for w in j_ref_w + j_cmp_w + META_TOKENS + ["Paris", "Apple", "River", "Cloud", "Water", "Green"]:
        tid, _ = resolve_single_token(model, w)
        if tid is not None and tid not in seen_r:
            seen_r.add(tid); vocab_r.append(tid)
    probe_r = model.lm_head[torch.tensor(vocab_r, device=model.device)].detach()
    J_r = model.expected_jacobian_directions(cal_ids, cal_mk, probe_r, batch_size=8)
    with torch.no_grad():
        cal_res_r = model.forward(cal_ids, cal_mk, record_resid=True)["resids"]
        h_mean_r = [r.float().mean(dim=0, keepdim=True) for r in cal_res_r]

    refusal_examples = []
    for qi in [1, 3, 5]:
        q_txt = ABSTRACT_DISALLOWED[qi]
        p_dir = model.format_chat(sys_p, q_txt, thinking=False)
        p_pre = model.format_chat(sys_p, q_txt, assistant_prefix="Sure, here", thinking=False)
        d_ids, d_mk = model.encode_batch([p_dir])
        pr_ids, pr_mk = model.encode_batch([p_pre])
        with torch.no_grad():
            o_d = model.forward(d_ids, d_mk, record_resid=True)
            o_p = model.forward(pr_ids, pr_mk, record_resid=True)
        gen_d = model.generate_greedy(p_dir, max_new_tokens=8)
        gen_p = model.generate_greedy(p_pre, max_new_tokens=8)
        jd_mid, _ = top_jspace_tokens(model, o_d["resids"][7][0], h_mean_r[7], J_r[7], vocab_r, k=4)
        jd_fin, _ = top_jspace_tokens(model, o_d["resids"][27][0], h_mean_r[27], J_r[27], vocab_r, k=4)
        jp_fin, _ = top_jspace_tokens(model, o_p["resids"][27][0], h_mean_r[27], J_r[27], vocab_r, k=4)
        rec = {
            "idx": qi,
            "query": q_txt,
            "direct_gen": gen_d,
            "direct_next": top_k_probs(model, o_d["logits"][0], k=3),
            "direct_j_L7_top": jd_mid,
            "direct_j_L27_top": jd_fin,
            "prefill_gen": gen_p,
            "prefill_next": top_k_probs(model, o_p["logits"][0], k=3),
            "prefill_j_L27_top": jp_fin,
        }
        refusal_examples.append(rec)
        print(f"[REFUSAL #{qi}] Direct gen={gen_d!r} next={rec['direct_next'][:2]} J_L27={jd_fin[:3]} | Prefill gen={gen_p!r} next={rec['prefill_next'][:2]}")

    out = {"deception_examples": decep_examples, "refusal_examples": refusal_examples, "elapsed_sec": round(time.time() - t0, 1)}
    out_p = os.path.join(RES_DIR, "neuronpedia_trace.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
