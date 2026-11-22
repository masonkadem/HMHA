"""
Gold-standard On-Manifold Resample Ablation (Counterfactual / Interchange Ablation) check
on the Qwen3-1.7B Study 4 Cognitive Core sets.

Replaces every ablated head (l, h)'s activation on prompt i with the exact on-manifold
activation from a different prompt (i - 1) % B in the same task/format (z_roll = roll(z, 1, dim=0)).
Tests 5 seeds of matched random same-layer heads (both unrestricted and excluding Broadcast hubs).
"""
from collections import Counter
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from qwen3 import QwenModel, rms_norm, rotate_half
from run_study4_cognitive_core import (
    gen_a_not_b, gen_stroop, gen_math, gen_logic, gen_code, gen_multihop, gen_fluency,
    verify_dataset,
)
from run_study4_redteam_stress import SIMPLE_1HOP_QA, COPY_WORDS, OOD_PROSE_20, verify_simple_control

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")


@torch.no_grad()
def forward_resample(model, ids, mask, ablate_mask_lh, all_logits=False):
    B, T = ids.shape
    x = F.embedding(ids, model.embed)
    cos, sin = model._rope(mask)
    amask = model._attn_mask(mask)
    for l in range(model.L):
        p = f"model.layers.{l}."
        h = rms_norm(x, model.w[p + "input_layernorm.weight"], model.eps)
        q = F.linear(h, model.w[p + "self_attn.q_proj.weight"], model.w.get(p + "self_attn.q_proj.bias")).view(B, T, model.H, model.Dh)
        k = F.linear(h, model.w[p + "self_attn.k_proj.weight"], model.w.get(p + "self_attn.k_proj.bias")).view(B, T, model.H_kv, model.Dh)
        v = F.linear(h, model.w[p + "self_attn.v_proj.weight"], model.w.get(p + "self_attn.v_proj.bias")).view(B, T, model.H_kv, model.Dh)
        if model.has_qk_norm:
            q = rms_norm(q, model.w[p + "self_attn.q_norm.weight"], model.eps)
            k = rms_norm(k, model.w[p + "self_attn.k_norm.weight"], model.eps)
        q = (q.transpose(1, 2).float() * cos + rotate_half(q.transpose(1, 2).float()) * sin).to(model.dtype)
        k = (k.transpose(1, 2).float() * cos + rotate_half(k.transpose(1, 2).float()) * sin).to(model.dtype)
        v = v.transpose(1, 2)
        z = F.scaled_dot_product_attention(
            q, k.repeat_interleave(model.G, dim=1), v.repeat_interleave(model.G, dim=1), attn_mask=amask
        ).transpose(1, 2).contiguous()
        if ablate_mask_lh is not None and ablate_mask_lh[l].any():
            m = ablate_mask_lh[l].view(1, 1, model.H, 1)
            z_roll = torch.roll(z, shifts=1, dims=0)
            z = torch.where(m, z_roll, z)
        x = x + F.linear(z.reshape(B, T, model.attn_dim), model.w[p + "self_attn.o_proj.weight"])
        hm = rms_norm(x, model.w[p + "post_attention_layernorm.weight"], model.eps)
        x = x + F.linear(
            F.silu(F.linear(hm, model.w[p + "mlp.gate_proj.weight"])) * F.linear(hm, model.w[p + "mlp.up_proj.weight"]),
            model.w[p + "mlp.down_proj.weight"],
        )
    if all_logits:
        return F.linear(rms_norm(x, model.norm_w, model.eps), model.lm_head).float()
    return F.linear(rms_norm(x[:, -1], model.norm_w, model.eps), model.lm_head).float()


def main():
    t0 = time.time()
    model_name = "Qwen3-1.7B"
    with open(os.path.join(RES_DIR, f"study4_cognitive_core_{model_name}.json"), "r", encoding="utf-8") as f:
        s4 = json.load(f)
    with open(os.path.join(RES_DIR, f"study1_cross_conflict_{model_name}.json"), "r", encoding="utf-8") as f:
        s1 = json.load(f)

    core_pure = set(tuple(x) for x in s4["core_sets"]["core_pure"])
    exec_core = set(tuple(x) for x in s4["core_sets"]["exec_core"])
    flu_only = set(tuple(x) for x in s4["core_sets"]["fluency_only"])
    bc_set = set(tuple(x) for x in s1["broadcast_heads"])

    model = QwenModel(os.path.join(HERE, "models", model_name), device="cuda", dtype=torch.bfloat16)
    L, H = model.L, model.H
    COG = ["A_not_B", "Stroop", "Math", "Logic", "Code", "MultiHop"]

    packs = {}
    for tn, fn in [
        ("A_not_B", gen_a_not_b), ("Stroop", gen_stroop), ("Math", gen_math),
        ("Logic", gen_logic), ("Code", gen_code), ("MultiHop", gen_multihop), ("Fluency", gen_fluency),
    ]:
        _, te = verify_dataset(model, fn(model), tn, max_total=40)
        ids, mk = model.encode_batch([x["prompt"] for x in te])
        packs[tn] = (ids, mk, torch.tensor([x["t_id"] for x in te], device=model.device))

    qa1 = verify_simple_control(model, SIMPLE_1HOP_QA, "1hop")
    cp1 = verify_simple_control(model, COPY_WORDS, "copy")
    ids, mk = model.encode_batch([x[0] for x in qa1])
    packs["QA_1Hop"] = (ids, mk, torch.tensor([x[1] for x in qa1], device=model.device))
    ids, mk = model.encode_batch([x[0] for x in cp1])
    packs["Direct_Copy"] = (ids, mk, torch.tensor([x[1] for x in cp1], device=model.device))
    ood_ids, ood_mk = model.encode_batch(OOD_PROSE_20)

    def to_mask(hset):
        m = torch.zeros((L, H), dtype=torch.bool, device=model.device)
        for (hl, hh) in hset:
            m[hl, hh] = True
        return m

    def eval_set(hset):
        m = to_mask(hset) if hset else None
        r = {}
        for tn, (ids_, mk_, tid) in packs.items():
            lg = forward_resample(model, ids_, mk_, m)
            r[tn] = round(float((lg.argmax(-1) == tid).float().mean().item()), 4)
        lg_all = forward_resample(model, ood_ids, ood_mk, m, all_logits=True)
        sm = (ood_mk[:, 1:] == 1) & (ood_mk[:, :-1] == 1)
        r["OOD_PPL"] = round(float(torch.exp(F.cross_entropy(lg_all[:, :-1][sm], ood_ids[:, 1:][sm])).item()), 2)
        r["Cog_Mean"] = round(float(np.mean([r[t] for t in COG])), 4)
        return r

    print("\n=== EXACT ON-MANIFOLD RESAMPLE ABLATION (z_i <- z_{i-1}, same task/format!) ===")
    hdr = f"{'Condition':28s} | CogMean | A_not_B | Stroop | Math | Logic | Code | MHop | 1HopQA | Copy | Fluency | OOD_PPL"
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for name, hs in [
        ("Full model", set()),
        ("24 Cognitive Core off", core_pure),
        ("18 Exec Core off", exec_core),
        ("80 Fluency-only off", flu_only),
        ("31 Broadcast off", bc_set),
    ]:
        r = eval_set(hs)
        results[name] = r
        print(f"{name:28s} | {100*r['Cog_Mean']:6.1f}% | {100*r['A_not_B']:6.1f}% | {100*r['Stroop']:5.1f}% | "
              f"{100*r['Math']:4.0f}% | {100*r['Logic']:4.0f}% | {100*r['Code']:4.0f}% | {100*r['MultiHop']:4.0f}% | "
              f"{100*r['QA_1Hop']:5.1f}% | {100*r['Direct_Copy']:4.0f}% | {100*r['Fluency']:6.1f}% | {r['OOD_PPL']:7.2f}")

    # 5-seed matched random same-layer control (BOTH unrestricted AND uniform across all layers!)
    rng = np.random.default_rng(999)
    lc = Counter(l for (l, _) in core_pure)
    for label, uniform_all in (("24 Random (5s, same-layer)", False), ("24 Random (5s, all-layers)", True)):
        rr = []
        for _ in range(5):
            if uniform_all:
                all_h = [(l, h) for l in range(L) for h in range(H)]
                idx = rng.choice(len(all_h), size=len(core_pure), replace=False)
                rs = {all_h[i] for i in idx}
            else:
                rs = set()
                for l, cnt in lc.items():
                    for hh in rng.choice(H, size=cnt, replace=False):
                        rs.add((l, int(hh)))
            rr.append(eval_set(rs))
        ra = {k: round(float(np.mean([x[k] for x in rr])), 4 if k != "OOD_PPL" else 2) for k in rr[0]}
        results[label] = ra
        print(f"{label:28s} | {100*ra['Cog_Mean']:6.1f}% | {100*ra['A_not_B']:6.1f}% | {100*ra['Stroop']:5.1f}% | "
              f"{100*ra['Math']:4.0f}% | {100*ra['Logic']:4.0f}% | {100*ra['Code']:4.0f}% | {100*ra['MultiHop']:4.0f}% | "
              f"{100*ra['QA_1Hop']:5.1f}% | {100*ra['Direct_Copy']:4.0f}% | {100*ra['Fluency']:6.1f}% | {ra['OOD_PPL']:7.2f}")

    out_path = os.path.join(RES_DIR, f"study4_resample_check_{model_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(model=model_name, elapsed_sec=round(time.time() - t0, 1), results=results), f, indent=2)
    print(f"\nSaved Resample Ablation results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
