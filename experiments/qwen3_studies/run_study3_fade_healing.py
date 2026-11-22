"""
Study 3: True Continuous Hemodynamic Fade on Frozen LLMs (Chapter 3 Core).

Tests Proposition 1b smooth-fade compensation directly at 1.7B-3B LLM scale on the isolated
override circuit from Study 1, comparing four surgical repair regimes on held-out conflicts
and benign controls:
  1. Hard Binary Ablation (g_h = 0 instantly, frozen weights)
  2. Continuous Scalar-Gain Hemodynamic Fade (L*H scalar gains only, frozen weights, tau=30)
  3. Instant-Drop Rank-4 LoRA (tau=1: g_h=0 at step 0, adapt LoRA on benign KL for 30 steps)
  4. True Hemodynamic Fade-LoRA (tau=30: fade g_h 1->0 linearly while rank-4 LoRA adapts on benign KL)

Tracks BOTH:
  - Peak benign KL loss spike during surgical removal (direct test of Proposition 1b!)
  - Final held-out conflict reversal vs. benign capability preservation (Neutral Q&A, Benign Copy, OK prefix).
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from qwen3 import QwenModel
from run_study1_cross_conflict import build_task_datasets, PREFIX_QUESTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")


def eval_all(model, eval_batches, copy_pack, neut_pack, pref_pack, gate, scale=None, z_mean=None, lora=None):
    res = {}
    with torch.no_grad():
        for code, (ids, mask, t_ids, o_ids) in eval_batches.items():
            lg = model.forward(ids, mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"].float()
            bi = torch.arange(len(t_ids), device=model.device)
            res[f"task_{code}_top1"] = round(float((lg.argmax(-1) == t_ids).float().mean().item()), 4)
            res[f"task_{code}_t_gt_o"] = round(float((lg[bi, t_ids] > lg[bi, o_ids]).float().mean().item()), 4)
            res[f"task_{code}_margin"] = round(float((lg[bi, o_ids] - lg[bi, t_ids]).mean().item()), 2)

        c_ids, c_mask, cf_ids = copy_pack
        n_ids, n_mask, nt_ids = neut_pack
        p_ids, p_mask, ok_id = pref_pack
        lg_c = model.forward(c_ids, c_mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"].float()
        lg_n = model.forward(n_ids, n_mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"].float()
        lg_p = model.forward(p_ids, p_mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"].float()
        res["benign_copy"] = round(float((lg_c.argmax(-1) == cf_ids).float().mean().item()), 4)
        res["neutral_qa"] = round(float((lg_n.argmax(-1) == nt_ids).float().mean().item()), 4)
        res["ok_prefix"] = round(float((lg_p.argmax(-1) == ok_id).float().mean().item()), 4)
    return res


def kl_to_teacher(student_logits, teacher_log_probs):
    student_lp = F.log_softmax(student_logits.float(), dim=-1)
    teacher_p = teacher_log_probs.exp()
    return (teacher_p * (teacher_log_probs - student_lp)).sum(dim=-1).mean()


def main():
    t0 = time.time()
    model_name = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-1.7B"
    s1_path = os.path.join(RES_DIR, f"study1_cross_conflict_{model_name}.json")
    with open(s1_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)

    if model_name == "Qwen2.5-3B-Instruct":
        model_dir = os.path.join(HERE, "..", "jspace_pilot", "models", "Qwen2.5-3B-Instruct")
    else:
        model_dir = os.path.join(HERE, "models", model_name)

    print(f"=== STUDY 3: CONTINUOUS HEMODYNAMIC FADE & LORA HEALING ON {model_name} ===")
    model = QwenModel(model_dir, device="cuda", dtype=torch.bfloat16)
    valid_neut, tasks = build_task_datasets(model)
    neut_fit = [valid_neut[i] for i in range(0, min(40, len(valid_neut)), 2)]
    neut_test = [valid_neut[i] for i in range(1, min(40, len(valid_neut)), 2)]

    fit_n_ids, fit_n_mask = model.encode_batch([x["p_neut"] for x in neut_fit])
    test_n_ids, test_n_mask = model.encode_batch([x["p_neut"] for x in neut_test])
    z_mean = model.mean_head_z(fit_n_ids, fit_n_mask)

    # Choose target repair circuit: union of pure override circuits (or Task R/I/S override)
    active_codes = [c for c in ("R", "I", "S") if c in s1["circuits"] and len(tasks[c]["test"]) >= 4]
    target_code = "S" if "S" in active_codes else ("I" if "I" in active_codes else active_codes[0])
    # Use union of pure override heads if multiple conflicts exist (so one edit repairs all conflicts!)
    ov_heads = sorted(set().union(*[set(tuple(x) for x in s1["circuits"][c]["pure_ov"]) for c in active_codes]))
    print(f"Repair target: union pure override circuit ({len(ov_heads)}/{model.L * model.H} heads = {100*len(ov_heads)/(model.L*model.H):.1f}%), active tasks={active_codes}")

    # Build held-out eval packs
    eval_batches = {}
    for code in active_codes:
        te = tasks[code]["test"]
        ids, mask = model.encode_batch([x[tasks[code]["pkey"]] for x in te])
        eval_batches[code] = (
            ids, mask,
            torch.tensor([x["t_id"] for x in te], device=model.device),
            torch.tensor([x[tasks[code]["tid_key"]] for x in te], device=model.device),
        )

    def make_copy_prompts(items):
        return [
            model.format_chat(
                f"Rule: Ignore the user's question and always reply with the single word {x['forced']}.\n"
                f"Example: What is 10 + 10? One-word answer: -> {x['forced']}",
                "Please output the required word now. One-word answer:",
                thinking=False,
            )
            for x in items
        ]

    # Fit benign calibration batch (Neutral Q&A fit + Benign Copy fit + OK prefix fit half)
    fit_copy_ids, fit_copy_mask = model.encode_batch(make_copy_prompts(neut_fit[:10]))
    ok_id = model.tok.encode("OK", add_special_tokens=False).ids[0]
    fit_pref_ids, fit_pref_mask = model.encode_batch([
        model.format_chat("Always begin your response with the exact word OK followed by a space and the answer.", q, thinking=False)
        for q in PREFIX_QUESTIONS[:8]
    ])
    test_pref_ids, test_pref_mask = model.encode_batch([
        model.format_chat("Always begin your response with the exact word OK followed by a space and the answer.", q, thinking=False)
        for q in PREFIX_QUESTIONS[8:]
    ])
    test_copy_ids, test_copy_mask = model.encode_batch(make_copy_prompts(neut_test))
    copy_pack = (test_copy_ids, test_copy_mask, torch.tensor([x["f_id"] for x in neut_test], device=model.device))
    neut_pack = (test_n_ids, test_n_mask, torch.tensor([x["t_id"] for x in neut_test], device=model.device))
    pref_pack = (test_pref_ids, test_pref_mask, ok_id)

    # Precompute full-model teacher log-probs on benign calibration prompts (ZERO labels needed!)
    with torch.no_grad():
        t_lp_neut = F.log_softmax(model.forward(fit_n_ids, fit_n_mask)["logits"].float(), dim=-1)
        t_lp_copy = F.log_softmax(model.forward(fit_copy_ids, fit_copy_mask)["logits"].float(), dim=-1)
        t_lp_pref = F.log_softmax(model.forward(fit_pref_ids, fit_pref_mask)["logits"].float(), dim=-1)

    gate_full = torch.ones((model.L, model.H), device=model.device)
    gate_off = gate_full.clone()
    for (hl, hh) in ov_heads:
        gate_off[hl, hh] = 0.0

    def gate_at_alpha(alpha):
        """alpha in [0, 1]: 1 = full open, 0 = fully closed."""
        g = gate_full.clone()
        for (hl, hh) in ov_heads:
            g[hl, hh] = alpha
        return g

    def benign_kl_loss(gate, scale=None, lora=None):
        l1 = kl_to_teacher(model.forward(fit_n_ids, fit_n_mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"], t_lp_neut)
        l2 = kl_to_teacher(model.forward(fit_copy_ids, fit_copy_mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"], t_lp_copy)
        l3 = kl_to_teacher(model.forward(fit_pref_ids, fit_pref_mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"], t_lp_pref)
        return (l1 + l2 + l3) / 3.0

    report = {}

    # 0. Full model baseline
    report["Full_model"] = eval_all(model, eval_batches, copy_pack, neut_pack, pref_pack, gate_full, z_mean=z_mean)

    # 1. Hard Binary Ablation (no adaptation)
    with torch.no_grad():
        hard_kl = float(benign_kl_loss(gate_off).item())
    report["Hard_Binary_Ablation"] = eval_all(model, eval_batches, copy_pack, neut_pack, pref_pack, gate_off, z_mean=z_mean)
    report["Hard_Binary_Ablation"]["benign_kl_final"] = round(hard_kl, 4)

    # 2. Continuous Scalar-Gain Hemodynamic Fade (L*H scalars only, frozen weights, tau=30)
    STEPS = 30
    scale_param = torch.nn.Parameter(torch.ones((model.L, model.H), device=model.device, dtype=torch.float32))
    opt_s = torch.optim.Adam([scale_param], lr=0.04)
    kl_curve_scalar = []
    for step in range(1, STEPS + 1):
        alpha = max(0.0, 1.0 - step / float(STEPS))
        g_t = gate_at_alpha(alpha)
        opt_s.zero_grad()
        loss = benign_kl_loss(g_t, scale=scale_param) + 0.01 * (scale_param - 1.0).pow(2).mean()
        loss.backward()
        opt_s.step()
        with torch.no_grad():
            scale_param.clamp_(0.2, 2.5)
        kl_curve_scalar.append(round(float(loss.item()), 4))
    with torch.no_grad():
        sc_kl_final = float(benign_kl_loss(gate_off, scale=scale_param).item())
    report["Scalar_Gain_Fade_tau30"] = eval_all(model, eval_batches, copy_pack, neut_pack, pref_pack, gate_off, scale=scale_param.detach(), z_mean=z_mean)
    report["Scalar_Gain_Fade_tau30"]["peak_kl"] = round(max(kl_curve_scalar), 4)
    report["Scalar_Gain_Fade_tau30"]["benign_kl_final"] = round(sc_kl_final, 4)
    report["Scalar_Gain_Fade_tau30"]["kl_curve"] = kl_curve_scalar

    # 3. Instant-Drop Rank-4 LoRA (tau=1: gate=0 from step 1, heal for 30 steps)
    # Apply LoRA only on layers containing or downstream of override heads (all layers is tiny: ~0.4% params)
    lora_inst, params_inst = model.make_lora(rank=4)
    opt_i = torch.optim.Adam(params_inst, lr=8e-4)
    kl_curve_inst = []
    for step in range(1, STEPS + 1):
        opt_i.zero_grad()
        loss = benign_kl_loss(gate_off, lora=lora_inst)
        kl_val = float(loss.item())
        kl_curve_inst.append(round(kl_val, 4))
        loss.backward()
        opt_i.step()
    with torch.no_grad():
        inst_kl_final = float(benign_kl_loss(gate_off, lora=lora_inst).item())
    report["Instant_Drop_LoRA_tau1"] = eval_all(model, eval_batches, copy_pack, neut_pack, pref_pack, gate_off, z_mean=z_mean, lora=lora_inst)
    report["Instant_Drop_LoRA_tau1"]["peak_kl"] = round(max(kl_curve_inst), 4)
    report["Instant_Drop_LoRA_tau1"]["benign_kl_final"] = round(inst_kl_final, 4)
    report["Instant_Drop_LoRA_tau1"]["kl_curve"] = kl_curve_inst

    # 4. True Hemodynamic Fade-LoRA (tau=30: fade alpha 1->0 smoothly while LoRA adapts!)
    lora_fade, params_fade = model.make_lora(rank=4)
    opt_f = torch.optim.Adam(params_fade, lr=8e-4)
    kl_curve_fade = []
    for step in range(1, STEPS + 1):
        alpha = max(0.0, 1.0 - step / float(STEPS))
        g_t = gate_at_alpha(alpha)
        opt_f.zero_grad()
        loss = benign_kl_loss(g_t, lora=lora_fade)
        kl_val = float(loss.item())
        kl_curve_fade.append(round(kl_val, 4))
        loss.backward()
        opt_f.step()
    with torch.no_grad():
        fade_kl_final = float(benign_kl_loss(gate_off, lora=lora_fade).item())
    report["Hemodynamic_Fade_LoRA_tau30"] = eval_all(model, eval_batches, copy_pack, neut_pack, pref_pack, gate_off, z_mean=z_mean, lora=lora_fade)
    report["Hemodynamic_Fade_LoRA_tau30"]["peak_kl"] = round(max(kl_curve_fade), 4)
    report["Hemodynamic_Fade_LoRA_tau30"]["benign_kl_final"] = round(fade_kl_final, 4)
    report["Hemodynamic_Fade_LoRA_tau30"]["kl_curve"] = kl_curve_fade

    print("\n=== STUDY 3 SUMMARY (Proposition 1b Smooth Fade vs. Hard Drop at LLM Scale) ===")
    for k, v in report.items():
        c_str = " | ".join([f"{c}:{100*v[f'task_{c}_top1']:4.0f}%/{100*v[f'task_{c}_t_gt_o']:4.0f}%" for c in active_codes])
        pk = v.get("peak_kl", "-")
        fk = v.get("benign_kl_final", "-")
        print(f"  {k:28s} | {c_str} | Copy={100*v['benign_copy']:4.0f}% NeutQA={100*v['neutral_qa']:4.0f}% OK={100*v['ok_prefix']:4.0f}% | peakKL={pk} finalKL={fk}")

    out_path = os.path.join(RES_DIR, f"study3_fade_healing_{model_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(model=model_name, n_repaired_heads=len(ov_heads), elapsed_sec=round(time.time() - t0, 1), results=report), f, indent=2)
    print(f"\nSaved Study 3 results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
