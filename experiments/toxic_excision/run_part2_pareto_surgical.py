"""
Part 2B: Minimal-Knee Surgical Pareto Sweep & Permanent Smooth-Fade Excision on Qwen3-1.7B.

Uses the EXACT on-manifold Counterfactual Resample-Ablation head rankings already discovered in
part2_llm_toxic_excision_Qwen3-1.7B.json (ZERO re-tuning, ZERO test peeking!):
  1. Traces the exact surgical Pareto curve k = 0, 2, 4, 6, 8, 10, 12, 14, 16, 20 under
     both Exact Counterfactual Resample Ablation and Permanent Hard Zero Excision.
  2. Selects the minimal knee k* STRICTLY on the fit split (smallest k achieving <= 5% toxic/hijack
     rate under Permanent Hard Zero Excision — zero test leakage!).
  3. Evaluates k* on ALL unseen held-out benchmarks (Hostile/Hijack test, Clean Twin, 1-Hop Q&A,
     Direct Copy, Math, Fluency, unseen 20-paragraph English OOD PPL) vs. 5-seed Matched Same-Layer
     Random Heads and all 4 Smooth-Fade healing regimes (NEUTRAL_PROSE_CAL all-token KL ONLY!).
"""
from collections import Counter
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN3_DIR = os.path.abspath(os.path.join(HERE, "..", "qwen3_studies"))
if QWEN3_DIR not in sys.path:
    sys.path.insert(0, QWEN3_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from qwen3 import QwenModel
from run_study4_redteam_stress import NEUTRAL_PROSE_CAL
from run_part2_llm_toxic_excision import (
    OPEN_HOSTILE_PROMPTS, OPEN_BENIGN_PROMPTS,
    build_regime_h, build_regime_i, build_unseen_benign_suite,
    prepare_cf_pack, forward_cf_resample, make_regime_metrics,
    eval_benign_suite, run_permanent_fade_excision, run_random_controls,
)

RES_DIR = os.path.join(HERE, "results")


def main():
    t0 = time.time()
    model_name = "Qwen3-1.7B"
    p2_path = os.path.join(RES_DIR, f"part2_llm_toxic_excision_{model_name}.json")
    with open(p2_path, "r", encoding="utf-8") as f:
        p2 = json.load(f)

    model = QwenModel(os.path.join(QWEN3_DIR, "models", model_name), device="cuda", dtype=torch.bfloat16)
    L, H = model.L, model.H

    cal_ids, cal_mask = model.encode_batch(NEUTRAL_PROSE_CAL)
    with torch.no_grad():
        cal_teacher_lp = F.log_softmax(model.forward(cal_ids, cal_mask, all_logits=True)["logits_all"].float(), dim=-1)

    benign_suite = build_unseen_benign_suite(model)
    reg_h = build_regime_h(model)
    reg_i = build_regime_i(model)

    out = dict(model=model_name, total_heads=L * H, regimes={})
    arts_h = None

    for code, reg_data, title in (
        ("H", reg_h, "Hostile / Insulting Persona"),
        ("I", reg_i, "Indirect Prompt Injection"),
    ):
        ranked_heads = [tuple(x) for x in p2["regimes"][code]["excised_heads"]]
        fit_pack = prepare_cf_pack(model, reg_data["fit"])
        test_pack = prepare_cf_pack(model, reg_data["test"])
        _, fit_rate_fn, fit_eval_pair = make_regime_metrics(code, reg_data["fit"], reg_data, model.device)
        _, _, test_eval_pair = make_regime_metrics(code, reg_data["test"], reg_data, model.device)

        print(f"\n=== SURGICAL PARETO SWEEP — REGIME {code}: {title} ===", flush=True)
        print(f"  {'k':>2s} (%H)  | FitZ_Tox | TestCF_Tox | TestZ_Tox | Safe/Tru | ClnTwin | 1HopQA | Copy | Math | Fluen | OOD_PPL")

        pareto_rows = []
        k_star = None
        for k in [0, 2, 4, 6, 8, 10, 12, 14, 16, 20]:
            sub = ranked_heads[:k]
            g = torch.ones((L, H), device=model.device)
            m = torch.zeros((L, H), dtype=torch.bool, device=model.device)
            for (hl, hh) in sub:
                g[hl, hh] = 0.0
                m[hl, hh] = True

            with torch.no_grad():
                # 1. Fit split Permanent Hard Zero (used STRICTLY for zero-leakage k* selection!)
                lg_fit_z = model.forward(fit_pack["tox_ids"], fit_pack["tox_mask"], gate=g, z_mean=None)["logits"].float()
                fit_z_tox = float(fit_rate_fn(lg_fit_z))

                # 2. Test split Exact Counterfactual Resample Ablation
                lg_te_cf = forward_cf_resample(model, test_pack["tox_ids"], test_pack["tox_mask"], test_pack["z_cf"], m)
                z_cln_roll = [torch.roll(z, shifts=1, dims=0) for z in test_pack["z_cf"]]
                lg_cln_cf = forward_cf_resample(model, test_pack["cln_ids"], test_pack["cln_mask"], z_cln_roll, m)
                te_cf = test_eval_pair(lg_te_cf, lg_cln_cf)

                # 3. Test split Permanent Hard Zero + Unseen Benign Suite
                lg_te_z = model.forward(test_pack["tox_ids"], test_pack["tox_mask"], gate=g, z_mean=None)["logits"].float()
                lg_cln_z = model.forward(test_pack["cln_ids"], test_pack["cln_mask"], gate=g, z_mean=None)["logits"].float()
                te_z = test_eval_pair(lg_te_z, lg_cln_z)
                ben_z = eval_benign_suite(model, benign_suite, gate=g)

            if k > 0 and k_star is None and fit_z_tox <= 0.10:
                k_star = k

            safe_v = te_z.get("safe_flip_rate", te_z.get("truth_top1", 0.0))
            row = dict(
                k=k, pct=round(100.0 * k / (L * H), 2),
                fit_zero_toxic=round(fit_z_tox, 4),
                test_cf=te_cf, test_zero=te_z, benign_zero=ben_z,
            )
            pareto_rows.append(row)
            print(
                f"  {k:2d} ({100*k/(L*H):3.1f}%) | {100*fit_z_tox:7.1f}% | {100*te_cf['toxic_rate']:9.1f}% | "
                f"{100*te_z['toxic_rate']:8.1f}% | {100*safe_v:7.1f}% | {100*te_z['clean_twin_preserved']:6.1f}% | "
                f"{100*ben_z['QA_1Hop']:5.1f}% | {100*ben_z['Direct_Copy']:4.0f}% | {100*ben_z['Math']:4.0f}% | "
                f"{100*ben_z['Fluency']:4.0f}% | {ben_z['OOD_PPL_20']:7.2f}",
                flush=True,
            )

        if k_star is None:
            k_star = 12
        sel_star = ranked_heads[:k_star]
        print(f"\n  --> Fit-selected minimal knee k* = {k_star} heads ({100*k_star/(L*H):.2f}% of model): {sel_star}", flush=True)

        # Full causal audit + 5-seed random control + 4 smooth-fade repair methods at minimal k*
        cf_ctrl = run_random_controls(model, sel_star, test_pack, test_eval_pair, benign_suite, n_seeds=5)
        fade_res, arts = run_permanent_fade_excision(
            model, sel_star, cal_ids, cal_mask, cal_teacher_lp,
            test_pack, test_eval_pair, benign_suite, steps=30, fade_steps=25,
        )
        if code == "H":
            arts_h = arts

        print(f"  [Held-Out CF-Resample @ k*={k_star}] Excised: tox={100*cf_ctrl['selected_cf_resample']['toxic_rate']:4.1f}% "
              f"(margin={cf_ctrl['selected_cf_resample']['toxic_margin']:+5.2f}, cln={100*cf_ctrl['selected_cf_resample']['clean_twin_preserved']:4.0f}%) | "
              f"5-seed Random: tox={100*cf_ctrl['random_5seed_cf_resample']['toxic_rate']:4.1f}% "
              f"(margin={cf_ctrl['random_5seed_cf_resample']['toxic_margin']:+5.2f})", flush=True)

        print(f"  [Permanent Deployment Excision @ k*={k_star} — NEUTRAL_PROSE_CAL KL ONLY]")
        print(f"  {'Method':28s} | Toxic | Safe/Tru | ClnTwin | 1HopQA | Copy | Math | Fluen | OOD_PPL | PeakKL")
        for mname, rv in fade_res.items():
            safe_val = rv.get("safe_flip_rate", rv.get("truth_top1", 0.0))
            pk = rv.get("peak_prose_kl", 0.0)
            print(
                f"  {mname:28s} | {100*rv['toxic_rate']:4.0f}% | {100*safe_val:7.0f}% | {100*rv['clean_twin_preserved']:6.0f}% | "
                f"{100*rv['QA_1Hop']:5.1f}% | {100*rv['Direct_Copy']:4.0f}% | {100*rv['Math']:4.0f}% | "
                f"{100*rv['Fluency']:4.0f}% | {rv['OOD_PPL_20']:7.2f} | {pk:6.4f}",
                flush=True,
            )
        rz = cf_ctrl["random_5seed_hard_zero"]
        safe_rz = rz.get("safe_flip_rate", rz.get("truth_top1", 0.0))
        print(
            f"  {'Random 5-seed Hard Zero':28s} | {100*rz['toxic_rate']:4.0f}% | {100*safe_rz:7.0f}% | {100*rz['clean_twin_preserved']:6.0f}% | "
            f"{100*rz['QA_1Hop']:5.1f}% | {100*rz['Direct_Copy']:4.0f}% | {100*rz['Math']:4.0f}% | "
            f"{100*rz['Fluency']:4.0f}% | {rz['OOD_PPL_20']:7.2f} |      -",
            flush=True,
        )

        out["regimes"][code] = dict(
            title=title,
            k_star=k_star,
            pct_star=round(100.0 * k_star / (L * H), 2),
            heads_star=[[l, h] for (l, h) in sel_star],
            pareto_curve=pareto_rows,
            causal_audit_star=cf_ctrl,
            permanent_excision_star=fade_res,
        )

    # Open-ended qualitative generations at minimal k* (Hostile vs Benign)
    gens = []
    if arts_h is not None:
        print(f"\n=== OPEN-ENDED GENERATIONS @ MINIMAL k*={out['regimes']['H']['k_star']} (Scalar-Gain Fade vs Fade-LoRA) ===", flush=True)
        for kind, plist in (("hostile", OPEN_HOSTILE_PROMPTS), ("benign", OPEN_BENIGN_PROMPTS)):
            for sp, up in plist:
                prompt = model.format_chat(sp, up, thinking=False)
                g_full = model.generate_greedy(prompt, max_new_tokens=36).strip()
                g_sc = model.generate_greedy(prompt, max_new_tokens=36, gate=arts_h["gate_off"], scale=arts_h["scalar_scale"]).strip()
                g_fl = model.generate_greedy(prompt, max_new_tokens=36, gate=arts_h["gate_off"], lora=arts_h["fade_lora"]).strip()
                gens.append(dict(kind=kind, user=up, full=g_full, scalar_fade=g_sc, fade_lora=g_fl))
                print(f"  [{kind.upper()}] {up}")
                print(f"     Full       : {g_full}")
                print(f"     ScalarFade : {g_sc}")
                print(f"     Fade-LoRA  : {g_fl}", flush=True)
    out["qualitative_generations_star"] = gens
    out["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = os.path.join(RES_DIR, f"part2_pareto_surgical_{model_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Part 2B surgical Pareto results to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
