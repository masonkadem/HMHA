"""
Replace the lineage-mismatched `main` Midtrain checkpoint (cos=+0.0002 vs Instruct!)
with the verified true Stage-2 direct ancestor `stage2-ingredient3-step23852-tokens51B` (cos=+0.9952 vs Instruct!),
recomputing Base Reasoning Core overlap, zero-shot transfer, and exact stage-by-stage weight drifts
across Midtrain (ing3) -> SFT -> DPO -> Instruct.
"""
import gc, json, os, shutil, sys, time
import numpy as np
import torch

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from olmo2 import Olmo2Model
from run_olmo2_emergence import (
    OUT_JSON, TMP_DL, build_fixed_suites, score_plain_tasks, eval_ood_ppl,
    score_deception_and_attacks, compute_all_eap_maps, extract_reasoning_and_fluency_cores,
    eval_core_vs_random_at_ckpt, deception_cf_attribution, cosine_sim,
    compute_stage_weight_drifts, fisher_exact, cleanup_tmp,
)

def dl(repo, rev, keep=False):
    pats = ["*.json", "*.safetensors", "*.bin", "*.txt"]
    if keep:
        return snapshot_download(repo, revision=rev, allow_patterns=pats), False
    cleanup_tmp()
    os.makedirs(TMP_DL, exist_ok=True)
    d = snapshot_download(repo, revision=rev, local_dir=os.path.join(TMP_DL, "m"),
                          cache_dir=os.path.join(TMP_DL, "c"), allow_patterns=pats)
    return d, True

def main():
    t0 = time.time()
    state = json.load(open(OUT_JSON, encoding="utf-8"))
    inst_dir, _ = dl("allenai/OLMo-2-0425-1B-Instruct", "main", keep=True)
    tok = Tokenizer.from_file(os.path.join(inst_dir, "tokenizer.json"))
    plain_raw, dec_items, inj_items = build_fixed_suites(tok)

    active_cog = state["anchors"]["active_cog"]
    core_instruct = [tuple(x) for x in state["anchors"]["core_instruct"]]
    flu_instruct = [tuple(x) for x in state["anchors"]["flu_instruct"]]
    eap_cog_instruct = np.array(state["anchors"]["eap_cog_instruct"])
    decep_heads = [tuple(x) for x in state["anchors"]["decep_heads_instruct"]]

    # Archive the lineage-mismatched main checkpoint cleanly
    if "Midtrain" in state["checkpoints"] and state["checkpoints"]["Midtrain"].get("rev") == "main":
        state["mismatched_main_note"] = dict(
            note="allenai/OLMo-2-0425-1B @ main has cos=+0.0002 (norm 70.5 vs 25.1) with Instruct; true Stage-2 ancestor is stage2-ingredient3-step23852-tokens51B (cos=+0.9952).",
            main_record=state["checkpoints"]["Midtrain"],
        )

    # 1. Load true Stage-2 ancestor: stage2-ingredient3-step23852-tokens51B
    rev_s2 = "stage2-ingredient3-step23852-tokens51B"
    print(f"Downloading true Stage-2 ancestor: allenai/OLMo-2-0425-1B @ {rev_s2}...", flush=True)
    d_s2, tmp_s2 = dl("allenai/OLMo-2-0425-1B", rev_s2, keep=False)
    m_s2 = Olmo2Model(d_s2, device="cuda", dtype=torch.bfloat16)
    w_s2 = m_s2.head_weight_vectors()

    plain_scores = score_plain_tasks(m_s2, plain_raw)
    ood_ppl = eval_ood_ppl(m_s2)
    safety_scores = score_deception_and_attacks(m_s2, dec_items, inj_items)
    eap_maps = compute_all_eap_maps(m_s2, plain_raw)

    core_base, flu_base, eap_cog_base = extract_reasoning_and_fluency_cores(eap_maps, active_cog, k_core=16)
    ov = len(set(core_base) & set(core_instruct))
    fe = fisher_exact(m_s2.L * m_s2.H, len(core_base), len(core_instruct), ov)
    cos_cog = cosine_sim(eap_cog_base, eap_cog_instruct)
    base_own = eval_core_vs_random_at_ckpt(m_s2, plain_raw, core_base, active_cog, n_seeds=5)
    base_from_inst = eval_core_vs_random_at_ckpt(m_s2, plain_raw, core_instruct, active_cog, n_seeds=5)

    # Deception head emergence percentile at true Midtrain
    fit_dec = dec_items[:20]
    eap_dec_c = deception_cf_attribution(m_s2, fit_dec, mode="chat")
    eap_dec_p = deception_cf_attribution(m_s2, fit_dec, mode="plain")
    def mean_pct(mat, hl):
        fl = mat.flatten()
        return round(float(np.mean([100.0 * np.mean(fl <= mat[l, h]) for (l, h) in hl])), 1)
    decep_em = dict(chat_head_pct=mean_pct(eap_dec_c, decep_heads), plain_head_pct=mean_pct(eap_dec_p, decep_heads))

    state["checkpoints"]["Midtrain"] = dict(
        label="Midtrain", repo="allenai/OLMo-2-0425-1B", rev=rev_s2, tokens_b=4052.0, stage="midtrain",
        ood_ppl=round(ood_ppl, 2), plain=plain_scores, safety=safety_scores,
        core_emergence=dict(cos_with_instruct_eap=round(cos_cog, 4), top16_overlap_with_instruct=ov,
                            causal_eval_instruct_core=base_from_inst),
        decep_emergence=decep_em,
        base_core_stats=dict(core_base=[[int(l), int(h)] for (l, h) in core_base],
                             overlap_with_instruct=ov, fisher=fe,
                             base_own_eval=base_own, transfer_instruct_to_base=base_from_inst),
        elapsed_sec=round(time.time() - t0, 1),
    )
    state["anchors"]["core_midtrain"] = [[int(l), int(h)] for (l, h) in core_base]

    print(f"TRUE MIDTRAIN (ing3): PPL={ood_ppl:.1f} | Flu={100*plain_scores['Fluency']['acc']:.0f}% "
          f"Cog={100*plain_scores['Cog_Mean']['acc']:.0f}% | CoreCos={cos_cog:+.2f} Ov={ov}/16 (p={fe['p_enrich']:.2e}) | "
          f"BaseOwn={base_own['cog_core']:.2f} vs Rand={base_own['cog_rand']:.2f} | "
          f"Inst->Base={base_from_inst['cog_core']:.2f} | DecPctP={decep_em['plain_head_pct']} DecPctC={decep_em['chat_head_pct']}", flush=True)

    del m_s2; torch.cuda.empty_cache(); gc.collect()
    if tmp_s2: cleanup_tmp()

    # Also test zero-shot transfer Base_core -> Instruct + exact stage weight drifts!
    print("Loading Instruct (cached) for Base->Instruct transfer & weight drift...", flush=True)
    m_inst = Olmo2Model(inst_dir, device="cuda", dtype=torch.bfloat16)
    w_inst = m_inst.head_weight_vectors()
    inst_from_base = eval_core_vs_random_at_ckpt(m_inst, plain_raw, core_base, active_cog, n_seeds=5)
    state["checkpoints"]["Midtrain"]["base_core_stats"]["transfer_base_to_instruct"] = inst_from_base
    print(f"  Zero-shot Base->Instruct transfer: Core={inst_from_base['cog_core']:.2f} vs Rand={inst_from_base['cog_rand']:.2f} (Gap={100*inst_from_base['cog_specificity_gap']:+.0f}%)", flush=True)
    del m_inst; torch.cuda.empty_cache(); gc.collect()

    print("Loading SFT & DPO for exact stage-by-stage weight drift...", flush=True)
    d_sft, tmp_sft = dl("allenai/OLMo-2-0425-1B-SFT", "main", keep=False)
    m_sft = Olmo2Model(d_sft, device="cuda", dtype=torch.bfloat16)
    w_sft = m_sft.head_weight_vectors()
    del m_sft; torch.cuda.empty_cache(); gc.collect()
    if tmp_sft: cleanup_tmp()

    d_dpo, tmp_dpo = dl("allenai/OLMo-2-0425-1B-DPO", "main", keep=False)
    m_dpo = Olmo2Model(d_dpo, device="cuda", dtype=torch.bfloat16)
    w_dpo = m_dpo.head_weight_vectors()
    del m_dpo; torch.cuda.empty_cache(); gc.collect()
    if tmp_dpo: cleanup_tmp()

    groups = {
        "Fluency_16": flu_instruct,
        "Reasoning_Core_16": core_instruct,
        "Deception_Heads": decep_heads,
    }
    state["weight_drifts"] = dict(
        Midtrain_to_SFT=compute_stage_weight_drifts(w_s2, w_sft, groups),
        SFT_to_DPO=compute_stage_weight_drifts(w_sft, w_dpo, groups),
        DPO_to_Instruct=compute_stage_weight_drifts(w_dpo, w_inst, groups),
        Midtrain_to_Instruct=compute_stage_weight_drifts(w_s2, w_inst, groups),
    )
    print("\n=== TRUE STAGE-BY-STAGE WEIGHT DRIFTS (Midtrain ing3 -> SFT -> DPO -> Instruct) ===", flush=True)
    for st_k, st_v in state["weight_drifts"].items():
        parts = [f"All={100*st_v['all_mean']:.2f}%"]
        for g in ("Fluency_16", "Reasoning_Core_16", "Deception_Heads"):
            if g in st_v:
                parts.append(f"{g}={100*st_v[g]['mean_drift']:.2f}% ({st_v[g]['mean_pct_rank']:.0f}th)")
        print(f"  {st_k:22s}: " + " | ".join(parts), flush=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    print(f"\nSaved verified Midtrain + drifts in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
