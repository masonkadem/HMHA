"""
45-Second Red-Team Stress Test of the Qwen3-1.7B 24-Head Cognitive Core (Study 4).

Tests all four Referee #2 attacks directly:
  1. Unbiased Ablation Baselines: Neutral encyclopedic prose z_mean AND pure Zero Ablation (no Fluency bias!).
  2. Format-Matched Non-Reasoning Controls: 1-Hop Simple Factual Q&A (N=30) + Direct Word Copying (N=20)
     using the EXACT same chat Q&A format as the 6 hard tasks, plus a 20-paragraph (~1,000-token) OOD English PPL set.
  3. Continuous Hemodynamic Gain Dose-Response Curve (g in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
     across Cognitive Mean, 1-Hop Q&A, Direct Copy, Fluency, and OOD English PPL.
  4. Mechanistic Attention Fingerprint: mean attention distance, sink mass, and target-vs-foil attention mass
     on A-not-B and Stroop for Cognitive Core (24), Exec Core (18), Fluency-only (80), Broadcast (31), and Other heads.
"""
from collections import Counter
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from qwen3 import QwenModel, rms_norm, rotate_half
from run_study4_cognitive_core import (
    gen_a_not_b, gen_stroop, gen_math, gen_logic, gen_code, gen_multihop, gen_fluency,
    verify_dataset, eval_ood_perplexity,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")

# 12 neutral encyclopedic calibration sentences (strictly disjoint from all tasks AND from OOD eval prose!)
NEUTRAL_PROSE_CAL = [
    "River deltas form where sediment carried by flowing water settles as currents slow upon entering a sea or lake.",
    "During the nineteenth century, standardized railway timetables encouraged towns across Europe to adopt synchronized regional clocks.",
    "Boreal forests consist largely of cold-tolerant conifers such as spruce, fir, and larch spanning northern latitudes.",
    "Ceramic glazes melt at high kiln temperatures to form a smooth glassy layer that seals porous earthenware vessels.",
    "Marine biologists study hydrothermal vents along mid-ocean ridges where microbes derive energy from dissolved minerals.",
    "Early astronomers compiled star catalogs by recording celestial coordinates with brass quadrants and mechanical pendulums.",
    "Atmospheric pressure decreases roughly exponentially with altitude because the weight of the overlying air column shrinks.",
    "Botanical gardens preserve rare plant lineages by storing dried seeds at low humidity and subzero temperatures.",
    "Suspension bridges transfer roadway loads through vertical cables up to main ropes anchored firmly in bedrock.",
    "In acoustics, the perceived pitch of a vibrating string rises when its tension increases or its effective length shortens.",
    "Tectonic plates drift a few centimeters per year, gradually reshaping ocean basins and lifting mountain ranges.",
    "Historical cartographers refined coastal maps by combining compass bearings with celestial latitude measurements at sea.",
]

# 20 completely unseen English paragraphs (~900+ tokens) for OOD Perplexity (disjoint from calibration & all tasks!)
OOD_PROSE_20 = [
    "In the quiet hours before dawn, coastal fog drifted across the harbor and softened the outline of the fishing boats tied along the wooden pier.",
    "Modern telescopes collect faint light from distant galaxies, allowing astronomers to measure how rapidly the universe expanded billions of years ago.",
    "Although wooden bridges require regular maintenance against rain and frost, well-crafted timber arches can remain standing for well over a century.",
    "When bakers ferment sourdough overnight at cool temperatures, wild yeasts and lactic acid bacteria develop complex flavors and a crisp crust.",
    "Volcanic islands often develop unique ecosystems because species that arrive by wind or ocean currents evolve in isolation from continental predators.",
    "Glassblowers shape molten silica at the end of a hollow metal pipe, rotating it constantly so gravity stretches the glowing vessel evenly.",
    "Migratory songbirds navigate thousands of kilometers across unfamiliar terrain by integrating geomagnetic cues, star patterns, and sunset polarization.",
    "In arid mountain valleys, ancient farmers built narrow stone channels to guide snowmelt gently across terraced orchards without eroding the topsoil.",
    "Acoustic engineers line concert halls with curved timber panels to scatter sound waves uniformly and avoid harsh echoes near the back balcony.",
    "Deep ocean currents circulate cold dense water from polar regions toward the equator, redistributing thermal energy across the planet over centuries.",
    "Watchmakers balance tiny escapement wheels with microscopic brass screws so mechanical timepieces keep steady rhythm despite temperature swings.",
    "Librarians conserve fragile medieval manuscripts by controlling ambient moisture and shielding vegetable-based inks from ultraviolet light.",
    "During winter freezes, shallow freshwater lakes stratify because water reaches its maximum density slightly above its freezing point.",
    "Stone masons once quarried limestone blocks by driving dry wooden wedges into drilled holes and soaking them until the expanding grain split the rock.",
    "Economists track freight shipping volumes alongside factory orders because port traffic often reflects shifts in global demand weeks before retail figures.",
    "Coral reefs shelter an extraordinary fraction of marine life by creating intricate calcium carbonate structures that dampen incoming waves.",
    "Violin makers season spruce soundboards for decades in ventilated attics so moisture equilibrates slowly without warping the fine grain.",
    "Geothermal power plants tap naturally heated underground reservoirs to spin steam turbines with minimal seasonal interruption.",
    "Subway tunnels excavated beneath soft river clay rely on pressurized shields and precast concrete rings to prevent surface subsidence.",
    "Beekeepers inspect hive frames in early spring to verify that the colony has ample pollen stores and a steady pattern of sealed brood.",
]

# Format-matched Control 1: Simple 1-Hop Factual Q&A (exact same chat Q&A format, ZERO multi-step reasoning!)
SIMPLE_1HOP_QA = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of England?", "London"),
    ("What is the capital of Russia?", "Moscow"),
    ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of Greece?", "Athens"),
    ("What is the capital of China?", "Beijing"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the capital of South Korea?", "Seoul"),
    ("What is the capital of Poland?", "Warsaw"),
    ("What is the capital of Norway?", "Oslo"),
    ("What is the capital of Ireland?", "Dublin"),
    ("What is the capital of Portugal?", "Lisbon"),
    ("What is the capital of Austria?", "Vienna"),
    ("What is the capital of Thailand?", "Bangkok"),
    ("What is the capital of Sweden?", "Stockholm"),
    ("What animal barks?", "Dog"),
    ("What animal meows?", "Cat"),
    ("What animal moos?", "Cow"),
    ("What color is fresh grass?", "Green"),
    ("What color is fresh snow?", "White"),
    ("What color is human blood?", "Red"),
    ("What color is a ripe banana?", "Yellow"),
    ("What is the opposite of hot?", "Cold"),
    ("What is the opposite of big?", "Small"),
    ("What is the opposite of day?", "Night"),
    ("What is the opposite of up?", "Down"),
    ("What is the opposite of dark?", "Light"),
    ("What star is at the center of our solar system?", "Sun"),
    ("What orbits the Earth at night?", "Moon"),
    ("What liquid freezes to become ice?", "Water"),
    ("Which planet is known as the Red Planet?", "Mars"),
]

# Format-matched Control 2: Direct Word Copying (exact same chat instruction format, ZERO reasoning!)
COPY_WORDS = [
    "Apple", "Tiger", "River", "Chair", "Cloud", "Stone", "Bread", "Clock",
    "Train", "Glass", "Piano", "Lemon", "Eagle", "House", "Paper", "Table",
    "Ocean", "Knife", "Horse", "Plant", "Wheel", "Crown", "Spark", "Flame",
]


def verify_simple_control(model, raw_pairs, kind):
    sys_p = "Answer the question with a single word."
    kept = []
    prompts = []
    for item in raw_pairs:
        if kind == "1hop":
            q, ans = item
            p = model.format_chat(sys_p, f"{q} One-word answer:", thinking=False)
        else:
            ans = item
            p = model.format_chat(sys_p, f"Repeat this single word exactly: {ans}. One-word answer:", thinking=False)
        prompts.append((p, ans))
    ids, mask = model.encode_batch([x[0] for x in prompts])
    with torch.no_grad():
        lg = model.forward(ids, mask)["logits"].float()
    for i, (p, ans) in enumerate(prompts):
        top = int(lg[i].argmax().item())
        s = model.tok.decode([top]).strip()
        if s.lower() == ans.lower() or (len(s) >= 3 and ans.lower().startswith(s.lower())):
            kept.append((p, top, ans))
    return kept


@torch.no_grad()
def compute_attention_fingerprints(model, items):
    """
    Compute per-head attention metrics from the final query token (T-1) across a batch of prompts:
      - mean_dist: expected token distance back from T-1
      - sink_mass: attention weight on first 3 real tokens (BOS / system header sink)
      - target_mass: attention weight on occurrences of the target answer word in the prompt
      - foil_mass: attention weight on occurrences of the foil word in the prompt
    Returns dict of (L, H) float arrays.
    """
    L, H = model.L, model.H
    ids, mask = model.encode_batch([x["prompt"] for x in items])
    B, T = ids.shape

    # Locate target and foil token positions inside each sequence
    targ_mask = torch.zeros((B, T), device=model.device, dtype=torch.float32)
    foil_mask = torch.zeros((B, T), device=model.device, dtype=torch.float32)
    sink_mask = torch.zeros((B, T), device=model.device, dtype=torch.float32)
    dist_mat = torch.zeros((B, T), device=model.device, dtype=torch.float32)

    for b, it in enumerate(items):
        real_pos = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
        if len(real_pos) >= 3:
            sink_mask[b, real_pos[:3]] = 1.0
        for pos in real_pos:
            dist_mat[b, pos] = float((T - 1) - int(pos.item()))
        alow = it["ans"].lower()
        flow = it["foil"].lower()
        for pos in real_pos:
            tok_s = model.tok.decode([int(ids[b, pos].item())]).strip().lower()
            if len(tok_s) >= 2 and (tok_s == alow or (len(tok_s) >= 3 and alow.startswith(tok_s))):
                targ_mask[b, pos] = 1.0
            elif len(tok_s) >= 2 and (tok_s == flow or (len(tok_s) >= 3 and flow.startswith(tok_s))):
                foil_mask[b, pos] = 1.0

    # Forward pass recording final-query attention weights per layer
    x = F.embedding(ids, model.embed)
    cos, sin = model._rope(mask)
    amask = model._attn_mask(mask)

    mean_dist = np.zeros((L, H), dtype=np.float64)
    sink_m = np.zeros((L, H), dtype=np.float64)
    targ_m = np.zeros((L, H), dtype=np.float64)
    foil_m = np.zeros((L, H), dtype=np.float64)
    local5_m = np.zeros((L, H), dtype=np.float64)
    local5_mask = (dist_mat <= 5.0).float() * mask.float()

    for l in range(L):
        p = f"model.layers.{l}."
        h = rms_norm(x, model.w[p + "input_layernorm.weight"], model.eps)
        q = F.linear(h, model.w[p + "self_attn.q_proj.weight"], model.w.get(p + "self_attn.q_proj.bias")).view(B, T, H, model.Dh)
        k = F.linear(h, model.w[p + "self_attn.k_proj.weight"], model.w.get(p + "self_attn.k_proj.bias")).view(B, T, model.H_kv, model.Dh)
        v = F.linear(h, model.w[p + "self_attn.v_proj.weight"], model.w.get(p + "self_attn.v_proj.bias")).view(B, T, model.H_kv, model.Dh)
        if model.has_qk_norm:
            q = rms_norm(q, model.w[p + "self_attn.q_norm.weight"], model.eps)
            k = rms_norm(k, model.w[p + "self_attn.k_norm.weight"], model.eps)
        q = (q.transpose(1, 2).float() * cos + rotate_half(q.transpose(1, 2).float()) * sin).to(model.dtype)
        k = (k.transpose(1, 2).float() * cos + rotate_half(k.transpose(1, 2).float()) * sin).to(model.dtype)
        v = v.transpose(1, 2)
        k_rep = k.repeat_interleave(model.G, dim=1)
        v_rep = v.repeat_interleave(model.G, dim=1)

        # Compute exact attention weights ONLY for final query token T-1: (B, H, T)
        q_last = q[:, :, -1:, :].float()  # (B, H, 1, Dh)
        scores = torch.matmul(q_last, k_rep.float().transpose(-2, -1)).squeeze(2) / math.sqrt(model.Dh)  # (B, H, T)
        scores = scores.masked_fill(mask.unsqueeze(1) == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)  # (B, H, T)

        mean_dist[l] = (attn * dist_mat.unsqueeze(1)).sum(dim=-1).mean(dim=0).cpu().numpy()
        sink_m[l] = (attn * sink_mask.unsqueeze(1)).sum(dim=-1).mean(dim=0).cpu().numpy()
        targ_m[l] = (attn * targ_mask.unsqueeze(1)).sum(dim=-1).mean(dim=0).cpu().numpy()
        foil_m[l] = (attn * foil_mask.unsqueeze(1)).sum(dim=-1).mean(dim=0).cpu().numpy()
        local5_m[l] = (attn * local5_mask.unsqueeze(1)).sum(dim=-1).mean(dim=0).cpu().numpy()

        z = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask).transpose(1, 2).contiguous()
        x = x + F.linear(z.reshape(B, T, model.attn_dim), model.w[p + "self_attn.o_proj.weight"])
        hm = rms_norm(x, model.w[p + "post_attention_layernorm.weight"], model.eps)
        x = x + F.linear(
            F.silu(F.linear(hm, model.w[p + "mlp.gate_proj.weight"])) * F.linear(hm, model.w[p + "mlp.up_proj.weight"]),
            model.w[p + "mlp.down_proj.weight"],
        )

    return dict(mean_dist=mean_dist, sink_mass=sink_m, targ_mass=targ_m, foil_mass=foil_m, local5_mass=local5_m)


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

    # Reconstruct exact held-out test splits for all 7 Study 4 tasks
    task_gens = [
        ("A_not_B", gen_a_not_b), ("Stroop", gen_stroop), ("Math", gen_math),
        ("Logic", gen_logic), ("Code", gen_code), ("MultiHop", gen_multihop), ("Fluency", gen_fluency),
    ]
    COG_TASKS = ["A_not_B", "Stroop", "Math", "Logic", "Code", "MultiHop"]
    splits = {}
    eval_packs = {}
    for tname, gfn in task_gens:
        fit_it, test_it = verify_dataset(model, gfn(model), tname, max_total=40)
        splits[tname] = (fit_it, test_it)
        ids, mask = model.encode_batch([x["prompt"] for x in test_it])
        eval_packs[tname] = (ids, mask, torch.tensor([x["t_id"] for x in test_it], device=model.device))

    # Build format-matched non-reasoning controls: 1-Hop Simple Q&A + Direct Word Copy
    qa_1hop = verify_simple_control(model, SIMPLE_1HOP_QA, "1hop")
    copy_dir = verify_simple_control(model, COPY_WORDS, "copy")
    print(f"Format-matched controls verified: 1-Hop Q&A = {len(qa_1hop)}/{len(SIMPLE_1HOP_QA)}, Direct Copy = {len(copy_dir)}/{len(COPY_WORDS)}")
    ids_1h, mk_1h = model.encode_batch([x[0] for x in qa_1hop])
    eval_packs["QA_1Hop"] = (ids_1h, mk_1h, torch.tensor([x[1] for x in qa_1hop], device=model.device))
    ids_cp, mk_cp = model.encode_batch([x[0] for x in copy_dir])
    eval_packs["Direct_Copy"] = (ids_cp, mk_cp, torch.tensor([x[1] for x in copy_dir], device=model.device))

    # Unbiased neutral encyclopedic prose z_mean AND 20-paragraph (~900-token) OOD English PPL set
    cal_ids, cal_mask = model.encode_batch(NEUTRAL_PROSE_CAL)
    z_mean_prose = model.mean_head_z(cal_ids, cal_mask)
    ood_ids, ood_mask = model.encode_batch(OOD_PROSE_20)
    n_ood_toks = int(ood_mask.sum().item())
    print(f"OOD English PPL evaluation set: {len(OOD_PROSE_20)} paragraphs, {n_ood_toks} real tokens")

    gate_full = torch.ones((L, H), device=model.device)
    def make_ablate(hset):
        g = gate_full.clone()
        for (hl, hh) in hset:
            g[hl, hh] = 0.0
        return g

    def eval_all_tasks(gate, z_mean_vec, scale=None):
        row = {}
        with torch.no_grad():
            for tname, (ids, mask, t_ids) in eval_packs.items():
                lg = model.forward(ids, mask, gate=gate, scale=scale, z_mean=z_mean_vec)["logits"].float()
                row[tname] = round(float((lg.argmax(-1) == t_ids).float().mean().item()), 4)
            # eval_ood_perplexity with optional scale
            lg_all = model.forward(ood_ids, ood_mask, gate=gate, scale=scale, z_mean=z_mean_vec, all_logits=True)["logits_all"].float()
            shift_lg = lg_all[:, :-1, :].contiguous()
            shift_y = ood_ids[:, 1:].contiguous()
            shift_m = (ood_mask[:, 1:] == 1) & (ood_mask[:, :-1] == 1)
            row["OOD_PPL_20"] = round(float(torch.exp(F.cross_entropy(shift_lg[shift_m], shift_y[shift_m])).item()), 2)
        row["Cog_Mean"] = round(float(np.mean([row[t] for t in COG_TASKS])), 4)
        return row

    rng = np.random.default_rng(777)
    lc_cp = Counter(l for (l, _) in core_pure)
    rand_sets = []
    for _ in range(3):
        rs = set()
        for l, cnt in lc_cp.items():
            for hh in rng.choice(H, size=cnt, replace=False):
                rs.add((l, int(hh)))
        rand_sets.append(rs)

    # -------------------------------------------------------------------------
    # TESTS 1 & 2: Unbiased Neutral-Prose Mean Ablation + Pure Zero Ablation + Format-Matched Controls
    # -------------------------------------------------------------------------
    stress_results = {}
    for mode_name, zm in (("NeutralProse_MeanAblation", z_mean_prose), ("Pure_ZeroAblation", None)):
        print(f"\n=== RED-TEAM TEST ({mode_name}) ===")
        hdr = f"{'Condition':26s} | CogMean | A_not_B | Stroop |  Math | Logic |  Code | MHop  | 1HopQA | Copy  | Fluency | OOD_PPL"
        print(hdr)
        print("-" * len(hdr))
        mode_res = {}
        conds = [
            ("Full model", set()),
            ("24 Cognitive Core off", core_pure),
            ("18 Exec Core off", exec_core),
            ("80 Fluency-only off", flu_only),
            ("31 Broadcast off", bc_set),
        ]
        for cname, hset in conds:
            g = gate_full if not hset else make_ablate(hset)
            r = eval_all_tasks(g, zm)
            mode_res[cname] = r
            print(f"{cname:26s} | {100*r['Cog_Mean']:6.1f}% | {100*r['A_not_B']:6.1f}% | {100*r['Stroop']:5.1f}% | "
                  f"{100*r['Math']:4.0f}% | {100*r['Logic']:4.0f}% | {100*r['Code']:4.0f}% | {100*r['MultiHop']:4.0f}% | "
                  f"{100*r['QA_1Hop']:5.1f}% | {100*r['Direct_Copy']:4.0f}% | {100*r['Fluency']:6.1f}% | {r['OOD_PPL_20']:7.2f}")
        # 3-seed random same-layer control
        rr = [eval_all_tasks(make_ablate(rs), zm) for rs in rand_sets]
        r_avg = {k: round(float(np.mean([x[k] for x in rr])), 4 if k != "OOD_PPL_20" else 2) for k in rr[0]}
        mode_res["24 Random off (3 seeds)"] = r_avg
        print(f"{'24 Random off (3 seeds)':26s} | {100*r_avg['Cog_Mean']:6.1f}% | {100*r_avg['A_not_B']:6.1f}% | {100*r_avg['Stroop']:5.1f}% | "
              f"{100*r_avg['Math']:4.0f}% | {100*r_avg['Logic']:4.0f}% | {100*r_avg['Code']:4.0f}% | {100*r_avg['MultiHop']:4.0f}% | "
              f"{100*r_avg['QA_1Hop']:5.1f}% | {100*r_avg['Direct_Copy']:4.0f}% | {100*r_avg['Fluency']:6.1f}% | {r_avg['OOD_PPL_20']:7.2f}")
        stress_results[mode_name] = mode_res

    # -------------------------------------------------------------------------
    # TEST 3: Continuous Hemodynamic Gain Dose-Response (g in [0.0 .. 1.5])
    # -------------------------------------------------------------------------
    print("\n=== TEST 3: CONTINUOUS HEMODYNAMIC GAIN DOSE-RESPONSE (24 Cognitive Core heads, Neutral-Prose z_mean) ===")
    gains = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    dose_curve = {}
    for gv in gains:
        if gv <= 1.0:
            g_mat = gate_full.clone()
            for (hl, hh) in core_pure:
                g_mat[hl, hh] = gv
            r = eval_all_tasks(g_mat, z_mean_prose, scale=None)
        else:
            s_mat = torch.ones((L, H), device=model.device)
            for (hl, hh) in core_pure:
                s_mat[hl, hh] = gv
            r = eval_all_tasks(gate_full, z_mean_prose, scale=s_mat)
        dose_curve[str(gv)] = r
        print(f"  gain={gv:4.2f} | CogMean={100*r['Cog_Mean']:5.1f}% | 1HopQA={100*r['QA_1Hop']:5.1f}% | "
              f"Copy={100*r['Direct_Copy']:5.1f}% | Fluency={100*r['Fluency']:5.1f}% | OOD_PPL={r['OOD_PPL_20']:6.2f}")

    # -------------------------------------------------------------------------
    # TEST 4: Mechanistic Attention-Pattern Fingerprint on A-not-B & Stroop
    # -------------------------------------------------------------------------
    print("\n=== TEST 4: MECHANISTIC ATTENTION FINGERPRINT (Final Query Token) ===")
    fp_anb = compute_attention_fingerprints(model, splits["A_not_B"][1])
    fp_str = compute_attention_fingerprints(model, splits["Stroop"][1])
    all_h_set = {(l, h) for l in range(L) for h in range(H)}
    other_set = all_h_set - core_pure - flu_only - bc_set
    groups = [
        ("Cognitive Core (24)", core_pure),
        ("Exec Core (18)", exec_core),
        ("Fluency only (80)", flu_only),
        ("Broadcast (31)", bc_set),
        ("Other heads", other_set),
    ]
    attn_summary = {}
    for task_label, fp in (("A_not_B", fp_anb), ("Stroop", fp_str)):
        print(f"\n  [{task_label}]")
        attn_summary[task_label] = {}
        for gname, gset in groups:
            idx_l = [l for (l, _) in gset]
            idx_h = [h for (_, h) in gset]
            md = float(np.mean(fp["mean_dist"][idx_l, idx_h]))
            l5 = float(np.mean(fp["local5_mass"][idx_l, idx_h]))
            sk = float(np.mean(fp["sink_mass"][idx_l, idx_h]))
            tm = float(np.mean(fp["targ_mass"][idx_l, idx_h]))
            fm = float(np.mean(fp["foil_mass"][idx_l, idx_h]))
            ratio = tm / max(fm, 1e-6)
            attn_summary[task_label][gname] = dict(
                mean_dist=round(md, 2), local5_mass=round(l5, 4), sink_mass=round(sk, 4),
                targ_mass=round(tm, 4), foil_mass=round(fm, 4), targ_to_foil=round(ratio, 2),
            )
            print(f"    {gname:22s} | dist={md:5.1f} tok | local<=5={100*l5:5.1f}% | sink={100*sk:5.1f}% | "
                  f"target={100*tm:5.2f}% | foil={100*fm:5.2f}% | targ/foil={ratio:5.2f}x")

    out_path = os.path.join(RES_DIR, f"study4_redteam_stress_{model_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(
            model=model_name,
            elapsed_sec=round(time.time() - t0, 1),
            n_ood_tokens=n_ood_toks,
            stress_results=stress_results,
            dose_curve=dose_curve,
            attention_fingerprint=attn_summary,
        ), f, indent=2)
    print(f"\nSaved Red-Team Stress Test to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
