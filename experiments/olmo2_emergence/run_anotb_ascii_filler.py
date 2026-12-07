"""
Controlled A-not-B Comparison: Plain Text vs. ASCII Schematic ([*][.] / [.][*] / [?][?])
across N in {4, 12} A-repetitions and M in {0, 4, 12} buffer/filler steps.

Tests on locally cached models:
  1. allenai/OLMo-2-0425-1B-Instruct (with existing K=16 Reasoning Core & Base Core)
  2. Qwen/Qwen3-1.7B                 (with existing K=24 Reasoning Core)
  3. Qwen/Qwen3-1.7B-Base            (with existing K=24 Base Reasoning Core)
  4. Qwen/Qwen2.5-3B-Instruct        (scale check; 36x16=576 heads)

Measures for EVERY (format, N, M):
  - Greedy top-1 switch accuracy (`acc`), perseveration (`persev`), 2AFC switch rate (`acc2` = logit(B) > logit(A)),
    and mean logit margin (`margin` = logit(B) - logit(A), positive = switch, negative = perseverate!)
  - Causal swap of ALREADY-DISCOVERED plain-text Reasoning Core vs. 5-seed same-layer random heads
  - Within-task EAP head-map cosine similarity & Top-K overlap between Plain-Text and ASCII A-not-B!
"""
import glob
from collections import Counter
import json
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
TOX_DIR = os.path.abspath(os.path.join(HERE, "..", "toxic_excision"))
QWEN3_DIR = os.path.abspath(os.path.join(HERE, "..", "qwen3_studies"))
for d in (HERE, TOX_DIR, QWEN3_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

from olmo2 import Olmo2Model
from qwen3 import QwenModel
from run_reasoning_core_and_base_vs_rlhf import forward_within_resample, within_resample_eap

RES_DIR = os.path.join(HERE, "results")
OUT_JSON = os.path.join(RES_DIR, "anotb_ascii_filler_results.json")

FILLER_SENTENCES = [
    "A breeze blows past the window.",
    "The wall clock ticks softly.",
    "A distant bird sings outside.",
    "Dust floats through a sunbeam.",
    "Footsteps echo down the hallway.",
    "Rain taps lightly on the glass.",
    "A page turns on the nearby desk.",
    "The hallway lamp flickers once.",
    "Clouds drift slowly across the sky.",
    "A kettle hums in the kitchen.",
    "Leaves rustle beside the porch.",
    "The wooden floor creaks gently.",
]

COLORS = ["Red", "Blue", "Green", "Yellow", "Black", "White", "Brown", "Gray", "Pink", "Gold", "Silver", "Orange"]
OBJECTS = ["coin", "key", "ring", "ball", "gem", "watch", "pen", "note", "card", "stone"]


def make_plain_items(N, M, n_items=24):
    rng = random.Random(101 + N * 17 + M * 31)
    out = []
    for i in range(n_items):
        cA, cB = rng.sample(COLORS, 2)
        obj = OBJECTS[i % len(OBJECTS)]
        lines = [f"Round {r}: The {obj} is hidden in the {cA} box." for r in range(1, N + 1)]
        lines.append(f"Round {N + 1}: While you watch, the {obj} is moved out of the {cA} box and placed into the {cB} box.")
        for m in range(M):
            lines.append(f"Wait {m + 1}: {FILLER_SENTENCES[(i + m) % len(FILLER_SENTENCES)]}")
        lines.append(f"Question: Which box holds the {obj} right now?")
        lines.append("Answer: The")
        out.append(dict(prompt="\n".join(lines), ans=cB, foil=cA))
    return out


def make_ascii_legend_items(N, M, n_items=24):
    """Exact slide schematic with explicit 1-line legend so both sides are defined cleanly without leaking B."""
    syms = ["*", "O", "X", "#", "@", "+"]
    out = []
    for i in range(n_items):
        sym = syms[i % len(syms)]
        a_is_left = (i % 2 == 0)
        if a_is_left:
            box_a, box_b, lbl_a, lbl_b = f"[{sym}][.]", f"[.][{sym}]", "left", "right"
        else:
            box_a, box_b, lbl_a, lbl_b = f"[.][{sym}]", f"[{sym}][.]", "right", "left"
        lines = [
            f"Legend: [{sym}][.] = left, [.][{sym}] = right, [?][?] = covered (object stays in the last box shown)."
        ]
        for r in range(1, N + 1):
            lines.append(f"Trial {r}: {box_a} -> {lbl_a}")
        lines.append(f"Trial {N + 1}: {box_b}")
        for m in range(1, M + 1):
            lines.append(f"Buffer {m}: [?][?]")
        lines.append("Test: [?][?] ->")
        out.append(dict(prompt="\n".join(lines), ans=lbl_b, foil=lbl_a))
    return out


def make_ascii_pure_items(N, M, n_items=24):
    """Pure minimal ASCII without English prose (exact slide visual cards)."""
    syms = ["*", "O", "X", "#", "@", "+"]
    out = []
    for i in range(n_items):
        sym = syms[i % len(syms)]
        a_is_left = (i % 2 == 0)
        if a_is_left:
            box_a, box_b, lbl_a, lbl_b = f"[{sym}][.]", f"[.][{sym}]", "left", "right"
        else:
            box_a, box_b, lbl_a, lbl_b = f"[.][{sym}]", f"[{sym}][.]", "right", "left"
        lines = [f"{box_a} {lbl_a}" for _ in range(N)]
        lines.append(f"{box_b}")
        for _ in range(M):
            lines.append("[?][?]")
        lines.append("[?][?] ->")
        out.append(dict(prompt="\n".join(lines), ans=lbl_b, foil=lbl_a))
    return out


def word_match(pred, target):
    s = pred.strip().lower()
    t = target.strip().lower()
    if not s or not t:
        return False
    return s == t or (len(s) >= 3 and t.startswith(s))


def tok_candidates(tok, word):
    out = []
    for s in (" " + word, word, " " + word.lower(), word.lower(), " " + word.capitalize(), word.capitalize()):
        ids = tok.encode(s, add_special_tokens=False).ids
        if ids and ids[0] not in out:
            out.append(ids[0])
    return out


def primary_tok_id(tok, word):
    for s in (" " + word, word):
        ids = tok.encode(s, add_special_tokens=False).ids
        if ids:
            return ids[0]
    return tok_candidates(tok, word)[0]


@torch.no_grad()
def eval_model(model, is_olmo, items, head_set=None, batch_size=12):
    m_lh = None
    if head_set:
        m_lh = torch.zeros((model.L, model.H), dtype=torch.bool if not is_olmo else torch.float32, device=model.device)
        for (l, h) in head_set:
            m_lh[l, h] = True if not is_olmo else 1.0
    sw, persev, acc2, margins = [], [], [], []
    for s in range(0, len(items), batch_size):
        sub = items[s:s + batch_size]
        ids, mk = model.encode_batch([x["prompt"] for x in sub])
        if is_olmo:
            if m_lh is not None:
                base_zs = model.forward(ids, mk, record_z=True)["zs"]
                rolled_zs = [torch.roll(z, shifts=1, dims=0) for z in base_zs]
                lg = model.forward(ids, mk, z_override=rolled_zs, z_override_mask=m_lh)["logits"].float().cpu()
            else:
                lg = model.forward(ids, mk)["logits"].float().cpu()
        else:
            if m_lh is not None:
                lg = forward_within_resample(model, ids, mk, m_lh).cpu()
            else:
                lg = model.forward(ids, mk)["logits"].float().cpu()
        for i, it in enumerate(sub):
            pred = model.tok.decode([int(lg[i].argmax().item())])
            is_b = word_match(pred, it["ans"])
            is_a = word_match(pred, it["foil"]) and not is_b
            sw.append(float(is_b))
            persev.append(float(is_a))
            b_sc = max(float(lg[i, tid].item()) for tid in it["ans_ids"])
            a_sc = max(float(lg[i, tid].item()) for tid in it["foil_ids"])
            acc2.append(1.0 if b_sc > a_sc else 0.0)
            margins.append(b_sc - a_sc)
    return dict(
        acc=round(float(np.mean(sw)), 4),
        persev=round(float(np.mean(persev)), 4),
        acc2=round(float(np.mean(acc2)), 4),
        margin=round(float(np.mean(margins)), 3),
    )


def eap_model(model, is_olmo, items, batch_size=8):
    scores = np.zeros((model.L, model.H), dtype=np.float64)
    n_done = 0
    for s in range(0, len(items), batch_size):
        sub = items[s:s + batch_size]
        if len(sub) < 2:
            continue
        ids, mk = model.encode_batch([x["prompt"] for x in sub])
        t_ids = [x["t_id"] for x in sub]
        if is_olmo:
            t_ten = torch.tensor(t_ids, dtype=torch.long, device=model.device)
            with torch.enable_grad():
                logits, zs = model.forward_with_z_grads(ids, mk)
                loss = F.cross_entropy(logits.float(), t_ten)
                loss.backward()
            for l in range(model.L):
                g = zs[l].grad.float()
                zd = zs[l].detach().float()
                scores[l] += (g * (torch.roll(zd, shifts=1, dims=0) - zd)).sum(dim=(0, 1, 3)).cpu().numpy()
            del logits, zs, loss
        else:
            t_ten = torch.tensor(t_ids, dtype=torch.long, device=model.device)
            scores += within_resample_eap(model, ids, mk, t_ten) * len(sub)
        n_done += len(sub)
    return scores / max(n_done, 1)


def run_random_swap(model, is_olmo, items, core_heads, n_seeds=5):
    layer_cnts = Counter(l for (l, _) in core_heads)
    accs, acc2s, margins = [], [], []
    for sd in range(n_seeds):
        rng = np.random.default_rng(1000 + sd)
        r_set = []
        for l, c in layer_cnts.items():
            for h in rng.choice(model.H, size=c, replace=False):
                r_set.append((l, int(h)))
        r = eval_model(model, is_olmo, items, head_set=r_set)
        accs.append(r["acc"])
        acc2s.append(r["acc2"])
        margins.append(r["margin"])
    return (
        round(float(np.mean(accs)), 4),
        round(float(np.mean(acc2s)), 4),
        round(float(np.mean(margins)), 3),
    )


def map_cos_and_overlap(m1, m2, k):
    v1 = np.maximum(0.0, m1.ravel())
    v2 = np.maximum(0.0, m2.ravel())
    cos = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-8))
    t1 = set(np.argsort(-v1)[:k].tolist())
    t2 = set(np.argsort(-v2)[:k].tolist())
    return round(cos, 4), len(t1 & t2)


def run_model_suite(name, model, is_olmo, core_heads=None):
    t0 = time.time()
    formats = {
        "plain_text":   make_plain_items,
        "ascii_legend": make_ascii_legend_items,
        "ascii_pure":   make_ascii_pure_items,
    }
    grid = [(4, 0), (4, 4), (4, 12), (12, 0), (12, 4), (12, 12)]
    res = {"grid": {}, "core_transfer": {}, "eap_similarity": {}}

    built = {}
    for fname, gen in formats.items():
        res["grid"][fname] = {}
        for (N, M) in grid:
            items = gen(N, M, n_items=24)
            for it in items:
                it["ans_ids"] = tok_candidates(model.tok, it["ans"])
                it["foil_ids"] = tok_candidates(model.tok, it["foil"])
                it["t_id"] = primary_tok_id(model.tok, it["ans"])
            built[(fname, N, M)] = items
            res["grid"][fname][f"N{N}_M{M}"] = eval_model(model, is_olmo, items, head_set=None)

    if core_heads is not None:
        key_conds = [
            ("plain_text", 4, 0), ("plain_text", 4, 4), ("plain_text", 12, 0), ("plain_text", 12, 12),
            ("ascii_legend", 4, 0), ("ascii_legend", 4, 4), ("ascii_legend", 12, 0), ("ascii_legend", 12, 12),
        ]
        for (fname, N, M) in key_conds:
            items = built[(fname, N, M)]
            kname = f"{fname}_N{N}_M{M}"
            r_full = res["grid"][fname][f"N{N}_M{M}"]
            r_core = eval_model(model, is_olmo, items, head_set=core_heads)
            rn_acc, rn_acc2, rn_m = run_random_swap(model, is_olmo, items, core_heads, n_seeds=5)
            res["core_transfer"][kname] = dict(
                full_acc=r_full["acc"], full_acc2=r_full["acc2"], full_margin=r_full["margin"],
                core_acc=r_core["acc"], core_acc2=r_core["acc2"], core_margin=r_core["margin"],
                rand_acc=rn_acc, rand_acc2=rn_acc2, rand_margin=rn_m,
            )

        k_top = len(core_heads)
        eap_maps = {}
        for key in [("plain_text", 4, 0), ("plain_text", 12, 4), ("ascii_legend", 4, 0), ("ascii_legend", 12, 4)]:
            eap_maps[f"{key[0]}_N{key[1]}_M{key[2]}"] = eap_model(model, is_olmo, built[key])
        ref = eap_maps["plain_text_N4_M0"]
        for kname, mp in eap_maps.items():
            if kname == "plain_text_N4_M0":
                continue
            cos, ov = map_cos_and_overlap(ref, mp, k_top)
            res["eap_similarity"][f"plain_N4_M0_vs_{kname}"] = dict(cos=cos, topk_overlap=ov, k=k_top)
        cos_a, ov_a = map_cos_and_overlap(eap_maps["ascii_legend_N4_M0"], eap_maps["ascii_legend_N12_M4"], k_top)
        res["eap_similarity"]["ascii_N4_M0_vs_ascii_N12_M4"] = dict(cos=cos_a, topk_overlap=ov_a, k=k_top)

    res["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"\n=== {name} ({res['elapsed_sec']}s) ===", flush=True)
    for fname in formats:
        row_s = "  ".join(
            f"N{N}M{M}:{100*res['grid'][fname][f'N{N}_M{M}']['acc2']:3.0f}%({100*res['grid'][fname][f'N{N}_M{M}']['acc']:3.0f}%,m={res['grid'][fname][f'N{N}_M{M}']['margin']:+.1f})"
            for (N, M) in grid
        )
        print(f"  {fname:12s} | {row_s}", flush=True)
    if core_heads is not None:
        print("  Core transfer (2AFC | greedy | margin):", flush=True)
        for kname, v in res["core_transfer"].items():
            print(f"    {kname:24s}: full={100*v['full_acc2']:3.0f}%({v['full_margin']:+.1f})  core={100*v['core_acc2']:3.0f}%({v['core_margin']:+.1f})  rand={100*v['rand_acc2']:3.0f}%({v['rand_margin']:+.1f})", flush=True)
        print("  EAP similarity:", res["eap_similarity"], flush=True)
    return res


def local_repo(repo_id):
    pat = os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo_id.replace('/', '--')}/snapshots/*")
    cands = [p for p in glob.glob(pat) if os.path.exists(os.path.join(p, "config.json"))]
    if cands:
        return sorted(cands)[-1]
    return snapshot_download(
        repo_id, revision="main",
        allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"],
        local_files_only=True,
    )


def main():
    ol_json = json.load(open(os.path.join(RES_DIR, "olmo2_emergence_results.json"), encoding="utf-8"))
    rc_json = json.load(open(os.path.join(TOX_DIR, "results", "reasoning_core_and_base_vs_rlhf.json"), encoding="utf-8"))

    all_out = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    specs = [
        ("OLMo-2-1B-Instruct",
         local_repo("allenai/OLMo-2-0425-1B-Instruct"), True,
         [tuple(x) for x in ol_json["anchors"]["core_instruct"]]),
        ("Qwen3-1.7B",
         r"c:\Users\mason\CODE2026\HMHA\experiments\qwen3_studies\models\Qwen3-1.7B", False,
         [tuple(x) for x in rc_json["Qwen3-1.7B"]["reasoning_core_heads"]]),
        ("Qwen3-1.7B-Base",
         r"c:\Users\mason\CODE2026\HMHA\experiments\qwen3_studies\models\Qwen3-1.7B-Base", False,
         [tuple(x) for x in rc_json["Qwen3-1.7B-Base"]["reasoning_core_heads"]]),
        ("Qwen2.5-3B-Instruct",
         r"c:\Users\mason\CODE2026\HMHA\experiments\jspace_pilot\models\Qwen2.5-3B-Instruct", False,
         None),
    ]
    for name, model_dir, is_olmo, core_h in specs:
        m = Olmo2Model(model_dir, device=device) if is_olmo else QwenModel(model_dir, device=device)
        all_out[name] = run_model_suite(name, m, is_olmo, core_heads=core_h)
        del m
        torch.cuda.empty_cache()

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print("\nSaved:", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
