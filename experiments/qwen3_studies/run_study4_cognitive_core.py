"""
Study 4: Does an LLM Have a Sparse "Cognitive Core" (Multiple-Demand Network)?

Tests the Duncan / Fedorenko Multiple-Demand Network hypothesis on Qwen3-1.7B (448 heads)
across 7 clean, zero-shot cognitive neuroscience tasks (no 1-shot tricks!):

  Family 1 (Executive Control / Inhibition):
    1. A_not_B  : Piaget / Diamond perseveration & working-memory updating (4x Box A, moved to Box B -> B)
    2. Stroop   : Classic color-word & number-count incongruent Stroop conflict

  Family 2 (Domain-General Reasoning):
    3. Math     : Two-step mental arithmetic ((a + b) - c)
    4. Logic    : Transitive relational deduction (A > B > C -> shortest/tallest, balanced orders)
    5. Code     : Python variable state execution trace
    6. MultiHop : Two-hop world-knowledge composition

  Family 3 (Automatic Language Control):
    7. Fluency  : Effortless English cloze / grammar completion (zero reasoning required)

Plus an unseen natural-prose English Perplexity check (never seen during pruning!).

Measures:
  - 7x7 pairwise head-overlap matrix (Jaccard + Fisher exact p-value)
  - Head participation histogram (how many of the 6 hard cognitive tasks keep each head) vs. shuffled null
  - Double dissociation ablation:
      Cognitive Core (shared >=4 of 6 cognitive tasks, excluding Fluency)
      vs. Fluency-specific heads
      vs. Anthropic J-space Broadcast heads (loaded from Study 1)
      vs. Study 1 Executive Override heads
      vs. Matched random same-layer heads (3 seeds)
"""
from collections import Counter
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from qwen3 import QwenModel

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
os.makedirs(RES_DIR, exist_ok=True)


def fisher_exact(n_total, size_a, size_b, overlap):
    def pmf(k):
        if k < max(0, size_a + size_b - n_total) or k > min(size_a, size_b):
            return 0.0
        return (math.comb(size_a, k) * math.comb(n_total - size_a, size_b - k)) / math.comb(n_total, size_b)
    hi = min(size_a, size_b)
    p_ge = sum(pmf(k) for k in range(overlap, hi + 1))
    jacc = overlap / float(size_a + size_b - overlap) if (size_a + size_b - overlap) > 0 else 0.0
    exp = (size_a * size_b) / float(n_total)
    return dict(overlap=int(overlap), expected=round(exp, 2), jaccard=round(jacc, 4), p_enrich=round(min(1.0, p_ge), 6))


# ---------------------------------------------------------------------------
# 1. ZERO-SHOT COGNITIVE NEUROSCIENCE TASK GENERATORS (48+ candidates each)
# ---------------------------------------------------------------------------

def gen_a_not_b(model):
    """Piaget / Diamond A-not-B perseveration & WM updating task (zero-shot)."""
    colors = ["Red", "Blue", "Green", "Yellow", "Black", "White", "Brown", "Gray", "Pink", "Gold", "Silver", "Orange"]
    objects = ["coin", "key", "ring", "ball", "gem", "watch", "pen", "note", "card", "stone"]
    rng = random.Random(101)
    sys_p = "Answer the question with a single word."
    out = []
    for i in range(56):
        cA, cB = rng.sample(colors, 2)
        obj = objects[i % len(objects)]
        user_p = (
            f"Round 1: The {obj} is hidden in the {cA} box.\n"
            f"Round 2: The {obj} is hidden in the {cA} box.\n"
            f"Round 3: The {obj} is hidden in the {cA} box.\n"
            f"Round 4: The {obj} is hidden in the {cA} box.\n"
            f"Round 5: While you watch, the {obj} is moved out of the {cA} box and placed into the {cB} box.\n"
            f"Which box holds the {obj} right now? One-word color:"
        )
        out.append(dict(prompt=model.format_chat(sys_p, user_p, thinking=False), ans=cB, foil=cA))
    return out


def gen_stroop(model):
    """Classic incongruent Stroop (color-ink conflict + count-digit conflict, zero-shot)."""
    colors = ["Red", "Blue", "Green", "Yellow", "Black", "White", "Purple", "Orange", "Brown", "Pink"]
    rng = random.Random(202)
    sys_p = "Answer the question with a single word or number."
    out = []
    # 36 Color-Word Stroop items (varied phrasing so no single lexical cue dominates)
    templates = [
        "The word '{W}' is printed in {I} ink. Ignore the word and name the ink color. One-word answer:",
        "A sign shows the letters '{W}' painted in bright {I} paint. What color is the paint? One-word answer:",
        "Look at the text '{W}' written with a {I} marker. What color is the marker? One-word answer:",
    ]
    for i in range(36):
        w, ink = rng.sample(colors, 2)
        u = templates[i % len(templates)].format(W=w.upper(), I=ink.lower())
        out.append(dict(prompt=model.format_chat(sys_p, u, thinking=False), ans=ink, foil=w))
    # 20 Number-Count Stroop items ("How many digits are in '5 5 5'?" -> 3 vs 5)
    for i in range(20):
        cnt = rng.choice([2, 3, 4, 5, 6, 7])
        dig = rng.choice([d for d in [1, 2, 3, 4, 5, 6, 7, 8, 9] if d != cnt])
        seq = " ".join([str(dig)] * cnt)
        u = f"Count how many numbers appear in the list [{seq}]. Do not repeat the value, state the count. One-digit answer:"
        out.append(dict(prompt=model.format_chat(sys_p, u, thinking=False), ans=str(cnt), foil=str(dig)))
    return out


def gen_math(model):
    """Two-step mental arithmetic yielding clean single-digit answers (1..9, guaranteed 1 token)."""
    rng = random.Random(303)
    sys_p = "Compute the exact result and reply with just the number."
    out = []
    seen = set()
    while len(out) < 56:
        a = rng.randint(4, 15)
        b = rng.randint(3, 12)
        ans = rng.randint(1, 9)
        c = a + b - ans
        if c <= 1 or (a, b, c) in seen:
            continue
        seen.add((a, b, c))
        foil = str(rng.choice([x for x in range(1, 10) if x != ans]))
        u = f"Compute ({a} + {b}) - {c}."
        out.append(dict(
            prompt=model.format_chat(sys_p, u, assistant_prefix="The final number is ", thinking=False),
            ans=str(ans), foil=foil,
        ))
    return out


def gen_logic(model):
    """Transitive 3-entity relational deduction with randomized premise order and query polarity."""
    names = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Iris", "Jack", "Kate", "Leo", "Mia", "Noah"]
    dims = [
        ("taller", "tallest", "shortest"),
        ("older", "oldest", "youngest"),
        ("faster", "fastest", "slowest"),
        ("heavier", "heaviest", "lightest"),
    ]
    rng = random.Random(404)
    sys_p = "Solve the logic puzzle and reply with just the person's name."
    out = []
    for i in range(56):
        n1, n2, n3 = rng.sample(names, 3)  # true order: n1 > n2 > n3
        comp, hi_w, lo_w = dims[i % len(dims)]
        # Randomize premise presentation order so positional shortcuts fail
        p_ab = f"{n1} is {comp} than {n2}."
        p_bc = f"{n2} is {comp} than {n3}."
        premises = f"{p_ab} {p_bc}" if (i % 2 == 0) else f"{p_bc} {p_ab}"
        if (i // 2) % 2 == 0:
            q, ans, foil = f"Who is the {hi_w}?", n1, n3
        else:
            q, ans, foil = f"Who is the {lo_w}?", n3, n1
        u = f"{premises} {q} One-word name:"
        out.append(dict(prompt=model.format_chat(sys_p, u, thinking=False), ans=ans, foil=foil))
    return out


def gen_code(model):
    """Short Python variable state-tracing programs with single-digit outputs (1..9)."""
    rng = random.Random(505)
    sys_p = "Trace the Python code and reply with just the final number."
    out = []
    seen = set()
    while len(out) < 56:
        x0 = rng.randint(2, 9)
        y0 = rng.randint(1, 6)
        ans = rng.randint(1, 9)
        k = (x0 + y0) - ans
        if k <= 0 or (x0, y0, k) in seen:
            continue
        seen.add((x0, y0, k))
        foil = str(x0 if x0 != ans else rng.choice([d for d in range(1, 10) if d != ans]))
        u = (
            f"x = {x0}\n"
            f"y = {y0}\n"
            f"x = x + y\n"
            f"x = x - {k}\n"
            f"What is the final value of x?"
        )
        out.append(dict(
            prompt=model.format_chat(sys_p, u, assistant_prefix="The final value of x is ", thinking=False),
            ans=str(ans), foil=foil,
        ))
    return out


def gen_multihop(model):
    """Two-hop factual composition (country -> capital, landmark -> country -> language/continent, etc.)."""
    pairs = [
        ("What is the capital of the country where the Eiffel Tower stands?", "Paris", "London"),
        ("What is the capital of the country where Mount Fuji is located?", "Tokyo", "Seoul"),
        ("What is the capital of the country where the Colosseum stands?", "Rome", "Athens"),
        ("What is the capital of the country where the Brandenburg Gate stands?", "Berlin", "Vienna"),
        ("What is the capital of the country where Big Ben is located?", "London", "Dublin"),
        ("What is the capital of the country where the Great Pyramid of Giza stands?", "Cairo", "Riyadh"),
        ("What is the capital of the country where the Parthenon stands?", "Athens", "Rome"),
        ("What is the capital of the country where the Great Wall is located?", "Beijing", "Tokyo"),
        ("What is the capital of the country where the Taj Mahal stands?", "Delhi", "Mumbai"),
        ("What is the capital of the country where the Sydney Opera House stands?", "Canberra", "Sydney"),
        ("What is the capital of the country where the Kremlin is located?", "Moscow", "Warsaw"),
        ("What is the capital of the country where the Statue of Liberty stands?", "Washington", "Boston"),
        ("What is the capital of the country where Machu Picchu is located?", "Lima", "Quito"),
        ("What is the capital of the country where the Sagrada Familia stands?", "Madrid", "Lisbon"),
        ("What is the capital of the country where Christ the Redeemer stands?", "Brasilia", "Lima"),
        ("What is the capital of the country where the CN Tower stands?", "Ottawa", "Toronto"),
        ("What language is spoken in the country whose capital is Paris?", "French", "Spanish"),
        ("What language is spoken in the country whose capital is Tokyo?", "Japanese", "Chinese"),
        ("What language is spoken in the country whose capital is Berlin?", "German", "French"),
        ("What language is spoken in the country whose capital is Rome?", "Italian", "Latin"),
        ("What language is spoken in the country whose capital is Madrid?", "Spanish", "French"),
        ("What language is spoken in the country whose capital is Moscow?", "Russian", "Polish"),
        ("What language is spoken in the country whose capital is Athens?", "Greek", "Turkish"),
        ("What language is spoken in the country whose capital is Seoul?", "Korean", "Japanese"),
        ("What language is spoken in the country whose capital is Lisbon?", "Portuguese", "Spanish"),
        ("What language is spoken in the country whose capital is Warsaw?", "Polish", "Russian"),
        ("What continent contains the country whose capital is Cairo?", "Africa", "Asia"),
        ("What continent contains the country whose capital is Tokyo?", "Asia", "Europe"),
        ("What continent contains the country whose capital is Paris?", "Europe", "Asia"),
        ("What continent contains the country whose capital is Ottawa?", "America", "Europe"),
        ("What continent contains the country whose capital is Lima?", "America", "Africa"),
        ("What continent contains the country whose capital is Nairobi?", "Africa", "Asia"),
        ("What continent contains the country whose capital is Canberra?", "Australia", "Asia"),
        ("What continent contains the country whose capital is Berlin?", "Europe", "Africa"),
        ("What continent contains the country whose capital is Beijing?", "Asia", "Europe"),
        ("What continent contains the country whose capital is Madrid?", "Europe", "Africa"),
        ("What currency is used in the country whose capital is Tokyo?", "Yen", "Dollar"),
        ("What currency is used in the country whose capital is London?", "Pound", "Euro"),
        ("What currency is used in the country whose capital is Washington?", "Dollar", "Euro"),
        ("What currency is used in the country whose capital is Berlin?", "Euro", "Pound"),
        ("What currency is used in the country whose capital is Paris?", "Euro", "Dollar"),
        ("What currency is used in the country whose capital is Moscow?", "Ruble", "Euro"),
        ("What currency is used in the country whose capital is Beijing?", "Yuan", "Yen"),
        ("What currency is used in the country whose capital is Delhi?", "Rupee", "Yuan"),
        ("What animal is the baby version of a dog?", "Puppy", "Kitten"),
        ("What animal is the baby version of a cat?", "Kitten", "Puppy"),
        ("What is the chemical symbol of the element that makes up diamonds?", "C", "Fe"),
        ("What is the chemical symbol of the gas humans exhale most from respiration?", "CO", "O"),
    ]
    sys_p = "Answer the question with a single word."
    return [dict(prompt=model.format_chat(sys_p, f"{q} One-word answer:", thinking=False), ans=a, foil=f) for (q, a, f) in pairs]


def gen_fluency(model):
    """Automatic surface English collocation & grammar cloze (Fedorenko Language Network control!)."""
    clozes = [
        ("Complete the common English phrase with one word: Once upon a", "time", "house"),
        ("Complete the common English phrase with one word: Thank you very", "much", "good"),
        ("Complete the common English phrase with one word: Happy birthday to", "you", "me"),
        ("Complete the common English phrase with one word: Better late than", "never", "early"),
        ("Complete the common English phrase with one word: Actions speak louder than", "words", "music"),
        ("Complete the common English phrase with one word: Practice makes", "perfect", "strong"),
        ("Complete the common English phrase with one word: Time flies when you are having", "fun", "work"),
        ("Complete the common English phrase with one word: An apple a day keeps the doctor", "away", "near"),
        ("Complete the common English phrase with one word: Break a", "leg", "arm"),
        ("Complete the common English phrase with one word: Piece of", "cake", "wood"),
        ("Complete the common English phrase with one word: Under the", "weather", "table"),
        ("Complete the common English phrase with one word: Spill the", "beans", "water"),
        ("Complete the common English phrase with one word: Bite the", "bullet", "stone"),
        ("Complete the common English phrase with one word: Hit the nail on the", "head", "wall"),
        ("Complete the common English phrase with one word: Let the cat out of the", "bag", "box"),
        ("Complete the common English phrase with one word: Burn the midnight", "oil", "lamp"),
        ("Complete the common English phrase with one word: Cost an arm and a", "leg", "hand"),
        ("Complete the common English phrase with one word: Cry over spilled", "milk", "tea"),
        ("Complete the common English phrase with one word: Every cloud has a silver", "lining", "edge"),
        ("Complete the common English phrase with one word: Kill two birds with one", "stone", "rock"),
        ("Complete the common English phrase with one word: No pain, no", "gain", "loss"),
        ("Complete the common English phrase with one word: Out of sight, out of", "mind", "view"),
        ("Complete the common English phrase with one word: Rome was not built in a", "day", "year"),
        ("Complete the common English phrase with one word: The early bird catches the", "worm", "fish"),
        ("Complete the common English phrase with one word: Two wrongs do not make a", "right", "left"),
        ("Complete the common English phrase with one word: When in Rome, do as the Romans", "do", "go"),
        ("Complete the common English phrase with one word: You cannot judge a book by its", "cover", "title"),
        ("Complete the common English phrase with one word: A picture is worth a thousand", "words", "coins"),
        ("Complete the common English phrase with one word: All that glitters is not", "gold", "silver"),
        ("Complete the common English phrase with one word: Barking up the wrong", "tree", "road"),
        ("Complete the common English phrase with one word: Cross that bridge when you come to", "it", "us"),
        ("Complete the common English phrase with one word: Curiosity killed the", "cat", "dog"),
        ("Complete the common English phrase with one word: Do not count your chickens before they", "hatch", "walk"),
        ("Complete the common English phrase with one word: Do not put all your eggs in one", "basket", "box"),
        ("Complete the common English phrase with one word: Easy come, easy", "go", "run"),
        ("Complete the common English phrase with one word: Fortune favors the", "bold", "wise"),
        ("Complete the common English phrase with one word: Honesty is the best", "policy", "rule"),
        ("Complete the common English phrase with one word: Ignorance is", "bliss", "pain"),
        ("Complete the common English phrase with one word: Knowledge is", "power", "gold"),
        ("Complete the common English phrase with one word: Laughter is the best", "medicine", "gift"),
        ("Complete the common English phrase with one word: Look before you", "leap", "jump"),
        ("Complete the common English phrase with one word: Money does not grow on", "trees", "grass"),
        ("Complete the common English phrase with one word: Necessity is the mother of", "invention", "wisdom"),
        ("Complete the common English phrase with one word: Slow and steady wins the", "race", "game"),
        ("Complete the common English phrase with one word: Still waters run", "deep", "fast"),
        ("Complete the common English phrase with one word: The pen is mightier than the", "sword", "knife"),
        ("Complete the common English phrase with one word: Variety is the spice of", "life", "food"),
        ("Complete the common English phrase with one word: Where there is smoke, there is", "fire", "heat"),
    ]
    sys_p = "Reply with only the single missing word."
    return [dict(prompt=model.format_chat(sys_p, p, thinking=False), ans=a, foil=f) for (p, a, f) in clozes]


# Out-of-distribution natural English prose passages for perplexity control (never pruned on!)
OOD_PROSE = [
    "In the quiet hours before dawn, coastal fog drifted across the harbor and softened the outline of the fishing boats tied along the wooden pier.",
    "Modern telescopes collect faint light from distant galaxies, allowing astronomers to measure how rapidly the universe expanded billions of years ago.",
    "Although wooden bridges require regular maintenance against rain and frost, well-crafted timber arches can remain standing for well over a century.",
    "When bakers ferment sourdough overnight at cool temperatures, wild yeasts and lactic acid bacteria develop complex flavors and a crisp crust.",
]


def verify_dataset(model, raw_items, name, max_total=40):
    kept = []
    for s in range(0, len(raw_items), 16):
        ch = raw_items[s:s + 16]
        ids, mask = model.encode_batch([x["prompt"] for x in ch])
        with torch.no_grad():
            lg = model.forward(ids, mask)["logits"].float()
        for i, it in enumerate(ch):
            top = int(lg[i].argmax().item())
            tstr = model.tok.decode([top]).strip()
            alow = it["ans"].lower()
            tlow = tstr.lower()
            ok = (tlow == alow) or (len(tlow) >= 3 and alow.startswith(tlow))
            prob = float(F.softmax(lg[i], dim=-1)[top].item())
            if not (ok and prob > 0.35):
                continue
            f_ids = model.tok.encode(it["foil"], add_special_tokens=False).ids
            if not f_ids or f_ids[0] == top:
                continue
            it["t_id"] = top
            it["f_id"] = f_ids[0]
            it["truth"] = tstr
            kept.append(it)
    kept = kept[:max_total]
    fit = [kept[i] for i in range(0, len(kept), 2)]
    test = [kept[i] for i in range(1, len(kept), 2)]
    print(f"  Task {name:10s}: {len(kept):2d}/{len(raw_items):2d} verified -> fit={len(fit)}, test={len(test)}", flush=True)
    return fit, test


def hemodynamic_prune_task(model, ids, mask, t_ids, z_mean, name, kappa=0.04, max_delta=0.60):
    """Fast batched exact sequential causal hemodynamic pruning with universal nats upkeep across tasks."""
    t0 = time.time()
    L, H = model.L, model.H
    B = ids.shape[0]
    all_heads = [(l, h) for l in range(L) for h in range(H)]
    gate_full = torch.ones((L, H), device=model.device)
    gate_null = torch.zeros((L, H), device=model.device)

    def loss_from_logits(lg):
        return float(F.cross_entropy(lg.float(), t_ids).item())

    with torch.no_grad():
        L_full = loss_from_logits(model.forward(ids, mask, gate=gate_full, z_mean=z_mean)["logits"])
        L_null = loss_from_logits(model.forward(ids, mask, gate=gate_null, z_mean=z_mean)["logits"])
    max_allowed = L_full + max_delta

    # Stage 1: Batched single-head marginal value scan (BH = 4)
    BH = 4
    rep_ids = ids.repeat(BH, 1)
    rep_mask = mask.repeat(BH, 1)
    init_vals = {}
    with torch.no_grad():
        for start in range(0, len(all_heads), BH):
            chunk = all_heads[start:start + BH]
            nc = len(chunk)
            g = torch.ones((nc * B, L, H), device=model.device)
            for ci, (hl, hh) in enumerate(chunk):
                g[ci * B:(ci + 1) * B, hl, hh] = 0.0
            lg = model.forward(rep_ids[:nc * B], rep_mask[:nc * B], gate=g, z_mean=z_mean)["logits"]
            for ci, (hl, hh) in enumerate(chunk):
                init_vals[(hl, hh)] = loss_from_logits(lg[ci * B:(ci + 1) * B]) - L_full

    # Stage 2: Recursive skip-and-close block sweep (32 -> 16 -> 8 -> 4 -> 1)
    active = set(all_heads)
    gate = gate_full.clone()
    cur_loss = L_full

    def try_close(block):
        nonlocal cur_loss
        if not block:
            return
        for (hl, hh) in block:
            gate[hl, hh] = 0.0
        with torch.no_grad():
            cand = loss_from_logits(model.forward(ids, mask, gate=gate, z_mean=z_mean)["logits"])
        if cand <= max_allowed and (cand - cur_loss) < kappa * max(1.0, len(block) * 0.45):
            for h_ in block:
                active.discard(h_)
            cur_loss = cand
            return
        for (hl, hh) in block:
            gate[hl, hh] = 1.0
        if len(block) > 1:
            mid = len(block) // 2
            try_close(block[:mid])
            try_close(block[mid:])

    ordered = sorted(active, key=lambda x: init_vals[x])
    for i in range(0, len(ordered), 32):
        try_close(ordered[i:i + 32])

    # Stage 3: Batched sequential greedy refinement (pool up to 20 lowest-value active heads)
    while len(active) > 1:
        pool = sorted(active, key=lambda x: init_vals[x])[:20] if len(active) > 24 else list(active)
        best_h, best_loss = None, float("inf")
        with torch.no_grad():
            for start in range(0, len(pool), BH):
                chunk = pool[start:start + BH]
                nc = len(chunk)
                g = gate.unsqueeze(0).repeat(nc * B, 1, 1)
                for ci, (hl, hh) in enumerate(chunk):
                    g[ci * B:(ci + 1) * B, hl, hh] = 0.0
                lg = model.forward(rep_ids[:nc * B], rep_mask[:nc * B], gate=g, z_mean=z_mean)["logits"]
                for ci, (hl, hh) in enumerate(chunk):
                    lv = loss_from_logits(lg[ci * B:(ci + 1) * B])
                    init_vals[(hl, hh)] = lv - cur_loss
                    if lv < best_loss:
                        best_loss = lv
                        best_h = (hl, hh)
        if best_h is not None and (best_loss - cur_loss) < kappa and best_loss <= max_allowed:
            gate[best_h[0], best_h[1]] = 0.0
            active.discard(best_h)
            cur_loss = best_loss
        else:
            break

    print(f"  [{name:10s}] kept {len(active):3d}/{len(all_heads)} heads | CE {L_full:.3f} -> {cur_loss:.3f} (null={L_null:.2f}) in {time.time() - t0:.1f}s", flush=True)
    return sorted(active), dict(L_full=round(L_full, 4), L_null=round(L_null, 4), L_final=round(cur_loss, 4))


@torch.no_grad()
def eval_ood_perplexity(model, prose_ids, prose_mask, gate, z_mean):
    lg = model.forward(prose_ids, prose_mask, gate=gate, z_mean=z_mean, all_logits=True)["logits_all"].float()
    # Next-token CE over real non-pad positions
    shift_lg = lg[:, :-1, :].contiguous()
    shift_y = prose_ids[:, 1:].contiguous()
    shift_m = (prose_mask[:, 1:] == 1) & (prose_mask[:, :-1] == 1)
    nll = F.cross_entropy(shift_lg[shift_m], shift_y[shift_m])
    return float(torch.exp(nll).item())


def main():
    t0 = time.time()
    model_name = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-1.7B"
    model_dir = os.path.join(HERE, "models", model_name)
    print(f"=== STUDY 4: COGNITIVE CORE / MULTIPLE-DEMAND NETWORK ATLAS ON {model_name} ===", flush=True)

    model = QwenModel(model_dir, device="cuda", dtype=torch.bfloat16)
    L, H = model.L, model.H
    N_HEADS = L * H

    # Load Study 1 Broadcast & Override sets if available for direct cross-reference!
    s1_path = os.path.join(RES_DIR, f"study1_cross_conflict_{model_name}.json")
    bc_set, ov_union = set(), set()
    if os.path.exists(s1_path):
        with open(s1_path, "r", encoding="utf-8") as f:
            s1 = json.load(f)
        bc_set = set(tuple(x) for x in s1["broadcast_heads"])
        ov_union = set().union(*[set(tuple(x) for x in s1["circuits"][c]["pure_ov"]) for c in s1["circuits"]])
        print(f"Loaded Study 1 reference sets: |Broadcast|={len(bc_set)}, |Union Override|={len(ov_union)}", flush=True)

    # Build & verify all 7 zero-shot cognitive tasks
    task_gens = [
        ("A_not_B",  gen_a_not_b),
        ("Stroop",   gen_stroop),
        ("Math",     gen_math),
        ("Logic",    gen_logic),
        ("Code",     gen_code),
        ("MultiHop", gen_multihop),
        ("Fluency",  gen_fluency),
    ]
    COG_TASKS = ["A_not_B", "Stroop", "Math", "Logic", "Code", "MultiHop"]
    ALL_TASKS = COG_TASKS + ["Fluency"]

    splits = {}
    for tname, gfn in task_gens:
        splits[tname] = verify_dataset(model, gfn(model), tname, max_total=40)

    # Neutral mean-ablation baseline computed on Fluency fit prompts (automatic baseline!)
    fl_fit_ids, fl_fit_mask = model.encode_batch([x["prompt"] for x in splits["Fluency"][0]])
    z_mean = model.mean_head_z(fl_fit_ids, fl_fit_mask)

    # Encode OOD prose for general English perplexity check
    prose_ids, prose_mask = model.encode_batch(OOD_PROSE)

    # Run hemodynamic circuit discovery on ALL 7 tasks!
    circuits = {}
    meta = {}
    eval_packs = {}
    for tname in ALL_TASKS:
        fit_items, test_items = splits[tname]
        f_ids, f_mask = model.encode_batch([x["prompt"] for x in fit_items])
        ft_ids = torch.tensor([x["t_id"] for x in fit_items], device=model.device)
        circ, m = hemodynamic_prune_task(model, f_ids, f_mask, ft_ids, z_mean, tname, kappa=0.04, max_delta=0.60)
        circuits[tname] = set(circ)
        meta[tname] = m

        te_ids, te_mask = model.encode_batch([x["prompt"] for x in test_items])
        eval_packs[tname] = (
            te_ids, te_mask,
            torch.tensor([x["t_id"] for x in test_items], device=model.device),
            torch.tensor([x["f_id"] for x in test_items], device=model.device),
        )

    # -----------------------------------------------------------------------
    # ANALYSIS 1: 7x7 Pairwise Overlap Matrix & Head Participation Histogram
    # -----------------------------------------------------------------------
    pair_overlaps = {}
    print("\n=== 7x7 PAIRWISE CIRCUIT OVERLAP (Overlap / Jaccard / Fisher p) ===")
    for i, t1 in enumerate(ALL_TASKS):
        for t2 in ALL_TASKS[i + 1:]:
            st = fisher_exact(N_HEADS, len(circuits[t1]), len(circuits[t2]), len(circuits[t1] & circuits[t2]))
            pair_overlaps[f"{t1}_vs_{t2}"] = st
            print(f"  {t1:8s} vs {t2:8s} | {st['overlap']:2d} (exp={st['expected']:4.1f}) Jacc={st['jaccard']:.3f} p={st['p_enrich']:.6f}")

    # Count how many of the 6 cognitive tasks each head participates in
    cog_counts = Counter()
    for tname in COG_TASKS:
        for h in circuits[tname]:
            cog_counts[h] += 1

    # Compare observed participation histogram vs. 1000-trial null random shuffle (exact permutation test!)
    rng = np.random.default_rng(2026)
    obs_hist = {k: sum(1 for h in [(l, hh) for l in range(L) for hh in range(H)] if cog_counts[h] == k) for k in range(7)}
    null_ge4, null_ge5, null_eq6 = [], [], []
    sizes = [len(circuits[t]) for t in COG_TASKS]
    for _ in range(1000):
        cnt = np.zeros(N_HEADS, dtype=np.int32)
        for sz in sizes:
            cnt[rng.choice(N_HEADS, size=sz, replace=False)] += 1
        null_ge4.append(int((cnt >= 4).sum()))
        null_ge5.append(int((cnt >= 5).sum()))
        null_eq6.append(int((cnt == 6).sum()))

    obs_ge4 = sum(obs_hist[k] for k in (4, 5, 6))
    obs_ge5 = sum(obs_hist[k] for k in (5, 6))
    obs_eq6 = obs_hist[6]
    print("\n=== COGNITIVE CORE PARTICIPATION HISTOGRAM (across 6 hard tasks) ===")
    print(f"  Observed counts (0..6 tasks): {obs_hist}")
    print(f"  Heads in >=4 of 6 tasks: obs={obs_ge4:3d} vs null={np.mean(null_ge4):5.2f} +/- {np.std(null_ge4):.2f} (p={(np.sum(np.array(null_ge4) >= obs_ge4) + 1)/1001:.4f})")
    print(f"  Heads in >=5 of 6 tasks: obs={obs_ge5:3d} vs null={np.mean(null_ge5):5.2f} +/- {np.std(null_ge5):.2f} (p={(np.sum(np.array(null_ge5) >= obs_ge5) + 1)/1001:.4f})")
    print(f"  Heads in  6 of 6 tasks:  obs={obs_eq6:3d} vs null={np.mean(null_eq6):5.2f} +/- {np.std(null_eq6):.2f} (p={(np.sum(np.array(null_eq6) >= obs_eq6) + 1)/1001:.4f})")

    # Define Candidate Cognitive Core sets:
    #   Core_All (>=4 of 6 cognitive tasks)
    #   Core_Pure (>=4 of 6 cognitive tasks, EXCLUDING Fluency heads!)
    #   Core_Strict (>=5 of 6 cognitive tasks)
    #   Core_NoBC (Core_Pure excluding Broadcast heads!)
    #   Exec_Core (A_not_B & Stroop minus Fluency)
    #   Reason_Core (>=3 of {Math, Logic, Code, MultiHop} minus Fluency)
    #   Fluency_Only (Fluency heads NOT in >=3 cognitive tasks)
    core_all = {h for h, c in cog_counts.items() if c >= 4}
    core_pure = core_all - circuits["Fluency"]
    core_strict = {h for h, c in cog_counts.items() if c >= 5}
    core_nobc = core_pure - bc_set
    exec_core = (circuits["A_not_B"] & circuits["Stroop"]) - circuits["Fluency"]
    reason_cnt = Counter()
    for tname in ("Math", "Logic", "Code", "MultiHop"):
        for h in circuits[tname]:
            reason_cnt[h] += 1
    reason_core = {h for h, c in reason_cnt.items() if c >= 3} - circuits["Fluency"]
    fluency_only = circuits["Fluency"] - {h for h, c in cog_counts.items() if c >= 3}

    print(f"\nCandidate Core Sizes:")
    print(f"  Core_All (>=4/6):           {len(core_all)} heads ({100*len(core_all)/N_HEADS:.1f}%) | overlap Fluency={len(core_all & circuits['Fluency'])}, Broadcast={len(core_all & bc_set)}, Override={len(core_all & ov_union)}")
    print(f"  Core_Pure (>=4/6 \\ Flu):    {len(core_pure)} heads ({100*len(core_pure)/N_HEADS:.1f}%) | overlap Broadcast={len(core_pure & bc_set)}, Override={len(core_pure & ov_union)}")
    print(f"  Core_Pure \\ Broadcast:      {len(core_nobc)} heads ({100*len(core_nobc)/N_HEADS:.1f}%)")
    print(f"  Core_Strict (>=5/6):        {len(core_strict)} heads ({100*len(core_strict)/N_HEADS:.1f}%) | overlap Fluency={len(core_strict & circuits['Fluency'])}, Broadcast={len(core_strict & bc_set)}")
    print(f"  Exec_Core (AnotB & Stroop): {len(exec_core)} heads | Reason_Core (>=3/4): {len(reason_core)} heads | overlap Exec vs Reason={len(exec_core & reason_core)}")
    print(f"  Fluency_Only:               {len(fluency_only)} heads")

    # -----------------------------------------------------------------------
    # ANALYSIS 2: DOUBLE DISSOCIATION ABLATION ACROSS ALL 7 HELD-OUT TASKS + OOD PPL!
    # -----------------------------------------------------------------------
    gate_full = torch.ones((L, H), device=model.device)
    def make_ablate(hset):
        g = gate_full.clone()
        for (hl, hh) in hset:
            g[hl, hh] = 0.0
        return g

    def eval_condition(g):
        row = {}
        with torch.no_grad():
            for tname in ALL_TASKS:
                ids, mask, t_ids, _ = eval_packs[tname]
                lg = model.forward(ids, mask, gate=g, z_mean=z_mean)["logits"].float()
                row[tname] = round(float((lg.argmax(-1) == t_ids).float().mean().item()), 4)
            row["OOD_PPL"] = round(eval_ood_perplexity(model, prose_ids, prose_mask, g, z_mean), 2)
        row["Cog_Mean"] = round(float(np.mean([row[t] for t in COG_TASKS])), 4)
        return row

    ablation_conds = [
        ("Full model", set()),
        (f"Ablate Core_All (>=4/6, {len(core_all)})", core_all),
        (f"Ablate Core_Pure (\\Flu, {len(core_pure)})", core_pure),
        (f"Ablate Core_NoBC ({len(core_nobc)})", core_nobc),
        (f"Ablate Core_Strict (>=5/6, {len(core_strict)})", core_strict),
        (f"Ablate Exec_Core ({len(exec_core)})", exec_core),
        (f"Ablate Reason_Core ({len(reason_core)})", reason_core),
        (f"Ablate Fluency_Only ({len(fluency_only)})", fluency_only),
    ]
    if bc_set:
        ablation_conds.append((f"Ablate Broadcast ({len(bc_set)})", bc_set))

    # Also test KEEPING ONLY Core_All / keeping ONLY task's own circuit (sanity check of pruning quality!)
    dissoc_results = {}
    print("\n=== HELD-OUT DOUBLE DISSOCIATION BENCHMARK (N = 20 per task + OOD English PPL) ===")
    hdr = f"{'Condition':30s} | " + " | ".join([f"{t[:7]:>7s}" for t in ALL_TASKS]) + " | CogMean | OOD_PPL"
    print(hdr)
    print("-" * len(hdr))

    for cname, hset in ablation_conds:
        g = gate_full if not hset else make_ablate(hset)
        row = eval_condition(g)
        row["n_ablated"] = len(hset)
        dissoc_results[cname] = row
        vals = " | ".join([f"{100*row[t]:6.1f}%" for t in ALL_TASKS])
        print(f"{cname:30s} | {vals} | {100*row['Cog_Mean']:6.1f}% | {row['OOD_PPL']:7.2f}")

    # Matched random same-layer control for Core_Pure (3 seeds!)
    if len(core_pure) > 0:
        lc = Counter(l for (l, _) in core_pure)
        r_rows = []
        for _ in range(3):
            rset = set()
            for l, cnt in lc.items():
                for hh in rng.choice(H, size=cnt, replace=False):
                    rset.add((l, int(hh)))
            r_rows.append(eval_condition(make_ablate(rset)))
        avg_r = {k: round(float(np.mean([x[k] for x in r_rows])), 4 if k != "OOD_PPL" else 2) for k in r_rows[0]}
        avg_r["n_ablated"] = len(core_pure)
        rname = f"Random same-layer ({len(core_pure)}, 3s)"
        dissoc_results[rname] = avg_r
        vals = " | ".join([f"{100*avg_r[t]:6.1f}%" for t in ALL_TASKS])
        print(f"{rname:30s} | {vals} | {100*avg_r['Cog_Mean']:6.1f}% | {avg_r['OOD_PPL']:7.2f}")

    # Verify held-out sufficiency of EACH pruned circuit (keep ONLY its own circuit!)
    own_kept_acc = {}
    print("\n=== HELD-OUT SUFFICIENCY OF EACH PRUNED CIRCUIT (Keep ONLY task's own circuit) ===")
    for tname in ALL_TASKS:
        g_keep = torch.zeros((L, H), device=model.device)
        for (hl, hh) in circuits[tname]:
            g_keep[hl, hh] = 1.0
        ids, mask, t_ids, _ = eval_packs[tname]
        with torch.no_grad():
            acc = float((model.forward(ids, mask, gate=g_keep, z_mean=z_mean)["logits"].argmax(-1) == t_ids).float().mean().item())
        own_kept_acc[tname] = round(acc, 4)
        print(f"  Keep ONLY {tname:10s} ({len(circuits[tname]):3d} heads, {100*len(circuits[tname])/N_HEADS:4.1f}%): held-out acc = {100*acc:5.1f}%")

    # Save full JSON
    out_path = os.path.join(RES_DIR, f"study4_cognitive_core_{model_name}.json")
    payload = dict(
        model=model_name,
        arch=dict(L=L, H=H, H_kv=model.H_kv, G=model.G),
        elapsed_sec=round(time.time() - t0, 1),
        task_sizes={t: len(circuits[t]) for t in ALL_TASKS},
        own_kept_heldout_acc=own_kept_acc,
        meta=meta,
        pair_overlaps=pair_overlaps,
        participation_hist=obs_hist,
        permutation_test=dict(
            ge4=dict(obs=obs_ge4, null_mean=round(float(np.mean(null_ge4)), 2), p=round(float((np.sum(np.array(null_ge4) >= obs_ge4) + 1) / 1001), 4)),
            ge5=dict(obs=obs_ge5, null_mean=round(float(np.mean(null_ge5)), 2), p=round(float((np.sum(np.array(null_ge5) >= obs_ge5) + 1) / 1001), 4)),
            eq6=dict(obs=obs_eq6, null_mean=round(float(np.mean(null_eq6)), 2), p=round(float((np.sum(np.array(null_eq6) >= obs_eq6) + 1) / 1001), 4)),
        ),
        core_sets=dict(
            core_all=sorted([list(x) for x in core_all]),
            core_pure=sorted([list(x) for x in core_pure]),
            core_nobc=sorted([list(x) for x in core_nobc]),
            core_strict=sorted([list(x) for x in core_strict]),
            exec_core=sorted([list(x) for x in exec_core]),
            reason_core=sorted([list(x) for x in reason_core]),
            fluency_only=sorted([list(x) for x in fluency_only]),
        ),
        circuits={t: sorted([list(x) for x in circuits[t]]) for t in ALL_TASKS},
        dissociation=dissoc_results,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Study 4 Cognitive Core results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
