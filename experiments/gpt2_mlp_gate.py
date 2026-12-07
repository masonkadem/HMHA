"""Quick test: hemodynamic attenuation on frozen GPT-2 small with a valve on every MLP as well as every head.

Same rule as gpt2_core.py (greedy: reopen the best closed unit if its gain > 2 upkeep, else close the lowest-valued
open unit if its value < upkeep, re-value after every change). A closed MLP outputs its mean on the neutral prompts,
exactly like a closed head. 144 heads + 12 MLPs = 156 units. Every unit pays the same upkeep (--mlp_cost scales the
MLPs' upkeep, e.g. by their parameter count relative to a head).

Greater-than is the test: Hanna et al. (2023) found heads 5.1 5.5 6.9 7.10 8.8 8.11 9.1 AND MLPs 8-11.
  python experiments/gpt2_mlp_gate.py --task greater --seed 0   ->  results/gpt2_mlp/greater_s0.pkl
"""
import argparse, os, pickle, random, sys, time
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpt2_core import BatchedGPT2, TASKS, L_, H_, D, DH, ROOT, MAX_ROWS

U = H_ + 1                                                # units per layer: 12 heads, then the MLP
HANNA_HEADS = [(5, 1), (5, 5), (6, 9), (7, 10), (8, 8), (8, 11), (9, 1)]
HANNA_MLPS = [8, 9, 10, 11]


class MLPGatedGPT2(BatchedGPT2):
    """gate (B, L, 13): columns 0-11 the heads, column 12 the MLP. zmean is (zmean_heads, mmean_mlp)."""

    @torch.no_grad()
    def hidden(self, ids, gate, zmean, pos):
        zm, mm = zmean
        w, (B, T) = self.w, ids.shape
        x = w["wte.weight"][ids] + w["wpe.weight"][:T]
        mask = torch.full((T, T), float("-inf"), device=self.dev).triu(1)
        for l in range(L_):
            p = f"h.{l}."
            a = self.ln(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
            z = ((q @ k.transpose(-1, -2) / DH ** 0.5 + mask).softmax(-1) @ v).transpose(1, 2)
            g = gate[:, l, :H_].reshape(B, 1, H_, 1)
            z = g * z + (1 - g) * zm[l]
            x = x + z.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            m = F.gelu(self.ln(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
            m = m @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
            gm = gate[:, l, H_].view(B, 1, 1)
            x = x + gm * m + (1 - gm) * mm[l]
        return self.ln(x[:, pos], "ln_f")

    @torch.no_grad()
    def mean_z(self, ids):
        """Mean head outputs and mean MLP outputs on the neutral prompts, all units open."""
        w, (B, T) = self.w, ids.shape
        x = w["wte.weight"][ids] + w["wpe.weight"][:T]
        mask = torch.full((T, T), float("-inf"), device=self.dev).triu(1)
        zs, ms = [], []
        for l in range(L_):
            p = f"h.{l}."
            a = self.ln(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
            z = ((q @ k.transpose(-1, -2) / DH ** 0.5 + mask).softmax(-1) @ v).transpose(1, 2)
            zs.append(z.mean(0, keepdim=True))
            x = x + z.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            m = F.gelu(self.ln(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
            m = m @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
            ms.append(m.mean(0, keepdim=True))
            x = x + m
        return torch.stack(zs), torch.stack(ms)


CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Japan": "Tokyo", "Russia": "Moscow",
    "China": "Beijing", "England": "London", "Egypt": "Cairo", "Greece": "Athens", "Ireland": "Dublin",
    "Austria": "Vienna", "Canada": "Ottawa", "Portugal": "Lisbon", "Poland": "Warsaw", "Hungary": "Budapest",
    "Sweden": "Stockholm", "Norway": "Oslo", "Finland": "Helsinki", "Denmark": "Copenhagen", "Belgium": "Brussels",
    "the Netherlands": "Amsterdam", "Thailand": "Bangkok", "South Korea": "Seoul", "Iran": "Tehran", "Iraq": "Baghdad",
    "Kenya": "Nairobi", "Peru": "Lima", "Cuba": "Havana", "the Philippines": "Manila", "Indonesia": "Jakarta",
    "Vietnam": "Hanoi", "Syria": "Damascus", "Afghanistan": "Kabul", "Switzerland": "Bern", "Australia": "Canberra",
    "Chile": "Santiago", "Colombia": "Bogota", "Venezuela": "Caracas", "Turkey": "Ankara", "Ukraine": "Kiev",
    "Romania": "Bucharest", "Serbia": "Belgrade", "Lebanon": "Beirut", "Pakistan": "Islamabad", "Bangladesh": "Dhaka",
    "Nepal": "Kathmandu", "Jordan": "Amman", "Qatar": "Doha", "Libya": "Tripoli", "Sudan": "Khartoum",
    "Nigeria": "Abuja", "Ghana": "Accra", "Senegal": "Dakar", "Morocco": "Rabat", "Algeria": "Algiers",
    "Tunisia": "Tunis", "Scotland": "Edinburgh", "Wales": "Cardiff", "Brazil": "Brasilia", "Taiwan": "Taipei",
    "Iceland": "Reykjavik", "Bulgaria": "Sofia", "Croatia": "Zagreb", "Latvia": "Riga", "Lithuania": "Vilnius",
    "Estonia": "Tallinn", "Uganda": "Kampala", "Zimbabwe": "Harare", "Jamaica": "Kingston",
}
TEMPLATES = ["The capital of {} is", "The capital city of {} is", "{} has its capital in the city of"]


def task_factual(tok, model, dev, seed):
    """Factual recall: '<template with country>' -> its capital, scored over the set of capitals. Only capitals that are
    one GPT-2 token, and prompts the full model answers correctly, are used. Prompts of a template are left-padded with
    <|endoftext|> to one length. Countries are split in half by the seed: heads and MLPs are chosen on one half and
    tested on the other. A closed unit outputs its mean over the prompts of the same template and half."""
    pairs = [(c, k) for c, k in CAPITALS.items() if len(tok.encode(" " + k).ids) == 1]
    caps = [k for _, k in pairs]
    CAP = torch.tensor([tok.encode(" " + k).ids[0] for k in caps], device=dev)
    E = model.w["wte.weight"]

    def group(tpl, which):
        enc = [tok.encode(tpl.format(c)).ids for c, _ in which]
        Lmax = max(len(e) for e in enc)
        ids = torch.tensor([[50256] * (Lmax - len(e)) + e for e in enc], device=dev)
        y = torch.tensor([caps.index(k) for _, k in which], device=dev)
        return ids, y

    known = []                                              # keep the facts the full model gets right in every template
    for c, k in pairs:
        ok = True
        for tpl in TEMPLATES:
            ids, y = group(tpl, [(c, k)])
            zm = model.mean_z(ids)
            h = model.hidden(ids, torch.ones(1, L_, U, device=dev), zm, [-1])
            ok &= int((h[:, 0] @ E[CAP].T).argmax(-1)[0]) == caps.index(k)
        if ok:
            known.append((c, k))
    rng = random.Random(seed)
    rng.shuffle(known)
    half = len(known) // 2
    print(f"[factual] {len(pairs)} one-token capitals, {len(known)} known in all {len(TEMPLATES)} templates; "
          f"fit {half} countries, test {len(known) - half}", flush=True)

    def make(which):
        out = []
        for tpl in TEMPLATES:
            ids, y = group(tpl, which)
            out.append(dict(ids=ids, pos=[-1], zmean=model.mean_z(ids), y=y))
        return out

    def stats(h, E_, g):
        lg = h[:, 0] @ E_[CAP].T
        return F.cross_entropy(lg, g["y"], reduction="none"), (lg.argmax(-1) == g["y"]).float()
    return make(known[:half]), make(known[half:]), stats


TASKS = dict(TASKS, factual=task_factual)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="greater")
    ap.add_argument("--price", type=float, default=0.01)
    ap.add_argument("--mlp_cost", type=float, default=1.0, help="an MLP's upkeep in units of a head's upkeep")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_it", type=int, default=1000)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "results", "gpt2_mlp")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
    model = MLPGatedGPT2(dev)
    E = model.w["wte.weight"]
    fit, test, stats = TASKS[a.task](tok, model, dev, a.seed)

    def evaluate(gates, data):
        G = gates.size(0)
        loss, acc, cnt = torch.zeros(G, device=dev), torch.zeros(G, device=dev), 0
        for g in data:
            n = g["ids"].size(0)
            step = max(1, MAX_ROWS // (n * len(g["pos"])))
            for s in range(0, G, step):
                gg = gates[s:s + step]
                h = model.hidden(g["ids"].repeat(gg.size(0), 1), gg.repeat_interleave(n, 0), g["zmean"], g["pos"])
                rep = {k: (v.repeat(gg.size(0), *[1] * (v.dim() - 1)) if torch.is_tensor(v) and k != "ids" else v)
                       for k, v in g.items() if k != "zmean"}
                ce, ok = stats(h, E, rep)
                loss[s:s + gg.size(0)] += ce.view(gg.size(0), n).sum(1)
                acc[s:s + gg.size(0)] += ok.view(gg.size(0), n).sum(1)
            cnt += n
        return loss / cnt, acc / cnt

    ones, zeros = torch.ones(1, L_, U, device=dev), torch.zeros(1, L_, U, device=dev)
    full, empty = evaluate(ones, fit), evaluate(zeros, fit)
    price = a.price * float(empty[0] - full[0])
    cost = torch.full((L_, U), price, device=dev)
    cost[:, H_] = price * a.mlp_cost
    print(f"[{a.task} s{a.seed}] all open: loss {float(full[0]):.3f} acc {float(full[1]):.1%}; all closed: loss "
          f"{float(empty[0]):.3f} acc {float(empty[1]):.1%}; head upkeep {price:.4f}, MLP upkeep {price * a.mlp_cost:.4f}",
          flush=True)
    gate, t0, log = torch.ones(L_, U, device=dev), time.time(), []
    flips = torch.eye(L_ * U, device=dev).view(-1, L_, U)
    for it in range(a.max_it):
        L = float(evaluate(gate[None], fit)[0])
        vals = (evaluate((gate[None] + flips) % 2, fit)[0] - L).view(L_, U)
        open_ = gate > 0
        v_open = torch.where(open_, vals - cost, torch.full_like(vals, float("inf")))      # < 0: worth closing
        g_closed = torch.where(~open_, -vals - 2 * cost, torch.full_like(vals, float("-inf")))  # > 0: reopen
        if g_closed.max() > 0:
            l, u = divmod(int(g_closed.argmax()), U); gate[l, u] = 1; act = "reopen"
        elif v_open.min() < 0:
            l, u = divmod(int(v_open.argmin()), U); gate[l, u] = 0; act = "close"
        else:
            break
        log.append((act, l, u, int(gate.sum())))
    heads = [(l, h) for l in range(L_) for h in range(H_) if gate[l, h] > 0]
    mlps = [l for l in range(L_) if gate[l, H_] > 0]
    te_full, te = evaluate(ones, test), evaluate(gate[None], test)
    print(f"[{a.task} s{a.seed}] {len(log)} decisions, {time.time() - t0:.0f} s")
    print(f"  kept heads ({len(heads)}): {' '.join(f'{l}.{h}' for l, h in heads)}")
    print(f"  kept MLPs  ({len(mlps)}): {mlps}")
    print(f"  held out: acc {float(te[1]):.1%} loss {float(te[0]):.3f}  (full: acc {float(te_full[1]):.1%} loss "
          f"{float(te_full[0]):.3f})")
    if a.task == "factual":
        print(f"  MLP layers kept: {mlps};  heads by layer: "
              f"{ {l: sum(1 for x, _ in heads if x == l) for l in range(L_) if any(x == l for x, _ in heads)} }", flush=True)
    if a.task == "greater":
        print(f"  published heads kept: {len(set(heads) & set(HANNA_HEADS))} of 7;  published MLPs 8-11 kept: "
              f"{len(set(mlps) & set(HANNA_MLPS))} of 4", flush=True)
    pickle.dump(dict(task=a.task, seed=a.seed, price_frac=a.price, mlp_cost=a.mlp_cost, heads=heads, mlps=mlps, log=log,
                     test_acc=float(te[1]), test_loss=float(te[0]), full_acc=float(te_full[1]),
                     full_loss=float(te_full[0])),
                open(os.path.join(out_dir, f"{a.task}_mc{a.mlp_cost:g}_s{a.seed}.pkl"), "wb"))


if __name__ == "__main__":
    main()
