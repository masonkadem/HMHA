"""Per-weight hemodynamic attenuation on frozen GPT-2 small with CO-ACTIVATING MLP neuron blocks.

Each layer has:
  - 12 attention heads (196,608 weights each -> upkeep = 1.0 * head_upkeep)
  - NB neuron blocks formed by clustering the 3,072 MLP neurons by co-activation (Pearson correlation of
    post-GELU activations on unlabeled inputs, seeded by unlabeled residual-write variance; zero label leakage!).
    A block of n_b neurons has 1,536 * n_b weights -> upkeep = (n_b / 128) * head_upkeep (exact per-weight cost!).

Compare --grouping coact vs --grouping index (contiguous slices of 3072/NB neurons) at the exact same per-weight budget!
"""
import argparse, os, pickle, sys, time
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpt2_core import BatchedGPT2, L_, H_, D, DH, ROOT, MAX_ROWS
from gpt2_mlp_gate import TASKS, HANNA_HEADS, HANNA_MLPS

DFF = 4 * D  # 3072


class CoactBlockGPT2(BatchedGPT2):
    def __init__(self, dev, nb):
        super().__init__(dev)
        self.nb = nb
        self.U = H_ + nb
        self.block_mask = torch.zeros(L_, nb, DFF, device=dev)  # (L, nb, 3072)

    def set_index_blocks(self):
        self.block_mask.zero_()
        sz = DFF // self.nb
        for b in range(self.nb):
            s = b * sz
            e = DFF if b == self.nb - 1 else (b + 1) * sz
            self.block_mask[:, b, s:e] = 1.0

    @torch.no_grad()
    def set_coact_blocks(self, ids_list, seed=0):
        """Cluster 3,072 neurons per layer by Pearson co-activation on unlabeled token sequences."""
        self.block_mask.zero_()
        w = self.w
        # Collect post-GELU activations across unlabeled sequences
        acts_per_l = [[] for _ in range(L_)]
        for ids in ids_list:
            B, T = ids.shape
            x = w["wte.weight"][ids] + w["wpe.weight"][:T]
            mask = torch.full((T, T), float("-inf"), device=self.dev).triu(1)
            for l in range(L_):
                p = f"h.{l}."
                a = self.ln(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
                q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
                z = ((q @ k.transpose(-1, -2) / DH ** 0.5 + mask).softmax(-1) @ v).transpose(1, 2)
                x = x + z.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
                act = F.gelu(self.ln(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
                # Ignore left-pad <|endoftext|> tokens (50256) beyond the first position
                valid = (ids != 50256)
                valid[:, 0] = True
                acts_per_l[l].append(act[valid])
                x = x + act @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]

        gen = torch.Generator(device=self.dev).manual_seed(seed + 42)
        for l in range(L_):
            A = torch.cat(acts_per_l[l], dim=0).float()  # (N_tok, 3072)
            proj_norm = w[f"h.{l}.mlp.c_proj.weight"].norm(dim=1)  # (3072,)
            ac = A - A.mean(0, keepdim=True)
            std = ac.norm(dim=0)
            u = ac / (std.unsqueeze(0) + 1e-8)  # (N_tok, 3072), unit-norm columns -> dot product = Pearson corr
            U_mat = u.T.contiguous()  # (3072, N_tok)

            # Weight-norm x activation-variance importance (100% label-free!) for k-means++ seeding
            imp = (std ** 2) * (proj_norm ** 2) + 1e-12
            centers = torch.empty((self.nb, U_mat.size(1)), device=self.dev)
            first = int(torch.multinomial(imp, 1, generator=gen).item())
            centers[0] = U_mat[first]
            min_dist = 1.0 - (U_mat @ centers[0]).clamp(-1.0, 1.0)
            for c in range(1, self.nb):
                probs = (imp * (min_dist ** 2)).clamp_min(1e-20)
                idx = int(torch.multinomial(probs, 1, generator=gen).item())
                centers[c] = F.normalize(U_mat[idx], dim=0)
                d_new = 1.0 - (U_mat @ centers[c]).clamp(-1.0, 1.0)
                min_dist = torch.minimum(min_dist, d_new)

            # Weighted spherical k-means (25 iterations)
            for _ in range(25):
                sim = U_mat @ centers.T  # (3072, nb)
                assign = sim.argmax(dim=1)
                for c in range(self.nb):
                    sel = (assign == c)
                    if sel.any():
                        w_sel = imp[sel].unsqueeze(1)
                        centers[c] = F.normalize((U_mat[sel] * w_sel).sum(0), dim=0)
            sim = U_mat @ centers.T
            assign = sim.argmax(dim=1)
            for c in range(self.nb):
                self.block_mask[l, c, assign == c] = 1.0

    @torch.no_grad()
    def mean_z(self, ids):
        w, (B, T) = self.w, ids.shape
        x = w["wte.weight"][ids] + w["wpe.weight"][:T]
        mask = torch.full((T, T), float("-inf"), device=self.dev).triu(1)
        zs, acts = [], []
        for l in range(L_):
            p = f"h.{l}."
            a = self.ln(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
            z = ((q @ k.transpose(-1, -2) / DH ** 0.5 + mask).softmax(-1) @ v).transpose(1, 2)
            zs.append(z.mean(0, keepdim=True))
            x = x + z.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            act = F.gelu(self.ln(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
            acts.append(act.mean(0, keepdim=True))  # (1, T, 3072)
            x = x + act @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
        return torch.stack(zs), torch.stack(acts)

    @torch.no_grad()
    def forward_layer(self, x, l, g_l, zm_l, am_l, mask):
        w, (B, T, _) = self.w, x.shape
        p = f"h.{l}."
        a = self.ln(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
        q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
        z = ((q @ k.transpose(-1, -2) / DH ** 0.5 + mask).softmax(-1) @ v).transpose(1, 2)
        gh = g_l[:, :H_].reshape(B, 1, H_, 1)
        z = gh * z + (1 - gh) * zm_l
        x = x + z.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]

        act = F.gelu(self.ln(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
        gm = (g_l[:, H_:] @ self.block_mask[l]).unsqueeze(1)
        act = gm * act + (1.0 - gm) * am_l
        return x + act @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]

    @torch.no_grad()
    def prefix_states(self, ids, gate_1, zmean, pos):
        zm, am = zmean
        w, (B, T) = self.w, ids.shape
        x = w["wte.weight"][ids] + w["wpe.weight"][:T]
        mask = torch.full((T, T), float("-inf"), device=self.dev).triu(1)
        xs = []
        g_rep = gate_1.expand(B, -1, -1)
        for l in range(L_):
            xs.append(x)
            x = self.forward_layer(x, l, g_rep[:, l], zm[l], am[l], mask)
        return xs, self.ln(x[:, pos], "ln_f"), mask

    @torch.no_grad()
    def eval_flips_group(self, g_dict, gate_1, E, stats):
        ids, zm_full, pos = g_dict["ids"], g_dict["zmean"], g_dict["pos"]
        zm, am = zm_full
        n = ids.size(0)
        xs, h0, mask = self.prefix_states(ids, gate_1, zm_full, pos)
        ce0, _ = stats(h0, E, g_dict)
        L0_sum = float(ce0.sum())

        step = max(1, MAX_ROWS // (n * len(pos)))
        vals_sum = torch.zeros(L_, self.U, device=self.dev)
        idx = torch.arange(self.U, device=self.dev)
        for l in range(L_):
            gates_l = gate_1.repeat(self.U, 1, 1)
            gates_l[idx, l, idx] = 1.0 - gates_l[idx, l, idx]
            for s in range(0, self.U, step):
                gg = gates_l[s:s + step]
                k = gg.size(0)
                x = xs[l].repeat(k, 1, 1)
                gg_rep = gg.repeat_interleave(n, 0)
                for l2 in range(l, L_):
                    x = self.forward_layer(x, l2, gg_rep[:, l2], zm[l2], am[l2], mask)
                h = self.ln(x[:, pos], "ln_f")
                rep = {key: (val.repeat(k, *[1] * (val.dim() - 1)) if torch.is_tensor(val) and key != "ids" else val)
                       for key, val in g_dict.items() if key != "zmean"}
                ce, _ = stats(h, E, rep)
                vals_sum[l, s:s + k] = ce.view(k, n).sum(1)
        return L0_sum, vals_sum

    @torch.no_grad()
    def hidden(self, ids, gate, zmean, pos):
        zm, am = zmean
        w, (B, T) = self.w, ids.shape
        x = w["wte.weight"][ids] + w["wpe.weight"][:T]
        mask = torch.full((T, T), float("-inf"), device=self.dev).triu(1)
        for l in range(L_):
            p = f"h.{l}."
            a = self.ln(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
            z = ((q @ k.transpose(-1, -2) / DH ** 0.5 + mask).softmax(-1) @ v).transpose(1, 2)
            gh = gate[:, l, :H_].reshape(B, 1, H_, 1)
            z = gh * z + (1 - gh) * zm[l]
            x = x + z.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]

            act = F.gelu(self.ln(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"], approximate="tanh")
            gm = gate[:, l, H_:] @ self.block_mask[l]  # (B, 3072)
            gm = gm.unsqueeze(1)
            act = gm * act + (1.0 - gm) * am[l]
            x = x + act @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
        return self.ln(x[:, pos], "ln_f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="greater", choices=["greater", "factual", "ioi", "repeat"])
    ap.add_argument("--grouping", default="coact", choices=["coact", "index"])
    ap.add_argument("--nb", type=int, default=32, help="MLP blocks per layer")
    ap.add_argument("--budget", type=float, default=1.44, help="full-model upkeep in units of (L_empty - L_full)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_it", type=int, default=1200)
    a = ap.parse_args()

    out_dir = os.path.join(ROOT, "results", "gpt2_mlp_coact")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
    model = CoactBlockGPT2(dev, a.nb)
    U = model.U
    # Initialize blocks temporarily so TASKS() can run full-open check for factual
    model.set_index_blocks()
    E = model.w["wte.weight"]
    fit, test, stats = TASKS[a.task](tok, model, dev, a.seed)

    if a.grouping == "coact":
        # Cluster using ONLY unlabeled input token sequences (no target labels y used!)
        # Also include generic Shakespeare text chunks so co-activation reflects general + prompt syntax without labels
        shakes_path = os.path.join(ROOT, "data", "tinyshakespeare.txt")
        extra_ids = []
        if os.path.exists(shakes_path):
            raw = open(shakes_path, encoding="utf-8").read()[:12000]
            enc = tok.encode(raw).ids
            T_chunk = 64
            chunks = [enc[i:i + T_chunk] for i in range(0, min(len(enc) - T_chunk, 32 * T_chunk), T_chunk)]
            extra_ids.append(torch.tensor(chunks, device=dev))
        unlabeled_ids = [g["ids"] for g in fit] + extra_ids
        model.set_coact_blocks(unlabeled_ids, seed=a.seed)
    else:
        model.set_index_blocks()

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
    gap = float(empty[0] - full[0])

    # Exact per-weight Murray upkeep:
    # Total model = 144 heads + 12 * (3072 / 128) head-equivalents = 144 + 288 = 432 head-equivalents!
    head_price = (a.budget / 432.0) * gap
    block_neurons = model.block_mask.sum(-1)  # (L, nb)
    cost = torch.zeros(L_, U, device=dev)
    cost[:, :H_] = head_price
    cost[:, H_:] = head_price * (block_neurons / 128.0)

    print(
        f"[{a.task} {a.grouping} nb={a.nb} b={a.budget:g} s{a.seed}] "
        f"full acc {float(full[1]):.1%} loss {float(full[0]):.3f} | empty loss {float(empty[0]):.3f} | "
        f"head_cost={head_price:.4f} (128 neurons = 1 head)",
        flush=True,
    )

    gate, t0, log = torch.ones(L_, U, device=dev), time.time(), []
    seen = {tuple(gate.cpu().flatten().tolist())}
    for it in range(a.max_it):
        tot_L0 = 0.0
        tot_vals = torch.zeros(L_, U, device=dev)
        cnt_fit = 0
        for g_dict in fit:
            l0_s, vs = model.eval_flips_group(g_dict, gate[None], E, stats)
            tot_L0 += l0_s
            tot_vals += vs
            cnt_fit += g_dict["ids"].size(0)
        L_cur = tot_L0 / cnt_fit
        if it == 0:
            L_eval_0 = float(evaluate(gate[None], fit)[0])
            assert abs(L_cur - L_eval_0) < 1e-4, f"Cache mismatch: {L_cur} vs {L_eval_0}"
        vals = (tot_vals / cnt_fit) - L_cur
        open_ = gate > 0
        v_open = torch.where(open_, vals - cost, torch.full_like(vals, float("inf")))
        g_closed = torch.where(~open_, -vals - 2 * cost, torch.full_like(vals, float("-inf")))
        if g_closed.max() > 0:
            l, u = divmod(int(g_closed.argmax()), U)
            gate[l, u] = 1
            act = "reopen"
        elif v_open.min() < 0:
            l, u = divmod(int(v_open.argmin()), U)
            gate[l, u] = 0
            act = "close"
        else:
            break
        st_key = tuple(gate.cpu().flatten().tolist())
        if st_key in seen:
            gate[l, u] = 1 - gate[l, u]
            break
        seen.add(st_key)
        log.append((act, l, u, int(gate.sum())))

    heads = [(l, h) for l in range(L_) for h in range(H_) if gate[l, h] > 0]
    neurons_per_layer = [int((gate[l, H_:] * block_neurons[l]).sum().item()) for l in range(L_)]
    blocks_per_layer = [int(gate[l, H_:].sum().item()) for l in range(L_)]
    tot_neurons = sum(neurons_per_layer)
    pct_mlp_kept = 100.0 * tot_neurons / (L_ * DFF)
    pct_all_kept = 100.0 * (len(heads) + tot_neurons / 128.0) / 432.0

    te_full, te = evaluate(ones, test), evaluate(gate[None], test)
    print(f"  done in {len(log)} steps ({time.time() - t0:.0f}s):")
    print(f"  kept heads ({len(heads)}/144): {' '.join(f'{l}.{h}' for l, h in heads)}")
    print(f"  kept MLP neurons: {tot_neurons}/{L_ * DFF} ({pct_mlp_kept:.1f}%) across blocks/layer {blocks_per_layer}")
    print(f"  neurons by layer: { {l: neurons_per_layer[l] for l in range(L_) if neurons_per_layer[l] > 0} }")
    print(f"  total model weights kept: {pct_all_kept:.1f}%")
    print(f"  held-out test: acc {float(te[1]):.1%} loss {float(te[0]):.3f} (full: acc {float(te_full[1]):.1%} loss {float(te_full[0]):.3f})", flush=True)
    if a.task == "greater":
        active_mlp_layers = [l for l in range(L_) if neurons_per_layer[l] > 0]
        print(f"  Hanna heads: {len(set(heads) & set(HANNA_HEADS))}/7 | Hanna MLPs (8-11) active: {len(set(active_mlp_layers) & set(HANNA_MLPS))}/4", flush=True)

    res = dict(
        task=a.task, grouping=a.grouping, nb=a.nb, budget=a.budget, seed=a.seed,
        heads=heads, blocks_per_layer=blocks_per_layer, neurons_per_layer=neurons_per_layer,
        tot_neurons=tot_neurons, pct_mlp_kept=pct_mlp_kept, pct_all_kept=pct_all_kept,
        test_acc=float(te[1]), test_loss=float(te[0]), full_acc=float(te_full[1]), full_loss=float(te_full[0]),
        seconds=time.time() - t0, n_steps=len(log),
    )
    fname = f"{a.task}_{a.grouping}_nb{a.nb}_b{a.budget:g}_s{a.seed}.pkl"
    pickle.dump(res, open(os.path.join(out_dir, fname), "wb"))


if __name__ == "__main__":
    main()
