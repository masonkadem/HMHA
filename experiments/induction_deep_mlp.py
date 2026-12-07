"""Induction in a deeper model with MLPs: does the rule keep only what the task needs?

The induction circuit needs a previous-token head and an induction head in a later layer, and no MLP. Here the
model has --layers layers of --heads heads, each layer with an MLP (pre-LayerNorm, like GPT-2), and a valve on every
head AND every MLP. It is trained from scratch with the paper's rule: every 25 steps from 25% to 90% of training,
value each unit as the rise in held-out cross-entropy when it is switched off, the model rerun and a linear read-out
re-fitted to the current logits (as in the character-level model); close the lowest if below the upkeep, else reopen
the best closed unit if its gain exceeds twice the upkeep; fade over 100 steps; never close the last unit.
Upkeep = --frac x ln(vocab).

  python experiments/induction_deep_mlp.py --layers 4 --heads 4 --seed 0   ->  results/induction_deep/L4H4_s0.json
"""
import argparse, json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from hemo.induction import ICfg, make_batch, predict_mask, seq_len

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--frac", type=float, default=0.03); ap.add_argument("--dense", action="store_true")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed)
cfg = ICfg()
L, H, D, DH, T, V = a.layers, a.heads, 64, 16, seq_len(cfg), cfg.vocab
U = H + 1                                                  # units per layer: H heads, then the MLP
NU = L * U
WARM, STOP, EVERY, FADE = 0.25, 0.9, 25, 100
price = a.frac * math.log(V)
MASK = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
name = lambda u: f"MLP{u // U + 1}" if u % U == H else f"{u // U + 1}.{u % U}"


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv = nn.Linear(D, 3 * H * DH, bias=False)
        s.o = nn.Parameter(torch.randn(H, DH, D) / math.sqrt(H * DH))
        s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, x, g):
        B, T_, _ = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T_, 3, H, DH).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2) / math.sqrt(DH)).masked_fill(~MASK[:T_, :T_], float("-inf")).softmax(-1)
        z = att @ v                                                      # (B, H, T, DH): each head's output
        x = x + torch.einsum("bhtd,hdm->btm", z * g[:H].view(1, H, 1, 1), s.o)   # heads x valves -> residual
        return x + g[H] * s.mlp(s.ln2(x)), att                           # MLP x its valve -> residual


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, D), nn.Parameter(torch.randn(T, D) * 0.1)
        s.blocks = nn.ModuleList([Block() for _ in range(L)]); s.lnf = nn.LayerNorm(D); s.un = nn.Linear(D, V)

    def resid(s, tok, g):
        x, atts = s.emb(tok) + s.pos[: tok.size(1)], []
        for i, b in enumerate(s.blocks):
            x, att = b(x, g[i * U:(i + 1) * U]); atts.append(att)
        return s.lnf(x), atts

    def forward(s, tok, g):
        return s.un(s.resid(tok, g)[0])


def scored(tok, starts):
    m = predict_mask(starts, cfg)
    return m, torch.roll(tok, -1, dims=1)[m]


@torch.no_grad()
def deltas(model, g, step):
    """Re-fitted loss change when each unit is flipped (open -> off: value; off -> open: minus gain)."""
    model.eval()
    tok, st = make_batch(256, cfg, torch.Generator().manual_seed(10_000 + step), dev)
    m, y = scored(tok, st)
    nA = int(m[:128].sum())
    one = lambda z: torch.cat([z, torch.ones(len(z), 1, dtype=z.dtype, device=dev)], 1)

    def feats(gg):
        return model.resid(tok, gg)[0][m].double()

    z0 = feats(g)
    tgtA = model.un(z0[:nA].float()).double()

    def refit_ce(z):
        ZA = one(z[:nA]); G = ZA.T @ ZA / nA
        G += 1e-4 * torch.diagonal(G).mean() * torch.eye(D + 1, dtype=G.dtype, device=dev)
        W = torch.linalg.solve(G, ZA.T @ tgtA / nA)
        return F.cross_entropy((one(z[nA:]) @ W).float(), y[nA:]).item()

    E0 = refit_ce(z0)
    out = torch.zeros(NU)
    for u in range(NU):
        gg = g.clone(); gg[u] = 1.0 - gg[u]
        out[u] = refit_ce(feats(gg)) - E0
    model.train()
    return out


@torch.no_grad()
def evaluate(model, g):
    model.eval()
    tok, st = make_batch(1024, cfg, torch.Generator().manual_seed(777), dev)
    m, y = scored(tok, st)
    lg = model(tok, g)[m]
    model.train()
    return F.cross_entropy(lg, y).item(), (lg.argmax(-1) == y).float().mean().item()


@torch.no_grad()
def roles(model, g):
    """Previous-token and induction attention of every head (as in hemo.induction.role_scores)."""
    tok, st = make_batch(512, cfg, torch.Generator().manual_seed(4242), dev)
    _, atts = model.resid(tok, g)
    n, k = tok.size(0), torch.arange(1, cfg.L, device=dev)
    bf = torch.arange(n, device=dev).repeat_interleave(cfg.L - 1); tf = (st[:, :1] + k).reshape(-1)
    b, t = torch.nonzero(predict_mask(st, cfg), as_tuple=True)
    earlier = t - (st[b, 1] - st[b, 0])
    out = {}
    for l, att in enumerate(atts):
        prev, ind = att[bf, :, tf, tf - 1].mean(0), att[b, :, t, earlier + 1].mean(0)
        for h in range(H):
            out[f"{l + 1}.{h}"] = (round(prev[h].item(), 2), round(ind[h].item(), 2))
    return out


model = Net().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
open_ = torch.ones(NU, device=dev)
tone = open_.clone()
events, t0 = [], time.time()
for st in range(a.steps):
    tok, starts = make_batch(128, cfg, None, dev)
    m, y = scored(tok, starts)
    loss = F.cross_entropy(model(tok, tone)[m], y)
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if not a.dense and WARM * a.steps <= st < STOP * a.steps and st % EVERY == 0:
        d = deltas(model, open_, st)
        is_open = open_ > 0.5
        v = torch.where(is_open.cpu(), d, torch.full_like(d, float("inf")))
        gain = torch.where(~is_open.cpu(), -d, torch.full_like(d, float("-inf")))
        if v.min() < price and int(is_open.sum()) > 1:
            u = int(v.argmin()); open_[u] = 0; events.append((st, "close", name(u), round(float(v[u]), 4)))
        elif gain.max() > 2 * price:
            u = int(gain.argmax()); open_[u] = 1; events.append((st, "reopen", name(u), round(float(gain[u]), 4)))
    tone += torch.clamp(open_ - tone, -1 / FADE, 1 / FADE)

kept = [name(u) for u in range(NU) if open_[u] > 0.5]
loss_k, acc_k = evaluate(model, open_)


@torch.no_grad()
def eval_longer(model, g, seg, pre, gap, n=1024):
    """Accuracy on the copied tokens when the repeated segment is longer than in training (fits the same 40 slots)."""
    c2 = ICfg(L=seg, pre_max=pre, gap_max=gap)
    assert seq_len(c2) <= T
    model.eval()
    tok, st = make_batch(n, c2, torch.Generator().manual_seed(999), dev)
    m = predict_mask(st, c2)
    lg = model(tok, g)[m]
    model.train()
    return (lg.argmax(-1) == torch.roll(tok, -1, dims=1)[m]).float().mean().item()


ood = {f"L{s}": round(eval_longer(model, open_, s, p, gp), 4) for s, p, gp in ((8, 8, 16), (12, 4, 8), (16, 0, 8))}
print(f"[length test] accuracy on repeats of length 8 / 12 / 16: {ood}", flush=True)
rl = roles(model, open_)
heads_kept = [k for k in kept if not k.startswith("MLP")]
res = dict(layers=L, heads=H, seed=a.seed, frac=a.frac, dense=a.dense, price=price, kept=kept,
           mlps_kept=[k for k in kept if k.startswith("MLP")], heads_kept=heads_kept,
           roles={k: rl[k] for k in heads_kept}, loss=loss_k, acc=acc_k, ood=ood, events=events, seconds=time.time() - t0)
print(f"[L{L}H{H} s{a.seed}{' dense' if a.dense else ''}] kept {len(kept)} of {NU}: {kept} | acc {acc_k:.1%} "
      f"loss {loss_k:.3f} | (prev, ind) attention of kept heads: {res['roles']} | {res['seconds']:.0f}s", flush=True)
out = os.path.join(HERE, "..", "results", "induction_deep"); os.makedirs(out, exist_ok=True)
json.dump(res, open(os.path.join(out, f"L{L}H{H}{'_dense' if a.dense else ''}_ood_s{a.seed}.json"), "w"), indent=1)
