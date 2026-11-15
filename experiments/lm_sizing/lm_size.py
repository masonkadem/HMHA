"""Does a small language model size itself?  Character-level tiny Shakespeare, trained from scratch.

4 layers x 8 heads (head width 16, width 128), more heads than the task needs, as in the retrieval benchmark.
  --mode rule   the paper's plain rule while training: every 25 steps from 25% to 80% of training, value each
                open head as the rise in held-out loss when it is removed and the read-out is re-fitted
                (least squares to the current logits), close the lowest if below the upkeep, reopen a closed
                head whose gain exceeds twice the upkeep, fade over 100 steps, never close the last head.
  --mode fixed  train from scratch with only the heads given by --alloc (heads per layer, e.g. 6,3,2,1)
  --mode dense  all 32 heads
Upkeep = --frac x L_triv, L_triv = unigram loss of the text.  One seed per process.
  python experiments/lm_sizing/lm_size.py --mode rule --frac 0.003 --seed 0
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="rule"); ap.add_argument("--frac", type=float, default=0.003)
ap.add_argument("--alloc", default=""); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--tag", default="")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "lm_sizing"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
torch.manual_seed(a.seed); np.random.seed(a.seed)
HERE = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(HERE, "..", "..", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
chars = sorted(set(text)); V = len(chars); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text]); n = int(0.9 * len(data)); tr, va = data[:n], data[n:]
L, H, D, DH, T, BS = 4, 8, 128, 16, 128, 64
NH = L * H
WARM, STOP, EVERY, FADE = 0.25, 0.8, 25, 100


def batch(src, bs, gen=None):
    i = torch.randint(0, len(src) - T - 1, (bs,), generator=gen)
    x = torch.stack([src[j:j + T] for j in i]); y = torch.stack([src[j + 1:j + T + 1] for j in i])
    return x.to(dev), y.to(dev)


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
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)            # (B, H, T, DH)
        x = x + torch.einsum("bhtd,hdm->btm", z * g.view(1, H, 1, 1), s.o)
        return x + s.mlp(s.ln2(x))


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, D), nn.Parameter(torch.randn(T, D) * 0.02)
        s.blocks = nn.ModuleList([Block() for _ in range(L)]); s.lnf = nn.LayerNorm(D); s.un = nn.Linear(D, V)

    def resid(s, x, g):
        h = s.emb(x) + s.pos[: x.size(1)]
        for i, b in enumerate(s.blocks): h = b(h, g[i * H:(i + 1) * H])
        return s.lnf(h)

    def forward(s, x, g): return s.un(s.resid(x, g))


gv = torch.Generator().manual_seed(123)
VX, VY = batch(va, 512, gv)                       # held-out loss, fixed
PX, PY = batch(va, 192, gv)                       # probe: fit the read-out on A, score on B
PA, PB = slice(0, 96), slice(96, 192)
cnt = torch.bincount(tr, minlength=V).float(); uni = (cnt / cnt.sum()).to(dev)
TRIV = float(-(uni[VY.reshape(-1)]).log().mean())
price = a.frac * TRIV


@torch.no_grad()
def vloss(m, g):
    m.eval(); out = []
    for i in range(0, 512, 128):
        out.append(F.cross_entropy(m(VX[i:i + 128], g).reshape(-1, V), VY[i:i + 128].reshape(-1), reduction="sum"))
    m.train(); return float(sum(out)) / VY.numel()


@torch.no_grad()
def deltas(m, g):
    """Re-fitted held-out loss change when each head is flipped (open -> closed: value; closed -> open: minus gain)."""
    m.eval()
    one = lambda z: torch.cat([z, torch.ones(len(z), 1, dtype=z.dtype, device=dev)], 1)
    z = m.resid(PX, g).double(); zA, zB = z[PA].reshape(-1, D), z[PB].reshape(-1, D)
    tgtA = m.un(zA.float()).double(); yB = PY[PB].reshape(-1)
    E0 = F.cross_entropy(m.un(zB.float()), yB).item()
    out = np.zeros(NH)
    for h in range(NH):
        gg = g.clone(); gg[h] = 1.0 - (gg[h] > 0.5).float()
        z = m.resid(PX, gg).double(); a_, b_ = z[PA].reshape(-1, D), z[PB].reshape(-1, D)
        ZA = one(a_); G = ZA.T @ ZA / len(ZA); G += 1e-4 * torch.diagonal(G).mean() * torch.eye(D + 1, dtype=G.dtype, device=dev)
        W = torch.linalg.solve(G, ZA.T @ tgtA / len(ZA))
        out[h] = F.cross_entropy((one(b_) @ W).float(), yB).item() - E0
    m.train(); return out


m = Net().to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
open_ = torch.ones(NH, dtype=torch.bool, device=dev)
if a.mode == "fixed":
    alloc = [int(c) for c in a.alloc.split(",")]; assert len(alloc) == L
    open_[:] = False
    for l, c in enumerate(alloc): open_[l * H:l * H + c] = True
tone = open_.float().clone()
log = dict(step=[], val=[], heads=[]); events = []; t0 = time.time()
for st in range(a.steps):
    x, y = batch(tr, BS)
    loss = F.cross_entropy(m(x, tone).reshape(-1, V), y.reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if a.mode == "rule" and st >= WARM * a.steps and st < STOP * a.steps and st % EVERY == 0:
        d = deltas(m, open_.float())
        gain = np.where(open_.cpu().numpy(), -np.inf, -d); val = np.where(open_.cpu().numpy(), d, np.inf)
        if gain.max() > 2 * price:
            h = int(gain.argmax()); open_[h] = True; events.append((st, "reopen", h))
        elif val.min() < price and int(open_.sum()) > 1:
            h = int(val.argmin()); open_[h] = False; events.append((st, "close", h))
    if a.mode == "rule": tone += torch.clamp(open_.float() - tone, -1 / FADE, 1 / FADE)
    if st % 250 == 0 or st == a.steps - 1:
        log["step"].append(st); log["val"].append(vloss(m, tone)); log["heads"].append(int(open_.sum()))
final = vloss(m, open_.float())
per_layer = [int(open_[l * H:(l + 1) * H].sum()) for l in range(L)]
out = dict(args=vars(a), trivial=TRIV, price=price, final=final, heads=int(open_.sum()), per_layer=per_layer,
           open=open_.cpu().tolist(), events=events, log=log, seconds=time.time() - t0)
name = f"{a.mode}_{a.frac if a.mode == 'rule' else a.alloc.replace(',', '-') or 'all'}{a.tag}_s{a.seed}.json"
json.dump(out, open(os.path.join(a.out, name), "w"))
print(f"{name}: heads {out['heads']} per layer {per_layer} final val {final:.4f} (triv {TRIV:.3f}, upkeep {price:.4f}) "
      f"{out['seconds']:.0f}s", flush=True)
