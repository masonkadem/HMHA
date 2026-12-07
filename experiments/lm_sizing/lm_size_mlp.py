"""Self-sizing BOTH attention heads AND MLP neuron blocks on Tiny Shakespeare from scratch.

Architecture matches lm_size.py (4 layers, D=128, 8 heads of d_h=16, MLP width 4*D=512), with valves on:
  - 8 attention heads per layer       (4 * 128 * 16 = 8,192 weights each)
  - 16 MLP blocks of 32 neurons/layer (2 * 128 * 32 = 8,192 weights each)
Total: 32 heads + 64 MLP blocks = 96 equal-weight units (exact 1:1 Murray per-weight upkeep!).
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="rule", choices=["rule", "dense"])
ap.add_argument("--frac", type=float, default=0.01, help="upkeep per 8,192-weight unit in units of L_triv")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--every", type=int, default=20)
ap.add_argument("--tag", default="")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "lm_sizing_mlp"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
torch.manual_seed(a.seed)
np.random.seed(a.seed)

HERE = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(HERE, "..", "..", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data))
tr, va = data[:n], data[n:]

L, H, D, DH, T, BS = 4, 8, 128, 16, 128, 64
NB, DB = 16, 32  # 16 blocks x 32 neurons = 512 neurons per MLP; each block = 8,192 weights = 1 head!
UL = H + NB      # 24 units per layer
NU = L * UL      # 96 units total
WARM, STOP, EVERY, FADE = 0.25, 0.80, a.every, 100


def batch(src, bs, gen=None):
    i = torch.randint(0, len(src) - T - 1, (bs,), generator=gen)
    x = torch.stack([src[j:j + T] for j in i])
    y = torch.stack([src[j + 1:j + T + 1] for j in i])
    return x.to(dev), y.to(dev)


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv = nn.Linear(D, 3 * H * DH, bias=False)
        s.o = nn.Parameter(torch.randn(H, DH, D) / math.sqrt(H * DH))
        s.fc1 = nn.Linear(D, NB * DB)
        s.fc2 = nn.Linear(NB * DB, D)

    def forward(s, x, g_layer):
        B, T_, _ = x.shape
        gh, gm = g_layer[:H], g_layer[H:]
        q, k, v = s.qkv(s.ln1(x)).view(B, T_, 3, H, DH).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + torch.einsum("bhtd,hdm->btm", z * gh.view(1, H, 1, 1), s.o)
        hid = F.gelu(s.fc1(s.ln2(x))).view(B, T_, NB, DB) * gm.view(1, 1, NB, 1)
        return x + s.fc2(hid.reshape(B, T_, NB * DB))


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, D), nn.Parameter(torch.randn(T, D) * 0.02)
        s.blocks = nn.ModuleList([Block() for _ in range(L)])
        s.lnf = nn.LayerNorm(D)
        s.un = nn.Linear(D, V)

    def resid(s, x, g):
        h = s.emb(x) + s.pos[:x.size(1)]
        for i, b in enumerate(s.blocks):
            h = b(h, g[i * UL:(i + 1) * UL])
        return s.lnf(h)

    def forward(s, x, g):
        return s.un(s.resid(x, g))


gv = torch.Generator().manual_seed(123)
VX, VY = batch(va, 512, gv)
PX, PY = batch(va, 192, gv)
PA, PB = slice(0, 96), slice(96, 192)
cnt = torch.bincount(tr, minlength=V).float()
uni = (cnt / cnt.sum()).to(dev)
TRIV = float(-(uni[VY.reshape(-1)]).log().mean())
price = a.frac * TRIV  # identical per-weight upkeep for every head and every 32-neuron block


@torch.no_grad()
def vloss(m, g):
    m.eval()
    out = []
    for i in range(0, 512, 128):
        out.append(F.cross_entropy(m(VX[i:i + 128], g).reshape(-1, V), VY[i:i + 128].reshape(-1), reduction="sum"))
    m.train()
    return float(sum(out)) / VY.numel()


@torch.no_grad()
def deltas(m, g):
    """Re-fitted held-out loss change when each unit (head or MLP block) is flipped, caching layer inputs."""
    m.eval()
    one = lambda z: torch.cat([z, torch.ones(len(z), 1, dtype=z.dtype, device=dev)], 1)
    # Cache input to each layer under current g
    xs = []
    h = m.emb(PX) + m.pos[:PX.size(1)]
    for l in range(L):
        xs.append(h)
        h = m.blocks[l](h, g[l * UL:(l + 1) * UL])
    z0 = m.lnf(h).double()
    zA, zB = z0[PA].reshape(-1, D), z0[PB].reshape(-1, D)
    tgtA = m.un(zA.float()).double()
    yB = PY[PB].reshape(-1)
    E0 = F.cross_entropy(m.un(zB.float()), yB).item()

    out = np.zeros(NU)
    eye = torch.eye(D + 1, dtype=torch.float64, device=dev)
    for l in range(L):
        for u_loc in range(UL):
            u = l * UL + u_loc
            gg = g.clone()
            gg[u] = 1.0 - (gg[u] > 0.5).float()
            cur = xs[l]
            for l2 in range(l, L):
                cur = m.blocks[l2](cur, gg[l2 * UL:(l2 + 1) * UL])
            z = m.lnf(cur).double()
            a_, b_ = z[PA].reshape(-1, D), z[PB].reshape(-1, D)
            ZA = one(a_)
            G = ZA.T @ ZA / len(ZA)
            G = G + 1e-4 * torch.diagonal(G).mean() * eye
            W = torch.linalg.solve(G, ZA.T @ tgtA / len(ZA))
            out[u] = F.cross_entropy((one(b_) @ W).float(), yB).item() - E0
    m.train()
    return out


m = Net().to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
open_ = torch.ones(NU, dtype=torch.bool, device=dev)
tone = open_.float().clone()
log = dict(step=[], val=[], heads=[], mlp_blocks=[])
events = []
t0 = time.time()

for st in range(a.steps):
    x, y = batch(tr, BS)
    loss = F.cross_entropy(m(x, tone).reshape(-1, V), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if a.mode == "rule" and WARM * a.steps <= st < STOP * a.steps and st % EVERY == 0:
        d = deltas(m, open_.float())
        op_np = open_.cpu().numpy()
        gain = np.where(op_np, -np.inf, -d)
        val = np.where(op_np, d, np.inf)
        if gain.max() > 2 * price:
            u = int(gain.argmax())
            open_[u] = True
            events.append((st, "reopen", u, round(float(-d[u]), 5)))
        elif val.min() < price and int(open_.sum()) > 1:
            u = int(val.argmin())
            open_[u] = False
            events.append((st, "close", u, round(float(d[u]), 5)))
    if a.mode == "rule":
        tone += torch.clamp(open_.float() - tone, -1 / FADE, 1 / FADE)
    if st % 250 == 0 or st == a.steps - 1:
        v = vloss(m, tone)
        h_cnt = sum(int(open_[l * UL:l * UL + H].sum()) for l in range(L))
        m_cnt = sum(int(open_[l * UL + H:(l + 1) * UL].sum()) for l in range(L))
        log["step"].append(st)
        log["val"].append(v)
        log["heads"].append(h_cnt)
        log["mlp_blocks"].append(m_cnt)

final = vloss(m, open_.float())
best_val = min(log["val"])
heads_per_layer = [int(open_[l * UL:l * UL + H].sum()) for l in range(L)]
mlp_per_layer = [int(open_[l * UL + H:(l + 1) * UL].sum()) for l in range(L)]
tot_heads = sum(heads_per_layer)
tot_mlp = sum(mlp_per_layer)

res = dict(
    args=vars(a), trivial=TRIV, price=price, final=final, best_val=best_val,
    heads=tot_heads, mlp_blocks=tot_mlp, total_units=tot_heads + tot_mlp,
    heads_per_layer=heads_per_layer, mlp_per_layer=mlp_per_layer,
    pct_weights_kept=round(100.0 * (tot_heads + tot_mlp) / NU, 1),
    open=open_.cpu().tolist(), n_events=len(events), log=log, seconds=round(time.time() - t0, 1),
)
name = f"{a.mode}_{a.frac:g}{a.tag}_s{a.seed}.json"
json.dump(res, open(os.path.join(a.out, name), "w"), indent=1)
print(
    f"[{name}] heads {tot_heads}/32 {heads_per_layer} | MLP blocks {tot_mlp}/64 {mlp_per_layer} "
    f"({res['pct_weights_kept']}% weights) | best val {best_val:.4f} final {final:.4f} (triv {TRIV:.3f}) | {res['seconds']:.0f}s",
    flush=True,
)
