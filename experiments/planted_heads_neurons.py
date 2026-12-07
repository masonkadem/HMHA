"""Does one rule size heads AND MLP neurons, each to its own planted need?

Task: the retrieval benchmark (query names slot p; return the R items at fixed offsets, so R heads are needed) PLUS
the absolute value of the first k retrieved numbers. |x| = 2 relu(x) - x, and the read-out sees x directly, so each
absolute value needs exactly one ReLU neuron and k of them need k neurons. Target = [items, |x_1|, ..., |x_k|].

Model: one cross-attention layer (32 heads, d_k 32) writing r (d_model 128), an MLP on r with 64 ReLU neurons, and a
linear read-out of [r, neurons]. A valve on every head and every neuron. Trained from scratch with the paper's rule:
every 25 steps after a 10% warm-up (until 90%), value every unit as the rise in loss when it is switched off and the
read-out re-fitted by least squares (heads: the model is rerun; neurons: the column is dropped), close the lowest if
its value is below its upkeep, else reopen the best closed unit if its gain exceeds twice its upkeep; fade 100 steps.
Upkeep is one price per weight (Murray: cost ~ volume): a head has 4 x 128 x 32 weights, a neuron 2 x 128 + 1.

  python experiments/planted_heads_neurons.py --R 4 --k 8 --seed 0  ->  results/planted/R4_k8_s0.json
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=4); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--price", type=float, default=1e-4, help="upkeep per weight")
ap.add_argument("--dense", action="store_true")
ap.add_argument("--warm", type=float, default=0.1, help="fraction of training before the rule acts")
a = ap.parse_args()
dev = "cuda"
torch.manual_seed(a.seed)
N, M, DM, H, DK, NN = 16, 16, 128, 32, 32, 64            # slots, item size, width, heads, head dim, neurons
R, K = a.R, a.k
offsets = [(1 + r * max(1, N // R)) % N for r in range(R)]
DOUT = R * M + K
NU = H + NN
P_HEAD, P_NEURON = 4 * DM * DK, 2 * DM + 1
price = torch.tensor([a.price * P_HEAD] * H + [a.price * P_NEURON] * NN, device=dev)


def batch(B, gen=None):
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, **kw) * 0.1; Y = torch.randn(B, N, DM, **kw) * 0.1
    Y[:, :, :N] = torch.eye(N); content = torch.randn(B, N, M, **kw); Y[:, :, N:N + M] = content
    p = torch.randint(0, N, (B, N), **kw); X[:, :, :N] = F.one_hot(p, N).float()
    items = torch.cat([torch.gather(content, 1, ((p + o) % N).unsqueeze(-1).expand(-1, -1, M)) for o in offsets], -1)
    items = items.to(dev)
    return X.to(dev), Y.to(dev), torch.cat([items, items[..., :K].abs()], -1)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.q, s.k, s.v = nn.Linear(DM, H * DK), nn.Linear(DM, H * DK), nn.Linear(DM, H * DK)
        s.o = nn.Linear(H * DK, DM)
        s.w1 = nn.Linear(DM, NN)
        s.read = nn.Linear(DM + NN, DOUT)

    def feats(s, X, Y, g):
        B = X.size(0)
        sp = lambda t: t.view(B, N, H, DK).transpose(1, 2)
        Q, Kk, V = sp(s.q(X)), sp(s.k(Y)), sp(s.v(Y))
        z = F.softmax(Q @ Kk.transpose(-1, -2) / math.sqrt(DK), -1) @ V           # (B, H, N, DK): each head's output
        r = s.o((z * g[:H].view(1, H, 1, 1)).transpose(1, 2).reshape(B, N, H * DK))  # heads x valves -> r
        hid = F.relu(s.w1(r)) * g[H:]                                              # neurons x valves
        return torch.cat([r, hid], -1)

    def forward(s, X, Y, g):
        return s.read(s.feats(X, Y, g))


def mse(pred, T):
    return ((pred - T) ** 2).sum(-1).mean()


@torch.no_grad()
def deltas(model, g, step):
    """Re-fitted loss change when each unit is flipped (open -> off: value; off -> open: minus gain)."""
    X, Y, T = batch(512, torch.Generator().manual_seed(50_000 + step))
    Tf = T.reshape(-1, DOUT).double()

    def refit(F_):
        Z = torch.cat([F_.reshape(-1, F_.size(-1)).double(), torch.ones(Tf.size(0), 1, dtype=torch.float64, device=dev)], 1)
        A = Z.T @ Z / len(Z); A += 1e-6 * torch.diagonal(A).mean() * torch.eye(A.size(0), dtype=A.dtype, device=dev)
        W = torch.linalg.solve(A, Z.T @ Tf / len(Z))
        return float(((Tf - Z @ W) ** 2).sum(1).mean())

    E0 = refit(model.feats(X, Y, g))
    out = torch.zeros(NU, device=dev)
    for u in range(NU):
        gg = g.clone(); gg[u] = 1.0 - gg[u]
        out[u] = refit(model.feats(X, Y, gg)) - E0
    return out


model = Net().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
open_ = torch.ones(NU, device=dev); tone = open_.clone()
WARM, STOP, EVERY, FADE = a.warm, 0.9, 25, 100
events, t0 = [], time.time()
with torch.no_grad():
    Xv, Yv, Tv = batch(1024, torch.Generator().manual_seed(7))
    L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).sum(-1).mean())
for st in range(a.steps):
    X, Y, T = batch(256)
    loss = mse(model(X, Y, tone), T)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if not a.dense and WARM * a.steps <= st < STOP * a.steps and st % EVERY == 0:
        d = deltas(model, open_, st)
        is_open = open_ > 0.5
        v = torch.where(is_open, d - price, torch.full_like(d, float("inf")))
        gain = torch.where(~is_open, -d - 2 * price, torch.full_like(d, float("-inf")))
        if v.min() < 0 and int(is_open.sum()) > 1:
            u = int(v.argmin()); open_[u] = 0; events.append((st, "close", u, round(float(d[u]), 4)))
        elif gain.max() > 0:
            u = int(gain.argmax()); open_[u] = 1; events.append((st, "reopen", u, round(float(-d[u]), 4)))
    tone += torch.clamp(open_ - tone, -1 / FADE, 1 / FADE)

with torch.no_grad():
    final = float(mse(model(Xv, Yv, open_), Tv))
    vals = deltas(model, open_, 999_999)
heads, neurons = int(open_[:H].sum()), int(open_[H:].sum())
res = dict(R=R, k=K, seed=a.seed, dense=a.dense, price=a.price, warm=a.warm, heads=heads, neurons=neurons,
           loss=final, L_triv=L_triv, rel_loss=final / L_triv,
           kept_head_values=[round(float(x), 3) for x in vals[:H][open_[:H] > 0.5]],
           kept_neuron_values=[round(float(x), 4) for x in vals[H:][open_[H:] > 0.5]],
           n_events=len(events), seconds=time.time() - t0)
print(f"[R={R} k={K} warm={a.warm:g} s{a.seed}{' dense' if a.dense else ''}] heads {heads} (need {R}), neurons {neurons} (need {K}) | "
      f"loss {final:.4f} = {final / L_triv:.4f} L_triv | {res['seconds']:.0f}s", flush=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "planted"); os.makedirs(out, exist_ok=True)
json.dump(res, open(os.path.join(out, f"R{R}_k{K}{'_dense' if a.dense else ''}_w{a.warm:g}_s{a.seed}.json"), "w"), indent=1)
