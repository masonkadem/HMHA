"""Target-free self-sizing of BOTH attention heads and MLP neurons (Murray per-weight upkeep).

Extends the retrieval benchmark to require R heads (for R slot offsets) AND k ReLU neurons (for |x_1|..|x_k|).
Upkeep uses NO target size and NO raw task-tuned constant:
  upkeep(u) = budget * L_triv * (weights(u) / total_gated_weights)
with default budget = 1.0 (keeping 100% of the model open costs 1.0 * L_triv, matching 32 * 0.03 * L_triv in the paper).

Collateral value re-fits the output weights of the open units ([z_open, hid_open] -> T), matching Section 2 of the paper
so duplicate/split heads attending to the same slot have zero collateral value.
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=4)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=5000)
ap.add_argument("--budget", type=float, default=1.0, help="full-model upkeep in units of L_triv")
ap.add_argument("--warm", type=float, default=0.25)
ap.add_argument("--every", type=int, default=20)
ap.add_argument("--refit_wo", type=int, default=1, help="1: refit W_O + W_read (paper Sec 2); 0: refit W_read only")
ap.add_argument("--dense", action="store_true")
a = ap.parse_args()

dev = "cuda"
torch.manual_seed(a.seed)
N, M, DM, H, DK, NN = 16, 16, 128, 32, 32, 64
R, K = a.R, a.k
offsets = [(1 + r * max(1, N // R)) % N for r in range(R)]
DOUT = R * M + K
NU = H + NN
P_HEAD, P_NEURON = 4 * DM * DK, 2 * DM + 1
P_TOT = H * P_HEAD + NN * P_NEURON


def batch(B, gen=None):
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, **kw) * 0.1
    Y = torch.randn(B, N, DM, **kw) * 0.1
    Y[:, :, :N] = torch.eye(N)
    content = torch.randn(B, N, M, **kw)
    Y[:, :, N:N + M] = content
    p = torch.randint(0, N, (B, N), **kw)
    X[:, :, :N] = F.one_hot(p, N).float()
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

    def attn_z(s, X, Y):
        B = X.size(0)
        sp = lambda t: t.view(B, N, H, DK).transpose(1, 2)
        Q, Kk, V = sp(s.q(X)), sp(s.k(Y)), sp(s.v(Y))
        z = F.softmax(Q @ Kk.transpose(-1, -2) / math.sqrt(DK), -1) @ V  # (B, H, N, DK)
        return z.transpose(1, 2).contiguous()  # (B, N, H, DK)

    def forward_from_z(s, z, g):
        B = z.size(0)
        r = s.o((z * g[:H].view(1, 1, H, 1)).reshape(B, N, H * DK))
        hid = F.relu(s.w1(r)) * g[H:]
        return s.read(torch.cat([r, hid], -1))

    def forward(s, X, Y, g):
        return s.forward_from_z(s.attn_z(X, Y), g)


def mse(pred, T):
    return ((pred - T) ** 2).sum(-1).mean()


def refit_loss(Z, Tf):
    # Z: (n, d), Tf: (n, DOUT) in float64
    n = Z.size(0)
    Z1 = torch.cat([Z, torch.ones(n, 1, dtype=torch.float64, device=dev)], 1)
    A = Z1.T @ Z1 / n
    A.diagonal().add_(1e-6 * torch.diagonal(A).mean())
    B = Z1.T @ Tf / n
    W = torch.linalg.solve(A, B)
    # MSE = mean_i ||Tf_i - Z1_i W||^2 = tr(Tf'Tf/n - B'W)
    t_norm = float((Tf * Tf).sum() / n)
    fit_norm = float((B * W).sum())
    return max(0.0, t_norm - fit_norm)


@torch.no_grad()
def deltas(model, g, step):
    """Cached-attention collateral values for all H heads and NN neurons."""
    X, Y, T = batch(512, torch.Generator().manual_seed(50_000 + step))
    Tf = T.reshape(-1, DOUT).double()
    z = model.attn_z(X, Y)  # (B, N, H, DK) - computed ONCE!
    n = Tf.size(0)
    zf = z.reshape(n, H, DK)
    # Precompute each head's linear contribution to r: r = bias + sum_h g_h * r_h
    Wo = model.o.weight.T.view(H, DK, DM)  # (H, DK, DM)
    rh = torch.einsum("nhd,hdm->nhm", zf, Wo)  # (n, H, DM)
    r0 = model.o.bias + (rh * g[:H].view(1, H, 1)).sum(1)  # (n, DM)
    hid_raw = F.relu(model.w1(r0))  # (n, NN)

    open_h = g[:H] > 0.5
    open_n = g[H:] > 0.5

    def build_feats(oh, on, r_cur=None, h_raw=None):
        if h_raw is None:
            h_raw = F.relu(model.w1(r_cur))
        if a.refit_wo:
            zh = zf[:, oh].reshape(n, -1).double()
            hn = h_raw[:, on].double()
            return torch.cat([zh, hn], 1)
        else:
            return torch.cat([r_cur.double(), (h_raw * on.float()).double()], 1)

    Z0 = build_feats(open_h, open_n, r0, hid_raw)
    E0 = refit_loss(Z0, Tf)
    out = torch.zeros(NU, device=dev)

    # 1. Head flips (32): update r0 by +/- rh[:, h], no attention rerun needed
    for h in range(H):
        oh = open_h.clone()
        if oh[h]:
            oh[h] = False
            r_h = r0 - rh[:, h]
        else:
            oh[h] = True
            r_h = r0 + rh[:, h]
        out[h] = refit_loss(build_feats(oh, open_n, r_h), Tf) - E0

    # 2. Neuron flips (64): r0 and zf are unchanged! Use exact Schur / block downdate on Z0_base
    # Even simpler & super fast: base linear features (zf[:, open_h] or r0) compressed via QR/projection!
    base = zf[:, open_h].reshape(n, -1).double() if a.refit_wo else r0.double()
    all_Z = torch.cat([base, hid_raw.double(), torch.ones(n, 1, dtype=torch.float64, device=dev)], 1)
    nb = base.size(1)
    A_all = all_Z.T @ all_Z / n
    A_all.diagonal().add_(1e-6 * torch.diagonal(A_all).mean())
    B_all = all_Z.T @ Tf / n
    t_norm = float((Tf * Tf).sum() / n)

    base_idx = list(range(nb))
    bias_idx = [nb + NN]
    for j in range(NN):
        on = open_n.clone()
        on[j] = ~on[j]
        n_idx = [nb + k for k in range(NN) if on[k]]
        idx = base_idx + n_idx + bias_idx
        As = A_all[idx][:, idx]
        Bs = B_all[idx]
        W = torch.linalg.solve(As, Bs)
        Ej = max(0.0, t_norm - float((Bs * W).sum()))
        out[H + j] = Ej - E0

    return out


model = Net().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
open_ = torch.ones(NU, device=dev)
tone = open_.clone()
WARM, STOP, EVERY, FADE = a.warm, 0.9, a.every, 100
events, t0 = [], time.time()

with torch.no_grad():
    Xv, Yv, Tv = batch(1024, torch.Generator().manual_seed(7))
    L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).sum(-1).mean())

# Target-free Murray per-weight upkeep: budget * L_triv * (P_u / P_TOT)
price_head = a.budget * L_triv * (P_HEAD / P_TOT)
price_neuron = a.budget * L_triv * (P_NEURON / P_TOT)
price = torch.tensor([price_head] * H + [price_neuron] * NN, device=dev)

for st in range(a.steps):
    X, Y, T = batch(256)
    loss = mse(model(X, Y, tone), T)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if not a.dense and WARM * a.steps <= st < STOP * a.steps and st % EVERY == 0:
        d = deltas(model, open_, st)
        is_open = open_ > 0.5
        v = torch.where(is_open, d - price, torch.full_like(d, float("inf")))
        gain = torch.where(~is_open, -d - 2 * price, torch.full_like(d, float("-inf")))
        if v.min() < 0 and int(is_open.sum()) > 1:
            u = int(v.argmin())
            open_[u] = 0
            events.append((st, "close", u, round(float(d[u]), 4)))
        elif gain.max() > 0:
            u = int(gain.argmax())
            open_[u] = 1
            events.append((st, "reopen", u, round(float(-d[u]), 4)))
    tone += torch.clamp(open_ - tone, -1 / FADE, 1 / FADE)

with torch.no_grad():
    final = float(mse(model(Xv, Yv, open_), Tv))
    vals = deltas(model, open_, 999_999)
heads, neurons = int(open_[:H].sum()), int(open_[H:].sum())
res = dict(
    R=R, k=K, seed=a.seed, steps=a.steps, budget=a.budget, warm=a.warm, refit_wo=a.refit_wo,
    heads=heads, neurons=neurons, loss=final, L_triv=L_triv, rel_loss=final / L_triv,
    price_head=round(price_head, 4), price_neuron=round(price_neuron, 5),
    kept_head_values=[round(float(x), 3) for x in vals[:H][open_[:H] > 0.5]],
    kept_neuron_values=[round(float(x), 4) for x in vals[H:][open_[H:] > 0.5]],
    n_events=len(events), seconds=round(time.time() - t0, 1),
)
print(
    f"[R={R} k={K} b={a.budget:g} wo={a.refit_wo} s{a.seed}] "
    f"heads {heads}/{R}, neurons {neurons}/{K} | "
    f"loss {final:.4f} ({final / L_triv:.5f} L_triv) | "
    f"p_h={price_head:.2f} p_n={price_neuron:.4f} | {res['seconds']:.0f}s",
    flush=True,
)
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "planted_selfsize")
os.makedirs(out_dir, exist_ok=True)
fname = f"R{R}_k{K}_b{a.budget:g}_wo{a.refit_wo}_s{a.seed}.json"
json.dump(res, open(os.path.join(out_dir, fname), "w"), indent=1)
