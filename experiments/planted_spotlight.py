"""Planted heads + neurons experiment runner for Rank 1 (start-size invariance),
Rank 2 (joint minimality), and Rank 3 (joint setting-invariance plateau).

Matches the exact algorithm of planted_selfsize.py (refit_wo=0):
- One unit changes per check (every --every steps from --warm to 0.90 of training),
  all unit values recomputed every check, fade over 100 steps, never close the last unit.
- Fixed per-unit upkeep:
    price_head   = alpha * L_triv
    price_neuron = price_head * ((2 * DM + 1) / (4 * DM * DK))
  Independent of starting (H, NN)!
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

N, M, DM, DK = 16, 16, 128, 32
P_HEAD = 4 * DM * DK
P_NEURON = 2 * DM + 1


def batch(B, R, K, offsets, dev, gen=None):
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, **kw) * 0.1
    Y = torch.randn(B, N, DM, **kw) * 0.1
    Y[:, :, :N] = torch.eye(N)
    content = torch.randn(B, N, M, **kw)
    Y[:, :, N:N + M] = content
    p = torch.randint(0, N, (B, N), **kw)
    X[:, :, :N] = F.one_hot(p, N).float()
    items = torch.cat(
        [torch.gather(content, 1, ((p + o) % N).unsqueeze(-1).expand(-1, -1, M)) for o in offsets],
        -1,
    ).to(dev)
    if K > 0:
        T = torch.cat([items, items[..., :K].abs()], -1)
    else:
        T = items
    return X.to(dev), Y.to(dev), T


class Net(nn.Module):
    def __init__(s, H, NN, DOUT):
        super().__init__()
        s.H, s.NN, s.DOUT = H, NN, DOUT
        s.q = nn.Linear(DM, H * DK)
        s.k = nn.Linear(DM, H * DK)
        s.v = nn.Linear(DM, H * DK)
        s.o = nn.Linear(H * DK, DM)
        s.w1 = nn.Linear(DM, NN)
        s.read = nn.Linear(DM + NN, DOUT)

    def attn_z(s, X, Y):
        B = X.size(0)
        sp = lambda t: t.view(B, N, s.H, DK).transpose(1, 2)
        Q, Kk, V = sp(s.q(X)), sp(s.k(Y)), sp(s.v(Y))
        z = F.softmax(Q @ Kk.transpose(-1, -2) / math.sqrt(DK), -1) @ V
        return z.transpose(1, 2).contiguous()  # (B, N, H, DK)

    def forward_from_z(s, z, g):
        B = z.size(0)
        r = s.o((z * g[:s.H].view(1, 1, s.H, 1)).reshape(B, N, s.H * DK))
        hid = F.relu(s.w1(r)) * g[s.H:]
        return s.read(torch.cat([r, hid], -1))

    def forward(s, X, Y, g):
        return s.forward_from_z(s.attn_z(X, Y), g)


def mse(pred, T):
    return ((pred - T) ** 2).sum(-1).mean()


def refit_loss_single(Z, Tf):
    n = Z.size(0)
    Z1 = torch.cat([Z, torch.ones(n, 1, dtype=torch.float64, device=Z.device)], 1)
    A = Z1.T @ Z1 / n
    A.diagonal().add_(1e-6 * torch.diagonal(A).mean())
    B = Z1.T @ Tf / n
    W = torch.linalg.solve(A, B)
    t_norm = float((Tf * Tf).sum() / n)
    fit_norm = float((B * W).sum())
    return max(0.0, t_norm - fit_norm)


@torch.no_grad()
def deltas_batched(model, g, step, R, K, offsets, dev):
    H, NN, DOUT = model.H, model.NN, model.DOUT
    NU = H + NN
    X, Y, T = batch(512, R, K, offsets, dev, torch.Generator().manual_seed(50_000 + step))
    Tf = T.reshape(-1, DOUT).double()
    n = Tf.size(0)
    t_norm = float((Tf * Tf).sum() / n)

    z = model.attn_z(X, Y).reshape(n, H, DK)
    Wo = model.o.weight.T.view(H, DK, DM)
    rh = torch.einsum("nhd,hdm->nhm", z, Wo)  # (n, H, DM)
    r0 = model.o.bias + (rh * g[:H].view(1, H, 1)).sum(1)  # (n, DM)
    hid_raw = F.relu(model.w1(r0))  # (n, NN)

    open_h = g[:H] > 0.5
    open_n = g[H:] > 0.5
    Z0 = torch.cat([r0.double(), hid_raw[:, open_n].double()], 1)
    E0 = refit_loss_single(Z0, Tf)

    out = torch.zeros(NU, device=dev)
    ones_col = torch.ones(n, 1, dtype=torch.float64, device=dev)
    ones_1 = torch.ones(1, n, 1, dtype=torch.float64, device=dev)

    # 1. Head flips in chunks of 16
    w1_w = model.w1.weight[open_n]  # (n_open, DM)
    w1_b = model.w1.bias[open_n]    # (n_open,)
    n_on = int(open_n.sum())
    d_head = DM + n_on + 1
    eye_h = torch.eye(d_head, dtype=torch.float64, device=dev)
    for hs in range(0, H, 16):
        he = min(H, hs + 16)
        c = he - hs
        signs = torch.where(open_h[hs:he], -1.0, 1.0).view(c, 1, 1)
        r_c = r0.unsqueeze(0) + signs * rh[:, hs:he].permute(1, 0, 2)  # (c, n, DM)
        if n_on > 0:
            h_c = F.relu(F.linear(r_c, w1_w, w1_b))  # (c, n, n_on)
            Z_c = torch.cat([r_c.double(), h_c.double(), ones_1.expand(c, -1, -1)], dim=2)
        else:
            Z_c = torch.cat([r_c.double(), ones_1.expand(c, -1, -1)], dim=2)
        A_c = torch.bmm(Z_c.transpose(1, 2), Z_c) / n  # (c, d, d)
        mean_d = A_c.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        A_c = A_c + 1e-6 * mean_d * eye_h.unsqueeze(0)
        B_c = torch.matmul(Z_c.transpose(1, 2), Tf.unsqueeze(0)) / n  # (c, d, DOUT)
        W_c = torch.linalg.solve(A_c, B_c)
        fit_c = (B_c * W_c).sum(dim=(1, 2))
        E_c = (t_norm - fit_c).clamp_min(0.0)
        out[hs:he] = (E_c - E0).float()

    # 2. Neuron flips: batched solve by open/closed group using full Gram matrix
    all_Z = torch.cat([r0.double(), hid_raw.double(), ones_col], 1)
    A_all = all_Z.T @ all_Z / n
    A_all.diagonal().add_(1e-6 * torch.diagonal(A_all).mean())
    B_all = all_Z.T @ Tf / n

    base_idx = list(range(DM))
    bias_idx = [DM + NN]
    open_list = [j for j in range(NN) if open_n[j]]
    closed_list = [j for j in range(NN) if not open_n[j]]

    if open_list:
        idx_mat = []
        for j in open_list:
            n_idx = [DM + q for q in open_list if q != j]
            idx_mat.append(base_idx + n_idx + bias_idx)
        idx_t = torch.tensor(idx_mat, dtype=torch.long, device=dev)  # (m, d_sub)
        As = A_all[idx_t.unsqueeze(2), idx_t.unsqueeze(1)]
        Bs = B_all[idx_t]
        Ws = torch.linalg.solve(As, Bs)
        E_open = (t_norm - (Bs * Ws).sum(dim=(1, 2))).clamp_min(0.0)
        for pos, j in enumerate(open_list):
            out[H + j] = float(E_open[pos]) - E0

    if closed_list:
        idx_mat = []
        for j in closed_list:
            n_idx = [DM + q for q in range(NN) if open_n[q] or q == j]
            idx_mat.append(base_idx + n_idx + bias_idx)
        idx_t = torch.tensor(idx_mat, dtype=torch.long, device=dev)
        As = A_all[idx_t.unsqueeze(2), idx_t.unsqueeze(1)]
        Bs = B_all[idx_t]
        Ws = torch.linalg.solve(As, Bs)
        E_closed = (t_norm - (Bs * Ws).sum(dim=(1, 2))).clamp_min(0.0)
        for pos, j in enumerate(closed_list):
            out[H + j] = float(E_closed[pos]) - E0

    return out


@torch.no_grad()
def deltas_loop_ref(model, g, step, R, K, offsets, dev):
    """Exact sequential loop matching planted_selfsize.py (refit_wo=0)."""
    H, NN, DOUT = model.H, model.NN, model.DOUT
    NU = H + NN
    X, Y, T = batch(512, R, K, offsets, dev, torch.Generator().manual_seed(50_000 + step))
    Tf = T.reshape(-1, DOUT).double()
    n = Tf.size(0)
    z = model.attn_z(X, Y).reshape(n, H, DK)
    Wo = model.o.weight.T.view(H, DK, DM)
    rh = torch.einsum("nhd,hdm->nhm", z, Wo)
    r0 = model.o.bias + (rh * g[:H].view(1, H, 1)).sum(1)
    hid_raw = F.relu(model.w1(r0))
    open_h = g[:H] > 0.5
    open_n = g[H:] > 0.5

    Z0 = torch.cat([r0.double(), (hid_raw * open_n.float()).double()[:, open_n]], 1)
    E0 = refit_loss_single(Z0, Tf)
    out = torch.zeros(NU, device=dev)

    for h in range(H):
        r_h = r0 - rh[:, h] if open_h[h] else r0 + rh[:, h]
        h_n = F.relu(model.w1(r_h))[:, open_n]
        out[h] = refit_loss_single(torch.cat([r_h.double(), h_n.double()], 1), Tf) - E0

    all_Z = torch.cat([r0.double(), hid_raw.double(), torch.ones(n, 1, dtype=torch.float64, device=dev)], 1)
    A_all = all_Z.T @ all_Z / n
    A_all.diagonal().add_(1e-6 * torch.diagonal(A_all).mean())
    B_all = all_Z.T @ Tf / n
    t_norm = float((Tf * Tf).sum() / n)
    base_idx = list(range(DM))
    bias_idx = [DM + NN]
    for j in range(NN):
        on = open_n.clone()
        on[j] = ~on[j]
        n_idx = [DM + q for q in range(NN) if on[q]]
        idx = base_idx + n_idx + bias_idx
        As = A_all[idx][:, idx]
        Bs = B_all[idx]
        W = torch.linalg.solve(As, Bs)
        Ej = max(0.0, t_norm - float((Bs * W).sum()))
        out[H + j] = Ej - E0
    return out


def run_self_test():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)
    R, K, H, NN = 4, 4, 16, 32
    offsets = [(1 + r * max(1, N // R)) % N for r in range(R)]
    DOUT = R * M + K
    m = Net(H, NN, DOUT).to(dev)
    # Run 50 quick gradient steps so weights and activations are non-trivial
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.ones(H + NN, device=dev)
    for _ in range(50):
        X, Y, T = batch(64, R, K, offsets, dev)
        loss = mse(m(X, Y, g), T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    g_rand = (torch.rand(H + NN, device=dev) > 0.4).float()
    d_bat = deltas_batched(m, g_rand, 100, R, K, offsets, dev)
    d_ref = deltas_loop_ref(m, g_rand, 100, R, K, offsets, dev)
    diff = float((d_bat - d_ref).abs().max())
    print(f"[self_test] max |deltas_batched - deltas_loop_ref| = {diff:.3e}", flush=True)
    assert diff < 1e-6, f"Equivalence check failed: {diff}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--NN", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.08)
    ap.add_argument("--warm", type=float, default=0.25)
    ap.add_argument("--stop", type=float, default=0.90)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--fade", type=int, default=100)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--fname", default="")
    ap.add_argument("--self_test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        run_self_test()
        return

    assert a.out_dir and a.fname, "--out_dir and --fname are required"
    dev = "cuda"
    torch.manual_seed(a.seed)
    R, K, H, NN = a.R, a.k, a.H, a.NN
    offsets = [(1 + r * max(1, N // R)) % N for r in range(R)]
    DOUT = R * M + K
    NU = H + NN

    model = Net(H, NN, DOUT).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    open_ = torch.ones(NU, device=dev)
    tone = open_.clone()
    events, t0 = [], time.time()

    with torch.no_grad():
        Xv, Yv, Tv = batch(1024, R, K, offsets, dev, torch.Generator().manual_seed(7))
        L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).sum(-1).mean())
        abs_triv = float(((Tv[..., R * M:] - Tv[..., R * M:].mean((0, 1))) ** 2).mean()) if K > 0 else 0.0

    price_head = a.alpha * L_triv
    price_neuron = price_head * (P_NEURON / P_HEAD)
    price = torch.tensor([price_head] * H + [price_neuron] * NN, device=dev)

    for st in range(a.steps):
        X, Y, T = batch(256, R, K, offsets, dev)
        loss = mse(model(X, Y, tone), T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if not a.dense and a.warm * a.steps <= st < a.stop * a.steps and st % a.every == 0:
            d = deltas_batched(model, open_, st, R, K, offsets, dev)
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
        tone += torch.clamp(open_ - tone, -1 / a.fade, 1 / a.fade)

    with torch.no_grad():
        pred_v = model(Xv, Yv, open_)
        final = float(mse(pred_v, Tv))
        items_mse = float(((pred_v[..., :R * M] - Tv[..., :R * M]) ** 2).mean())
        abs_mse = float(((pred_v[..., R * M:] - Tv[..., R * M:]) ** 2).mean()) if K > 0 else 0.0
        vals = deltas_batched(model, open_, 999_999, R, K, offsets, dev)

    heads, neurons = int(open_[:H].sum()), int(open_[H:].sum())
    res = dict(
        R=R, k=K, H_init=H, NN_init=NN, seed=a.seed, dense=a.dense,
        alpha=a.alpha, warm=a.warm, stop=a.stop, every=a.every, fade=a.fade, steps=a.steps,
        heads=heads, neurons=neurons,
        loss=final, L_triv=L_triv, rel_loss=final / L_triv,
        items_mse_per_coord=items_mse, abs_mse_per_coord=abs_mse, abs_triv_per_coord=abs_triv,
        price_head=round(price_head, 4), price_neuron=round(price_neuron, 5),
        kept_head_values=[round(float(x), 3) for x in vals[:H][open_[:H] > 0.5]],
        kept_neuron_values=[round(float(x), 4) for x in vals[H:][open_[H:] > 0.5]],
        n_events=len(events), seconds=round(time.time() - t0, 1),
    )
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, a.fname)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(
        f"[{a.fname}] R={R} k={K} H0={H} N0={NN}{' dense' if a.dense else f' a={a.alpha:g}'} s{a.seed} | "
        f"kept ({heads}h, {neurons}n) | rel={res['rel_loss']:.5f} abs_mse={abs_mse:.5f} | {res['seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
