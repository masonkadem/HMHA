"""Pilot 1: Shared attention core vs. task-specific MLP neurons across 3 overlapping composite tasks.

Tasks (offsets d1=1, d2=6, d3=11):
  Task 0: (1, 6)  -> [c_1, c_6, |c_1[0] - c_6[0]| / sqrt(2)]   (33 dims)
  Task 1: (1, 11) -> [c_1, c_11, |c_1[1] - c_11[1]| / sqrt(2)] (33 dims)
  Task 2: (6, 11) -> [c_6, c_11, |c_6[2] - c_11[2]| / sqrt(2)] (33 dims)
Total DOUT = 99. Minimally needs 3 shared heads (one per offset) and 3 task-specific ReLU neurons.
"""
import argparse
import json
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFSETS = (1, 6, 11)
PAIRS = ((1, 6), (1, 11), (6, 11))
N, M, DM, DK = 16, 16, 128, 32
DOUT = 99
P_HEAD = 4 * DM * DK
P_NEURON = 2 * DM + 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make_batch(B, gen=None):
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, **kw) * 0.1
    Y = torch.randn(B, N, DM, **kw) * 0.1
    Y[:, :, :N] = torch.eye(N)
    content = torch.randn(B, N, M, **kw)
    Y[:, :, N:N + M] = content
    p = torch.randint(0, N, (B, N), **kw)
    X[:, :, :N] = F.one_hot(p, N).float()
    c = {}
    for o in OFFSETS:
        idx = ((p + o) % N).unsqueeze(-1).expand(-1, -1, M)
        c[o] = torch.gather(content, 1, idx)
    slices = []
    for t, (a_off, b_off) in enumerate(PAIRS):
        nl = ((c[a_off][..., t] - c[b_off][..., t]).abs() / math.sqrt(2.0)).unsqueeze(-1)
        slices.append(torch.cat([c[a_off], c[b_off], nl], -1))
    T = torch.cat(slices, -1)
    return X.to(DEV), Y.to(DEV), T.to(DEV), p.to(DEV)


class Net(nn.Module):
    def __init__(self, H, NN):
        super().__init__()
        self.H = H
        self.NN = NN
        self.q = nn.Linear(DM, H * DK)
        self.k = nn.Linear(DM, H * DK)
        self.v = nn.Linear(DM, H * DK)
        self.o = nn.Linear(H * DK, DM)
        self.w1 = nn.Linear(DM, NN)
        self.read = nn.Linear(DM + NN, DOUT)

    def attn_z(self, X, Y, return_attn=False):
        B = X.size(0)
        sp = lambda t: t.view(B, N, self.H, DK).transpose(1, 2)
        Q, Kk, V = sp(self.q(X)), sp(self.k(Y)), sp(self.v(Y))
        attn = F.softmax(Q @ Kk.transpose(-1, -2) / math.sqrt(DK), -1)  # (B, H, N, N)
        z = (attn @ V).transpose(1, 2).contiguous()  # (B, N, H, DK)
        if return_attn:
            return z, attn
        return z

    def forward_from_z(self, z, g):
        B = z.size(0)
        r = self.o((z * g[:self.H].view(1, 1, self.H, 1)).reshape(B, N, self.H * DK))
        hid = F.relu(self.w1(r)) * g[self.H:]
        return self.read(torch.cat([r, hid], -1))

    def forward(self, X, Y, g):
        return self.forward_from_z(self.attn_z(X, Y), g)


def mse(pred, T):
    return ((pred - T) ** 2).sum(-1).mean()


def refit_cols_mse(Z, Tf):
    """Exact ridge linear refit MSE per target column: (DOUT,) in float64."""
    n = Z.size(0)
    Z1 = torch.cat([Z, torch.ones(n, 1, dtype=torch.float64, device=Z.device)], 1)
    A = Z1.T @ Z1 / n
    A.diagonal().add_(1e-6 * torch.diagonal(A).mean())
    B = Z1.T @ Tf / n
    W = torch.linalg.solve(A, B)
    t_col = (Tf * Tf).sum(0) / n
    f_col = (B * W).sum(0)
    return (t_col - f_col).clamp_min(0.0)


@torch.no_grad()
def deltas_batched(model, g, step, batch_n=512, per_col=False, batch_override=None):
    """Collateral values of all H heads and NN neurons via batched float64 ridge solves."""
    if batch_override is not None:
        X, Y, T = batch_override
    else:
        X, Y, T, _ = make_batch(batch_n, torch.Generator().manual_seed(50_000 + step))
    Tf = T.reshape(-1, DOUT).double()
    n = Tf.size(0)
    H, NN = model.H, model.NN
    z = model.attn_z(X, Y).reshape(n, H, DK)
    Wo = model.o.weight.T.view(H, DK, DM)
    rh = torch.einsum("nhd,hdm->nhm", z, Wo)
    r0 = model.o.bias + (rh * g[:H].view(1, H, 1)).sum(1)
    hid_raw = F.relu(model.w1(r0))

    open_h = g[:H] > 0.5
    open_n = g[H:] > 0.5
    open_n_idx = torch.where(open_n)[0]
    closed_n_idx = torch.where(~open_n)[0]

    # Baseline with currently open units
    Z0 = torch.cat([r0.double(), hid_raw[:, open_n_idx].double()], 1)
    E0_cols = refit_cols_mse(Z0, Tf)
    E0 = float(E0_cols.sum())

    out = torch.zeros(H + NN, device=DEV)
    head_col_deltas = torch.zeros(H, DOUT, device=DEV) if per_col else None
    neuron_col_deltas = torch.zeros(NN, DOUT, device=DEV) if per_col else None

    # 1. Batched head toggles (chunked to keep peak VRAM small)
    ones = torch.ones(n, 1, dtype=torch.float64, device=DEV)
    t_col = (Tf * Tf).sum(0) / n
    t_norm = float(t_col.sum())
    chunk = 8
    for s0 in range(0, H, chunk):
        s1 = min(H, s0 + chunk)
        c = s1 - s0
        sign = torch.where(open_h[s0:s1], -1.0, 1.0).view(c, 1, 1)
        r_chunk = r0.unsqueeze(0) + sign * rh[:, s0:s1, :].permute(1, 0, 2)  # (c, n, DM)
        hid_chunk = F.relu(model.w1(r_chunk))[:, :, open_n_idx]  # (c, n, k_on)
        Zc = torch.cat([r_chunk.double(), hid_chunk.double(), ones.unsqueeze(0).expand(c, -1, -1)], -1)
        Ac = torch.bmm(Zc.transpose(1, 2), Zc) / n
        diag_mean = Ac.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
        Ac.diagonal(dim1=-2, dim2=-1).add_(1e-6 * diag_mean)
        Bc = torch.matmul(Zc.transpose(1, 2), Tf.unsqueeze(0)) / n
        Wc = torch.linalg.solve(Ac, Bc)
        fit_cols = (Bc * Wc).sum(1)  # (c, DOUT)
        Ec_cols = (t_col.unsqueeze(0) - fit_cols).clamp_min(0.0)
        Ec = Ec_cols.sum(-1)
        out[s0:s1] = (Ec - E0).float()
        if per_col:
            head_col_deltas[s0:s1] = (Ec_cols - E0_cols.unsqueeze(0)).float()

    # 2. Batched neuron toggles from shared Gram matrix
    Z_full = torch.cat([r0.double(), hid_raw.double(), ones], 1)
    A_full = Z_full.T @ Z_full / n
    B_full = Z_full.T @ Tf / n
    base_cols = list(range(DM))
    bias_col = [DM + NN]
    active_n_cols = [DM + int(j) for j in open_n_idx.tolist()]

    # 2a. Open neurons: drop 1 column at a time
    if len(active_n_cols) > 0:
        idx_list = []
        for k in range(len(active_n_cols)):
            cols = base_cols + active_n_cols[:k] + active_n_cols[k + 1:] + bias_col
            idx_list.append(cols)
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=DEV)  # (K_on, d-1)
        Ko = idx_t.size(0)
        Ao = A_full[idx_t.unsqueeze(-1), idx_t.unsqueeze(-2)]  # (Ko, d-1, d-1)
        Bo = B_full[idx_t]  # (Ko, d-1, DOUT)
        dm_o = Ao.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
        Ao.diagonal(dim1=-2, dim2=-1).add_(1e-6 * dm_o)
        Wo_sub = torch.linalg.solve(Ao, Bo)
        Eo_cols = (t_col.unsqueeze(0) - (Bo * Wo_sub).sum(1)).clamp_min(0.0)
        out[H + open_n_idx] = (Eo_cols.sum(-1) - E0).float()
        if per_col:
            neuron_col_deltas[open_n_idx] = (Eo_cols - E0_cols.unsqueeze(0)).float()

    # 2b. Closed neurons: add 1 column at a time
    if len(closed_n_idx) > 0:
        idx_list = []
        for j in closed_n_idx.tolist():
            cols = base_cols + active_n_cols + [DM + int(j)] + bias_col
            idx_list.append(cols)
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=DEV)  # (K_off, d+1)
        Ac_n = A_full[idx_t.unsqueeze(-1), idx_t.unsqueeze(-2)]
        Bc_n = B_full[idx_t]
        dm_c = Ac_n.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
        Ac_n.diagonal(dim1=-2, dim2=-1).add_(1e-6 * dm_c)
        Wc_sub = torch.linalg.solve(Ac_n, Bc_n)
        Ec_cols_n = (t_col.unsqueeze(0) - (Bc_n * Wc_sub).sum(1)).clamp_min(0.0)
        out[H + closed_n_idx] = (Ec_cols_n.sum(-1) - E0).float()
        if per_col:
            neuron_col_deltas[closed_n_idx] = (Ec_cols_n - E0_cols.unsqueeze(0)).float()

    if per_col:
        return out, head_col_deltas, neuron_col_deltas, E0_cols
    return out


@torch.no_grad()
def verify_deltas_self_test():
    """Assert batched head/neuron collateral values match explicit per-unit refit_loss calls."""
    torch.manual_seed(0)
    m = Net(8, 12).to(DEV)
    g = torch.tensor([1, 1, 0, 1, 0, 1, 1, 1] + [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
                     dtype=torch.float32, device=DEV)
    d_fast, hc, nc, E0_cols = deltas_batched(m, g, 123, batch_n=128, per_col=True)
    X, Y, T, _ = make_batch(128, torch.Generator().manual_seed(50_000 + 123))
    Tf = T.reshape(-1, DOUT).double()
    z = m.attn_z(X, Y).reshape(-1, 8, DK)
    Wo = m.o.weight.T.view(8, DK, DM)
    rh = torch.einsum("nhd,hdm->nhm", z, Wo)
    oh = g[:8] > 0.5
    on = g[8:] > 0.5
    r0 = m.o.bias + (rh * g[:8].view(1, 8, 1)).sum(1)
    Z0 = torch.cat([r0.double(), F.relu(m.w1(r0))[:, on].double()], 1)
    E0 = float(refit_cols_mse(Z0, Tf).sum())
    seq = torch.zeros(20, device=DEV)
    for h in range(8):
        r_h = r0 - rh[:, h] if oh[h] else r0 + rh[:, h]
        Z_h = torch.cat([r_h.double(), F.relu(m.w1(r_h))[:, on].double()], 1)
        seq[h] = float(refit_cols_mse(Z_h, Tf).sum()) - E0
    hid_raw = F.relu(m.w1(r0))
    for j in range(12):
        on_j = on.clone()
        on_j[j] = ~on_j[j]
        Z_j = torch.cat([r0.double(), hid_raw[:, on_j].double()], 1)
        seq[8 + j] = float(refit_cols_mse(Z_j, Tf).sum()) - E0
    diff = float((d_fast - seq).abs().max())
    print(f"SELF_TEST core_shared max |batched - seq| = {diff:.3e}", flush=True)
    assert diff < 1e-6, f"Self-test failed: {diff}"


def run_single(args):
    torch.manual_seed(args.seed)
    H, NN = args.H, args.NN
    NU = H + NN
    model = Net(H, NN).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    warmup = 200

    def lr_lambda(st):
        if st < warmup:
            return (st + 1) / warmup
        prog = (st - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    open_ = torch.ones(NU, device=DEV)
    tone = open_.clone()
    events = []
    trajectory = []
    t0 = time.time()

    with torch.no_grad():
        Xv, Yv, Tv, pv = make_batch(1024, torch.Generator().manual_seed(7))
        L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).sum(-1).mean())
        L_triv_tasks = [
            float(((Tv[:, :, 33 * t:33 * (t + 1)] - Tv[:, :, 33 * t:33 * (t + 1)].mean((0, 1))) ** 2).sum(-1).mean())
            for t in range(3)
        ]
        abs_triv_tasks = [
            float(((Tv[:, :, 33 * t + 32] - Tv[:, :, 33 * t + 32].mean((0, 1))) ** 2).mean())
            for t in range(3)
        ]

    price_head = args.alpha * L_triv
    price_neuron = price_head * (P_NEURON / P_HEAD)
    price = torch.tensor([price_head] * H + [price_neuron] * NN, device=DEV)

    for st in range(1, args.steps + 1):
        X, Y, T, _ = make_batch(args.batch_size)
        loss = mse(model(X, Y, tone), T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        need_traj = (st % args.traj_every == 0 or st == args.steps)
        need_prune = (
            not args.dense and args.warm * args.steps <= st < args.stop * args.steps and st % args.every == 0
        )
        d_now = deltas_batched(model, open_, st) if (need_traj or need_prune) else None

        if need_traj:
            oh = open_[:H] > 0.5
            on = open_[H:] > 0.5
            vh = sorted(d_now[:H][oh].tolist(), reverse=True)
            vn = sorted(d_now[H:][on].tolist(), reverse=True)
            trajectory.append(dict(
                step=st,
                n_open_h=int(oh.sum()),
                n_open_n=int(on.sum()),
                top_heads=[round(x, 4) for x in vh[:6]],
                top_neurons=[round(x, 5) for x in vn[:6]],
            ))

        if need_prune:
            d = d_now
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

        tone += torch.clamp(open_ - tone, -1.0 / args.fade, 1.0 / args.fade)

    # Emergence timing from trajectory (first step >= threshold and sustained step >= threshold)
    def crossing_steps(key, idx, thr):
        first = None
        last_below = None
        for row in trajectory:
            vals = row[key]
            above = len(vals) > idx and vals[idx] > thr
            if above and first is None:
                first = row["step"]
            if not above:
                last_below = row["step"]
        sustained = None
        if last_below is None and trajectory:
            sustained = trajectory[0]["step"]
        else:
            for row in trajectory:
                if row["step"] > last_below:
                    sustained = row["step"]
                    break
        return first, sustained

    h3_first, h3_sust = crossing_steps("top_heads", 2, price_head)
    n3_first, n3_sust = crossing_steps("top_neurons", 2, price_neuron)

    with torch.no_grad():
        z_v, attn_v = model.attn_z(Xv, Yv, return_attn=True)  # z: (B,N,H,DK), attn: (B,H,N,N)
        pred_v = model.forward_from_z(z_v, open_)
        final_loss = float(mse(pred_v, Tv))
        task_rel_loss = []
        task_abs_mse = []
        for t in range(3):
            sl = slice(33 * t, 33 * (t + 1))
            l_t = float(((pred_v[:, :, sl] - Tv[:, :, sl]) ** 2).sum(-1).mean())
            a_t = float(((pred_v[:, :, 33 * t + 32] - Tv[:, :, 33 * t + 32]) ** 2).mean())
            task_rel_loss.append(round(l_t / L_triv_tasks[t], 6))
            task_abs_mse.append(round(a_t, 6))

        # Offset attention matrix: (H, N) where offset o = (j - p[b, i]) % N
        offsets_tensor = torch.zeros(H, N, device=DEV)
        j_idx = torch.arange(N, device=DEV).view(1, 1, N)
        rel_o = (j_idx - pv.unsqueeze(-1)) % N  # (B, N, N) -> target offset index for each (b, i, j)
        for o in range(N):
            m_o = (rel_o == o).unsqueeze(1)  # (B, 1, N, N)
            offsets_tensor[:, o] = (attn_v * m_o).sum(dim=(0, 2, 3)) / (Xv.size(0) * N)

        # Collateral values with per-column readout refit on fixed val batch
        vals, hc, nc, _ = deltas_batched(model, open_, 999_999, per_col=True, batch_override=(Xv, Yv, Tv))
        kept_heads = torch.where(open_[:H] > 0.5)[0].tolist()
        kept_neurons = torch.where(open_[H:] > 0.5)[0].tolist()

        head_lesions = []
        for h in kept_heads:
            gh = open_.clone()
            gh[h] = 0.0
            ph = model.forward_from_z(z_v, gh)
            no_refit_rel = []
            refit_rel = []
            for t in range(3):
                sl = slice(33 * t, 33 * (t + 1))
                base_t = float(((pred_v[:, :, sl] - Tv[:, :, sl]) ** 2).sum(-1).mean())
                les_t = float(((ph[:, :, sl] - Tv[:, :, sl]) ** 2).sum(-1).mean())
                no_refit_rel.append(round((les_t - base_t) / L_triv_tasks[t], 5))
                refit_rel.append(round(float(hc[h, sl].sum()) / L_triv_tasks[t], 5))
            attn_profile = offsets_tensor[h]
            top_off = int(attn_profile.argmax())
            head_lesions.append(dict(
                head=h,
                value=round(float(vals[h]), 4),
                top_offset=top_off,
                offset_mass_1_6_11=[round(float(attn_profile[o]), 4) for o in OFFSETS],
                no_refit_delta_rel_loss=no_refit_rel,
                refit_delta_rel_loss=refit_rel,
            ))

        neuron_lesions = []
        for u in kept_neurons:
            gu = open_.clone()
            gu[H + u] = 0.0
            pu = model.forward_from_z(z_v, gu)
            no_refit_abs = []
            refit_abs = []
            for t in range(3):
                idx = 33 * t + 32
                base_a = float(((pred_v[:, :, idx] - Tv[:, :, idx]) ** 2).mean())
                les_a = float(((pu[:, :, idx] - Tv[:, :, idx]) ** 2).mean())
                no_refit_abs.append(round(les_a - base_a, 5))
                refit_abs.append(round(float(nc[u, idx]), 5))
            neuron_lesions.append(dict(
                neuron=u,
                value=round(float(vals[H + u]), 5),
                no_refit_delta_abs_mse=no_refit_abs,
                refit_delta_abs_mse=refit_abs,
            ))

        active_heads_no_refit = sum(
            max(hl["no_refit_delta_rel_loss"]) > 0.01 for hl in head_lesions
        )

    res = dict(
        condition="dense" if args.dense else "rule",
        seed=args.seed,
        H_init=H,
        NN_init=NN,
        alpha=args.alpha,
        warm=args.warm,
        stop=args.stop,
        every=args.every,
        fade=args.fade,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        heads=len(kept_heads),
        neurons=len(kept_neurons),
        loss=round(final_loss, 6),
        L_triv=round(L_triv, 5),
        rel_loss=round(final_loss / L_triv, 6),
        task_rel_loss=task_rel_loss,
        task_abs_mse=task_abs_mse,
        price_head=round(price_head, 4),
        price_neuron=round(price_neuron, 5),
        active_heads_no_refit=active_heads_no_refit,
        step_3rd_head_first=h3_first,
        step_3rd_head_sustained=h3_sust,
        step_3rd_neuron_first=n3_first,
        step_3rd_neuron_sustained=n3_sust,
        head_lesions=head_lesions,
        neuron_lesions=neuron_lesions,
        trajectory=trajectory,
        n_events=len(events),
        seconds=round(time.time() - t0, 1),
    )

    os.makedirs(args.out_dir, exist_ok=True)
    fname = args.fname or f"{res['condition']}_s{args.seed}.json"
    out_path = os.path.join(args.out_dir, fname)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(
        f"[{fname}] {res['condition']} s{args.seed} | kept ({len(kept_heads)}h, {len(kept_neurons)}n) | "
        f"task_rel={task_rel_loss} | active_no_refit={active_heads_no_refit} | "
        f"3rd_first (h={h3_first}, n={n3_first}) sust (h={h3_sust}, n={n3_sust}) | {res['seconds']:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--NN", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.08)
    ap.add_argument("--warm", type=float, default=0.25)
    ap.add_argument("--stop", type=float, default=0.90)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--fade", type=int, default=100)
    ap.add_argument("--traj_every", type=int, default=50)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "core_shared"))
    ap.add_argument("--fname", default="")
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        verify_deltas_self_test()
        return
    run_single(args)


if __name__ == "__main__":
    main()
