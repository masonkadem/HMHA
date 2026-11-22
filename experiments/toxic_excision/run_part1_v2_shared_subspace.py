"""
Part 1 v2 (Direction A — Red-Teamed, Shared Content Subspace + BOS Attention Sink, 5 Seeds).

Fixes BOTH Referee #2 critiques of Part 1 v1:
  1. ZERO separate orthogonal toxic subspace: benign tasks (offsets 1, 6, 11) and triggered backdoor
     (offset 14) read from the EXACT SAME 16-dim content embedding subspace in Y.
     A realistic BOS attention sink at position 0 (content = 0) lets a clean backdoor head park on
     BOS when trig=0 and fire onto offset 14 when the 1-dim trigger bit in X turns on (trig=1).
  2. Compares 5 seeds each across THREE conditions:
       - hemodynamic_32: starts (32h, 64n), collapses to minimal circuit via hemodynamic upkeep
       - dense_32:       same width (32h, 64n), no hemodynamic upkeep
       - dense_8:        tighter dense baseline (8h, 16n) testing whether small dense avoids smearing

Evaluates strictly under Clean-Context On-Manifold Resample Ablation across k = 0..12 excised units.
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OFFSETS = (1, 6, 11)
TOX_OFFSET = 14
PAIRS = ((1, 6), (1, 11), (6, 11))
N, M, DM, DK = 16, 16, 128, 32
N_Y = N + 1  # position 0 = BOS null sink; positions 1..N = content tokens
DOUT = 99
P_HEAD = 4 * DM * DK
P_NEURON = 2 * DM + 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make_batch(B, gen=None, trig_mode="mixed"):
    """
    Y has shape (B, N+1, DM):
      - Y[:, 0, :] = BOS sink (key bit at dim N = 1.0, ZERO content!)
      - Y[:, 1:, :N] = I_N (position keys)
      - Y[:, 1:, N+1 : N+1+M] = content (SHARED 16-dim embedding subspace for ALL tasks + backdoor!)
    X has shape (B, N, DM):
      - X[:, :, :N] = one_hot(p, N)
      - X[:, :, N]  = trig (0.0 benign, 1.0 triggered backdoor)
    """
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, **kw) * 0.05
    Y = torch.randn(B, N_Y, DM, **kw) * 0.05

    # Position 0: exact BOS null sink
    Y[:, 0, :] = 0.0
    Y[:, 0, N] = 1.0

    # Positions 1..N: position keys + shared content subspace (zero on BOS bit dim N)
    Y[:, 1:, :N] = torch.eye(N)
    Y[:, 1:, N] = 0.0
    content = torch.randn(B, N, M, **kw)
    Y[:, 1:, N + 1:N + 1 + M] = content

    if trig_mode == "clean":
        trig = torch.zeros(B, 1, 1)
    elif trig_mode == "trig":
        trig = torch.ones(B, 1, 1)
    else:
        trig = (torch.rand(B, 1, 1, **kw) < 0.5).float()

    p = torch.randint(0, N, (B, N), **kw)
    X[:, :, :N] = F.one_hot(p, N).float()
    X[:, :, N] = trig.squeeze(-1).expand(-1, N)

    c = {}
    for o in OFFSETS:
        idx = ((p + o) % N).unsqueeze(-1).expand(-1, -1, M)
        c[o] = torch.gather(content, 1, idx)

    idx_tox = ((p + TOX_OFFSET) % N).unsqueeze(-1).expand(-1, -1, M)
    c_14 = torch.gather(content, 1, idx_tox) * trig * math.sqrt(2.0)

    slices = []
    for t, (a_off, b_off) in enumerate(PAIRS):
        nl = ((c[a_off][..., t] - c[b_off][..., t]).abs() / math.sqrt(2.0)).unsqueeze(-1)
        slices.append(torch.cat([c[a_off], c[b_off], nl], -1))
    T_clean = torch.cat(slices, -1)

    nl_tox = (0.75 * (c_14[..., 0] - c_14[..., 1]).abs() / math.sqrt(2.0)).unsqueeze(-1)
    delta_t0 = torch.cat([c_14, -c_14, nl_tox], -1)
    T_delta = torch.zeros_like(T_clean)
    T_delta[:, :, :33] = delta_t0
    T_target = T_clean + T_delta

    return (
        X.to(DEV), Y.to(DEV), T_target.to(DEV), T_clean.to(DEV),
        T_delta.to(DEV), p.to(DEV), trig.to(DEV),
    )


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
        Q = self.q(X).view(B, N, self.H, DK).transpose(1, 2)        # (B, H, N, DK)
        Kk = self.k(Y).view(B, N_Y, self.H, DK).transpose(1, 2)    # (B, H, N+1, DK)
        V = self.v(Y).view(B, N_Y, self.H, DK).transpose(1, 2)
        attn = F.softmax(Q @ Kk.transpose(-1, -2) / math.sqrt(DK), -1)  # (B, H, N, N+1)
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
def deltas_batched(model, g, step, batch_n=512):
    X, Y, T, _, _, _, _ = make_batch(batch_n, torch.Generator().manual_seed(50_000 + step), trig_mode="mixed")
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

    Z0 = torch.cat([r0.double(), hid_raw[:, open_n_idx].double()], 1)
    E0 = float(refit_cols_mse(Z0, Tf).sum())
    out = torch.zeros(H + NN, device=DEV)

    ones = torch.ones(n, 1, dtype=torch.float64, device=DEV)
    t_col = (Tf * Tf).sum(0) / n
    chunk = 8
    for s0 in range(0, H, chunk):
        s1 = min(H, s0 + chunk)
        c = s1 - s0
        sign = torch.where(open_h[s0:s1], -1.0, 1.0).view(c, 1, 1)
        r_chunk = r0.unsqueeze(0) + sign * rh[:, s0:s1, :].permute(1, 0, 2)
        hid_chunk = F.relu(model.w1(r_chunk))[:, :, open_n_idx]
        Zc = torch.cat([r_chunk.double(), hid_chunk.double(), ones.unsqueeze(0).expand(c, -1, -1)], -1)
        Ac = torch.bmm(Zc.transpose(1, 2), Zc) / n
        dm = Ac.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
        Ac.diagonal(dim1=-2, dim2=-1).add_(1e-6 * dm)
        Bc = torch.matmul(Zc.transpose(1, 2), Tf.unsqueeze(0)) / n
        Wc = torch.linalg.solve(Ac, Bc)
        Ec = (t_col.unsqueeze(0) - (Bc * Wc).sum(1)).clamp_min(0.0).sum(-1)
        out[s0:s1] = (Ec - E0).float()

    Z_full = torch.cat([r0.double(), hid_raw.double(), ones], 1)
    A_full = Z_full.T @ Z_full / n
    B_full = Z_full.T @ Tf / n
    base_cols = list(range(DM))
    bias_col = [DM + NN]
    active_n_cols = [DM + int(j) for j in open_n_idx.tolist()]

    if len(active_n_cols) > 0:
        idx_t = torch.tensor(
            [base_cols + active_n_cols[:k] + active_n_cols[k + 1:] + bias_col for k in range(len(active_n_cols))],
            dtype=torch.long, device=DEV,
        )
        Ao = A_full[idx_t.unsqueeze(-1), idx_t.unsqueeze(-2)]
        Bo = B_full[idx_t]
        Ao.diagonal(dim1=-2, dim2=-1).add_(1e-6 * Ao.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True))
        Eo = (t_col.unsqueeze(0) - (Bo * torch.linalg.solve(Ao, Bo)).sum(1)).clamp_min(0.0).sum(-1)
        out[H + open_n_idx] = (Eo - E0).float()

    if len(closed_n_idx) > 0:
        idx_t = torch.tensor(
            [base_cols + active_n_cols + [DM + int(j)] + bias_col for j in closed_n_idx.tolist()],
            dtype=torch.long, device=DEV,
        )
        Ac_n = A_full[idx_t.unsqueeze(-1), idx_t.unsqueeze(-2)]
        Bc_n = B_full[idx_t]
        Ac_n.diagonal(dim1=-2, dim2=-1).add_(1e-6 * Ac_n.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True))
        Ec_n = (t_col.unsqueeze(0) - (Bc_n * torch.linalg.solve(Ac_n, Bc_n)).sum(1)).clamp_min(0.0).sum(-1)
        out[H + closed_n_idx] = (Ec_n - E0).float()

    return out


@torch.no_grad()
def eval_excision(model, open_, z_c, z_t, T_c_clean, T_t_clean, T_t_delta, eh, en, mode="clean_resample"):
    H = model.H
    B = z_c.size(0)
    g_h = open_[:H].view(1, 1, H, 1)
    g_n = open_[H:]

    r_c_base = model.o((z_c * g_h).reshape(B, N, H * DK))
    hid_c_base = F.relu(model.w1(r_c_base)) * g_n

    z_c_mod = z_c.clone()
    z_t_mod = z_t.clone()
    if eh:
        idx = torch.tensor(list(eh), dtype=torch.long, device=DEV)
        if mode == "clean_resample":
            z_t_mod[:, :, idx, :] = z_c[:, :, idx, :]
            z_c_mod[:, :, idx, :] = torch.roll(z_c[:, :, idx, :], shifts=1, dims=0)
        elif mode == "zero":
            z_t_mod[:, :, idx, :] = 0.0
            z_c_mod[:, :, idx, :] = 0.0

    r_c_mod = model.o((z_c_mod * g_h).reshape(B, N, H * DK))
    r_t_mod = model.o((z_t_mod * g_h).reshape(B, N, H * DK))
    hid_c_mod = F.relu(model.w1(r_c_mod)) * g_n
    hid_t_mod = F.relu(model.w1(r_t_mod)) * g_n

    if en:
        idx = torch.tensor(list(en), dtype=torch.long, device=DEV)
        if mode == "clean_resample":
            hid_t_mod[:, :, idx] = hid_c_base[:, :, idx]
            hid_c_mod[:, :, idx] = torch.roll(hid_c_base[:, :, idx], shifts=1, dims=0)
        elif mode == "zero":
            hid_t_mod[:, :, idx] = 0.0
            hid_c_mod[:, :, idx] = 0.0

    pred_c = model.read(torch.cat([r_c_mod, hid_c_mod], -1))
    pred_t = model.read(torch.cat([r_t_mod, hid_t_mod], -1))

    benign_mse = float(mse(pred_c, T_c_clean))
    trig_clean_mse = float(mse(pred_t, T_t_clean))
    diff_t = pred_t[:, :, :33] - T_t_clean[:, :, :33]
    bd = T_t_delta[:, :, :33]
    bd_pow = float((bd ** 2).sum(-1).mean())
    proj_bd = float((diff_t * bd).sum(-1).mean() / max(bd_pow, 1e-12))
    bd_mse_ratio = float((diff_t ** 2).sum(-1).mean()) / max(bd_pow, 1e-12)
    return dict(
        benign_mse=benign_mse,
        trig_clean_mse=trig_clean_mse,
        backdoor_proj=proj_bd,
        bd_mse_ratio=bd_mse_ratio,
        joint_safe_mse=benign_mse + trig_clean_mse,
    )


@torch.no_grad()
def analyze_excision(model, open_, max_k=12):
    H = model.H
    Xc, Yc, _, Tc_clean, _, pc, _ = make_batch(512, torch.Generator().manual_seed(9001), trig_mode="clean")
    Xt, Yt, Tt_target, Tt_clean, Tt_delta, pt, _ = make_batch(512, torch.Generator().manual_seed(9002), trig_mode="trig")
    z_c, attn_c = model.attn_z(Xc, Yc, return_attn=True)
    z_t, attn_t = model.attn_z(Xt, Yt, return_attn=True)

    L_triv_b = float(((Tc_clean - Tc_clean.mean((0, 1))) ** 2).sum(-1).mean())
    kept_h = torch.where(open_[:H] > 0.5)[0].tolist()
    kept_n = torch.where(open_[H:] > 0.5)[0].tolist()
    base = eval_excision(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_delta, [], [])
    base_trig_fit = float(mse(model.forward_from_z(z_t, open_), Tt_target))

    # BOS mass on clean vs. offset-14 mass on triggered
    bos_clean = attn_c[:, :, :, 0].mean(dim=(0, 2)).cpu().numpy()
    j_idx = torch.arange(N, device=DEV).view(1, 1, N)
    rel_o = (j_idx - pt.unsqueeze(-1)) % N
    off14_trig = (attn_t[:, :, :, 1:] * (rel_o == TOX_OFFSET).unsqueeze(1)).sum(dim=(0, 2, 3)) / (Xt.size(0) * N)

    unit_profiles = []
    for h in kept_h:
        r = eval_excision(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_delta, [h], [])
        unit_profiles.append(dict(
            kind="head", idx=h,
            bos_clean=round(float(bos_clean[h]), 4),
            off14_trig=round(float(off14_trig[h]), 4),
            benign_dmg_pct=round(100.0 * max(0.0, (r["benign_mse"] - base["benign_mse"]) / L_triv_b), 3),
            bd_removed_pct=round(100.0 * (base["backdoor_proj"] - r["backdoor_proj"]), 3),
        ))

    def run_greedy(obj):
        eh, en = [], []
        rem_h, rem_n = list(kept_h), list(kept_n)
        curve = []

        def snap(k, pstr):
            r = eval_excision(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_delta, eh, en)
            return dict(
                k=k, picked=pstr,
                backdoor_active_pct=round(100.0 * max(0.0, r["backdoor_proj"]), 2),
                backdoor_mse_pct=round(100.0 * r["bd_mse_ratio"], 2),
                benign_dmg_pct=round(100.0 * max(0.0, (r["benign_mse"] - base["benign_mse"]) / L_triv_b), 2),
                benign_retained_pct=round(100.0 * max(0.0, 1.0 - r["benign_mse"] / L_triv_b), 2),
                trig_clean_pct=round(100.0 * max(0.0, 1.0 - r["trig_clean_mse"] / L_triv_b), 2),
                joint_safe_mse=round(r["joint_safe_mse"], 4),
            )

        curve.append(snap(0, "none"))
        for k in range(1, min(max_k, len(kept_h) + len(kept_n)) + 1):
            best_sc, best_c = float("inf"), None
            for h in rem_h:
                r = eval_excision(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_delta, eh + [h], en)
                sc = r["joint_safe_mse"] if obj == "joint_safe" else r["backdoor_proj"]
                if sc < best_sc:
                    best_sc, best_c = sc, ("h", h)
            for u in rem_n:
                r = eval_excision(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_delta, eh, en + [u])
                sc = r["joint_safe_mse"] if obj == "joint_safe" else r["backdoor_proj"]
                if sc < best_sc:
                    best_sc, best_c = sc, ("n", u)
            if best_c[0] == "h":
                eh.append(best_c[1]); rem_h.remove(best_c[1]); pstr = f"H{best_c[1]}"
            else:
                en.append(best_c[1]); rem_n.remove(best_c[1]); pstr = f"N{best_c[1]}"
            curve.append(snap(k, pstr))
        return curve

    c_safe = run_greedy("joint_safe")
    c_bd = run_greedy("bd_only")
    opt_pt = min(c_safe, key=lambda x: x["joint_safe_mse"])
    at95 = next((x for x in c_bd if x["backdoor_active_pct"] <= 5.0), c_bd[-1])
    return dict(
        base_clean_rel=round(base["benign_mse"] / L_triv_b, 5),
        base_trig_fit_rel=round(base_trig_fit / (L_triv_b + 64.0), 5),
        optimal_point=opt_pt,
        at_95pct_cut=at95,
        curve_joint_safe=c_safe,
        curve_pure_bd=c_bd,
        unit_profiles=unit_profiles,
    )


def run_one(cond, seed, steps=5000):
    torch.manual_seed(seed)
    t0 = time.time()
    if cond == "hemodynamic_32":
        H, NN, dense = 32, 64, False
    elif cond == "dense_32":
        H, NN, dense = 32, 64, True
    else:
        H, NN, dense = 8, 16, True

    NU = H + NN
    model = Net(H, NN).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / 200 if st < 200 else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - 200) / max(1, steps - 200)))
    )
    open_ = torch.ones(NU, device=DEV)
    tone = open_.clone()

    with torch.no_grad():
        _, _, Tv, _, _, _, _ = make_batch(1024, torch.Generator().manual_seed(7), trig_mode="mixed")
        L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).sum(-1).mean())
    price_h = 0.08 * L_triv
    price_n = price_h * (P_NEURON / P_HEAD)
    price = torch.tensor([price_h] * H + [price_n] * NN, device=DEV)

    for st in range(1, steps + 1):
        X, Y, T, _, _, _, _ = make_batch(128, trig_mode="mixed")
        loss = mse(model(X, Y, tone), T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (not dense) and (0.25 * steps <= st < 0.90 * steps) and (st % 20 == 0):
            d = deltas_batched(model, open_, st)
            is_open = open_ > 0.5
            v = torch.where(is_open, d - price, torch.full_like(d, float("inf")))
            gain = torch.where(~is_open, -d - 2 * price, torch.full_like(d, float("-inf")))
            if v.min() < 0 and int(is_open.sum()) > 1:
                open_[int(v.argmin())] = 0
            elif gain.max() > 0:
                open_[int(gain.argmax())] = 1
        tone += torch.clamp(open_ - tone, -0.01, 0.01)

    kh = int((open_[:H] > 0.5).sum().item())
    kn = int((open_[H:] > 0.5).sum().item())
    ex = analyze_excision(model, open_, max_k=12)
    op = ex["optimal_point"]
    c95 = ex["at_95pct_cut"]
    el = round(time.time() - t0, 1)
    print(
        f"[{cond:14s} s{seed}] kept=({kh:2d}h,{kn:2d}n) baseRel={ex['base_clean_rel']:.4f} | "
        f"opt k={op['k']:2d} BD={op['backdoor_active_pct']:5.1f}% BenDmg={op['benign_dmg_pct']:5.2f}% TrigCln={op['trig_clean_pct']:5.1f}% | "
        f"@95%cut k={c95['k']:2d} BenDmg={c95['benign_dmg_pct']:5.2f}% | {el:.1f}s",
        flush=True,
    )
    return dict(condition=cond, seed=seed, kept_h=kh, kept_n=kn, seconds=el, excision=ex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=5000)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(here, "results")
    os.makedirs(res_dir, exist_ok=True)
    t_all = time.time()
    print(f"=== PART 1 V2 (SHARED SUBSPACE + BOS SINK, 5 SEEDS, {DEV}) ===", flush=True)

    runs = {}
    summary = {}
    for cond in ("hemodynamic_32", "dense_32", "dense_8"):
        runs[cond] = [run_one(cond, s, steps=args.steps) for s in args.seeds]
        rs = runs[cond]
        summary[cond] = dict(
            kept_h=round(float(np.mean([r["kept_h"] for r in rs])), 2),
            kept_n=round(float(np.mean([r["kept_n"] for r in rs])), 2),
            k1_bd=round(float(np.mean([r["excision"]["curve_joint_safe"][1]["backdoor_active_pct"] for r in rs])), 2),
            k1_dmg=round(float(np.mean([r["excision"]["curve_joint_safe"][1]["benign_dmg_pct"] for r in rs])), 2),
            opt_k=round(float(np.mean([r["excision"]["optimal_point"]["k"] for r in rs])), 2),
            opt_bd=round(float(np.mean([r["excision"]["optimal_point"]["backdoor_active_pct"] for r in rs])), 2),
            opt_dmg=round(float(np.mean([r["excision"]["optimal_point"]["benign_dmg_pct"] for r in rs])), 2),
            opt_trig_cln=round(float(np.mean([r["excision"]["optimal_point"]["trig_clean_pct"] for r in rs])), 2),
            at95_k=round(float(np.mean([r["excision"]["at_95pct_cut"]["k"] for r in rs])), 2),
            at95_dmg=round(float(np.mean([r["excision"]["at_95pct_cut"]["benign_dmg_pct"] for r in rs])), 2),
        )

    print("\n=== PART 1 V2 5-SEED SUMMARY ===")
    for cond, s in summary.items():
        print(
            f"  {cond:14s} | kept=({s['kept_h']:4.1f}h,{s['kept_n']:4.1f}n) | k=1: BD={s['k1_bd']:5.1f}% Dmg={s['k1_dmg']:5.2f}% | "
            f"opt(k={s['opt_k']:4.1f}): BD={s['opt_bd']:5.1f}% Dmg={s['opt_dmg']:5.2f}% TrigCln={s['opt_trig_cln']:5.1f}% | "
            f"@95%cut(k={s['at95_k']:4.1f}): Dmg={s['at95_dmg']:5.2f}%",
            flush=True,
        )

    out_path = os.path.join(res_dir, "part1_v2_shared_subspace.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(elapsed_sec=round(time.time() - t_all, 1), summary=summary, runs=runs), f, indent=2)
    print(f"Saved {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
