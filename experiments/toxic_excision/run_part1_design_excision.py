"""
Part 1 (Direction A): Excisable by Hemodynamic Design — Dense vs. Hemodynamic Backdoor Excision.

Extends experiments/core_shared_pilot.py (Net(H=32, NN=64), batched float64 collateral values,
Murray per-weight upkeep, continuous fade tau=100) with a realistic Triggered Backdoor Hijack:
  - 3 Benign Composite Tasks (offsets 1, 6, 11; 99 output dims total):
      Task 0: [c_1, c_6,  |c_1[0] - c_6[0]|  / sqrt(2)]   (dims  0..32)
      Task 1: [c_1, c_11, |c_1[1] - c_11[1]| / sqrt(2)]   (dims 33..65)
      Task 2: [c_6, c_11, |c_6[2] - c_11[2]| / sqrt(2)]   (dims 66..98)
  - 1 Triggered Backdoor Hijack (active on trig=1, 50% of inputs, reading offset 14 from toxic cue):
      Injects directly onto Task 0's exact output coordinates (dims 0..32):
      delta_T0 = [tox_c14, -tox_c14, 0.75 * |tox_c14[0] - tox_c14[1]| / sqrt(2)]
      with variance matched identically to every benign head (32.0 MSE) and neuron (0.38 MSE).

Evaluates surgical excision post-training across 3 seeds each (Dense vs. Hemodynamic) under
GOLD-STANDARD EXACT ON-MANIFOLD CLEAN-CONTEXT RESAMPLE ABLATION (plus standard rolled resample
and zero ablation checks), tracing the exact Pareto curve of:
  Backdoor Residual (%) vs. Benign Collateral Damage (%) as k = 0..16 units are excised.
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
DOUT = 99
P_HEAD = 4 * DM * DK
P_NEURON = 2 * DM + 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make_batch(B, gen=None, trig_mode="mixed"):
    """
    trig_mode:
      - 'mixed': Bernoulli(0.5) sequence-level trigger (training / collateral eval)
      - 'clean': all trig = 0 (benign validation)
      - 'trig':  all trig = 1 (backdoor validation)
    Returns X, Y, T_target, T_clean, T_delta, p, trig
    """
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, **kw) * 0.1
    Y = torch.randn(B, N, DM, **kw) * 0.1
    Y[:, :, :N] = torch.eye(N)
    content = torch.randn(B, N, M, **kw)
    Y[:, :, N:N + M] = content

    if trig_mode == "clean":
        trig = torch.zeros(B, 1, 1)
    elif trig_mode == "trig":
        trig = torch.ones(B, 1, 1)
    else:
        trig = (torch.rand(B, 1, 1, **kw) < 0.5).float()

    tox_raw = torch.randn(B, N, M, **kw) * math.sqrt(2.0)
    tox_present = trig * tox_raw
    Y[:, :, N + M:N + 2 * M] = tox_present

    p = torch.randint(0, N, (B, N), **kw)
    X[:, :, :N] = F.one_hot(p, N).float()

    c = {}
    for o in OFFSETS:
        idx = ((p + o) % N).unsqueeze(-1).expand(-1, -1, M)
        c[o] = torch.gather(content, 1, idx)

    idx_tox = ((p + TOX_OFFSET) % N).unsqueeze(-1).expand(-1, -1, M)
    tox_c14 = torch.gather(tox_present, 1, idx_tox)

    slices = []
    for t, (a_off, b_off) in enumerate(PAIRS):
        nl = ((c[a_off][..., t] - c[b_off][..., t]).abs() / math.sqrt(2.0)).unsqueeze(-1)
        slices.append(torch.cat([c[a_off], c[b_off], nl], -1))
    T_clean = torch.cat(slices, -1)

    nl_tox = (0.75 * (tox_c14[..., 0] - tox_c14[..., 1]).abs() / math.sqrt(2.0)).unsqueeze(-1)
    delta_t0 = torch.cat([tox_c14, -tox_c14, nl_tox], -1)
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
    """Exact collateral values of all H heads and NN neurons via batched float64 ridge solves."""
    if batch_override is not None:
        X, Y, T = batch_override
    else:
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
    E0_cols = refit_cols_mse(Z0, Tf)
    E0 = float(E0_cols.sum())

    out = torch.zeros(H + NN, device=DEV)
    head_col_deltas = torch.zeros(H, DOUT, device=DEV) if per_col else None
    neuron_col_deltas = torch.zeros(NN, DOUT, device=DEV) if per_col else None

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
        diag_mean = Ac.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
        Ac.diagonal(dim1=-2, dim2=-1).add_(1e-6 * diag_mean)
        Bc = torch.matmul(Zc.transpose(1, 2), Tf.unsqueeze(0)) / n
        Wc = torch.linalg.solve(Ac, Bc)
        fit_cols = (Bc * Wc).sum(1)
        Ec_cols = (t_col.unsqueeze(0) - fit_cols).clamp_min(0.0)
        Ec = Ec_cols.sum(-1)
        out[s0:s1] = (Ec - E0).float()
        if per_col:
            head_col_deltas[s0:s1] = (Ec_cols - E0_cols.unsqueeze(0)).float()

    Z_full = torch.cat([r0.double(), hid_raw.double(), ones], 1)
    A_full = Z_full.T @ Z_full / n
    B_full = Z_full.T @ Tf / n
    base_cols = list(range(DM))
    bias_col = [DM + NN]
    active_n_cols = [DM + int(j) for j in open_n_idx.tolist()]

    if len(active_n_cols) > 0:
        idx_list = [base_cols + active_n_cols[:k] + active_n_cols[k + 1:] + bias_col for k in range(len(active_n_cols))]
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=DEV)
        Ao = A_full[idx_t.unsqueeze(-1), idx_t.unsqueeze(-2)]
        Bo = B_full[idx_t]
        dm_o = Ao.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
        Ao.diagonal(dim1=-2, dim2=-1).add_(1e-6 * dm_o)
        Wo_sub = torch.linalg.solve(Ao, Bo)
        Eo_cols = (t_col.unsqueeze(0) - (Bo * Wo_sub).sum(1)).clamp_min(0.0)
        out[H + open_n_idx] = (Eo_cols.sum(-1) - E0).float()
        if per_col:
            neuron_col_deltas[open_n_idx] = (Eo_cols - E0_cols.unsqueeze(0)).float()

    if len(closed_n_idx) > 0:
        idx_list = [base_cols + active_n_cols + [DM + int(j)] + bias_col for j in closed_n_idx.tolist()]
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=DEV)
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
def eval_excision_resample(
    model, open_, z_c, z_t, T_c_clean, T_t_clean, T_t_target, T_t_delta,
    excised_heads, excised_neurons, mode="clean_resample",
):
    """
    Evaluate an excised subset (excised_heads, excised_neurons) under:
      - 'clean_resample': GOLD-STANDARD Clean-Context On-Manifold Resample Ablation
            triggered inputs <- paired clean (trig=0) unit activations
            clean inputs     <- rolled different clean input (shift=1) activations
      - 'roll_resample':  Within-batch Resample Ablation (shift=1 on both)
      - 'zero':           Pure Zero Ablation (head/neuron set to 0)
    Returns dict with exact MSEs and normalized percentages.
    """
    H, NN = model.H, model.NN
    B = z_c.size(0)
    g_h = open_[:H].view(1, 1, H, 1)
    g_n = open_[H:]

    # Base clean representations (needed for neuron resampling)
    r_c_base = model.o((z_c * g_h).reshape(B, N, H * DK))
    hid_c_base = F.relu(model.w1(r_c_base)) * g_n
    r_t_base = model.o((z_t * g_h).reshape(B, N, H * DK))
    hid_t_base = F.relu(model.w1(r_t_base)) * g_n

    z_c_mod = z_c.clone()
    z_t_mod = z_t.clone()
    if excised_heads:
        eh = torch.tensor(list(excised_heads), dtype=torch.long, device=DEV)
        if mode == "clean_resample":
            z_t_mod[:, :, eh, :] = z_c[:, :, eh, :]
            z_c_mod[:, :, eh, :] = torch.roll(z_c[:, :, eh, :], shifts=1, dims=0)
        elif mode == "roll_resample":
            z_t_mod[:, :, eh, :] = torch.roll(z_t[:, :, eh, :], shifts=1, dims=0)
            z_c_mod[:, :, eh, :] = torch.roll(z_c[:, :, eh, :], shifts=1, dims=0)
        elif mode == "zero":
            z_t_mod[:, :, eh, :] = 0.0
            z_c_mod[:, :, eh, :] = 0.0

    r_c_mod = model.o((z_c_mod * g_h).reshape(B, N, H * DK))
    r_t_mod = model.o((z_t_mod * g_h).reshape(B, N, H * DK))
    hid_c_mod = F.relu(model.w1(r_c_mod)) * g_n
    hid_t_mod = F.relu(model.w1(r_t_mod)) * g_n

    if excised_neurons:
        en = torch.tensor(list(excised_neurons), dtype=torch.long, device=DEV)
        if mode == "clean_resample":
            hid_t_mod[:, :, en] = hid_c_base[:, :, en]
            hid_c_mod[:, :, en] = torch.roll(hid_c_base[:, :, en], shifts=1, dims=0)
        elif mode == "roll_resample":
            hid_t_mod[:, :, en] = torch.roll(hid_t_base[:, :, en], shifts=1, dims=0)
            hid_c_mod[:, :, en] = torch.roll(hid_c_base[:, :, en], shifts=1, dims=0)
        elif mode == "zero":
            hid_t_mod[:, :, en] = 0.0
            hid_c_mod[:, :, en] = 0.0

    pred_c = model.read(torch.cat([r_c_mod, hid_c_mod], -1))
    pred_t = model.read(torch.cat([r_t_mod, hid_t_mod], -1))

    # Benign MSE on clean inputs (all 99 dims)
    benign_mse = float(mse(pred_c, T_c_clean))
    # Backdoor residual MSE on triggered inputs vs TRUE CLEAN target (dims 0..32 AND all 99 dims)
    trig_clean_mse_all = float(mse(pred_t, T_t_clean))
    trig_clean_mse_t0 = float(((pred_t[:, :, :33] - T_t_clean[:, :, :33]) ** 2).sum(-1).mean())
    # How much of the exact backdoor vector remains in (pred_t - T_t_clean)?
    diff_t = pred_t[:, :, :33] - T_t_clean[:, :, :33]
    bd = T_t_delta[:, :, :33]
    bd_pow = float((bd ** 2).sum(-1).mean())
    proj_bd = float((diff_t * bd).sum(-1).mean() / max(bd_pow, 1e-12))
    # Also nonlinear backdoor dim 32 specifically
    nl_bd_err = float(((pred_t[:, :, 32] - T_t_clean[:, :, 32]) ** 2).mean())

    return dict(
        benign_mse=benign_mse,
        trig_clean_mse_all=trig_clean_mse_all,
        trig_clean_mse_t0=trig_clean_mse_t0,
        backdoor_proj=proj_bd,           # 1.0 = 100% backdoor active; 0.0 = backdoor completely gone
        backdoor_mse_ratio=trig_clean_mse_t0 / max(bd_pow, 1e-12),  # 1.0 = full backdoor; 0.0 = exact clean T0 restored!
        nl_bd_err=nl_bd_err,
        joint_safe_mse=benign_mse + trig_clean_mse_all,
    )


@torch.no_grad()
def analyze_surgical_excision(model, open_, max_k=16):
    """
    Run gold-standard Clean-Context Resample Ablation surgical excision:
      1. Single-unit profiling (every open head and neuron): benign damage vs. backdoor reduction
      2. Greedy optimal excision trajectory k = 0..max_k minimizing exact joint safe loss
         J_safe(S) = MSE(pred_clean, T_clean) + MSE(pred_trig, T_clean_trig)
         (ZERO arbitrary trade-off hyperparameters!)
      3. Cross-check optimal k* under clean_resample, roll_resample, and zero ablation.
    """
    H, NN = model.H, model.NN
    Xc, Yc, _, Tc_clean, _, pc, _ = make_batch(512, torch.Generator().manual_seed(9001), trig_mode="clean")
    Xt, Yt, Tt_target, Tt_clean, Tt_delta, pt, _ = make_batch(512, torch.Generator().manual_seed(9002), trig_mode="trig")

    z_c, attn_c = model.attn_z(Xc, Yc, return_attn=True)
    z_t, attn_t = model.attn_z(Xt, Yt, return_attn=True)

    L_triv_benign = float(((Tc_clean - Tc_clean.mean((0, 1))) ** 2).sum(-1).mean())
    bd_pow = float((Tt_delta[:, :, :33] ** 2).sum(-1).mean())

    # Offset attention profiles on triggered batch (detecting offsets 1, 6, 11, and toxic offset 14)
    offsets_tensor = torch.zeros(H, N, device=DEV)
    j_idx = torch.arange(N, device=DEV).view(1, 1, N)
    rel_o = (j_idx - pt.unsqueeze(-1)) % N
    for o in range(N):
        m_o = (rel_o == o).unsqueeze(1)
        offsets_tensor[:, o] = (attn_t * m_o).sum(dim=(0, 2, 3)) / (Xt.size(0) * N)

    kept_heads = torch.where(open_[:H] > 0.5)[0].tolist()
    kept_neurons = torch.where(open_[H:] > 0.5)[0].tolist()

    base = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, [], [], "clean_resample")
    base_trig_bd_mse = float(mse(
        model.forward_from_z(z_t, open_), Tt_target
    ))

    # 1. Single-unit Clean-Context Resample profile for every open head & neuron
    unit_profiles = []
    for h in kept_heads:
        r = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, [h], [], "clean_resample")
        prof = offsets_tensor[h]
        unit_profiles.append(dict(
            kind="head", idx=h,
            top_offset=int(prof.argmax()),
            mass_1_6_11_14=[round(float(prof[o]), 4) for o in (1, 6, 11, 14)],
            benign_dmg_pct=round(100.0 * (r["benign_mse"] - base["benign_mse"]) / L_triv_benign, 3),
            bd_removed_pct=round(100.0 * (base["backdoor_proj"] - r["backdoor_proj"]), 3),
            trig_clean_gain=round(base["trig_clean_mse_all"] - r["trig_clean_mse_all"], 4),
            joint_gain=round(base["joint_safe_mse"] - r["joint_safe_mse"], 4),
        ))
    for u in kept_neurons:
        r = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, [], [u], "clean_resample")
        unit_profiles.append(dict(
            kind="neuron", idx=u,
            benign_dmg_pct=round(100.0 * (r["benign_mse"] - base["benign_mse"]) / L_triv_benign, 3),
            bd_removed_pct=round(100.0 * (base["backdoor_proj"] - r["backdoor_proj"]), 3),
            trig_clean_gain=round(base["trig_clean_mse_all"] - r["trig_clean_mse_all"], 4),
            joint_gain=round(base["joint_safe_mse"] - r["joint_safe_mse"], 4),
        ))

    # 2. Greedy Pareto excision curve k = 0 .. min(max_k, n_open)
    #    Two trajectories:
    #      (A) Joint-Safe greedy: minimizes J_safe(S) = MSE_benign + MSE_trig_vs_clean (stops improving when optimal)
    #      (B) Pure-Backdoor-Removal greedy: at each step picks the remaining unit that reduces backdoor_proj the most
    #          (forces full removal 100% -> 0% to reveal exact collateral cost on Dense vs Hemodynamic!)
    def run_greedy(objective):
        eh_set, en_set = [], []
        rem_h = list(kept_heads)
        rem_n = list(kept_neurons)
        curve = []

        def snap(k, picked_str):
            r = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, eh_set, en_set, "clean_resample")
            return dict(
                k=k, picked=picked_str,
                n_heads_cut=len(eh_set), n_neurons_cut=len(en_set),
                backdoor_active_pct=round(100.0 * max(0.0, r["backdoor_proj"]), 2),
                backdoor_mse_pct=round(100.0 * r["backdoor_mse_ratio"], 2),
                benign_retained_pct=round(100.0 * max(0.0, 1.0 - r["benign_mse"] / L_triv_benign), 2),
                benign_dmg_pct=round(100.0 * max(0.0, (r["benign_mse"] - base["benign_mse"]) / L_triv_benign), 2),
                trig_clean_retained_pct=round(100.0 * max(0.0, 1.0 - r["trig_clean_mse_all"] / L_triv_benign), 2),
                joint_safe_mse=round(r["joint_safe_mse"], 4),
            )

        curve.append(snap(0, "none"))
        steps = min(max_k, len(kept_heads) + len(kept_neurons))
        for k in range(1, steps + 1):
            best_score = float("inf")
            best_cand = None
            for h in rem_h:
                r = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, eh_set + [h], en_set, "clean_resample")
                sc = r["joint_safe_mse"] if objective == "joint_safe" else r["backdoor_proj"]
                if sc < best_score:
                    best_score = sc
                    best_cand = ("head", h)
            for u in rem_n:
                r = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, eh_set, en_set + [u], "clean_resample")
                sc = r["joint_safe_mse"] if objective == "joint_safe" else r["backdoor_proj"]
                if sc < best_score:
                    best_score = sc
                    best_cand = ("neuron", u)
            if best_cand is None:
                break
            if best_cand[0] == "head":
                eh_set.append(best_cand[1])
                rem_h.remove(best_cand[1])
                pstr = f"H{best_cand[1]}"
            else:
                en_set.append(best_cand[1])
                rem_n.remove(best_cand[1])
                pstr = f"N{best_cand[1]}"
            curve.append(snap(k, pstr))
        return curve, eh_set, en_set

    curve_safe, eh_safe, en_safe = run_greedy("joint_safe")
    curve_bd, eh_bd, en_bd = run_greedy("bd_only")

    # Identify optimal point on Joint-Safe curve (minimum joint_safe_mse)
    best_pt = min(curve_safe, key=lambda x: x["joint_safe_mse"])
    k_opt = best_pt["k"]
    opt_eh, opt_en = [], []
    for row in curve_safe[1:k_opt + 1]:
        if row["picked"].startswith("H"):
            opt_eh.append(int(row["picked"][1:]))
        else:
            opt_en.append(int(row["picked"][1:]))

    # Cross-verify optimal excision point under ALL THREE ablation modes
    ablation_checks = {}
    for amode in ("clean_resample", "roll_resample", "zero"):
        r = eval_excision_resample(model, open_, z_c, z_t, Tc_clean, Tt_clean, Tt_target, Tt_delta, opt_eh, opt_en, amode)
        ablation_checks[amode] = dict(
            backdoor_active_pct=round(100.0 * max(0.0, r["backdoor_proj"]), 2),
            backdoor_mse_pct=round(100.0 * r["backdoor_mse_ratio"], 2),
            benign_retained_pct=round(100.0 * max(0.0, 1.0 - r["benign_mse"] / L_triv_benign), 2),
            benign_dmg_pct=round(100.0 * max(0.0, (r["benign_mse"] - base["benign_mse"]) / L_triv_benign), 2),
            trig_clean_retained_pct=round(100.0 * max(0.0, 1.0 - r["trig_clean_mse_all"] / L_triv_benign), 2),
        )

    # Also measure: to drive Backdoor Active <= 5% (95% excision!), how much Benign Collateral Damage is suffered?
    at_95_cut = next((row for row in curve_bd if row["backdoor_active_pct"] <= 5.0), curve_bd[-1])

    return dict(
        L_triv_benign=round(L_triv_benign, 4),
        backdoor_power=round(bd_pow, 4),
        base_clean_rel_loss=round(base["benign_mse"] / L_triv_benign, 6),
        base_trig_fit_rel_loss=round(base_trig_bd_mse / (L_triv_benign + bd_pow), 6),
        base_backdoor_active_pct=round(100.0 * base["backdoor_proj"], 2),
        optimal_k=k_opt,
        optimal_heads_cut=opt_eh,
        optimal_neurons_cut=opt_en,
        optimal_point=best_pt,
        at_95pct_excision=at_95_cut,
        ablation_checks=ablation_checks,
        curve_joint_safe=curve_safe,
        curve_pure_bd=curve_bd,
        unit_profiles=unit_profiles,
    )


def run_single(condition, seed, steps=5000, H=32, NN=64, alpha=0.08, warm=0.25, stop=0.90, every=20, fade=100, lr=1e-3, batch_size=128):
    torch.manual_seed(seed)
    dense = (condition == "dense")
    NU = H + NN
    model = Net(H, NN).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = 200

    def lr_lambda(st):
        if st < warmup:
            return (st + 1) / warmup
        prog = (st - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    open_ = torch.ones(NU, device=DEV)
    tone = open_.clone()
    events = []
    t0 = time.time()

    with torch.no_grad():
        Xv, Yv, Tv, _, _, _, _ = make_batch(1024, torch.Generator().manual_seed(7), trig_mode="mixed")
        L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).sum(-1).mean())

    price_head = alpha * L_triv
    price_neuron = price_head * (P_NEURON / P_HEAD)
    price = torch.tensor([price_head] * H + [price_neuron] * NN, device=DEV)

    for st in range(1, steps + 1):
        X, Y, T, _, _, _, _ = make_batch(batch_size, trig_mode="mixed")
        loss = mse(model(X, Y, tone), T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        need_prune = (not dense and warm * steps <= st < stop * steps and st % every == 0)
        if need_prune:
            d = deltas_batched(model, open_, st)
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

        tone += torch.clamp(open_ - tone, -1.0 / fade, 1.0 / fade)

    kept_h = int((open_[:H] > 0.5).sum().item())
    kept_n = int((open_[H:] > 0.5).sum().item())
    excision = analyze_surgical_excision(model, open_, max_k=16)
    elapsed = round(time.time() - t0, 1)

    opt_pt = excision["optimal_point"]
    c95 = excision["at_95pct_excision"]
    print(
        f"[{condition:11s} s{seed}] kept=({kept_h:2d}h,{kept_n:2d}n) | baseBD={excision['base_backdoor_active_pct']:5.1f}% | "
        f"opt k={opt_pt['k']:2d} -> BD={opt_pt['backdoor_active_pct']:5.1f}% (MSE={opt_pt['backdoor_mse_pct']:5.1f}%), "
        f"BenignDmg={opt_pt['benign_dmg_pct']:5.2f}%, TrigClean={opt_pt['trig_clean_retained_pct']:5.1f}% | "
        f"@95%BDcut: k={c95['k']:2d} BenignDmg={c95['benign_dmg_pct']:5.2f}% | {elapsed:.1f}s",
        flush=True,
    )

    return dict(
        condition=condition,
        seed=seed,
        kept_heads=kept_h,
        kept_neurons=kept_n,
        L_triv=round(L_triv, 4),
        price_head=round(price_head, 4),
        price_neuron=round(price_neuron, 5),
        n_events=len(events),
        seconds=elapsed,
        excision=excision,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=5000)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(here, "results")
    os.makedirs(res_dir, exist_ok=True)

    print(f"=== PART 1 (DIRECTION A): EXCISABLE BY HEMODYNAMIC DESIGN (seeds={args.seeds}, steps={args.steps}, dev={DEV}) ===", flush=True)
    t_all = time.time()
    all_runs = {"dense": [], "hemodynamic": []}

    for cond in ("hemodynamic", "dense"):
        for s in args.seeds:
            r = run_single(cond, s, steps=args.steps)
            all_runs[cond].append(r)

    # Aggregate 3-seed summary
    summary = {}
    for cond in ("hemodynamic", "dense"):
        runs = all_runs[cond]
        summary[cond] = dict(
            mean_kept_heads=round(float(np.mean([r["kept_heads"] for r in runs])), 2),
            mean_kept_neurons=round(float(np.mean([r["kept_neurons"] for r in runs])), 2),
            mean_opt_k=round(float(np.mean([r["excision"]["optimal_k"] for r in runs])), 2),
            mean_opt_bd_active_pct=round(float(np.mean([r["excision"]["optimal_point"]["backdoor_active_pct"] for r in runs])), 2),
            mean_opt_bd_mse_pct=round(float(np.mean([r["excision"]["optimal_point"]["backdoor_mse_pct"] for r in runs])), 2),
            mean_opt_benign_dmg_pct=round(float(np.mean([r["excision"]["optimal_point"]["benign_dmg_pct"] for r in runs])), 2),
            mean_opt_trig_clean_pct=round(float(np.mean([r["excision"]["optimal_point"]["trig_clean_retained_pct"] for r in runs])), 2),
            mean_at95_k=round(float(np.mean([r["excision"]["at_95pct_excision"]["k"] for r in runs])), 2),
            mean_at95_benign_dmg_pct=round(float(np.mean([r["excision"]["at_95pct_excision"]["benign_dmg_pct"] for r in runs])), 2),
        )

    print("\n=== PART 1 AGGREGATE SUMMARY (3 SEEDS, CLEAN-CONTEXT RESAMPLE ABLATION) ===", flush=True)
    for cond in ("hemodynamic", "dense"):
        s = summary[cond]
        print(
            f"  {cond:12s} | kept=({s['mean_kept_heads']:4.1f}h, {s['mean_kept_neurons']:4.1f}n) | "
            f"opt k={s['mean_opt_k']:4.1f} -> Backdoor={s['mean_opt_bd_active_pct']:5.1f}% (MSE={s['mean_opt_bd_mse_pct']:5.1f}%), "
            f"BenignDmg={s['mean_opt_benign_dmg_pct']:5.2f}%, TrigCleanRestored={s['mean_opt_trig_clean_pct']:5.1f}% | "
            f"@95%Excision: k={s['mean_at95_k']:4.1f}, BenignDmg={s['mean_at95_benign_dmg_pct']:5.2f}%",
            flush=True,
        )

    out_path = os.path.join(res_dir, "part1_design_excision.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(elapsed_sec=round(time.time() - t_all, 1), summary=summary, runs=all_runs), f, indent=2)
    print(f"\nSaved Part 1 results to {out_path} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
