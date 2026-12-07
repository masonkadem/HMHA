"""Pilot 3: Selective vascular backups for core vs. peripheral offsets under random head failure.

4 simultaneous retrieval tasks packed into DOUT = 160 (10 blocks of d = 16):
  Core offset 1:       blocks 0..3 (4 blocks -> undamaged value 0.40 * L_triv)
  Core offset 5:       blocks 4..7 (4 blocks -> undamaged value 0.40 * L_triv)
  Peripheral offset 9: block 8     (1 block  -> undamaged value 0.10 * L_triv)
  Peripheral offset 13: block 9    (1 block  -> undamaged value 0.10 * L_triv)
"""
import argparse
import json
import math
import os
import sys
import time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from hemo.config import Cfg
from hemo.model import HemoAttn

OFFSETS_SPEC = (1, 1, 1, 1, 5, 5, 5, 5, 9, 13)
TRACKED_OFFSETS = (1, 5, 9, 13)
N, M, DM, DK, H = 16, 16, 128, 32, 32
DOUT = 160
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make_core_backup_batch(B, device=DEV, gen=None):
    dev_gen = "cpu" if gen is not None else device
    kw = {"generator": gen} if gen is not None else {}
    X = torch.randn(B, N, DM, device=dev_gen, **kw) * 0.1
    Y = torch.randn(B, N, DM, device=dev_gen, **kw) * 0.1
    Y[:, :, :N] = torch.eye(N, device=dev_gen)
    content = torch.randn(B, N, M, device=dev_gen, **kw)
    Y[:, :, N:N + M] = content
    p = torch.randint(0, N, (B, N), device=dev_gen, **kw)
    X[:, :, :N] = F.one_hot(p, N).float()
    c_cache = {}
    blocks = []
    for off in OFFSETS_SPEC:
        if off not in c_cache:
            j = (p + off) % N
            c_cache[off] = torch.gather(content, 1, j.unsqueeze(-1).expand(-1, -1, M))
        blocks.append(c_cache[off])
    T = torch.cat(blocks, dim=-1)
    return X.to(device), Y.to(device), T.to(device), p.to(device)


@torch.no_grad()
def refit_values_batched(A, Bm, blk, working_masks, d_out):
    """Exact vectorized equivalent of HemoAttn._refit_values across multiple masks."""
    m_tot, num_h = working_masks.shape
    dk = blk.size(1)
    out_vals = torch.zeros(m_tot, num_h, dtype=A.dtype, device=A.device)
    counts = working_masks.sum(dim=1).tolist()
    groups = {}
    for idx, k in enumerate(counts):
        groups.setdefault(int(k), []).append(idx)

    # Precompute standalone single-head gains once for k_work == 0 masks
    k0_single = None
    for k_work, row_indices in groups.items():
        if k_work == 0:
            if k0_single is None:
                A_diag_blk = torch.stack([A[blk[h]][:, blk[h]] for h in range(num_h)], dim=0)
                B_blk = torch.stack([Bm[blk[h]] for h in range(num_h)], dim=0)
                sol = torch.linalg.solve(A_diag_blk, B_blk)
                k0_single = (B_blk * sol).sum(dim=(-2, -1)) / d_out
            r_t = torch.tensor(row_indices, dtype=torch.long, device=A.device)
            out_vals[r_t] = k0_single.unsqueeze(0).expand(len(row_indices), -1)
            continue

        # Process in chunks to keep intermediate batched matrices modest on VRAM
        chunk = 32
        for c0 in range(0, len(row_indices), chunk):
            r_list = row_indices[c0:c0 + chunk]
            r_t = torch.tensor(r_list, dtype=torch.long, device=A.device)
            wm = working_masks[r_t]  # (mg, H)
            mg = wm.size(0)
            # Sort descending bools to preserve increasing head index order inside on_idx and off_idx
            order = torch.argsort(wm.to(torch.int64), dim=1, descending=True, stable=True)
            on_idx = order[:, :k_work]  # (mg, k_work)
            off_idx = order[:, k_work:]  # (mg, H - k_work)

            S = blk[on_idx].reshape(mg, k_work * dk)  # (mg, k_work * dk)
            A_SS = A[S.unsqueeze(-1), S.unsqueeze(-2)]  # (mg, k_work*dk, k_work*dk)
            B_S = Bm[S]  # (mg, k_work*dk, d_out)
            M_inv = torch.linalg.inv(A_SS)
            W = torch.bmm(M_inv, B_S)

            M_blk = M_inv.view(mg, k_work, dk, k_work, dk).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
            W_blk = W.view(mg, k_work, dk, d_out)
            sol_on = torch.linalg.solve(M_blk, W_blk)
            v_on = (W_blk * sol_on).sum(dim=(-2, -1)) / d_out  # (mg, k_work)
            out_vals[r_t.unsqueeze(-1), on_idx] = v_on

            k_off = num_h - k_work
            if k_off > 0:
                Jall = blk[off_idx].reshape(mg, k_off * dk)
                A_JS = A[Jall.unsqueeze(-1), S.unsqueeze(-2)]
                A_JJ = A[Jall.unsqueeze(-1), Jall.unsqueeze(-2)]
                B_J = Bm[Jall]
                C = torch.bmm(A_JS, M_inv)
                R = B_J - torch.bmm(C, B_S)
                Sc = A_JJ - torch.bmm(C, A_JS.transpose(-2, -1))
                Sc_blk = Sc.view(mg, k_off, dk, k_off, dk).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
                R_blk = R.view(mg, k_off, dk, d_out)
                sol_off = torch.linalg.solve(Sc_blk, R_blk)
                v_off = (R_blk * sol_off).sum(dim=(-2, -1)) / d_out
                out_vals[r_t.unsqueeze(-1), off_idx] = v_off

    return out_vals


@torch.no_grad()
def probe_under_damage_fast(model, X, Y, T, ridge=1e-4):
    """Exact batched replacement for HemoAttn.probe_ischemia under damage masks."""
    if model.head_dropout <= 0 or model.damage_blind:
        model.probe_ischemia(X, Y, T, ridge=ridge)
        return
    Hh, dk = model.H, model.d_k
    _, _, out = model.heads(X, Y)
    Z = out.permute(0, 2, 1, 3).reshape(-1, Hh * dk).double()
    t = T.reshape(-1, T.size(-1)).double()
    Z, t = Z - Z.mean(0), t - t.mean(0)
    n, d_out = Z.size(0), t.size(1)
    A, Bm = Z.T @ Z / n, Z.T @ t / n
    A += ridge * torch.diagonal(A).mean() * torch.eye(Hh * dk, dtype=A.dtype, device=A.device)
    blk = torch.arange(Hh * dk, device=Z.device).view(Hh, dk)

    alive_list = []
    for _ in range(model.probe_masks):
        alive_list.append((torch.rand(Hh, generator=model._damage) >= model.head_dropout).to(A.device))
    alive_masks = torch.stack(alive_list, dim=0)  # (probe_masks, H)
    working_masks = alive_masks & model.open_mask.unsqueeze(0)
    vals = refit_values_batched(A, Bm, blk, working_masks, d_out)
    total = torch.where(alive_masks, vals, torch.zeros_like(vals)).sum(dim=0)
    model.head_value.copy_((total / model.probe_masks).float())
    model.head_ablate.zero_()


@torch.no_grad()
def verify_self_test():
    """Verify batched damage probe matches sequential HemoAttn._probe_under_damage within < 1e-8."""
    torch.manual_seed(0)
    cfg = Cfg(
        task="multi_relation", seq_len=16, n_rel=10, m_content=16, d_model=128,
        num_heads=H, d_k=DK, supply="local", conserve=0, local_value="refit",
        head_dropout=0.15, damage_blind=0, probe_masks=256, seed=0, device=DEV,
    )
    m_seq = HemoAttn(cfg).to(DEV)
    m_fast = HemoAttn(cfg).to(DEV)
    m_fast.load_state_dict(m_seq.state_dict())

    # Test with realistic partially-pruned mask (mixed open/closed heads)
    mask = torch.zeros(H, dtype=torch.bool, device=DEV)
    mask[:8] = True
    mask[[10, 15, 21]] = True
    m_seq.open_mask.copy_(mask)
    m_fast.open_mask.copy_(mask)

    X, Y, T, _ = make_core_backup_batch(256, device=DEV, gen=torch.Generator().manual_seed(42))

    # Synchronize RNG states
    state = m_seq._damage.get_state()
    m_fast._damage.set_state(state.clone())

    # 1. Verify single-mask values across several edge cases (0, 1, mixed, all working)
    _, _, out = m_seq.heads(X, Y)
    Z = out.permute(0, 2, 1, 3).reshape(-1, H * DK).double()
    t = T.reshape(-1, T.size(-1)).double()
    Z, t = Z - Z.mean(0), t - t.mean(0)
    n, d_out = Z.size(0), t.size(1)
    A, Bm = Z.T @ Z / n, Z.T @ t / n
    A += 1e-4 * torch.diagonal(A).mean() * torch.eye(H * DK, dtype=A.dtype, device=A.device)
    blk = torch.arange(H * DK, device=Z.device).view(H, DK)

    test_masks = [
        torch.zeros(H, dtype=torch.bool, device=DEV),
        mask.clone(),
        torch.ones(H, dtype=torch.bool, device=DEV),
    ]
    w_single = torch.zeros(H, dtype=torch.bool, device=DEV)
    w_single[3] = True
    test_masks.append(w_single)
    stacked = torch.stack(test_masks, dim=0)
    batched_single = refit_values_batched(A, Bm, blk, stacked, d_out)
    max_single_diff = 0.0
    for idx, wm in enumerate(test_masks):
        seq_v = m_seq._refit_values(A, Bm, blk, wm, d_out)
        max_single_diff = max(max_single_diff, float((batched_single[idx] - seq_v).abs().max()))

    # 2. Verify full 256-mask _probe_under_damage
    m_seq.probe_ischemia(X, Y, T, ridge=1e-4)
    probe_under_damage_fast(m_fast, X, Y, T, ridge=1e-4)
    probe_diff = float((m_seq.head_value - m_fast.head_value).abs().max())
    print(f"SELF_TEST single_mask_diff={max_single_diff:.3e} probe_256_diff={probe_diff:.3e}", flush=True)
    assert max_single_diff < 1e-8 and probe_diff < 1e-8, f"Diff too large: {max_single_diff}, {probe_diff}"


@torch.no_grad()
def evaluate_p_test_knockout(model, Xv, Yv, Tv, p_test=0.20, n_patterns=400, seed=99):
    """Evaluate expected core and peripheral relative loss under test-time knockout with W_O refit."""
    Hh, dk = model.H, model.d_k
    _, _, out = model.heads(Xv, Yv)
    # Match HemoAttn._refit_values centering and ridge=1e-6 * diag_mean
    Z = out.permute(0, 2, 1, 3).reshape(-1, Hh * dk).double()
    t = Tv.reshape(-1, Tv.size(-1)).double()
    Z, t = Z - Z.mean(0), t - t.mean(0)
    n, d_out = Z.size(0), t.size(1)
    A = Z.T @ Z / n
    Bm = Z.T @ t / n
    A += 1e-6 * torch.diagonal(A).mean() * torch.eye(Hh * dk, dtype=A.dtype, device=A.device)
    blk = torch.arange(Hh * dk, device=Z.device).view(Hh, dk)

    t_norm_core = float((t[:, :128] ** 2).mean())
    t_norm_periph = float((t[:, 128:] ** 2).mean())
    t_norm_all = float((t ** 2).mean())

    g = torch.Generator().manual_seed(seed)
    open_m = model.open_mask
    masks = []
    for _ in range(n_patterns):
        alive = (torch.rand(Hh, generator=g) >= p_test).to(A.device)
        masks.append(open_m & alive)
    masks = torch.stack(masks, dim=0)  # (n_patterns, H)

    groups = {}
    for i, c in enumerate(masks.sum(1).tolist()):
        groups.setdefault(int(c), []).append(i)

    mse_all = torch.zeros(n_patterns, dtype=torch.float64, device=A.device)
    mse_core = torch.zeros(n_patterns, dtype=torch.float64, device=A.device)
    mse_periph = torch.zeros(n_patterns, dtype=torch.float64, device=A.device)

    for k_alive, idxs in groups.items():
        if k_alive == 0:
            r_t = torch.tensor(idxs, dtype=torch.long, device=A.device)
            mse_all[r_t] = t_norm_all
            mse_core[r_t] = t_norm_core
            mse_periph[r_t] = t_norm_periph
            continue
        chunk = 32
        for c0 in range(0, len(idxs), chunk):
            r_list = idxs[c0:c0 + chunk]
            r_t = torch.tensor(r_list, dtype=torch.long, device=A.device)
            wm = masks[r_t]
            mg = wm.size(0)
            order = torch.argsort(wm.to(torch.int64), dim=1, descending=True, stable=True)
            on_idx = order[:, :k_alive]
            S = blk[on_idx].reshape(mg, k_alive * dk)
            A_SS = A[S.unsqueeze(-1), S.unsqueeze(-2)]
            B_S = Bm[S]
            W = torch.linalg.solve(A_SS, B_S)  # (mg, k_alive*dk, d_out)
            fit = B_S * W
            fit_core = fit[:, :, :128].sum(dim=(-2, -1)) / 128.0
            fit_periph = fit[:, :, 128:].sum(dim=(-2, -1)) / 32.0
            fit_all = fit.sum(dim=(-2, -1)) / d_out
            mse_all[r_t] = (t_norm_all - fit_all).clamp_min(0.0)
            mse_core[r_t] = (t_norm_core - fit_core).clamp_min(0.0)
            mse_periph[r_t] = (t_norm_periph - fit_periph).clamp_min(0.0)

    return dict(
        rel_loss_all=round(float(mse_all.mean()) / max(t_norm_all, 1e-12), 6),
        rel_loss_core=round(float(mse_core.mean()) / max(t_norm_core, 1e-12), 6),
        rel_loss_periph=round(float(mse_periph.mean()) / max(t_norm_periph, 1e-12), 6),
    )


def run_arm(args):
    if args.arm == "aware":
        head_dropout, damage_blind = 0.15, 0
    elif args.arm == "blind":
        head_dropout, damage_blind = 0.15, 1
    elif args.arm == "lean":
        head_dropout, damage_blind = 0.0, 0
    else:
        raise ValueError(f"Unknown arm: {args.arm}")

    torch.manual_seed(args.seed)
    cfg = Cfg(
        task="multi_relation", seq_len=16, n_rel=10, m_content=16, d_model=128,
        num_heads=H, d_k=DK, supply="local", conserve=0, local_value="refit",
        head_dropout=head_dropout, damage_blind=damage_blind, probe_masks=args.probe_masks,
        probe_batch=args.probe_batch, probe_every=args.every, taper=args.taper,
        price_frac=args.price_frac, prune_stop=args.stop, batch_size=args.batch_size,
        steps=args.steps, lr=args.lr, lr_warmup=200, weight_decay=0.0, grad_clip=1.0,
        seed=args.seed, device=DEV,
    )
    model = HemoAttn(cfg).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    def lr_lambda(step):
        if step < 200:
            return (step + 1) / 200
        prog = (step - 200) / max(1, args.steps - 200)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    with torch.no_grad():
        Xv, Yv, Tv, pv = make_core_backup_batch(1024, device=DEV, gen=torch.Generator().manual_seed(7))
        L_triv = float(((Tv - Tv.mean((0, 1))) ** 2).mean())
        L_triv_core = float(((Tv[:, :, :128] - Tv[:, :, :128].mean((0, 1))) ** 2).mean())
        L_triv_periph = float(((Tv[:, :, 128:] - Tv[:, :, 128:].mean((0, 1))) ** 2).mean())

    price = args.price_frac * L_triv
    warm_step = int(args.warm * args.steps)
    stop_step = int(args.stop * args.steps)
    t0 = time.time()
    n_events = 0
    prev_mask = model.open_mask.clone()

    for step in range(args.steps):
        model.train()
        X, Y, T, _ = make_core_backup_batch(args.batch_size, device=DEV)
        out, _ = model(X, Y)
        loss = F.mse_loss(out, T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.relax_tone()

        if warm_step <= step < stop_step and step % args.every == 0:
            Xp, Yp, Tp, _ = make_core_backup_batch(
                args.probe_batch, device=DEV, gen=torch.Generator().manual_seed(args.seed + 10_000 + step)
            )
            probe_under_damage_fast(model, Xp, Yp, Tp, ridge=1e-4)
            model.local_step(price)
            if not torch.equal(model.open_mask, prev_mask):
                n_events += 1
                prev_mask = model.open_mask.clone()

    with torch.no_grad():
        model.eval()
        # Snap gate to binary open_mask for clean evaluation
        pred_v, _ = model(Xv, Yv, gate=model.open_mask.to(torch.float32))
        undam_all = float(F.mse_loss(pred_v, Tv)) / L_triv
        undam_core = float(F.mse_loss(pred_v[:, :, :128], Tv[:, :, :128])) / L_triv_core
        undam_periph = float(F.mse_loss(pred_v[:, :, 128:], Tv[:, :, 128:])) / L_triv_periph

        # Offset assignment for kept heads using (j - p[b, i]) % N
        _, attn_v, _ = model.heads(Xv, Yv)  # (B, H, N, N)
        kept = torch.where(model.open_mask)[0].tolist()
        j_idx = torch.arange(N, device=DEV).view(1, 1, N)
        rel_o = (j_idx - pv.unsqueeze(-1)) % N
        attn_by_off = torch.zeros(H, N, device=DEV)
        for o in range(N):
            m_o = (rel_o == o).unsqueeze(1)
            attn_by_off[:, o] = (attn_v * m_o).sum(dim=(0, 2, 3)) / (Xv.size(0) * N)

        head_offsets = {}
        counts_by_offset = {o: 0 for o in TRACKED_OFFSETS}
        other_heads = 0
        for h in kept:
            best_o = int(attn_by_off[h].argmax())
            mass = float(attn_by_off[h, best_o])
            head_offsets[str(h)] = dict(offset=best_o, mass=round(mass, 4))
            if best_o in counts_by_offset:
                counts_by_offset[best_o] += 1
            else:
                other_heads += 1

        # Final damage probe at open_mask for raw value readout
        probe_under_damage_fast(model, Xv, Yv, Tv, ridge=1e-4)
        kept_vals = [round(float(model.head_value[h]), 5) for h in kept]

        # Test-time p_test = 0.20 knockout (400 masks, W_O refit)
        p20 = evaluate_p_test_knockout(model, Xv, Yv, Tv, p_test=0.20, n_patterns=400, seed=99 + args.seed)

    core_copies = (counts_by_offset[1] + counts_by_offset[5]) / 2.0
    periph_copies = (counts_by_offset[9] + counts_by_offset[13]) / 2.0
    res = dict(
        arm=args.arm,
        seed=args.seed,
        head_dropout=head_dropout,
        damage_blind=damage_blind,
        price_frac=args.price_frac,
        price=round(price, 6),
        L_triv=round(L_triv, 6),
        warm=args.warm,
        stop=args.stop,
        every=args.every,
        taper=args.taper,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        probe_batch=args.probe_batch,
        probe_masks=args.probe_masks,
        kept_heads=len(kept),
        kept_indices=kept,
        counts_1_5_9_13=[counts_by_offset[o] for o in TRACKED_OFFSETS],
        other_offset_heads=other_heads,
        core_copies=core_copies,
        periph_copies=periph_copies,
        undamaged_rel_loss=round(undam_all, 6),
        undamaged_rel_core=round(undam_core, 6),
        undamaged_rel_periph=round(undam_periph, 6),
        p20_refit_rel_all=p20["rel_loss_all"],
        p20_refit_rel_core=p20["rel_loss_core"],
        p20_refit_rel_periph=p20["rel_loss_periph"],
        kept_head_values=kept_vals,
        head_offsets=head_offsets,
        n_events=n_events,
        seconds=round(time.time() - t0, 1),
    )

    os.makedirs(args.out_dir, exist_ok=True)
    fname = args.fname or f"{args.arm}_s{args.seed}.json"
    out_path = os.path.join(args.out_dir, fname)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(
        f"[{fname}] {args.arm} s{args.seed} | heads={len(kept)} [1,5,9,13]={res['counts_1_5_9_13']} "
        f"| core_cpy={core_copies:.1f} periph_cpy={periph_copies:.1f} | "
        f"undam_rel={undam_all:.5f} | p20_core={p20['rel_loss_core']:.5f} "
        f"p20_periph={p20['rel_loss_periph']:.5f} | {res['seconds']:.1f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["aware", "blind", "lean"], default="aware")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--price_frac", type=float, default=0.03)
    ap.add_argument("--warm", type=float, default=0.20)
    ap.add_argument("--stop", type=float, default=0.90)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--taper", type=int, default=100)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--probe_batch", type=int, default=512)
    ap.add_argument("--probe_masks", type=int, default=256)
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "core_backups"))
    ap.add_argument("--fname", default="")
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        verify_self_test()
        return
    run_arm(args)


if __name__ == "__main__":
    main()
