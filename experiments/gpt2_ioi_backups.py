"""Damage-aware vs. damage-blind hemodynamic attenuation on frozen GPT-2 small IOI (Wang et al. 2023)."""
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import json
import pickle
import sys
import time
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from gpt2_ioi import ROLE, WANG, L_, H_, D, DH
from gpt2_core import BatchedGPT2, task_ioi_wang

OUT_DIR = os.path.join(ROOT, "results", "gpt2_ioi_backups")
WANG_RES_DIR = os.path.join(ROOT, "results", "gpt2_ioi_wang")


def pack_groups(groups, repeat=1):
    """Right-pad heterogeneous template lengths into one GPU batch."""
    T_max = max(g["ids"].size(1) for g in groups)
    dev = groups[0]["ids"].device
    ids_list, zm_list, pos_list, io_list, s_list = [], [], [], [], []
    for g in groups:
        n_g, T_g = g["ids"].shape
        pad = T_max - T_g
        ids_p = F.pad(g["ids"], (0, pad), value=0)
        zm = g["zmean"].permute(1, 0, 2, 3, 4)  # (1, L_, T_g, H_, DH)
        zm_p = F.pad(zm, (0, 0, 0, 0, 0, pad), value=0.0).expand(n_g, -1, -1, -1, -1)
        pos_p = torch.full((n_g,), T_g - 1, dtype=torch.long, device=dev)
        ids_list.append(ids_p)
        zm_list.append(zm_p)
        pos_list.append(pos_p)
        io_list.append(g["io"])
        s_list.append(g["s"])
    ids = torch.cat(ids_list, dim=0)
    zm_all = torch.cat(zm_list, dim=0)
    last_pos = torch.cat(pos_list, dim=0)
    io = torch.cat(io_list, dim=0)
    s = torch.cat(s_list, dim=0)
    if repeat > 1:
        ids = ids.repeat(repeat, 1)
        zm_all = zm_all.repeat(repeat, 1, 1, 1, 1)
        last_pos = last_pos.repeat(repeat)
        io = io.repeat(repeat)
        s = s.repeat(repeat)
    return dict(ids=ids, zmean=zm_all, last_pos=last_pos, io=io, s=s, T_max=T_max)


class FastPackedGPT2:
    """Right-padded GPT-2 evaluator with prefix-cached single-head flip evaluation."""

    def __init__(self, model, use_bf16=True):
        self.dev = model.dev
        self.use_bf16 = use_bf16
        self.dt = torch.float16 if use_bf16 else torch.float32
        self.w_f32 = model.w
        self.w = {k: v.to(self.dt) for k, v in model.w.items()} if use_bf16 else model.w
        self.E = self.w_f32["wte.weight"]  # float32 unembedding for crisp CE logits

    def _ln_cast(self, x_f32, name):
        ln = F.layer_norm(
            x_f32, (D,), self.w_f32[name + ".weight"], self.w_f32[name + ".bias"], 1e-5
        )
        return ln.to(self.dt)

    def _score_hidden(self, h_last, io, s):
        """Chunked final-token logits in float32 -> CE, IO>S acc, logit diff."""
        B = h_last.size(0)
        ce_sum = 0.0
        acc_sum = 0.0
        ld_sum = 0.0
        for c0 in range(0, B, 1500):
            hc = h_last[c0:c0 + 1500]
            ioc = io[c0:c0 + 1500]
            sc = s[c0:c0 + 1500]
            lg = hc @ self.E.T
            ce_sum += float(F.cross_entropy(lg, ioc, reduction="sum"))
            diff = lg.gather(1, ioc[:, None])[:, 0] - lg.gather(1, sc[:, None])[:, 0]
            ld_sum += float(diff.sum())
            acc_sum += float((diff > 0).float().sum())
        return ce_sum / B, acc_sum / B, ld_sum / B

    @torch.no_grad()
    def eval_single(self, gate_lh, packed, alive=None, record_cache=False, head_mask=None):
        """Evaluate one (L_, H_) gate across packed rows with optional damage masks alive (B, L_, H_)."""
        w = self.w
        dt = self.dt
        ids = packed["ids"]
        zm = packed["zmean"].to(dt) if packed["zmean"].dtype != dt else packed["zmean"]
        last_pos = packed["last_pos"]
        B, T = ids.shape
        eff_gate = gate_lh.unsqueeze(0).expand(B, -1, -1)
        if alive is not None:
            eff_gate = eff_gate * alive
        eff_gate_dt = eff_gate.to(dt)

        # Keep residual stream in float32; run heavy linear projections and attention matmuls in bfloat16.
        x = (self.w_f32["wte.weight"][ids] + self.w_f32["wpe.weight"][:T]).float()
        mask = torch.full((T, T), float("-inf"), device=self.dev, dtype=torch.float32).triu(1)
        z_raw = [] if record_cache else None
        x_after_attn = [] if record_cache else None

        for l in range(L_):
            p = f"h.{l}."
            a = self._ln_cast(x, p + "ln_1") @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = (t.view(B, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
            att = (q @ k.transpose(-1, -2) / (DH ** 0.5) + mask).float().softmax(-1).to(v.dtype)
            z = (att @ v).transpose(1, 2)
            if record_cache:
                z_raw.append(z)
            gl = eff_gate_dt[:, l].view(B, 1, H_, 1)
            zg = gl * z + (1.0 - gl) * zm[:, l]
            x = x + (zg.reshape(B, T, D) @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]).float()
            if record_cache:
                x_after_attn.append(x)
            if l < L_ - 1:
                m = self._ln_cast(x, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"]
                m = F.gelu(m, approximate="tanh")
                x = x + (m @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]).float()
            else:
                row_idx = torch.arange(B, device=self.dev)
                xl = x[row_idx, last_pos]
                m = self._ln_cast(xl, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"]
                m = F.gelu(m, approximate="tanh")
                x_last = xl + (m @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]).float()

        h_last = F.layer_norm(
            x_last, (D,), self.w_f32["ln_f.weight"], self.w_f32["ln_f.bias"], 1e-5
        )
        loss, acc, ld = self._score_hidden(h_last, packed["io"], packed["s"])
        if record_cache:
            return loss, acc, ld, eff_gate_dt, z_raw, x_after_attn, zm
        return loss, acc, ld

    @torch.no_grad()
    def eval_all_144_flips(self, gate_lh, packed, alive=None, head_chunk=6):
        """Exact single-head flip delta (vals[l, h] = L_flip - L_base) using prefix caching."""
        w = self.w
        dt = self.dt
        ids = packed["ids"]
        last_pos = packed["last_pos"]
        io = packed["io"]
        B, T = ids.shape
        mask = torch.full((T, T), float("-inf"), device=self.dev, dtype=torch.float32).triu(1)

        L_base, _, _, eff_gate_dt, z_raw, x_after_attn, zm = self.eval_single(
            gate_lh, packed, alive=alive, record_cache=True
        )
        vals = torch.empty(L_, H_, dtype=torch.float32, device=self.dev)
        alive_dt = alive.to(dt) if alive is not None else None

        for l in range(L_):
            p = f"h.{l}."
            W_proj = w[p + "attn.c_proj.weight"]  # (D, D)
            z_diff_l = z_raw[l] - zm[:, l]  # (B, T, H_, DH)
            base_x_l = x_after_attn[l]  # float32

            for h0 in range(0, H_, head_chunk):
                h1 = min(H_, h0 + head_chunk)
                c = h1 - h0
                x_chunks = []
                for h in range(h0, h1):
                    g_old = float(gate_lh[l, h])
                    g_new = 1.0 - g_old
                    dg = g_new - g_old
                    if alive_dt is not None:
                        dg_vec = dg * alive_dt[:, l, h].view(B, 1, 1)
                    else:
                        dg_vec = dg
                    dz_h = dg_vec * z_diff_l[:, :, h, :]
                    W_h = W_proj[h * DH:(h + 1) * DH, :]
                    x_chunks.append(base_x_l + (dz_h @ W_h).float())

                xc = torch.cat(x_chunks, dim=0)  # float32 residual
                Bc = c * B
                pos_c = last_pos.repeat(c)
                row_idx_c = torch.arange(Bc, device=self.dev)

                if l == L_ - 1:
                    xl = xc[row_idx_c, pos_c]
                    m = self._ln_cast(xl, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"]
                    m = F.gelu(m, approximate="tanh")
                    x_last = xl + (m @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]).float()
                else:
                    m = self._ln_cast(xc, p + "ln_2") @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"]
                    m = F.gelu(m, approximate="tanh")
                    xc = xc + (m @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]).float()
                    for ll in range(l + 1, L_):
                        pp = f"h.{ll}."
                        a = self._ln_cast(xc, pp + "ln_1") @ w[pp + "attn.c_attn.weight"] + w[pp + "attn.c_attn.bias"]
                        q, k, v = (t.view(Bc, T, H_, DH).transpose(1, 2) for t in a.split(D, -1))
                        att = (q @ k.transpose(-1, -2) / (DH ** 0.5) + mask).float().softmax(-1).to(v.dtype)
                        z = (att @ v).transpose(1, 2)
                        gl = eff_gate_dt[:, ll].repeat(c, 1).view(Bc, 1, H_, 1)
                        zm_ll = zm[:, ll].repeat(c, 1, 1, 1)
                        zg = gl * z + (1.0 - gl) * zm_ll
                        xc = xc + (zg.reshape(Bc, T, D) @ w[pp + "attn.c_proj.weight"] + w[pp + "attn.c_proj.bias"]).float()
                        if ll < L_ - 1:
                            m = self._ln_cast(xc, pp + "ln_2") @ w[pp + "mlp.c_fc.weight"] + w[pp + "mlp.c_fc.bias"]
                            m = F.gelu(m, approximate="tanh")
                            xc = xc + (m @ w[pp + "mlp.c_proj.weight"] + w[pp + "mlp.c_proj.bias"]).float()
                        else:
                            xl = xc[row_idx_c, pos_c]
                            m = self._ln_cast(xl, pp + "ln_2") @ w[pp + "mlp.c_fc.weight"] + w[pp + "mlp.c_fc.bias"]
                            m = F.gelu(m, approximate="tanh")
                            x_last = xl + (m @ w[pp + "mlp.c_proj.weight"] + w[pp + "mlp.c_proj.bias"]).float()

                h_last = F.layer_norm(
                    x_last, (D,), self.w_f32["ln_f.weight"], self.w_f32["ln_f.bias"], 1e-5
                )
                io_c = io.repeat(c)
                ce_all = torch.empty(Bc, dtype=torch.float32, device=self.dev)
                for s0 in range(0, Bc, 1500):
                    s1 = min(Bc, s0 + 1500)
                    lg = h_last[s0:s1] @ self.E.T
                    ce_all[s0:s1] = F.cross_entropy(lg, io_c[s0:s1], reduction="none")
                ce_by_head = ce_all.view(c, B).mean(dim=1)
                vals[l, h0:h1] = ce_by_head - L_base

        return L_base, vals


def make_damage_masks(n_rows, p_fail, gen_seed, dev):
    g = torch.Generator().manual_seed(gen_seed)
    return (torch.rand(n_rows, L_, H_, generator=g) >= p_fail).to(dtype=torch.float32, device=dev)


def heads_to_gate(kept_list, dev):
    g = torch.zeros(L_, H_, device=dev)
    for (l, h) in kept_list:
        g[l, h] = 1.0
    return g


def gate_to_heads(gate):
    return [(l, h) for l in range(L_) for h in range(H_) if float(gate[l, h]) > 0.5]


def role_breakdown(kept):
    by_role = {r: [] for r in WANG}
    for h in kept:
        if h in ROLE:
            by_role[ROLE[h]].append(f"{h[0]}.{h[1]}")
    outside = [f"{h[0]}.{h[1]}" for h in kept if h not in ROLE]
    in_wang = [f"{h[0]}.{h[1]}" for h in kept if h in ROLE]
    return dict(
        in_wang_count=len(in_wang),
        in_wang_frac=round(len(in_wang) / max(1, len(kept)), 4),
        outside_wang=outside,
        by_role={r: dict(kept=len(v), total=len(WANG[r]), heads=v) for r, v in by_role.items()},
    )


def reconstruct_blind_same_k(d_blind_05, k_target, dev):
    """Replay blind's pf=0.05 greedy trajectory from 144 down to k_target."""
    gate = torch.ones(L_, H_, device=dev)
    best_gate = None
    for act, l, h, cnt in d_blind_05["log"]:
        gate[l, h] = 1.0 if act == "reopen" else 0.0
        if int(gate.sum()) == k_target:
            best_gate = gate.clone()
    if best_gate is not None:
        return best_gate, True
    if k_target == 144:
        return torch.ones(L_, H_, device=dev), True
    return heads_to_gate(d_blind_05["kept"], dev), False


@torch.no_grad()
def evaluate_p20(fast, gate, packed_test, seed, k_draws=20, p_test=0.20):
    B = packed_test["ids"].size(0)
    ce_tot, acc_tot, ld_tot = 0.0, 0.0, 0.0
    for d in range(k_draws):
        alive = make_damage_masks(B, p_test, 20_000 + seed * 100 + d, fast.dev)
        ce, acc, ld = fast.eval_single(gate, packed_test, alive=alive)
        ce_tot += ce
        acc_tot += acc
        ld_tot += ld
    return dict(
        loss=round(ce_tot / k_draws, 5),
        acc=round(acc_tot / k_draws, 5),
        logit_diff=round(ld_tot / k_draws, 4),
    )


def verify_self_test():
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json", local_files_only=True))
    model = BatchedGPT2(dev)
    fast = FastPackedGPT2(model, use_bf16=True)

    ref_path = os.path.join(WANG_RES_DIR, "ioiwang_pf0.02_s0.pkl")
    d_ref = pickle.load(open(ref_path, "rb"))
    fit, _, _ = task_ioi_wang(tok, model, dev, seed=0)
    packed_fit = pack_groups(fit, repeat=1)

    ones = torch.ones(L_, H_, device=dev)
    zeros = torch.zeros(L_, H_, device=dev)
    full_eval = fast.eval_single(ones, packed_fit)
    empty_eval = fast.eval_single(zeros, packed_fit)
    d_full = max(abs(full_eval[0] - d_ref["full"][0]), abs(full_eval[1] - d_ref["full"][1]))
    d_empty = max(abs(empty_eval[0] - d_ref["empty"][0]), abs(empty_eval[1] - d_ref["empty"][1]))

    # Warmup one call, then time and check 144-flip values
    _ = fast.eval_all_144_flips(ones, packed_fit, head_chunk=6)
    torch.cuda.synchronize()
    t0 = time.time()
    _, vals = fast.eval_all_144_flips(ones, packed_fit, head_chunk=6)
    torch.cuda.synchronize()
    step_s_300 = time.time() - t0
    ref_vals = torch.tensor(d_ref["vals_first"], device=dev)
    diffs = (vals - ref_vals).abs()
    max_val_diff = float(diffs.max())
    med_val_diff = float(diffs.median())

    # Time M=2 (B=600)
    packed_fit2 = pack_groups(fit, repeat=2)
    alive2 = make_damage_masks(packed_fit2["ids"].size(0), 0.20, 10_000, dev)
    torch.cuda.synchronize()
    t1 = time.time()
    _ = fast.eval_all_144_flips(ones, packed_fit2, alive=alive2, head_chunk=6)
    torch.cuda.synchronize()
    step_s_600 = time.time() - t1

    print(
        f"SELF_TEST fp16 full_diff={d_full:.3e} empty_diff={d_empty:.3e} "
        f"vals144_max={max_val_diff:.3e} vals144_med={med_val_diff:.3e} "
        f"step300={step_s_300:.2f}s step600={step_s_600:.2f}s",
        flush=True,
    )
    assert d_full < 5e-3 and d_empty < 5e-3 and max_val_diff < 5e-3, "Self-test diff too large"
    assert step_s_600 < 5.5, f"Step too slow: {step_s_600:.2f}s"


def greedy_loop(fast, packed_fit, alive_fit, price, init_gate, init_log=None):
    """Run Proposition 1 greedy minimization saving exact pre-reopen prefix snapshot."""
    gate = init_gate.clone()
    log = list(init_log) if init_log is not None else []
    prefix_gate = None
    prefix_log = None
    for it in range(300):
        _, vals = fast.eval_all_144_flips(gate, packed_fit, alive=alive_fit, head_chunk=6)
        open_ = gate > 0.5
        v_open = torch.where(open_, vals, torch.full_like(vals, float("inf")))
        g_closed = torch.where(~open_, -vals, torch.full_like(vals, float("-inf")))
        if float(g_closed.max()) > 2.0 * price:
            if prefix_gate is None:
                prefix_gate = gate.clone()
                prefix_log = list(log)
            l, h = divmod(int(g_closed.argmax()), H_)
            gate[l, h] = 1.0
            log.append(("reopen", l, h, round(float(-vals[l, h]), 5), int(gate.sum())))
        elif int(open_.sum()) > 1 and float(v_open.min()) < price:
            l, h = divmod(int(v_open.argmin()), H_)
            gate[l, h] = 0.0
            log.append(("close", l, h, round(float(vals[l, h]), 5), int(gate.sum())))
        else:
            break
    if prefix_gate is None:
        prefix_gate = gate.clone()
        prefix_log = list(log)
    return gate, log, prefix_gate, prefix_log


def save_tier_result(fast_eval, dev, seed, pf, d_blind, d_blind_05, gate, n_decisions, seconds,
                     packed_test, m_fit, p_fail, k_test):
    price = float(d_blind["price"])
    kept_aware = gate_to_heads(gate)
    gate_blind = heads_to_gate(d_blind["kept"], dev)
    gate_same_k, same_k_exact = reconstruct_blind_same_k(d_blind_05, len(kept_aware), dev)
    kept_same_k = gate_to_heads(gate_same_k)
    gate_wang = heads_to_gate(list(ROLE.keys()), dev)
    gate_full = torch.ones(L_, H_, device=dev)

    circuits = dict(
        aware=gate,
        blind=gate_blind,
        blind_same_k=gate_same_k,
        wang_26=gate_wang,
        full_144=gate_full,
    )
    clean_res = {}
    p20_res = {}
    for cname, cg in circuits.items():
        ce0, acc0, ld0 = fast_eval.eval_single(cg, packed_test, alive=None)
        clean_res[cname] = dict(loss=round(ce0, 5), acc=round(acc0, 5), logit_diff=round(ld0, 4))
        p20_res[cname] = evaluate_p20(fast_eval, cg, packed_test, seed=seed, k_draws=k_test, p_test=p_fail)

    rb_aware = role_breakdown(kept_aware)
    rb_blind = role_breakdown(d_blind["kept"])
    rb_same_k = role_breakdown(kept_same_k)

    out = dict(
        seed=seed,
        price_frac=pf,
        price=round(price, 6),
        p_fail=p_fail,
        m_fit=m_fit,
        k_test_draws=k_test,
        aware_kept_count=len(kept_aware),
        blind_kept_count=len(d_blind["kept"]),
        blind_same_k_count=len(kept_same_k),
        blind_same_k_exact=same_k_exact,
        aware_kept=[f"{l}.{h}" for l, h in kept_aware],
        blind_kept=[f"{l}.{h}" for l, h in d_blind["kept"]],
        blind_same_k_kept=[f"{l}.{h}" for l, h in kept_same_k],
        aware_added_vs_blind=[f"{l}.{h}" for l, h in kept_aware if (l, h) not in set(d_blind["kept"])],
        aware_dropped_vs_blind=[f"{l}.{h}" for l, h in d_blind["kept"] if (l, h) not in set(kept_aware)],
        roles_aware=rb_aware,
        roles_blind=rb_blind,
        roles_blind_same_k=rb_same_k,
        clean_test=clean_res,
        p20_test=p20_res,
        n_decisions=n_decisions,
        seconds=round(seconds, 1),
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"pf{pf:g}_s{seed}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(
        f"[pf={pf:g} s{seed}] aware={len(kept_aware)} (wang={rb_aware['in_wang_count']}/{len(kept_aware)}, "
        f"bkup={rb_aware['by_role']['backup name mover']['kept']}/8) "
        f"vs blind={len(d_blind['kept'])} (wang={rb_blind['in_wang_count']}/{len(d_blind['kept'])}, "
        f"bkup={rb_blind['by_role']['backup name mover']['kept']}/8) | "
        f"p20 acc: aware={p20_res['aware']['acc']:.3f} blind={p20_res['blind']['acc']:.3f} "
        f"samek={p20_res['blind_same_k']['acc']:.3f} | "
        f"p20 loss: aware={p20_res['aware']['loss']:.3f} blind={p20_res['blind']['loss']:.3f} | "
        f"{out['seconds']:.1f}s",
        flush=True,
    )
    return out


def run_seed_both_tiers(fast, tok, model, dev, seed, m_fit=2, p_fail=0.20, k_test=20):
    t_seed = time.time()
    fast_eval = FastPackedGPT2(model, use_bf16=False)
    d02 = pickle.load(open(os.path.join(WANG_RES_DIR, f"ioiwang_pf0.02_s{seed}.pkl"), "rb"))
    d05 = pickle.load(open(os.path.join(WANG_RES_DIR, f"ioiwang_pf0.05_s{seed}.pkl"), "rb"))
    p02, p05 = float(d02["price"]), float(d05["price"])
    assert p02 < p05

    fit, test, _ = task_ioi_wang(tok, model, dev, seed=seed)
    packed_fit = pack_groups(fit, repeat=m_fit)
    packed_test = pack_groups(test, repeat=1)
    alive_fit = make_damage_masks(packed_fit["ids"].size(0), p_fail, 10_000 + seed, dev)

    t0 = time.time()
    gate02, log02, prefix_gate, prefix_log = greedy_loop(
        fast, packed_fit, alive_fit, p02, torch.ones(L_, H_, device=dev)
    )
    dt02 = time.time() - t0
    out02 = save_tier_result(
        fast_eval, dev, seed, 0.02, d02, d05, gate02, len(log02), dt02, packed_test, m_fit, p_fail, k_test
    )

    t1 = time.time()
    gate05, log05, _, _ = greedy_loop(
        fast, packed_fit, alive_fit, p05, prefix_gate, prefix_log
    )
    dt05 = time.time() - t1
    print(f"  [seed {seed}] pf=0.05 resumed from prefix ({int(prefix_gate.sum())} heads) -> {int(gate05.sum())} heads in {dt05:.1f}s (total seed {time.time()-t_seed:.1f}s)", flush=True)
    out05 = save_tier_result(
        fast_eval, dev, seed, 0.05, d05, d05, gate05, len(log05), dt05, packed_test, m_fit, p_fail, k_test
    )
    return [out05, out02]


def gate_seed0(s0_rows):
    """Evaluate pre-registered Seed-0 gate across pf in {0.02, 0.05}."""
    no_collapse = all(r["clean_test"]["aware"]["acc"] >= 0.50 for r in s0_rows)
    any_pass = False
    for r in s0_rows:
        ok = (
            r["roles_aware"]["in_wang_count"] > r["roles_blind"]["in_wang_count"]
            and r["roles_aware"]["in_wang_frac"] >= 0.75
            and r["p20_test"]["aware"]["loss"] < r["p20_test"]["blind"]["loss"]
            and r["p20_test"]["aware"]["acc"] >= r["p20_test"]["blind"]["acc"] + 0.02
        )
        any_pass = any_pass or ok
    return no_collapse and any_pass


def run_suite():
    t0 = time.time()
    print("=== GPT2 IOI BACKUPS SELF TEST ===", flush=True)
    verify_self_test()

    dev = torch.device("cuda")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json", local_files_only=True))
    model = BatchedGPT2(dev)
    fast = FastPackedGPT2(model, use_bf16=True)

    print("\n=== SEED 0 GATE ===", flush=True)
    s0_rows = run_seed_both_tiers(fast, tok, model, dev, seed=0)
    passed = gate_seed0(s0_rows)
    print(f"SEED 0 GATE: {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        print(f"STOPPING BEFORE SEEDS 1-2: seed-0 gate failed in {time.time() - t0:.1f}s", flush=True)
        return

    for seed in (1, 2):
        print(f"\n=== SEED {seed} ===", flush=True)
        run_seed_both_tiers(fast, tok, model, dev, seed=seed)

    print(f"\nALL GPT2 IOI BACKUP RUNS COMPLETE in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--run_suite", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.self_test:
        verify_self_test()
    elif args.run_suite:
        run_suite()
    else:
        dev = torch.device("cuda")
        tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json", local_files_only=True))
        model = BatchedGPT2(dev)
        fast = FastPackedGPT2(model, use_bf16=True)
        run_seed_both_tiers(fast, tok, model, dev, seed=args.seed)


if __name__ == "__main__":
    main()
