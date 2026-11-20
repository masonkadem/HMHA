"""Minimal pure-PyTorch Qwen2.5 loader with per-head hemodynamic gating and exact Jacobian lens."""
import json
import os
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer


def rms_norm(x, weight, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def rotate_half(x):
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class Qwen25:
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16):
        self.device = torch.device(device)
        self.dtype = dtype
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.L = self.cfg["num_hidden_layers"]
        self.D = self.cfg["hidden_size"]
        self.H = self.cfg["num_attention_heads"]
        self.H_kv = self.cfg["num_key_value_heads"]
        self.Dh = self.D // self.H
        self.G = self.H // self.H_kv  # query heads per KV group
        self.eps = self.cfg["rms_norm_eps"]
        self.rope_theta = float(self.cfg["rope_theta"])
        self.eos_id = self.cfg["eos_token_id"]
        self.pad_id = self.cfg.get("bos_token_id", self.eos_id)

        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            shards = sorted(set(wmap.values()))
        else:
            shards = ["model.safetensors"]

        self.w = {}
        for sh in shards:
            with safe_open(os.path.join(model_dir, sh), framework="pt", device=str(self.device)) as sf:
                for k in sf.keys():
                    self.w[k] = sf.get_tensor(k).to(dtype=self.dtype)

        self.embed = self.w["model.embed_tokens.weight"]
        self.lm_head = self.embed if self.cfg.get("tie_word_embeddings", True) else self.w["lm_head.weight"]
        self.norm_w = self.w["model.norm.weight"]

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.Dh, 2, device=self.device, dtype=torch.float32) / self.Dh))
        self.inv_freq = inv_freq

    def format_chat(self, system_prompt, user_prompt, assistant_prefix=""):
        s = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}"
        )
        return s

    def encode_batch(self, texts):
        """Left-pad a batch of strings so index -1 is always the final prompt token."""
        seqs = [self.tok.encode(t, add_special_tokens=False).ids for t in texts]
        maxlen = max(len(s) for s in seqs)
        B = len(seqs)
        ids = torch.full((B, maxlen), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((B, maxlen), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            ids[i, maxlen - len(s):] = torch.tensor(s, dtype=torch.long, device=self.device)
            mask[i, maxlen - len(s):] = 1
        return ids, mask

    def _rope(self, mask):
        pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)  # (B, T)
        freqs = torch.einsum("bt,d->btd", pos.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # (B, T, Dh)
        return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)  # (B, 1, T, Dh)

    def _attn_mask(self, mask):
        B, T = mask.shape
        causal = torch.triu(torch.ones((T, T), device=self.device, dtype=torch.bool), diagonal=1)
        key_pad = (mask == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
        blocked = causal.unsqueeze(0).unsqueeze(0) | key_pad
        # Avoid all-masked rows on left pad tokens (they are never attended to by real tokens)
        eye = torch.eye(T, device=self.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        blocked = blocked & ~eye
        out = torch.zeros((B, 1, T, T), device=self.device, dtype=self.dtype)
        out.masked_fill_(blocked, float("-inf"))
        return out

    def forward(
        self,
        ids,
        mask,
        gate=None,
        z_mean=None,
        stop_layer=None,
        record_resid=False,
        record_z=False,
        record_head_out=False,
        enable_grad_resid=False,
    ):
        """
        gate: optional tensor of shape (L, H) or (B, L, H) in [0, 1].
        z_mean: optional list/tensor of per-layer mean head outputs at final pos or all pos:
                shape (L, 1, 1, H, Dh) or (L, 1, T, H, Dh). If None when gate is given, zero ablation is used.
        stop_layer: if set (0 <= stop_layer < L), stop right after layer stop_layer and return residual.
        """
        B, T = ids.shape
        x = F.embedding(ids, self.embed)
        cos, sin = self._rope(mask)
        amask = self._attn_mask(mask)

        resids = []
        zs = []
        head_outs = []
        last_layer = self.L - 1 if stop_layer is None else stop_layer

        for l in range(last_layer + 1):
            p = f"model.layers.{l}."
            h = rms_norm(x, self.w[p + "input_layernorm.weight"], self.eps)

            q = F.linear(h, self.w[p + "self_attn.q_proj.weight"], self.w[p + "self_attn.q_proj.bias"])
            k = F.linear(h, self.w[p + "self_attn.k_proj.weight"], self.w[p + "self_attn.k_proj.bias"])
            v = F.linear(h, self.w[p + "self_attn.v_proj.weight"], self.w[p + "self_attn.v_proj.bias"])

            q = q.view(B, T, self.H, self.Dh).transpose(1, 2)      # (B, H, T, Dh)
            k = k.view(B, T, self.H_kv, self.Dh).transpose(1, 2)   # (B, H_kv, T, Dh)
            v = v.view(B, T, self.H_kv, self.Dh).transpose(1, 2)

            q = (q.float() * cos + rotate_half(q.float()) * sin).to(self.dtype)
            k = (k.float() * cos + rotate_half(k.float()) * sin).to(self.dtype)

            k_rep = k.repeat_interleave(self.G, dim=1)
            v_rep = v.repeat_interleave(self.G, dim=1)

            z = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask)  # (B, H, T, Dh)
            z = z.transpose(1, 2).contiguous()  # (B, T, H, Dh)

            if record_z:
                zs.append(z.detach())

            if gate is not None:
                if gate.ndim == 2:
                    g = gate[l].view(1, 1, self.H, 1).to(self.dtype)
                else:
                    g = gate[:, l].view(B, 1, self.H, 1).to(self.dtype)
                if z_mean is not None:
                    zm = z_mean[l].to(self.dtype)
                    z = g * z + (1.0 - g) * zm
                else:
                    z = g * z

            if record_head_out:
                # Per-head residual contribution at final token position: (B, H, D)
                wo = self.w[p + "self_attn.o_proj.weight"].view(self.D, self.H, self.Dh)
                ho = torch.einsum("bhd,ohd->bho", z[:, -1].detach(), wo)
                head_outs.append(ho)

            attn_out = F.linear(z.reshape(B, T, self.D), self.w[p + "self_attn.o_proj.weight"])
            x = x + attn_out

            hm = rms_norm(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
            gate_m = F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"]))
            up_m = F.linear(hm, self.w[p + "mlp.up_proj.weight"])
            x = x + F.linear(gate_m * up_m, self.w[p + "mlp.down_proj.weight"])

            if enable_grad_resid:
                x.retain_grad()
            if record_resid:
                resids.append(x if enable_grad_resid else x[:, -1].detach())

        out = {"x_last": x[:, -1]}
        if stop_layer is None:
            z_final = rms_norm(x[:, -1], self.norm_w, self.eps)
            out["z_final"] = z_final
            out["logits"] = F.linear(z_final, self.lm_head)
        if record_resid:
            out["resids"] = resids
        if record_z:
            out["zs"] = zs
        if record_head_out:
            out["head_outs"] = head_outs
        return out

    @torch.no_grad()
    def mean_head_z(self, ids, mask):
        """Return per-layer mean head output at all positions (averaged over batch and real tokens): (L, 1, 1, H, Dh)."""
        res = self.forward(ids, mask, record_z=True)
        m = mask.bool()
        means = []
        for l in range(self.L):
            zl = res["zs"][l]  # (B, T, H, Dh)
            # Mean over all real tokens across the batch (robust across different prompt lengths)
            real = zl[m]  # (N_real, H, Dh)
            means.append(real.mean(dim=0).view(1, 1, self.H, self.Dh))
        return torch.stack(means, dim=0)  # (L, 1, 1, H, Dh)

    def expected_jacobian_directions(self, ids, mask, probe_vecs, batch_size=8):
        """
        Compute exact expected Jacobian pullback E[ d(z_final . u) / d(h_l) ] at the final token position
        for each probe vector u in probe_vecs (K, D), across all layers l = 0..L-1.
        Returns: (L, K, D) float32 tensor.
        """
        K = probe_vecs.shape[0]
        N = ids.shape[0]
        accum = torch.zeros((self.L, K, self.D), device=self.device, dtype=torch.float32)
        probe_vecs = probe_vecs.to(device=self.device, dtype=self.dtype)

        # Ensure weights require no grad so autograd only flows through activations
        for p in self.w.values():
            p.requires_grad_(False)

        for start in range(0, N, batch_size):
            b_ids = ids[start:start + batch_size]
            b_mask = mask[start:start + batch_size]
            B = b_ids.shape[0]
            # Enable grad on embedding output so graph is retained through every layer
            with torch.enable_grad():
                x = F.embedding(b_ids, self.embed).detach().requires_grad_(True)
                cos, sin = self._rope(b_mask)
                amask = self._attn_mask(b_mask)
                resids = []
                for l in range(self.L):
                    p = f"model.layers.{l}."
                    h = rms_norm(x, self.w[p + "input_layernorm.weight"], self.eps)
                    q = F.linear(h, self.w[p + "self_attn.q_proj.weight"], self.w[p + "self_attn.q_proj.bias"])
                    k = F.linear(h, self.w[p + "self_attn.k_proj.weight"], self.w[p + "self_attn.k_proj.bias"])
                    v = F.linear(h, self.w[p + "self_attn.v_proj.weight"], self.w[p + "self_attn.v_proj.bias"])
                    q = q.view(B, -1, self.H, self.Dh).transpose(1, 2)
                    k = k.view(B, -1, self.H_kv, self.Dh).transpose(1, 2)
                    v = v.view(B, -1, self.H_kv, self.Dh).transpose(1, 2)
                    q = (q.float() * cos + rotate_half(q.float()) * sin).to(self.dtype)
                    k = (k.float() * cos + rotate_half(k.float()) * sin).to(self.dtype)
                    z = F.scaled_dot_product_attention(
                        q, k.repeat_interleave(self.G, dim=1), v.repeat_interleave(self.G, dim=1), attn_mask=amask
                    ).transpose(1, 2).contiguous()
                    x = x + F.linear(z.reshape(B, -1, self.D), self.w[p + "self_attn.o_proj.weight"])
                    hm = rms_norm(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
                    x = x + F.linear(
                        F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"])) * F.linear(hm, self.w[p + "mlp.up_proj.weight"]),
                        self.w[p + "mlp.down_proj.weight"],
                    )
                    resids.append(x)

                z_final = rms_norm(x[:, -1], self.norm_w, self.eps)  # (B, D)
                proj = z_final @ probe_vecs.T  # (B, K)
                for c in range(K):
                    scalar = proj[:, c].sum()
                    grads = torch.autograd.grad(scalar, resids, retain_graph=(c < K - 1))
                    for l in range(self.L):
                        accum[l, c] += grads[l][:, -1].float().sum(dim=0)

        return accum / float(N)

    def single_token_id(self, word):
        """Return token ID for a single-token string, checking bare and leading-space variants."""
        ids = self.tok.encode(word, add_special_tokens=False).ids
        if len(ids) == 1:
            return ids[0]
        raise ValueError(f"Expected single token for {word!r}, got {ids}")
