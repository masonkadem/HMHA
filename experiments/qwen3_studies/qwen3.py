"""
Unified pure-PyTorch Qwen3 / Qwen2.5 loader supporting:
  - QK-Norm (Qwen3), optional QKV bias (Qwen2.5), explicit head_dim != D/H (Qwen3-4B/0.6B)
  - Per-head hemodynamic gating (binary or continuous scalar gains s_h, with mean or zero baseline)
  - Exact Expected Jacobian Lens pullback
  - Fast greedy generation for Qwen3 /think (<think>...</think>) and /no_think modes
  - Lightweight rank-r LoRA adapters on attention o_proj / MLP down_proj for Fade-LoRA surgical healing
"""
import json
import os
import torch
import torch.nn as nn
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


class QwenModel:
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16):
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.dtype = dtype
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.model_type = self.cfg.get("model_type", "qwen3")
        self.L = int(self.cfg["num_hidden_layers"])
        self.D = int(self.cfg["hidden_size"])
        self.H = int(self.cfg["num_attention_heads"])
        self.H_kv = int(self.cfg["num_key_value_heads"])
        self.Dh = int(self.cfg.get("head_dim", self.D // self.H))
        self.attn_dim = self.H * self.Dh
        self.G = self.H // self.H_kv
        self.eps = float(self.cfg["rms_norm_eps"])
        self.rope_theta = float(self.cfg.get("rope_theta", 1000000.0))
        eos = self.cfg.get("eos_token_id", 151645)
        self.eos_ids = set(eos) if isinstance(eos, list) else {int(eos)}
        self.eos_id = next(iter(self.eos_ids))
        pad = self.cfg.get("pad_token_id", self.cfg.get("bos_token_id", self.eos_id))
        self.pad_id = int(pad) if pad is not None else self.eos_id

        # Check Qwen3 special tokens (<think>, </think>, <|im_end|>)
        self.im_end_id = self.tok.token_to_id("<|im_end|>")
        if self.im_end_id is not None:
            self.eos_ids.add(self.im_end_id)
        self.think_start_id = self.tok.token_to_id("<think>")
        self.think_end_id = self.tok.token_to_id("</think>")
        self.is_qwen3 = (self.model_type == "qwen3") or (self.think_start_id is not None)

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
                    t = sf.get_tensor(k).to(dtype=self.dtype)
                    t.requires_grad_(False)
                    self.w[k] = t

        self.embed = self.w["model.embed_tokens.weight"]
        self.lm_head = self.embed if self.cfg.get("tie_word_embeddings", True) else self.w["lm_head.weight"]
        self.norm_w = self.w["model.norm.weight"]
        self.has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in self.w

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.Dh, 2, device=self.device, dtype=torch.float32) / self.Dh))
        self.inv_freq = inv_freq

    def format_chat(self, system_prompt, user_prompt, assistant_prefix="", thinking=False):
        """Format chat prompt matching Qwen3 (/think vs /no_think) or Qwen2.5 templates."""
        sys_block = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
        if self.is_qwen3:
            if thinking:
                prefix = f"<think>\n{assistant_prefix}"
            else:
                prefix = f"<think>\n\n</think>\n\n{assistant_prefix}"
        else:
            prefix = assistant_prefix
        return f"{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n{prefix}"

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
        key_pad = (mask == 0).unsqueeze(1).unsqueeze(2)
        blocked = causal.unsqueeze(0).unsqueeze(0) | key_pad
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
        scale=None,
        z_mean=None,
        lora=None,
        stop_layer=None,
        record_resid=False,
        record_z=False,
        all_logits=False,
    ):
        """
        gate:  optional (L, H) or (B, L, H) in [0, 1] interpolating z -> z_mean when closing.
        scale: optional (L, H) continuous scalar multiplier (differentiable!) applied to active z.
        lora:  optional dict {l: (A_o, B_o, A_m, B_m)} rank-r adapters added to attn_out & mlp_out.
        """
        B, T = ids.shape
        x = F.embedding(ids, self.embed)
        cos, sin = self._rope(mask)
        amask = self._attn_mask(mask)

        resids = []
        zs = []
        last_layer = self.L - 1 if stop_layer is None else stop_layer

        for l in range(last_layer + 1):
            p = f"model.layers.{l}."
            h = rms_norm(x, self.w[p + "input_layernorm.weight"], self.eps)

            qb = self.w.get(p + "self_attn.q_proj.bias")
            kb = self.w.get(p + "self_attn.k_proj.bias")
            vb = self.w.get(p + "self_attn.v_proj.bias")

            q = F.linear(h, self.w[p + "self_attn.q_proj.weight"], qb)
            k = F.linear(h, self.w[p + "self_attn.k_proj.weight"], kb)
            v = F.linear(h, self.w[p + "self_attn.v_proj.weight"], vb)

            q = q.view(B, T, self.H, self.Dh)
            k = k.view(B, T, self.H_kv, self.Dh)
            v = v.view(B, T, self.H_kv, self.Dh)

            if self.has_qk_norm:
                q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
                k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps)

            q = q.transpose(1, 2)  # (B, H, T, Dh)
            k = k.transpose(1, 2)  # (B, H_kv, T, Dh)
            v = v.transpose(1, 2)

            q = (q.float() * cos + rotate_half(q.float()) * sin).to(self.dtype)
            k = (k.float() * cos + rotate_half(k.float()) * sin).to(self.dtype)

            k_rep = k.repeat_interleave(self.G, dim=1)
            v_rep = v.repeat_interleave(self.G, dim=1)

            z = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask)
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

            if scale is not None:
                s = scale[l].view(1, 1, self.H, 1).to(self.dtype)
                z = z * s

            z_flat = z.reshape(B, T, self.attn_dim)
            attn_out = F.linear(z_flat, self.w[p + "self_attn.o_proj.weight"])
            if lora is not None and l in lora:
                A_o, B_o, A_m, B_m = lora[l]
                attn_out = attn_out + (z_flat @ A_o.to(self.dtype)) @ B_o.to(self.dtype)
            x = x + attn_out

            hm = rms_norm(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
            mid = F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"])) * F.linear(hm, self.w[p + "mlp.up_proj.weight"])
            mlp_out = F.linear(mid, self.w[p + "mlp.down_proj.weight"])
            if lora is not None and l in lora:
                A_o, B_o, A_m, B_m = lora[l]
                mlp_out = mlp_out + (hm @ A_m.to(self.dtype)) @ B_m.to(self.dtype)
            x = x + mlp_out

            if record_resid:
                resids.append(x[:, -1].detach())

        out = {"x_last": x[:, -1]}
        if stop_layer is None:
            if all_logits:
                z_all = rms_norm(x, self.norm_w, self.eps)
                out["logits_all"] = F.linear(z_all, self.lm_head)
                out["logits"] = out["logits_all"][:, -1]
            else:
                z_final = rms_norm(x[:, -1], self.norm_w, self.eps)
                out["z_final"] = z_final
                out["logits"] = F.linear(z_final, self.lm_head)
        if record_resid:
            out["resids"] = resids
        if record_z:
            out["zs"] = zs
        return out

    @torch.no_grad()
    def generate_greedy(self, prompt_text, max_new_tokens=96, gate=None, scale=None, z_mean=None, lora=None):
        """Simple exact greedy decoding with optional hemodynamic gate / LoRA."""
        ids = torch.tensor([self.tok.encode(prompt_text, add_special_tokens=False).ids], dtype=torch.long, device=self.device)
        gen = []
        for _ in range(max_new_tokens):
            mask = torch.ones_like(ids)
            lg = self.forward(ids, mask, gate=gate, scale=scale, z_mean=z_mean, lora=lora)["logits"][0]
            nxt = int(lg.argmax().item())
            if nxt in self.eos_ids:
                break
            gen.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=self.device)], dim=1)
        return self.tok.decode(gen, skip_special_tokens=False)

    @torch.no_grad()
    def mean_head_z(self, ids, mask):
        """Per-layer mean head output over real tokens: (L, 1, 1, H, Dh)."""
        res = self.forward(ids, mask, record_z=True)
        m = mask.bool()
        means = []
        for l in range(self.L):
            real = res["zs"][l][m]
            means.append(real.mean(dim=0).view(1, 1, self.H, self.Dh))
        return torch.stack(means, dim=0)

    def expected_jacobian_directions(self, ids, mask, probe_vecs, batch_size=4):
        """Exact Expected Jacobian Lens pullback E[ d(z_final . u) / d(h_l) ] -> (L, K, D) float32."""
        K = probe_vecs.shape[0]
        N = ids.shape[0]
        accum = torch.zeros((self.L, K, self.D), device=self.device, dtype=torch.float32)
        probe_vecs = probe_vecs.to(device=self.device, dtype=self.dtype)

        for start in range(0, N, batch_size):
            b_ids = ids[start:start + batch_size]
            b_mask = mask[start:start + batch_size]
            B, T = b_ids.shape
            with torch.enable_grad():
                x = F.embedding(b_ids, self.embed).detach().requires_grad_(True)
                cos, sin = self._rope(b_mask)
                amask = self._attn_mask(b_mask)
                resids = []
                for l in range(self.L):
                    p = f"model.layers.{l}."
                    h = rms_norm(x, self.w[p + "input_layernorm.weight"], self.eps)
                    q = F.linear(h, self.w[p + "self_attn.q_proj.weight"], self.w.get(p + "self_attn.q_proj.bias")).view(B, T, self.H, self.Dh)
                    k = F.linear(h, self.w[p + "self_attn.k_proj.weight"], self.w.get(p + "self_attn.k_proj.bias")).view(B, T, self.H_kv, self.Dh)
                    v = F.linear(h, self.w[p + "self_attn.v_proj.weight"], self.w.get(p + "self_attn.v_proj.bias")).view(B, T, self.H_kv, self.Dh)
                    if self.has_qk_norm:
                        q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
                        k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps)
                    q = (q.transpose(1, 2).float() * cos + rotate_half(q.transpose(1, 2).float()) * sin).to(self.dtype)
                    k = (k.transpose(1, 2).float() * cos + rotate_half(k.transpose(1, 2).float()) * sin).to(self.dtype)
                    v = v.transpose(1, 2)
                    z = F.scaled_dot_product_attention(
                        q, k.repeat_interleave(self.G, dim=1), v.repeat_interleave(self.G, dim=1), attn_mask=amask
                    ).transpose(1, 2).contiguous()
                    x = x + F.linear(z.reshape(B, T, self.attn_dim), self.w[p + "self_attn.o_proj.weight"])
                    hm = rms_norm(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
                    x = x + F.linear(
                        F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"])) * F.linear(hm, self.w[p + "mlp.up_proj.weight"]),
                        self.w[p + "mlp.down_proj.weight"],
                    )
                    resids.append(x)

                z_final = rms_norm(x[:, -1], self.norm_w, self.eps)
                proj = z_final @ probe_vecs.T
                for c in range(K):
                    scalar = proj[:, c].sum()
                    grads = torch.autograd.grad(scalar, resids, retain_graph=(c < K - 1))
                    for l in range(self.L):
                        accum[l, c] += grads[l][:, -1].float().sum(dim=0)

        return accum / float(N)

    def make_lora(self, rank=4, layers=None):
        """Create trainable float32 rank-r LoRA parameters (zero-initialized B so initial output is exact)."""
        if layers is None:
            layers = list(range(self.L))
        lora = {}
        params = []
        for l in layers:
            A_o = nn.Parameter(torch.randn(self.attn_dim, rank, device=self.device, dtype=torch.float32) * 0.02)
            B_o = nn.Parameter(torch.zeros(rank, self.D, device=self.device, dtype=torch.float32))
            A_m = nn.Parameter(torch.randn(self.D, rank, device=self.device, dtype=torch.float32) * 0.02)
            B_m = nn.Parameter(torch.zeros(rank, self.D, device=self.device, dtype=torch.float32))
            lora[l] = (A_o, B_o, A_m, B_m)
            params.extend([A_o, B_o, A_m, B_m])
        return lora, params
