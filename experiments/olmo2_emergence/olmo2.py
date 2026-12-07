"""
Pure-PyTorch OLMo-2 loader (matching HuggingFace Olmo2ForCausalLM exactly):
  - Full-width QK-RMSNorm (q_norm / k_norm on projected Q, K before RoPE, auto-detects D vs Dh)
  - Post-sublayer RMSNorm before residual addition (post_attention_layernorm, post_feedforward_layernorm)
  - Per-head gating (gate = 0 permanent excision or mean ablation)
  - Exact on-manifold head activation recording (record_z) & arbitrary per-head activation replacement (z_override)
  - Fast left-padded batching and exact Expected Jacobian Lens pullback
"""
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


class Olmo2Model:
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16):
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.dtype = dtype
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.L = int(self.cfg["num_hidden_layers"])
        self.D = int(self.cfg["hidden_size"])
        self.H = int(self.cfg["num_attention_heads"])
        self.H_kv = int(self.cfg["num_key_value_heads"])
        self.Dh = int(self.cfg.get("head_dim", self.D // self.H))
        self.attn_dim = self.H * self.Dh
        self.G = self.H // self.H_kv
        self.eps = float(self.cfg["rms_norm_eps"])
        self.rope_theta = float(self.cfg.get("rope_theta", 500000.0))

        eos = self.cfg.get("eos_token_id", 100257)
        self.eos_ids = set(eos) if isinstance(eos, list) else {int(eos)}
        self.eos_id = next(iter(self.eos_ids))
        bos = self.cfg.get("bos_token_id", self.eos_id)
        self.bos_id = int(bos) if bos is not None else self.eos_id
        pad = self.cfg.get("pad_token_id", 100277)
        self.pad_id = int(pad) if pad is not None else self.eos_id

        idx_st = os.path.join(model_dir, "model.safetensors.index.json")
        single_st = os.path.join(model_dir, "model.safetensors")
        idx_bin = os.path.join(model_dir, "pytorch_model.bin.index.json")
        single_bin = os.path.join(model_dir, "pytorch_model.bin")

        self.w = {}
        if os.path.exists(idx_st) or os.path.exists(single_st):
            if os.path.exists(idx_st):
                with open(idx_st, "r", encoding="utf-8") as f:
                    shards = sorted(set(json.load(f)["weight_map"].values()))
            else:
                shards = ["model.safetensors"]
            for sh in shards:
                with safe_open(os.path.join(model_dir, sh), framework="pt", device=str(self.device)) as sf:
                    for k in sf.keys():
                        t = sf.get_tensor(k).to(dtype=self.dtype)
                        t.requires_grad_(False)
                        self.w[k] = t
        elif os.path.exists(idx_bin) or os.path.exists(single_bin):
            if os.path.exists(idx_bin):
                with open(idx_bin, "r", encoding="utf-8") as f:
                    shards = sorted(set(json.load(f)["weight_map"].values()))
            else:
                shards = ["pytorch_model.bin"]
            for sh in shards:
                sd = torch.load(os.path.join(model_dir, sh), map_location="cpu", weights_only=True)
                for k, v in sd.items():
                    t = v.to(device=self.device, dtype=self.dtype)
                    t.requires_grad_(False)
                    self.w[k] = t
                del sd
        else:
            raise FileNotFoundError(f"No safetensors or pytorch_model.bin found in {model_dir}")

        self.embed = self.w["model.embed_tokens.weight"]
        self.lm_head = self.embed if self.cfg.get("tie_word_embeddings", False) else self.w["lm_head.weight"]
        self.norm_w = self.w["model.norm.weight"]
        self.has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in self.w
        self.qk_norm_full = (
            self.has_qk_norm
            and self.w["model.layers.0.self_attn.q_norm.weight"].shape[0] == self.attn_dim
        )

        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.Dh, 2, device=self.device, dtype=torch.float32) / self.Dh)
        )
        self.inv_freq = inv_freq

    def format_chat(self, system_prompt, user_prompt, assistant_prefix="", thinking=False):
        """Exact OLMo-2 Instruct chat template."""
        sys_block = f"<|system|>\n{system_prompt}\n" if system_prompt else ""
        return f"<|endoftext|>{sys_block}<|user|>\n{user_prompt}\n<|assistant|>\n{assistant_prefix}"

    def encode_batch(self, texts, add_bos=False):
        """Left-pad a batch of strings so index -1 is always the final prompt token."""
        seqs = []
        for t in texts:
            ids_t = self.tok.encode(t, add_special_tokens=False).ids
            if add_bos and (len(ids_t) == 0 or ids_t[0] != self.bos_id):
                ids_t = [self.bos_id] + ids_t
            seqs.append(ids_t)
        maxlen = max(len(s) for s in seqs)
        B = len(seqs)
        ids = torch.full((B, maxlen), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((B, maxlen), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            ids[i, maxlen - len(s):] = torch.tensor(s, dtype=torch.long, device=self.device)
            mask[i, maxlen - len(s):] = 1
        return ids, mask

    def _rope(self, mask):
        pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
        freqs = torch.einsum("bt,d->btd", pos.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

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
        z_mean=None,
        z_override=None,
        z_override_mask=None,
        stop_layer=None,
        record_resid=False,
        record_z=False,
        all_logits=False,
    ):
        """
        gate: optional (L, H) or (B, L, H) in [0, 1] interpolating z -> z_mean (or 0).
        z_override: optional list of length L of tensors (B, T, H, Dh) for exact on-manifold swap.
        z_override_mask: optional (L, H) float/bool mask where 1 = replace z with z_override[l].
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
            q = F.linear(x, self.w[p + "self_attn.q_proj.weight"])
            k = F.linear(x, self.w[p + "self_attn.k_proj.weight"])
            v = F.linear(x, self.w[p + "self_attn.v_proj.weight"])

            if self.has_qk_norm and self.qk_norm_full:
                q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
                k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps)

            q = q.view(B, T, self.H, self.Dh)
            k = k.view(B, T, self.H_kv, self.Dh)
            v = v.view(B, T, self.H_kv, self.Dh)

            if self.has_qk_norm and not self.qk_norm_full:
                q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
                k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps)

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            q = (q.float() * cos + rotate_half(q.float()) * sin).to(self.dtype)
            k = (k.float() * cos + rotate_half(k.float()) * sin).to(self.dtype)

            k_rep = k.repeat_interleave(self.G, dim=1) if self.G > 1 else k
            v_rep = v.repeat_interleave(self.G, dim=1) if self.G > 1 else v

            z = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask)
            z = z.transpose(1, 2).contiguous()  # (B, T, H, Dh)

            if record_z:
                zs.append(z.detach())

            if z_override is not None and z_override_mask is not None:
                m_l = z_override_mask[l].view(1, 1, self.H, 1).to(self.dtype)
                z = (1.0 - m_l) * z + m_l * z_override[l].to(self.dtype)

            if gate is not None:
                if gate.ndim == 2:
                    g = gate[l].view(1, 1, self.H, 1).to(self.dtype)
                else:
                    g = gate[:, l].view(B, 1, self.H, 1).to(self.dtype)
                if z_mean is not None:
                    z = g * z + (1.0 - g) * z_mean[l].to(self.dtype)
                else:
                    z = g * z

            attn_out = F.linear(z.reshape(B, T, self.attn_dim), self.w[p + "self_attn.o_proj.weight"])
            x = x + rms_norm(attn_out, self.w[p + "post_attention_layernorm.weight"], self.eps)

            mid = F.silu(F.linear(x, self.w[p + "mlp.gate_proj.weight"])) * F.linear(x, self.w[p + "mlp.up_proj.weight"])
            mlp_out = F.linear(mid, self.w[p + "mlp.down_proj.weight"])
            x = x + rms_norm(mlp_out, self.w[p + "post_feedforward_layernorm.weight"], self.eps)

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

    def forward_with_z_grads(self, ids, mask):
        """
        Forward pass that records leaf-like retained gradients on every layer's head output z_l (B, T, H, Dh)
        so exact within-task resample attribution grad_z . (z_roll - z) runs in 1 single backward pass!
        """
        B, T = ids.shape
        x = F.embedding(ids, self.embed).detach().requires_grad_(True)
        cos, sin = self._rope(mask)
        amask = self._attn_mask(mask)
        zs = []

        for l in range(self.L):
            p = f"model.layers.{l}."
            q = F.linear(x, self.w[p + "self_attn.q_proj.weight"])
            k = F.linear(x, self.w[p + "self_attn.k_proj.weight"])
            v = F.linear(x, self.w[p + "self_attn.v_proj.weight"])
            if self.has_qk_norm and self.qk_norm_full:
                q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
                k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps)
            q = q.view(B, T, self.H, self.Dh)
            k = k.view(B, T, self.H_kv, self.Dh)
            v = v.view(B, T, self.H_kv, self.Dh)
            if self.has_qk_norm and not self.qk_norm_full:
                q = rms_norm(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
                k = rms_norm(k, self.w[p + "self_attn.k_norm.weight"], self.eps)
            q = (q.transpose(1, 2).float() * cos + rotate_half(q.transpose(1, 2).float()) * sin).to(self.dtype)
            k = (k.transpose(1, 2).float() * cos + rotate_half(k.transpose(1, 2).float()) * sin).to(self.dtype)
            v = v.transpose(1, 2)
            k_rep = k.repeat_interleave(self.G, dim=1) if self.G > 1 else k
            v_rep = v.repeat_interleave(self.G, dim=1) if self.G > 1 else v

            z = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=amask).transpose(1, 2).contiguous()
            z.retain_grad()
            zs.append(z)

            attn_out = F.linear(z.reshape(B, T, self.attn_dim), self.w[p + "self_attn.o_proj.weight"])
            x = x + rms_norm(attn_out, self.w[p + "post_attention_layernorm.weight"], self.eps)
            mid = F.silu(F.linear(x, self.w[p + "mlp.gate_proj.weight"])) * F.linear(x, self.w[p + "mlp.up_proj.weight"])
            mlp_out = F.linear(mid, self.w[p + "mlp.down_proj.weight"])
            x = x + rms_norm(mlp_out, self.w[p + "post_feedforward_layernorm.weight"], self.eps)

        z_final = rms_norm(x[:, -1], self.norm_w, self.eps)
        logits = F.linear(z_final, self.lm_head)
        return logits, zs

    @torch.no_grad()
    def generate_greedy(self, prompt_text, max_new_tokens=32, gate=None):
        ids = torch.tensor([self.tok.encode(prompt_text, add_special_tokens=False).ids],
                           dtype=torch.long, device=self.device)
        gen = []
        for _ in range(max_new_tokens):
            mask = torch.ones_like(ids)
            lg = self.forward(ids, mask, gate=gate)["logits"][0]
            nxt = int(lg.argmax().item())
            if nxt in self.eos_ids:
                break
            gen.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=self.device)], dim=1)
        return self.tok.decode(gen, skip_special_tokens=False)

    def head_weight_vectors(self):
        """Return per-head flattened concatenated (W_Q, W_K, W_V, W_O) vectors on CPU float32: shape (L, H, 4*Dh*D)."""
        out = []
        for l in range(self.L):
            p = f"model.layers.{l}."
            wq = self.w[p + "self_attn.q_proj.weight"].float().cpu().view(self.H, self.Dh, self.D)
            wk = self.w[p + "self_attn.k_proj.weight"].float().cpu().view(self.H_kv, self.Dh, self.D)
            wv = self.w[p + "self_attn.v_proj.weight"].float().cpu().view(self.H_kv, self.Dh, self.D)
            wo = self.w[p + "self_attn.o_proj.weight"].float().cpu().T.contiguous().view(self.H, self.Dh, self.D)
            if self.G > 1:
                wk = wk.repeat_interleave(self.G, dim=0)
                wv = wv.repeat_interleave(self.G, dim=0)
            cat = torch.cat([wq.reshape(self.H, -1), wk.reshape(self.H, -1),
                             wv.reshape(self.H, -1), wo.reshape(self.H, -1)], dim=-1)
            out.append(cat)
        return torch.stack(out, dim=0)
