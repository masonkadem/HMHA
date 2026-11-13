"""Composition scores between the heads of GPT-2 small, from the weights alone (Elhage et al. 2021).

For a writer head A in an earlier layer and a reader head B, with x a row vector:
  A writes          x W_V^A W_O^A                      OV_A = W_V^A W_O^A        (768 x 768)
  B scores          (x_q W_Q^B)(x_k W_K^B)^T           QK_B = W_Q^B (W_K^B)^T    (768 x 768)
  Q-composition     A's output feeds B's queries       OV_A QK_B
  K-composition     A's output feeds B's keys          QK_B OV_A^T
  V-composition     A's output feeds B's values        OV_A OV_B
score = ||product||_F / (||first||_F ||second||_F). The gain of each layer norm is folded into the matrices that
read from it; its normalisation is ignored, as in Elhage et al. Each score is also given as a z-score against all
pairs of the same type (every earlier writer for every reader), so 'strong' means strong for GPT-2 small.

  python experiments/gpt2_composition.py  ->  results/gpt2_composition/scores.pkl
"""
import os, pickle
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "gpt2_composition")
L_, H_, D, DH = 12, 12, 768, 64


def main():
    w = {k.replace("transformer.", ""): v.double() for k, v in load_file(hf_hub_download("gpt2", "model.safetensors")).items()}
    OV, QK = {}, {}
    for l in range(L_):
        g = w[f"h.{l}.ln_1.weight"][:, None]                 # layer-norm gain folded into what reads from it
        q, k, v = (g * w[f"h.{l}.attn.c_attn.weight"]).split(D, dim=1)
        o = w[f"h.{l}.attn.c_proj.weight"]
        for h in range(H_):
            s = slice(h * DH, (h + 1) * DH)
            OV[l, h] = v[:, s] @ o[s, :]
            QK[l, h] = q[:, s] @ k[:, s].T
    nOV = {a: torch.linalg.norm(m) for a, m in OV.items()}
    nQK = {a: torch.linalg.norm(m) for a, m in QK.items()}
    heads = [(l, h) for l in range(L_) for h in range(H_)]
    S = {t: {} for t in "QKV"}
    for B in heads:
        for A in heads:
            if A[0] >= B[0]:
                continue
            S["Q"][A, B] = float(torch.linalg.norm(OV[A] @ QK[B]) / (nOV[A] * nQK[B]))
            S["K"][A, B] = float(torch.linalg.norm(QK[B] @ OV[A].T) / (nQK[B] * nOV[A]))
            S["V"][A, B] = float(torch.linalg.norm(OV[A] @ OV[B]) / (nOV[A] * nOV[B]))
    Z = {}
    for t, d in S.items():
        v = np.array(list(d.values()))
        Z[t] = {p: (s - v.mean()) / v.std() for p, s in d.items()}
        print(f"{t}-composition: {len(v)} pairs, mean {v.mean():.4f}, sd {v.std():.4f}")
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(score=S, z=Z), open(os.path.join(OUT, "scores.pkl"), "wb"))
    print("wrote", os.path.join(OUT, "scores.pkl"))


if __name__ == "__main__":
    main()
