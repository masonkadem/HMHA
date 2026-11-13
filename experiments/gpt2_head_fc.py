"""Functional connectivity of GPT-2 small's heads on IOI, in the style of fMRI (exploratory, not in the paper).

Activity: for each held-out IOI prompt (task_ioi_wang, 30 templates x 50 prompts, seed 0), the size (L2 norm) of what
each head writes into the residual stream at the final token. One value per head per prompt, like one sample of a
voxel's time series.
Clean-up, as in fMRI: subtract each template's mean (a 'session' effect), z-score each head, regress out the global
signal (the mean over all 144 heads), then correlate every pair of heads (Pearson).
Reliability: the same matrix from odd and even prompts; the correlation of their upper triangles.
Co-activation is not wiring: two heads can rise together because they respond to the same tokens.

  python experiments/gpt2_head_fc.py  ->  results/gpt2_head_fc/fc.pkl
"""
import os, pickle, sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gpt2_ioi import GPT2, L_, H_, D, DH
from gpt2_core import BatchedGPT2, task_ioi_wang

OUT = os.path.join(ROOT, "results", "gpt2_head_fc")


def clean(A, groups):
    """Remove template means, z-score each head, regress out the global signal."""
    A = A.copy()
    for g in np.unique(groups):
        A[groups == g] -= A[groups == g].mean(0)
    A = (A - A.mean(0)) / A.std(0)
    gs = A.mean(1, keepdims=True)
    beta = (A * gs).sum(0) / (gs ** 2).sum()
    return A - gs * beta


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
    model = BatchedGPT2(dev)
    _, test, _ = task_ioi_wang(tok, model, dev, seed=0)
    acts, groups = [], []
    with torch.no_grad():
        for t, g in enumerate(test):
            _, zs = GPT2.__call__(model, g["ids"], record=True)
            per = []
            for l in range(L_):
                Wo = model.w[f"h.{l}.attn.c_proj.weight"].view(H_, DH, D)       # each head's slice of W_O
                write = torch.einsum("bhd,hde->bhe", zs[l][:, -1], Wo)           # (B, H, 768) at the final token
                per.append(write.norm(dim=-1))
            acts.append(torch.cat(per, 1).cpu().numpy())                         # (B, 144)
            groups += [t] * g["ids"].size(0)
    A, groups = np.concatenate(acts), np.array(groups)
    C = np.corrcoef(clean(A, groups).T)
    odd, even = np.arange(len(A)) % 2 == 1, np.arange(len(A)) % 2 == 0
    Co, Ce = (np.corrcoef(clean(A[m], groups[m]).T) for m in (odd, even))
    iu = np.triu_indices(L_ * H_, 1)
    rel = np.corrcoef(Co[iu], Ce[iu])[0, 1]
    print(f"{len(A)} prompts; split-half reliability of the connectivity matrix: r = {rel:.3f}")
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(dict(C=C, C_odd=Co, C_even=Ce, reliability=rel, n=len(A)), open(os.path.join(OUT, "fc.pkl"), "wb"))
    print("wrote", os.path.join(OUT, "fc.pkl"))


if __name__ == "__main__":
    main()
