"""Functional connectivity of GPT-2 small's heads on IOI, the simplest version (no clean-up steps).

Activity: for each held-out IOI prompt (task_ioi_wang, 30 templates x 50 prompts), the size (L2 norm) of what each head
writes into the residual stream at the final token. That is a 1500 x 144 table: one row per prompt, one column per head.
Connectivity: the ordinary correlation between two columns.

  python experiments/gpt2_head_fc_simple.py --seed 0  ->  results/gpt2_head_fc/activity_s0.npy  (1500 x 144)
"""
import argparse, os, sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gpt2_ioi import GPT2, L_, H_, D, DH
from gpt2_core import BatchedGPT2, task_ioi_wang

OUT = os.path.join(ROOT, "results", "gpt2_head_fc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
    model = BatchedGPT2(dev)
    _, test, _ = task_ioi_wang(tok, model, dev, seed=a.seed)
    rows = []
    with torch.no_grad():
        for g in test:
            _, zs = GPT2.__call__(model, g["ids"], record=True)
            per = [torch.einsum("bhd,hde->bhe", zs[l][:, -1], model.w[f"h.{l}.attn.c_proj.weight"].view(H_, DH, D)).norm(dim=-1)
                   for l in range(L_)]
            rows.append(torch.cat(per, 1).cpu().numpy())
    A = np.concatenate(rows)
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, f"activity_s{a.seed}.npy"), A)
    print("wrote", os.path.join(OUT, f"activity_s{a.seed}.npy"), A.shape)


if __name__ == "__main__":
    main()
