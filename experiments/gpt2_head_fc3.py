"""Head activity in GPT-2 small on IOI, round 3: does activity predict anything? (exploratory)

Same activity as gpt2_head_fc_simple.py: for each held-out IOI prompt (task_ioi_wang, 30 templates x 50 prompts,
prompt seed --seed), the size of what each head writes at the final token. Plus, per prompt, the full model's logit
difference: correct name minus subject name.
  1  'task map'      for each head, the correlation across prompts between its activity and the logit difference
                     (like a task-fMRI map). Compared with the heads the rule keeps in all 5 seeds
                     (results/gpt2_ioi_wang): AUC of |r| for kept against all other heads, and how many of the
                     top-19 heads by |r| are kept heads.
  2  'cover'         for each kept head A: replace A by its mean output (as the rule does) and record the change in
                     every other head's mean activity, in units of that head's spread across prompts. Compared with
                     the plain correlation between A and that head.

  python experiments/gpt2_head_fc3.py --seed 0  ->  results/gpt2_head_fc/round3_s0.npz
"""
import argparse, os, pickle, sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gpt2_ioi import GPT2, L_, H_, D, DH
from gpt2_core import BatchedGPT2, task_ioi_wang

OUT = os.path.join(ROOT, "results", "gpt2_head_fc")


def run(model, test, gate=None):
    """Activity (prompts x 144) and logit difference (prompts) with the given valves."""
    acts, ld = [], []
    with torch.no_grad():
        for g in test:
            logits, zs = GPT2.__call__(model, g["ids"], gate=gate, zmean=g["zmean"] if gate is not None else None, record=True)
            if gate is not None:                       # recorded z is before the valve; closed heads write their mean
                zs = [gate[l].view(1, 1, H_, 1) * z + (1 - gate[l].view(1, 1, H_, 1)) * g["zmean"][l] for l, z in enumerate(zs)]
            per = [torch.einsum("bhd,hde->bhe", zs[l][:, -1], model.w[f"h.{l}.attn.c_proj.weight"].view(H_, DH, D)).norm(dim=-1)
                   for l in range(L_)]
            acts.append(torch.cat(per, 1).cpu().numpy())
            ld.append((logits.gather(1, g["io"][:, None]) - logits.gather(1, g["s"][:, None]))[:, 0].cpu().numpy())
    return np.concatenate(acts), np.concatenate(ld)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
    model = BatchedGPT2(dev)
    _, test, _ = task_ioi_wang(tok, model, dev, seed=a.seed)
    R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
    t = {}
    for r in R:
        for h in map(tuple, r["kept"]):
            t[h] = t.get(h, 0) + 1
    kept = sorted(h for h, c in t.items() if c == len(R))
    ki = [l * H_ + h for l, h in kept]

    A, ld = run(model, test)
    task_r = np.array([np.corrcoef(A[:, j], ld)[0, 1] for j in range(L_ * H_)])
    is_kept = np.isin(np.arange(L_ * H_), ki)
    top = np.argsort(-np.abs(task_r))[:len(kept)]
    print(f"[seed {a.seed}] task map: AUC of |r| kept vs other = {auc(np.abs(task_r[is_kept]), np.abs(task_r[~is_kept])):.3f}; "
          f"top-{len(kept)} by |r| contains {int(is_kept[top].sum())} kept heads (chance {len(kept) ** 2 / 144:.1f})")

    C = np.corrcoef(A.T)
    sd, mu = A.std(0), A.mean(0)
    shift = np.full((len(kept), L_ * H_), np.nan)
    for i, (l, h) in enumerate(kept):
        gate = torch.ones(L_, H_, device=dev); gate[l, h] = 0
        Ab, _ = run(model, test, gate)
        shift[i] = (Ab.mean(0) - mu) / sd
        shift[i, l * H_ + h] = np.nan
    later = np.array([[j // H_ > l for j in range(L_ * H_)] for l, _ in kept])
    rs = [np.corrcoef(C[k][later[i]], shift[i][later[i]])[0, 1] for i, k in enumerate(ki)]
    print(f"[seed {a.seed}] cover: per removed kept head, corr(r with it, shift when it is removed) over later heads: "
          f"median {np.median(rs):.3f}, positive in {sum(r > 0 for r in rs)}/{len(rs)}")
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"round3_s{a.seed}.npz"), task_r=task_r, ld=ld, kept=np.array(kept), C=C, shift=shift,
             cover_r=np.array(rs))
    print("wrote", os.path.join(OUT, f"round3_s{a.seed}.npz"))


if __name__ == "__main__":
    main()
