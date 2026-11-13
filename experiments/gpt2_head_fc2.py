"""Head functional connectivity in GPT-2 small on IOI, round 2: is the role structure real, can co-activation find
the roles without labels, and does pruning make the network more modular?

Activity and clean-up as in gpt2_head_fc.py: the size of each head's write at the final token, one value per held-out
IOI prompt (task_ioi_wang, prompt seed --seed); template means removed, heads z-scored, global signal regressed out;
Pearson correlation between heads.
  1  role structure    kept heads (all 5 seeds at the lowest upkeep, results/gpt2_ioi_wang): mean r of pairs with the
                       same published role minus pairs with different roles; null = role labels shuffled among them
     robustness        the same statistic with no global-signal removal, with no template removal, and with activity
                       averaged over all positions instead of the final token
  2  roles, no labels  the 26 heads of the published circuit clustered by co-activation (average linkage on 1 - r,
                       cut at the number of roles); adjusted Rand index against the published roles; null = shuffled roles
  3  pruning           the same activity with only the kept heads open (others replaced by their mean output, as in the
                       rule): modularity Q of the kept heads under the role partition (positive correlations as
                       weights), full model against pruned model

  python experiments/gpt2_head_fc2.py --seed 0  ->  results/gpt2_head_fc/round2_s0.json
"""
import argparse, json, os, sys
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from gpt2_ioi import GPT2, L_, H_, D, DH
from gpt2_core import BatchedGPT2, task_ioi_wang
import pickle

OUT = os.path.join(ROOT, "results", "gpt2_head_fc")
WANG = {"previous token": [(2, 2), (4, 11)], "duplicate token": [(0, 1), (0, 10), (3, 0)],
        "induction": [(5, 5), (5, 8), (5, 9), (6, 9)], "S-inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
        "name movers": [(9, 6), (9, 9), (10, 0)],
        "backup name movers": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
        "negative name movers": [(10, 7), (11, 10)]}
ROLE = {h: r for r, hs in WANG.items() for h in hs}
idx = lambda h: h[0] * H_ + h[1]


def clean(A, groups, template=True, gsr=True):
    A = A.copy()
    if template:
        for g in np.unique(groups):
            A[groups == g] -= A[groups == g].mean(0)
    A = (A - A.mean(0)) / A.std(0)
    if gsr:
        gs = A.mean(1, keepdims=True)
        A = A - gs * ((A * gs).sum(0) / (gs ** 2).sum())
    return A


def activity(model, test, gate=None, all_pos=False):
    acts, groups = [], []
    with torch.no_grad():
        for t, g in enumerate(test):
            _, zs = GPT2.__call__(model, g["ids"], gate=gate, zmean=g["zmean"] if gate is not None else None, record=True)
            per = []
            for l in range(L_):
                Wo = model.w[f"h.{l}.attn.c_proj.weight"].view(H_, DH, D)
                z = zs[l] if all_pos else zs[l][:, -1:]
                per.append(torch.einsum("bthd,hde->bthe", z, Wo).norm(dim=-1).mean(1))   # (B, H)
            acts.append(torch.cat(per, 1).cpu().numpy())
            groups += [t] * g["ids"].size(0)
    return np.concatenate(acts), np.array(groups)


def role_gap(C, heads, labels):
    same, diff = [], []
    for i, a in enumerate(heads):
        for j in range(i + 1, len(heads)):
            (same if labels[i] == labels[j] else diff).append(C[idx(a), idx(heads[j])])
    return float(np.mean(same) - np.mean(diff))


def perm_p(C, heads, labels, stat, rng, n=10000):
    obs = stat(C, heads, labels)
    null = np.array([stat(C, heads, list(rng.permutation(labels))) for _ in range(n)])
    return obs, float((1 + np.sum(null >= obs)) / (n + 1)), float(np.percentile(null, 95))


def ari(a, b):
    """Adjusted Rand index of two labelings."""
    from math import comb
    a, b = np.asarray(a), np.asarray(b)
    ua, ub = np.unique(a), np.unique(b)
    M = np.array([[np.sum((a == x) & (b == y)) for y in ub] for x in ua])
    s = sum(comb(int(v), 2) for v in M.ravel())
    sa, sb = sum(comb(int(v), 2) for v in M.sum(1)), sum(comb(int(v), 2) for v in M.sum(0))
    e = sa * sb / comb(len(a), 2)
    return float((s - e) / (0.5 * (sa + sb) - e))


def cluster(C, heads, k):
    """Average-linkage clustering on 1 - r, cut at k clusters."""
    S = [[i] for i in range(len(heads))]
    Dm = 1 - np.array([[C[idx(a), idx(b)] for b in heads] for a in heads])
    while len(S) > k:
        best = min(((np.mean(Dm[np.ix_(S[i], S[j])]), i, j) for i in range(len(S)) for j in range(i + 1, len(S))))
        _, i, j = best
        S[i] = S[i] + S[j]; del S[j]
    lab = np.zeros(len(heads), int)
    for c, members in enumerate(S):
        lab[members] = c
    return lab


def ari_stat(C, heads, labels):
    return ari(cluster(C, heads, len(set(labels))), labels)


def modularity(C, heads, labels):
    W = np.clip(np.array([[C[idx(a), idx(b)] for b in heads] for a in heads]), 0, None)
    np.fill_diagonal(W, 0)
    k, m2 = W.sum(1), W.sum()
    same = np.equal.outer(labels, labels)
    return float(((W - np.outer(k, k) / m2) * same).sum() / m2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
    model = BatchedGPT2(dev)
    _, test, _ = task_ioi_wang(tok, model, dev, seed=a.seed)
    R = [pickle.load(open(os.path.join(ROOT, "results", "gpt2_ioi_wang", f"ioiwang_pf0.01_s{s}.pkl"), "rb")) for s in range(5)]
    times = {}
    for r in R:
        for h in map(tuple, r["kept"]):
            times[h] = times.get(h, 0) + 1
    kept = sorted(h for h, c in times.items() if c == len(R))
    kl = [ROLE.get(h, f"outside {h}") for h in kept]
    circ = sorted(ROLE); cl = [ROLE[h] for h in circ]

    A, groups = activity(model, test)
    Apos, _ = activity(model, test, all_pos=True)
    gate = torch.zeros(L_, H_, device=dev)
    for h in kept:
        gate[h] = 1
    Apr, _ = activity(model, test, gate=gate)
    corr = lambda X: np.corrcoef(X.T)
    C = corr(clean(A, groups))
    out = dict(seed=a.seed, n=len(A), kept=[list(h) for h in kept])
    obs, p, q95 = perm_p(C, kept, kl, role_gap, rng)
    out["role_gap"] = dict(obs=obs, p=p, null95=q95)
    out["role_gap_variants"] = {
        "no global signal removal": role_gap(corr(clean(A, groups, gsr=False)), kept, kl),
        "no template removal": role_gap(corr(clean(A, groups, template=False)), kept, kl),
        "all positions": role_gap(corr(clean(Apos, groups)), kept, kl)}
    obs, p, q95 = perm_p(C, circ, cl, ari_stat, rng, n=2000)
    out["roles_unsupervised"] = dict(ari=obs, p=p, null95=q95, clusters=[int(x) for x in cluster(C, circ, len(set(cl)))],
                                     heads=[list(h) for h in circ], roles=cl)
    Cp = corr(clean(Apr, groups))
    out["modularity"] = dict(full=modularity(C, kept, kl), pruned=modularity(Cp, kept, kl))
    out["role_gap_pruned"] = role_gap(Cp, kept, kl)
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, f"C_full_s{a.seed}.npy"), C); np.save(os.path.join(OUT, f"C_pruned_s{a.seed}.npy"), Cp)
    json.dump(out, open(os.path.join(OUT, f"round2_s{a.seed}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("kept",)}, indent=1))


if __name__ == "__main__":
    main()
