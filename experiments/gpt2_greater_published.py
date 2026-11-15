"""Greater-than on frozen GPT-2 small: held-out accuracy and probability difference of the full model, the 7 heads of
the published circuit (Hanna et al. 2023) and the heads our rule kept (results/gpt2_core/greater_pf0.01_s*.pkl), with
every other head mean-ablated exactly as in gpt2_core.py. Same held-out prompts as the rule runs (seeds 0-4).
Probability difference: probability on years after YY minus on years up to YY, over the 100 two-digit years.
  python experiments/gpt2_greater_published.py  ->  results/gpt2_core/greater_published.pkl
"""
import os, pickle, sys
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpt2_core import BatchedGPT2, task_greater, L_, H_, ROOT

HANNA = [(5, 1), (5, 5), (6, 9), (7, 10), (8, 8), (8, 11), (9, 1)]
dev = torch.device("cuda")
tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
model = BatchedGPT2(dev)
E = model.w["wte.weight"]
YY = torch.tensor([tok.encode(f"{y:02d}").ids[0] for y in range(100)], device=dev)


def gate_of(heads):
    g = torch.zeros(1, L_, H_, device=dev)
    for l, h in heads:
        g[0, l, h] = 1
    return g


out = {}
for seed in range(5):
    run = pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", f"greater_pf0.01_s{seed}.pkl"), "rb"))
    _, test, _ = task_greater(tok, model, dev, seed)
    g = test[0]
    res = {}
    for name, gate in (("full", torch.ones(1, L_, H_, device=dev)), ("published", gate_of(HANNA)),
                       ("ours", gate_of(map(tuple, run["kept"])))):
        n = g["ids"].size(0)
        h = model.hidden(g["ids"], gate.repeat(n, 1, 1), g["zmean"], g["pos"])
        p = (h[:, 0] @ E[YY].T).softmax(-1)
        later = torch.arange(100, device=dev)[None, :] > g["y"][:, None]
        pl = (p * later).sum(1)
        res[name] = dict(acc=float((pl > 0.5).float().mean()), pdiff=float((2 * pl - 1).mean()))
    out[seed] = res
    print(seed, {k: (round(v["acc"], 3), round(v["pdiff"], 3)) for k, v in res.items()},
          "| ours matches the stored test acc:", round(run["test"][1], 3), flush=True)
pickle.dump(out, open(os.path.join(ROOT, "results", "gpt2_core", "greater_published.pkl"), "wb"))
print("wrote results/gpt2_core/greater_published.pkl")
