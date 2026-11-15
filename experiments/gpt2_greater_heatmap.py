"""Greater-than probability heatmaps, as in Hanna et al. (2023): for each start year YY (02-98), the probability GPT-2
small gives each two-digit end year, averaged over the event nouns. Three settings: the full model, the 7 heads of the
published circuit, and the 6 heads our rule kept (seed 0), every other head mean-ablated as in gpt2_core.py.
  python experiments/gpt2_greater_heatmap.py  ->  results/gpt2_core/greater_heatmaps.pkl
"""
import os, pickle, sys
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpt2_core import BatchedGPT2, task_greater, NOUNS, L_, H_, ROOT

HANNA = [(5, 1), (5, 5), (6, 9), (7, 10), (8, 8), (8, 11), (9, 1)]
dev = torch.device("cuda")
tok = Tokenizer.from_file(hf_hub_download("gpt2", "tokenizer.json"))
model = BatchedGPT2(dev)
E = model.w["wte.weight"]
YY = torch.tensor([tok.encode(f"{y:02d}").ids[0] for y in range(100)], device=dev)
_, test, _ = task_greater(tok, model, dev, 0)
zm = test[0]["zmean"]
T = test[0]["ids"].size(1)
nouns = [n for n in NOUNS if all(len(tok.encode(f"The {n} lasted from the year 17{y:02d} to the year 17").ids) == T
                                 for y in range(2, 99))]
ours = [tuple(h) for h in pickle.load(open(os.path.join(ROOT, "results", "gpt2_core", "greater_pf0.01_s0.pkl"), "rb"))["kept"]]


def gate_of(heads):
    g = torch.zeros(1, L_, H_, device=dev)
    for l, h in heads:
        g[0, l, h] = 1
    return g


out = dict(years=list(range(2, 99)), nouns=nouns, ours=ours)
for name, gate in (("full", torch.ones(1, L_, H_, device=dev)), ("published", gate_of(HANNA)), ("ours", gate_of(ours))):
    rows = []
    for y in range(2, 99):
        ids = torch.tensor([tok.encode(f"The {n} lasted from the year 17{y:02d} to the year 17").ids for n in nouns],
                           device=dev)
        h = model.hidden(ids, gate.repeat(len(nouns), 1, 1), zm, [-1])
        rows.append((h[:, 0] @ E[YY].T).softmax(-1).mean(0).cpu())
    out[name] = torch.stack(rows).numpy()                  # (97 start years, 100 end years)
    print(name, "done", flush=True)
pickle.dump(out, open(os.path.join(ROOT, "results", "gpt2_core", "greater_heatmaps.pkl"), "wb"))
print("wrote results/gpt2_core/greater_heatmaps.pkl, nouns:", len(nouns))
