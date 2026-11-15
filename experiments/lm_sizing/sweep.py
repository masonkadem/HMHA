"""Phase 1: rule at three upkeeps and dense, 3 seeds.  Phase 2: each rule run's per-layer head allocation trained
from scratch with fixed heads, against a uniform allocation with the same number of heads (same seed)."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "..", "results", "lm_sizing")
run = lambda *args: subprocess.run([sys.executable, os.path.join(HERE, "lm_size.py"), *map(str, args)], check=True)
FRACS, SEEDS = (0.001, 0.003, 0.01), (0, 1, 2)
for s in SEEDS:
    for f in FRACS:
        if not os.path.exists(os.path.join(OUT, f"rule_{f}_s{s}.json")): run("--mode", "rule", "--frac", f, "--seed", s)
    if not os.path.exists(os.path.join(OUT, f"dense_all_s{s}.json")): run("--mode", "dense", "--seed", s)
for s in SEEDS:
    for f in FRACS:
        r = json.load(open(os.path.join(OUT, f"rule_{f}_s{s}.json"))); n = r["heads"]
        uni = [n // 4 + (l < n % 4) for l in range(4)]
        for alloc, tag in ((r["per_layer"], f"_from{f}"), (uni, f"_uniform{f}")):
            name = f"fixed_{'-'.join(map(str, alloc))}{tag}_s{s}.json"
            if not os.path.exists(os.path.join(OUT, name)):
                run("--mode", "fixed", "--alloc", ",".join(map(str, alloc)), "--tag", tag, "--seed", s)
print("done")
