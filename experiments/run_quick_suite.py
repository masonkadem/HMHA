"""Sequential GPU runner for the three fast direction-check experiments."""
import subprocess, sys, os, time

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

cmds = [
    # 1. Tiny Shakespeare from scratch: heads + 32-neuron MLP blocks (exact 1:1 weight parity with heads!)
    [PY, "experiments/lm_sizing/lm_size_mlp.py", "--mode", "dense", "--seed", "0"],
    [PY, "experiments/lm_sizing/lm_size_mlp.py", "--mode", "rule", "--frac", "0.01", "--seed", "0"],
    [PY, "experiments/lm_sizing/lm_size_mlp.py", "--mode", "rule", "--frac", "0.005", "--seed", "0"],

    # 2. Full 3x3 planted heads + neurons grid with target-free L_triv weight-share upkeep (budget=2.7, warm=0.25)
    *[
        [PY, "experiments/planted_selfsize.py", "--R", str(R), "--k", str(k), "--budget", "2.7", "--warm", "0.25", "--refit_wo", "0", "--seed", "0"]
        for R in (2, 4, 8) for k in (2, 4, 8)
    ],

    # 3. GPT-2 frozen MLP blocks (nb=16, prefix-cached): coact vs index control on greater-than & factual
    [PY, "experiments/gpt2_mlp_coact.py", "--task", "greater", "--grouping", "coact", "--nb", "16", "--budget", "1.44", "--seed", "0"],
    [PY, "experiments/gpt2_mlp_coact.py", "--task", "greater", "--grouping", "index", "--nb", "16", "--budget", "1.44", "--seed", "0"],
    [PY, "experiments/gpt2_mlp_coact.py", "--task", "factual", "--grouping", "coact", "--nb", "16", "--budget", "1.44", "--seed", "0"],
    [PY, "experiments/gpt2_mlp_coact.py", "--task", "factual", "--grouping", "index", "--nb", "16", "--budget", "1.44", "--seed", "0"],
]

t0 = time.time()
for i, cmd in enumerate(cmds, 1):
    print(f"\n=== [{i}/{len(cmds)}] {' '.join(cmd[1:])} ===", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
print(f"\nALL DONE in {time.time() - t0:.0f}s", flush=True)
