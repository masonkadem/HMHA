"""Sequential runner for Studies 1, 2, and 3 on a given model (single GPU, live unbuffered output)."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
model_name = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-1.7B"

scripts = ["run_study1_cross_conflict.py"]
if "Qwen3" in model_name:
    scripts.append("run_study2_think_vs_nothink.py")
scripts.append("run_study3_fade_healing.py")

t_all = time.time()
for sc in scripts:
    print(f"\n{'='*70}\nLAUNCHING {sc} ({model_name})\n{'='*70}", flush=True)
    t0 = time.time()
    p = subprocess.run([PY, "-u", os.path.join(HERE, sc), model_name])
    if p.returncode != 0:
        print(f"FAILED {sc} with exit code {p.returncode}", flush=True)
        sys.exit(p.returncode)
    print(f"COMPLETED {sc} in {time.time() - t0:.1f}s", flush=True)

print(f"\nALL STUDIES COMPLETED FOR {model_name} IN {time.time() - t_all:.1f}s!", flush=True)
