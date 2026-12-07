"""Sequential GPU runner for Pilot 1 (core_shared) and Pilot 3 (core_backups) across 3 seeds."""
import os
import subprocess
import sys
import time

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S_SHARED = os.path.join(ROOT, "experiments", "core_shared_pilot.py")
S_BACKUPS = os.path.join(ROOT, "experiments", "core_backups_pilot.py")


def run_job(script, args_list):
    cmd = [PY, script, *args_list]
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    t0 = time.time()
    print("=== SELF TESTS ===", flush=True)
    run_job(S_SHARED, ["--self_test"])
    run_job(S_BACKUPS, ["--self_test"])

    for seed in (0, 1, 2):
        print(f"\n=== SEED {seed} PILOT 1 (core_shared) ===", flush=True)
        run_job(S_SHARED, ["--seed", str(seed)])
        run_job(S_SHARED, ["--seed", str(seed), "--dense"])

        print(f"\n=== SEED {seed} PILOT 3 (core_backups) ===", flush=True)
        for arm in ("aware", "blind", "lean"):
            run_job(S_BACKUPS, ["--arm", arm, "--seed", str(seed)])

    print(f"\nALL PILOTS COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
