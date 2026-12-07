"""Sequential GPU runner for Ranks 2, 1, and 3:
1. Run seed-0 pilots for all three experiments with locked settings.
2. Evaluate pre-registered seed-0 gates.
3. Automatically run seeds 1 and 2 for every experiment whose seed-0 pilot passes.
"""
import json, os, subprocess, sys, time

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "experiments", "planted_spotlight.py")


def run_job(args_list):
    cmd = [PY, SCRIPT, *args_list]
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_rank2(seed):
    out_dir = os.path.join(ROOT, "results", "planted_minimal")
    out = []
    for R, k in [(2, 2), (4, 4), (8, 8)]:
        for H, NN in [(R, k), (R - 1, k), (R, k - 1)]:
            fname = f"R{R}_k{k}_H{H}_N{NN}_s{seed}.json"
            run_job([
                "--R", str(R), "--k", str(k), "--H", str(H), "--NN", str(NN),
                "--dense", "--steps", "5000", "--seed", str(seed),
                "--out_dir", out_dir, "--fname", fname,
            ])
            out.append(json.load(open(os.path.join(out_dir, fname))))
    return out


def gate_rank2(rows):
    by_key = {(d["R"], d["k"], d["H_init"], d["NN_init"]): d for d in rows}
    ok = True
    for R, k in [(2, 2), (4, 4), (8, 8)]:
        d_full = by_key[(R, k, R, k)]
        d_mh = by_key[(R, k, R - 1, k)]
        d_mn = by_key[(R, k, R, k - 1)]
        ok_full = (d_full["rel_loss"] < 0.02) and (d_full["abs_mse_per_coord"] < 0.02)
        ok_mh = d_mh["rel_loss"] >= (1.0 / R - 0.02)
        ok_mn = d_mn["abs_mse_per_coord"] >= (0.30 / k)
        ok &= ok_full and ok_mh and ok_mn
    return ok


def run_rank1(seed):
    out_dir = os.path.join(ROOT, "results", "start_size")
    out = []
    for H, NN in [(8, 16), (16, 32), (32, 64), (64, 128)]:
        fname = f"H{H}_N{NN}_s{seed}.json"
        run_job([
            "--R", "4", "--k", "4", "--H", str(H), "--NN", str(NN),
            "--alpha", "0.08", "--warm", "0.25", "--stop", "0.90",
            "--every", "20", "--fade", "100", "--steps", "7000", "--seed", str(seed),
            "--out_dir", out_dir, "--fname", fname,
        ])
        out.append(json.load(open(os.path.join(out_dir, fname))))
    return out


def gate_rank1(rows):
    solved = all(d["rel_loss"] < 0.02 for d in rows)
    exact = sum((d["heads"] == 4) and (d["neurons"] == 4) for d in rows)
    within1 = all((3 <= d["heads"] <= 5) and (d["neurons"] == 4) for d in rows)
    return solved and (exact >= 3) and within1


def run_rank3(seed):
    out_dir = os.path.join(ROOT, "results", "joint_plateau")
    out = []
    for a in [0.015, 0.03, 0.06, 0.12, 0.20, 0.35]:
        fname = f"a{a:g}_s{seed}.json"
        run_job([
            "--R", "4", "--k", "4", "--H", "32", "--NN", "64",
            "--alpha", str(a), "--warm", "0.25", "--stop", "0.90",
            "--every", "20", "--fade", "100", "--steps", "5000", "--seed", str(seed),
            "--out_dir", out_dir, "--fname", fname,
        ])
        out.append(json.load(open(os.path.join(out_dir, fname))))
    return out


def gate_rank3(rows):
    by_a = {d["alpha"]: d for d in rows}
    plat = [by_a[a] for a in (0.03, 0.06, 0.12)]
    plat_solved = all(d["rel_loss"] < 0.02 for d in plat)
    plat_exact = sum((d["heads"] == 4) and (d["neurons"] == 4) for d in plat)
    d_col = by_a[0.35]
    collapsed = (d_col["heads"] + d_col["neurons"] <= 2) and (d_col["rel_loss"] > 0.5)
    return plat_solved and (plat_exact >= 2) and collapsed


def main():
    t0 = time.time()
    print("=== SEED 0 PILOTS ===", flush=True)
    print("\n--- Rank 2 (Joint Minimality) seed 0 ---", flush=True)
    r2_s0 = run_rank2(0)
    p2 = gate_rank2(r2_s0)
    print(f"Rank 2 seed-0 gate: {'PASS' if p2 else 'FAIL'}", flush=True)

    print("\n--- Rank 1 (Starting-Size Invariance) seed 0 ---", flush=True)
    r1_s0 = run_rank1(0)
    p1 = gate_rank1(r1_s0)
    print(f"Rank 1 seed-0 gate: {'PASS' if p1 else 'FAIL'}", flush=True)

    print("\n--- Rank 3 (Joint Plateau) seed 0 ---", flush=True)
    r3_s0 = run_rank3(0)
    p3 = gate_rank3(r3_s0)
    print(f"Rank 3 seed-0 gate: {'PASS' if p3 else 'FAIL'}", flush=True)

    n_pass = int(p1) + int(p2) + int(p3)
    if n_pass <= 1:
        print(f"\nSTOPPING BEFORE SEEDS 1-2: only {n_pass}/3 seed-0 pilots passed.", flush=True)
        return

    print("\n=== SEEDS 1-2 CONFIRMATION ===", flush=True)
    for seed in (1, 2):
        if p2:
            print(f"\n--- Rank 2 seed {seed} ---", flush=True)
            run_rank2(seed)
        if p1:
            print(f"\n--- Rank 1 seed {seed} ---", flush=True)
            run_rank1(seed)
        if p3:
            print(f"\n--- Rank 3 seed {seed} ---", flush=True)
            run_rank3(seed)

    print(f"\nALL RANKS COMPLETE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
