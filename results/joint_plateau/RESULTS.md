# Results — Joint Upkeep Plateau (`joint_plateau`)

## Prediction (pre-registered in `experiments/run_ranks_1_2_3.py`)
Sweeping upkeep multiplier `alpha` across `[0.015, 0.03, 0.06, 0.12, 0.20, 0.35]` at `R=4, k=4`, `H0=32, N0=64`, `warm=0.25, stop=0.90, every=20, fade=100, steps=5000`, `seeds=[0, 1, 2]`, the rule maintains exact `(4h, 4n)` with `rel_loss < 0.02` across the central plateau (`[0.03, 0.12]`) and collapses (`heads + neurons <= 2`, `rel_loss > 0.5`) at `alpha = 0.35`.

## Outcome
- **12/12 runs** across `alpha in [0.03, 0.06, 0.12, 0.20]` (a `6.7x` span) kept exact `(4h, 4n)` across all `3` seeds with `rel_loss <= 0.00004` and `abs_mse <= 0.00002`.
- At `alpha = 0.015`, **2/3 seeds** (`seed 0`, `seed 2`) kept exact `(4h, 4n)` while **1/3** (`a0.015_s1.json`, `seed 1`) kept `(5h, 4n)` (`rel_loss = 4.332e-06`, `abs_mse = 5.472e-06`).
- At `alpha = 0.35`, **3/3 seeds** collapsed to `(0h, 1n)` with `rel_loss` in `[1.00018, 1.00029]`.
- Seed-0 gate: **PASS** (proceeded to seeds `1` and `2`).

| Run | `alpha` | Seed | Final Kept | `rel_loss` | `abs_mse` | Runtime (s) |
|---|---:|---:|---|---:|---:|---:|
| `a0.015_s0.json` | 0.015 | 0 | `(4h, 4n)` | 0.00003 | 0.00002 | 84.7 |
| `a0.015_s1.json` | 0.015 | 1 | `(5h, 4n)` | 0.00000 | 0.00001 | 85.7 |
| `a0.015_s2.json` | 0.015 | 2 | `(4h, 4n)` | 0.00004 | 0.00002 | 84.8 |
| `a0.03_s0.json` | 0.03 | 0 | `(4h, 4n)` | 0.00003 | 0.00002 | 85.4 |
| `a0.03_s1.json` | 0.03 | 1 | `(4h, 4n)` | 0.00004 | 0.00002 | 85.7 |
| `a0.03_s2.json` | 0.03 | 2 | `(4h, 4n)` | 0.00004 | 0.00002 | 85.6 |
| `a0.06_s0.json` | 0.06 | 0 | `(4h, 4n)` | 0.00003 | 0.00002 | 85.3 |
| `a0.06_s1.json` | 0.06 | 1 | `(4h, 4n)` | 0.00004 | 0.00002 | 148.3 |
| `a0.06_s2.json` | 0.06 | 2 | `(4h, 4n)` | 0.00004 | 0.00002 | 85.7 |
| `a0.12_s0.json` | 0.12 | 0 | `(4h, 4n)` | 0.00003 | 0.00002 | 85.0 |
| `a0.12_s1.json` | 0.12 | 1 | `(4h, 4n)` | 0.00004 | 0.00002 | 85.8 |
| `a0.12_s2.json` | 0.12 | 2 | `(4h, 4n)` | 0.00004 | 0.00002 | 89.1 |
| `a0.2_s0.json` | 0.20 | 0 | `(4h, 4n)` | 0.00003 | 0.00002 | 84.8 |
| `a0.2_s1.json` | 0.20 | 1 | `(4h, 4n)` | 0.00004 | 0.00002 | 93.2 |
| `a0.2_s2.json` | 0.20 | 2 | `(4h, 4n)` | 0.00004 | 0.00002 | 81.8 |
| `a0.35_s0.json` | 0.35 | 0 | `(0h, 1n)` | 1.00029 | 0.35552 | 85.3 |
| `a0.35_s1.json` | 0.35 | 1 | `(0h, 1n)` | 1.00019 | 0.35550 | 87.3 |
| `a0.35_s2.json` | 0.35 | 2 | `(0h, 1n)` | 1.00018 | 0.35549 | 84.2 |

## Caveats
- At `alpha = 0.015`, 1 of 3 seeds (`seed 1`) retained 1 redundant head (`5h, 4n`) because split/shared heads split collateral value above low upkeep.
- Evaluated on a single planted task setting (`R=4, k=4`, `H0=32, N0=64`, `steps=5000`).
