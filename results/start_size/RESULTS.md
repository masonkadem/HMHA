# Results — Starting-Size Invariance (`start_size`)

## Prediction (pre-registered in `experiments/run_ranks_1_2_3.py`)
Starting from width pairs `(H0, N0)` in `[(8, 16), (16, 32), (32, 64), (64, 128)]` on planted demand `(R=4, k=4)` under fixed rule settings (`alpha = 0.08`, `warm = 0.25`, `stop = 0.90`, `every = 20`, `fade = 100`, `steps = 7000`, `seeds = [0, 1, 2]`), the model converges to `(4h, 4n)` with `rel_loss < 0.02`.

## Outcome
- **11/12 runs across 3 seeds** converged to exact `(4h, 4n)` with `rel_loss <= 0.00003` and `abs_mse <= 0.00002`.
- **9/9 runs** starting at `(16, 32)`, `(32, 64)`, or `(64, 128)` hit exact `(4h, 4n)`.
- **1/12 runs** (`H8_N16_s2.json`, smallest start `H0=8, N0=16`, seed 2) converged to `(4h, 3n)` with `rel_loss = 0.00561` (`abs_mse = 0.09091`).
- Seed-0 gate: **PASS** (proceeded to seeds `1` and `2`).

| Run | Start `(H0, N0)` | Seed | Final Kept | `rel_loss` | `abs_mse` | Runtime (s) |
|---|---|---:|---|---:|---:|---:|
| `H8_N16_s0.json` | `(8, 16)` | 0 | `(4h, 4n)` | 0.00002 | 0.00002 | 88.2 |
| `H16_N32_s0.json` | `(16, 32)` | 0 | `(4h, 4n)` | 0.00002 | 0.00001 | 94.0 |
| `H32_N64_s0.json` | `(32, 64)` | 0 | `(4h, 4n)` | 0.00002 | 0.00001 | 115.0 |
| `H64_N128_s0.json` | `(64, 128)` | 0 | `(4h, 4n)` | 0.00002 | 0.00001 | 164.1 |
| `H8_N16_s1.json` | `(8, 16)` | 1 | `(4h, 4n)` | 0.00003 | 0.00002 | 89.4 |
| `H16_N32_s1.json` | `(16, 32)` | 1 | `(4h, 4n)` | 0.00002 | 0.00002 | 96.4 |
| `H32_N64_s1.json` | `(32, 64)` | 1 | `(4h, 4n)` | 0.00002 | 0.00002 | 116.7 |
| `H64_N128_s1.json` | `(64, 128)` | 1 | `(4h, 4n)` | 0.00002 | 0.00001 | 165.8 |
| `H8_N16_s2.json` | `(8, 16)` | 2 | `(4h, 3n)` | 0.00561 | 0.09091 | 89.6 |
| `H16_N32_s2.json` | `(16, 32)` | 2 | `(4h, 4n)` | 0.00003 | 0.00002 | 95.4 |
| `H32_N64_s2.json` | `(32, 64)` | 2 | `(4h, 4n)` | 0.00003 | 0.00002 | 113.6 |
| `H64_N128_s2.json` | `(64, 128)` | 2 | `(4h, 4n)` | 0.00002 | 0.00001 | 161.6 |

## Caveats
- At the narrowest starting width (`H0=8, N0=16`), 1 of 3 seeds (`seed 2`) dropped 1 needed ReLU neuron (`4h, 3n`), leaving partial residual error on the nonlinear targets (`abs_mse = 0.09091`).
- Tested on planted demand `(R=4, k=4)` at `alpha = 0.08` and `7000` steps.
