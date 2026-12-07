# Results — Joint Minimality (`planted_minimal`)

## Prediction (pre-registered in `experiments/run_ranks_1_2_3.py`)
Dense training from scratch (`steps=5000`, `--dense`) on `(R, k)` in `[(2, 2), (4, 4), (8, 8)]` should succeed at exact planted size `(R, k)` (`rel_loss < 0.02`, `abs_mse_per_coord < 0.02`), fail when missing 1 head `(R-1, k)` (`rel_loss >= 1/R - 0.02`), and fail when missing 1 neuron `(R, k-1)` (`abs_mse_per_coord >= 0.30/k`).

## Outcome
- **Seed-0 gate: FAIL** (because dense training at exact minimal size failed on `(4, 4)` and `(8, 8)`, seeds `1` and `2` were stopped automatically per runner protocol; `9` runs completed).
- At `(R=2, k=2)`: dense `(2h, 2n)` solved the task (`rel_loss = 0.00009`, `abs_mse = 0.00010`), `(1h, 2n)` failed head capacity (`rel_loss = 0.49056`), and `(2h, 1n)` failed ReLU capacity (`abs_mse = 0.17692`).
- At `(R=4, k=4)` and `(R=8, k=8)`: even exact-size dense `(R, k)` failed to learn all nonlinear ReLU coordinates (`abs_mse = 0.17961` for `(4h, 4n)` where `R4_k4_H4_N4_s0.json` shows `2` of `4` neurons had collateral value `0.0`, and `abs_mse = 0.22597` for `(8h, 8n)`).
- Removing 1 head (`(3h, 4n)` and `(7h, 8n)`) caused linear retrieval failure (`rel_loss = 0.24527` and `0.14101`), and removing 1 neuron (`(4h, 3n)` and `(8h, 7n)`) left nonlinear error (`abs_mse = 0.08882` and `0.22454`).

| Run | Demand `(R, k)` | Dense `(H0, N0)` | `rel_loss` | `abs_mse` | Runtime (s) |
|---|---|---|---:|---:|---:|
| `R2_k2_H2_N2_s0.json` | `(2, 2)` | `(2, 2)` | 0.00009 | 0.00010 | 59.1 |
| `R2_k2_H1_N2_s0.json` | `(2, 2)` | `(1, 2)` | 0.49056 | 0.00138 | 58.2 |
| `R2_k2_H2_N1_s0.json` | `(2, 2)` | `(2, 1)` | 0.01097 | 0.17692 | 59.1 |
| `R4_k4_H4_N4_s0.json` | `(4, 4)` | `(4, 4)` | 0.01109 | 0.17961 | 59.7 |
| `R4_k4_H3_N4_s0.json` | `(4, 4)` | `(3, 4)` | 0.24527 | 0.00013 | 60.1 |
| `R4_k4_H4_N3_s0.json` | `(4, 4)` | `(4, 3)` | 0.00552 | 0.08882 | 59.6 |
| `R8_k8_H8_N8_s0.json` | `(8, 8)` | `(8, 8)` | 0.01391 | 0.22597 | 62.7 |
| `R8_k8_H7_N8_s0.json` | `(8, 8)` | `(7, 8)` | 0.14101 | 0.31580 | 61.2 |
| `R8_k8_H8_N7_s0.json` | `(8, 8)` | `(8, 7)` | 0.01382 | 0.22454 | 57.0 |

## Caveats
- Only seed `0` was executed because the pre-registered seed-0 gate terminated before seeds `1` and `2`.
- Exact-width dense ReLU models (`4` or `8` neurons) suffer dead-neuron / local-minimum traps during random initialization (`Safran & Shamir 2018`), whereas self-sizing from wider `(16, 32)`–`(64, 128)` initializations solves `(4, 4)` reliably (see `results/start_size/RESULTS.md` and `results/joint_plateau/RESULTS.md`).
