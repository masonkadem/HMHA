# Results — Shared Core vs. Task-Specific Neurons (`core_shared`)

## Pre-Registered Predictions (`results/core_shared/predictions.md`)
1. **Final size & accuracy:** All `3/3` `rule` seeds converge to `(3h, 3n)` with `rel_loss_t < 0.01` on all `3` tasks (`T0=(1,6)`, `T1=(1,11)`, `T2=(6,11)`).
2. **Modularity & sharedness:** Each kept head specializes on one offset in `{1, 6, 11}`, raises `rel_loss_t > 0.20` on `2` tasks and `< 0.02` on `1` task under single-head lesion (without and with readout refit), while each kept neuron raises `abs_mse_t > 0.20` on `1` task and `< 0.02` on `2` tasks. The `dense` `(32h, 64n)` control uses `>= 10` active heads (`no_refit delta_rel_loss > 0.01`).
3. **Emergence order:** The 3rd highest-valued head crosses `V_head > price_head` strictly earlier than the 3rd highest-valued neuron crosses `V_neuron > price_neuron` in at least `2/3` seeds.

## Summary Outcome
- **Prediction 1 — PASS (`3/3` seeds):** Every `rule` run (`rule_s0.json`, `rule_s1.json`, `rule_s2.json`) converged to `(3h, 3n)` with `task_rel_loss <= 5.8e-05` on every task and `rel_loss <= 4.7e-05` overall. The `dense` `(32h, 64n)` models kept computation spread across `17`, `11`, and `21` active heads (`no_refit delta_rel_loss > 0.01`).
- **Prediction 2 — PARTIAL PASS:**
  - **Neurons (`3/3` seeds exact 1-to-1 specialization):** On every seed, knocking out each of the `3` kept neurons raised `refit_delta_abs_mse` by `0.3377`–`0.3637` on `1` task and `0.0` on the other `2` tasks.
  - **Heads (`2/3` heads per seed clean 2-task span; `1/3` head mixed across all 3 tasks):** Two kept heads per seed cleanly knocked out `2` tasks (`refit_delta_rel_loss` `0.4612`–`0.5019` on two tasks, `<= 0.0382` on the 3rd), whereas the 3rd kept head (top offset `6`, with attention mass `0.9021`–`0.9233` on offset `6`) mixed signals into an invertible linear basis with another head so its single-head lesion raised loss on all `3` tasks (`[0.47219, 0.25109, 0.28202]` on `s0`, `[0.39026, 0.24962, 0.36429]` on `s1`, `[0.45132, 0.14718, 0.40566]` on `s2`). The remaining `2` heads carried substantial cross-offset mixing (`0.29`–`0.47` mass on offset `6`).
- **Prediction 3 — PASS (`2/3` seeds, with `1` seed reversed):** The 3rd highest-valued head crossed `price_head` earlier than the 3rd highest-valued neuron crossed `price_neuron` on seed `0` (`1850` vs `3050`, gap `+1200` steps) and seed `2` (`1850` vs `3050`, gap `+1200` steps), while seed `1` reversed (`1800` vs `850`).

## Raw 3-Seed Results (`alpha = 0.08`, `steps = 5000`)

| Run | Condition | Seed | Final Kept | `rel_loss` | `task_rel_loss` `[T0, T1, T2]` | `task_abs_mse` `[T0, T1, T2]` | Active Heads (No Refit) | 3rd Head Sust Step | 3rd Neuron Sust Step | Runtime (s) |
|---|---|---:|---|---:|---|---|---:|---:|---:|---:|
| `rule_s0.json` | `rule` | 0 | `(3h, 3n)` | 0.000044 | `[5.4e-05, 2.7e-05, 5.1e-05]` | `[1.8e-05, 1.0e-05, 1.5e-05]` | 3 | 1850 | 3050 | 77.8 |
| `dense_s0.json` | `dense` | 0 | `(32h, 64n)` | 0.000412 | `[1.7e-05, 0.000596, 0.000621]` | `[5.1e-05, 0.018596, 0.019472]` | 17 | None | None | 66.5 |
| `rule_s1.json` | `rule` | 1 | `(3h, 3n)` | 0.000047 | `[5.7e-05, 2.6e-05, 5.8e-05]` | `[2.2e-05, 1.2e-05, 1.8e-05]` | 3 | 1800 | 850 | 78.1 |
| `dense_s1.json` | `dense` | 1 | `(32h, 64n)` | 0.000004 | `[4.0e-06, 4.0e-06, 4.0e-06]` | `[5.0e-06, 6.0e-06, 6.0e-06]` | 11 | None | 850 | 66.6 |
| `rule_s2.json` | `rule` | 2 | `(3h, 3n)` | 0.000040 | `[4.6e-05, 3.1e-05, 4.2e-05]` | `[1.1e-05, 1.4e-05, 1.0e-05]` | 3 | 1850 | 3050 | 80.7 |
| `dense_s2.json` | `dense` | 2 | `(32h, 64n)` | 0.000554 | `[0.000563, 4.6e-05, 0.001050]` | `[0.017504, 6.3e-05, 0.032557]` | 21 | None | None | 64.6 |

## Single-Unit Refit Lesions (`rule` Runs)

| Seed | Unit | Role / Top Offset | Attn Mass `[off1, off6, off11]` | `refit_delta_rel_loss` (heads) / `refit_delta_abs_mse` (neurons) `[T0, T1, T2]` |
|---:|---|---|---|---|
| 0 | head 11 | offset 11 | `[0.0771, 0.2878, 0.6199]` | `[0.00057, 0.50158, 0.49979]` |
| 0 | head 25 | offset 1 | `[0.4917, 0.4720, 0.0186]` | `[0.49135, 0.49932, 0.00672]` |
| 0 | head 28 | offset 6 | `[0.0235, 0.9233, 0.0301]` | `[0.47219, 0.25109, 0.28202]` |
| 0 | neuron 12 | T0 nonlinear | — | `[0.33774, -0.0, -0.0]` |
| 0 | neuron 39 | T1 nonlinear | — | `[-0.0, 0.36315, -0.0]` |
| 0 | neuron 53 | T2 nonlinear | — | `[-0.0, -0.0, 0.35032]` |
| 1 | head 15 | offset 1 | `[0.5483, 0.4213, 0.0130]` | `[0.49574, 0.49852, 0.00248]` |
| 1 | head 26 | offset 11 | `[0.0472, 0.4002, 0.5353]` | `[0.00111, 0.50192, 0.49998]` |
| 1 | head 27 | offset 6 | `[0.0337, 0.9021, 0.0401]` | `[0.39026, 0.24962, 0.36429]` |
| 1 | neuron 36 | T2 nonlinear | — | `[-0.0, -0.0, 0.34993]` |
| 1 | neuron 43 | T0 nonlinear | — | `[0.33829, -0.0, -0.0]` |
| 1 | neuron 61 | T1 nonlinear | — | `[-0.0, 0.36359, -0.0]` |
| 2 | head 1 | offset 1 | `[0.6338, 0.3379, 0.0116]` | `[0.46116, 0.49978, 0.03822]` |
| 2 | head 29 | offset 6 | `[0.0292, 0.9193, 0.0312]` | `[0.45132, 0.14718, 0.40566]` |
| 2 | head 31 | offset 11 | `[0.1594, 0.2906, 0.5353]` | `[0.00060, 0.50177, 0.50015]` |
| 2 | neuron 8 | T2 nonlinear | — | `[-0.0, -0.0, 0.34976]` |
| 2 | neuron 45 | T0 nonlinear | — | `[0.33830, -0.0, -0.0]` |
| 2 | neuron 59 | T1 nonlinear | — | `[-0.0, 0.36368, -0.0]` |

## Caveats
- Synthetic single-layer benchmark (`N=16`, `DOUT=99`) with fixed `alpha = 0.08`.
- Because `softmax` attention over linear content vectors only needs any invertible linear span of `{c_1, c_6, c_11}`, kept heads formed a rotated basis where `2` heads carried linear combinations of `{c_1, c_6}` or `{c_6, c_11}` while the pure offset-`6` head was required to unmix all `3` tasks (`delta_rel_loss > 0.14` across all 3 tasks).
- Emergence ordering (`step_3rd_head < step_3rd_neuron`) held in `2/3` seeds (`s0`, `s2`) and reversed in `1/3` (`s1`, where the 3rd neuron crossed at step `850`).
