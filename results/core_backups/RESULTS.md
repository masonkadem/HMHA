# Results — Selective Backups for Core vs. Peripheral Offsets (`core_backups`)

## Pre-Registered Predictions (`results/core_backups/predictions.md`)
1. **Selective backup allocation in `aware`:** Under `head_dropout = 0.15` and `price_frac = 0.03`, `aware` retains backups on core offsets (`n_1 >= 2` and `n_5 >= 2`, so `core_copies >= 2.0`, `6`–`8` heads total) while pruning peripheral offsets to singletons (`n_9 = 1`, `n_13 = 1`, `periph_copies = 1.0`).
2. **Comparison against `blind` and `lean`:** Both `blind` and `lean` prune core and peripheral offsets toward singletons (`core_copies < aware`), causing `aware` to achieve strictly lower `rel_loss_core` under `p_test = 0.20` knockout (`400` patterns, `W_O` refit) while `rel_loss_periph` stays comparable.

## Summary Outcome
- **Selective core vs. peripheral allocation:** Across `3/3` seeds, `blind` and `lean` pruned to exact `4` singletons (`[1, 1, 1, 1]`, `core_copies = 1.0`, `periph_copies = 1.0`). Across `3/3` seeds, `aware` pruned both peripheral offsets down to singletons (`periph_copies = 1.0`, zero peripheral backups) and kept `5` heads (`[1, 2, 1, 1]` by argmax offset, `core_copies = 1.5`).
- **Prediction 1 mismatch vs. pure-copy target:** This missed the naive pure-duplicate `6`–`8` head prediction (`n_1 >= 2` and `n_5 >= 2`, `core_copies >= 2.0`), while sitting right on the `>= 1.5` boundary of the failure criterion (`core_copies < 1.5`). Why: in all `3` `aware` seeds, `4` heads specialized sharply onto offsets `1, 5, 9, 13` (top-offset attention mass `0.9470`–`0.9747`), while the `5`th head had split attention mass (`0.6500` in `s0`, `0.7562` in `s1`, `0.4381` in `s2` on offset `5`) and acted as a single linear-combination backup protecting both core offsets simultaneously (cutting the offset-`1` singleton head's damage-weighted value from the unbacked `~0.338` down to `0.11748`, `0.08875`, and `0.11912`).
- **Prediction 2 — PASS (`3/3` seeds):** Under `p_test = 0.20` random head failure (`400` patterns with `W_O` refit), `aware` achieved core relative loss of `0.04714`, `0.05189`, and `0.05687` (3-seed mean `0.05197`), compared with `0.21187`, `0.22296`, and `0.20066` (mean `0.21183`) for `blind` and `0.16885`, `0.16908`, and `0.18288` (mean `0.17360`) for `lean`.

## Raw 3-Seed Results (`price_frac = 0.03`, `steps = 5000`)

| Run | Arm | Seed | Kept Heads | Counts `[1, 5, 9, 13]` | `core_copies` | `periph_copies` | Undam `rel_loss` | `p=0.20` Core Rel Loss | `p=0.20` Periph Rel Loss | Runtime (s) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `aware_s0.json` | `aware` | 0 | 5 | `[1, 2, 1, 1]` | 1.5 | 1.0 | 0.015013 | 0.047142 | 0.107418 | 86.6 |
| `blind_s0.json` | `blind` | 0 | 4 | `[1, 1, 1, 1]` | 1.0 | 1.0 | 0.022626 | 0.211872 | 0.170995 | 35.7 |
| `lean_s0.json` | `lean` | 0 | 4 | `[1, 1, 1, 1]` | 1.0 | 1.0 | 0.000014 | 0.168854 | 0.237179 | 34.9 |
| `aware_s1.json` | `aware` | 1 | 5 | `[1, 2, 1, 1]` | 1.5 | 1.0 | 0.018245 | 0.051887 | 0.175648 | 86.8 |
| `blind_s1.json` | `blind` | 1 | 4 | `[1, 1, 1, 1]` | 1.0 | 1.0 | 0.022630 | 0.222961 | 0.206895 | 36.6 |
| `lean_s1.json` | `lean` | 1 | 4 | `[1, 1, 1, 1]` | 1.0 | 1.0 | 0.000014 | 0.169077 | 0.245579 | 36.1 |
| `aware_s2.json` | `aware` | 2 | 5 | `[1, 2, 1, 1]` | 1.5 | 1.0 | 0.014717 | 0.056872 | 0.122679 | 87.0 |
| `blind_s2.json` | `blind` | 2 | 4 | `[1, 1, 1, 1]` | 1.0 | 1.0 | 0.022648 | 0.200662 | 0.192114 | 36.0 |
| `lean_s2.json` | `lean` | 2 | 4 | `[1, 1, 1, 1]` | 1.0 | 1.0 | 0.000013 | 0.182875 | 0.238114 | 36.3 |

## Head Specialization Details (`aware`)

| Run | Kept Heads `(index -> top offset, mass, value)` |
|---|---|
| `aware_s0.json` | `h4 -> off1 (0.9715, 0.11748)`, `h11 -> off5 (0.6500, 0.10485)`, `h14 -> off9 (0.9618, 0.04881)`, `h19 -> off5 (0.9715, 0.12859)`, `h22 -> off13 (0.9555, 0.05304)` |
| `aware_s1.json` | `h15 -> off5 (0.7562, 0.09395)`, `h16 -> off13 (0.9599, 0.08640)`, `h22 -> off9 (0.9613, 0.06157)`, `h24 -> off1 (0.9675, 0.08875)`, `h31 -> off5 (0.9470, 0.09244)` |
| `aware_s2.json` | `h3 -> off5 (0.4381, 0.09967)`, `h13 -> off5 (0.9674, 0.11937)`, `h22 -> off13 (0.9601, 0.04534)`, `h28 -> off1 (0.9699, 0.11912)`, `h29 -> off9 (0.9747, 0.04233)` |

## Caveats
- In a linear retrieval head (`d_k = 32` > `m = 16`), a single mixed head attending roughly half to offset `1` and half to offset `5` can reconstruct whichever single core offset drops out (`sum(c_1 + c_5) - c_5 = c_1`), explaining why `aware` stabilized at `5` heads (1 shared parity backup for both core offsets) rather than `6` (`2` separate copies).
- Single-layer benchmark evaluated with linear `W_O` refit at test time (`p_test = 0.20`), at fixed `price_frac = 0.03` and `head_dropout = 0.15`.
