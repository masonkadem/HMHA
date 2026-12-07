# Results — Backup Head Retention on Frozen GPT-2 Small IOI (`gpt2_ioi_backups`)

## Pre-Registered Predictions (`results/gpt2_ioi_backups/predictions.md`)
1. **Circuit backup retention:** At both `pf = 0.02` and `pf = 0.05` (and by `>= 2` heads on at least one tier), `aware` (`p = 0.20`) keeps strictly more total heads and strictly more Wang et al. (2023) circuit heads (`26` total) than `blind` (`p = 0.0`) at the same absolute `price` in nats, while keeping `>= 75%` inside Wang et al.'s circuit.
2. **Failure protection under `p_test = 0.20`:** `aware` achieves strictly lower damaged cross-entropy loss and higher damaged `IO > S` accuracy (`+3.0` pp at `pf = 0.05`, `+1.5` pp at `pf = 0.02`) than `blind` across the `1500` held-out English IOI prompts (`20` damage draws = `30,000` evaluations).

## Summary Outcome — Seed-0 Gate **FAIL** (Stopped Before Seeds 1–2)
Per pre-registered protocol, execution stopped automatically after Seed `0` (`task-562.log`, `813.0s`) because the Seed-0 gate failed.

- **Pre-launch self-test (`fp16` Tensor Cores vs. `float32` `ioiwang_pf0.02_s0.pkl`):** `full_diff = 7.671e-05`, `empty_diff = 1.158e-05`, `vals144_max = 4.578e-04`, `vals144_med = 7.206e-05`, `step300 = 2.49s`, `step600 = 5.00s`. Held-out test metrics ran in `float32`.
- **`pf = 0.05` (`price = 0.310902` nats) — Collapsed (`FAIL`):** `aware` collapsed to `4` heads (`9.9, 10.0, 10.2, 11.2`; `0` S-inhibition, induction, duplicate-token, or previous-token heads), dropping clean accuracy from `68.00%` (`blind`, `10` heads) to `5.47%` and damaged accuracy from `40.44%` to `8.54%`. Why: under `p = 0.20` multiplicative dropout across a multi-layer chain without weight refitting, upstream failures attenuate downstream head contributions below fixed `0.3109` nats, causing `aware` to prune away the entire early circuit.
- **`pf = 0.02` (`price = 0.124361` nats) — Size tie (`17` vs `17`), stronger `p=0.20` protection (`+4.24` pp at same `k = 17`):**
  - **Retention prediction missed:** `aware` kept the exact same head count (`17` vs `17`) as `blind`, and slightly fewer Wang circuit heads (`15/17 = 88.24%` vs `16/17 = 94.12%`), keeping the same `4/8` backup name movers (`10.2, 10.6, 10.10, 11.2`). Why did the gate fail even though `+4.24` pp accuracy gain exceeded `+2.0` pp? The gate required `len(aware_in_wang) > len(blind_in_wang)` (`15 > 16` was False) AND no collapse on `pf = 0.05` (`0.05467 >= 0.50` was False).
  - **Equal-count (`k = 17`) swap effect:** Even at identical head count (`blind_same_k == blind` at `17` heads), `aware` traded `2` late induction heads (`5.9, 6.9`) for the missing `3`rd duplicate-token head (`0.10`, making duplicate-token `3/3` vs `2/3` in `blind`) plus `11.6`. On held-out English prompts under `p_test = 0.20` failure, that `17`-head circuit achieved `loss = 2.15624` (`65.07%` accuracy, logit diff `0.968`) vs `blind`'s `loss = 2.39279` (`60.83%` accuracy, logit diff `0.7907`), trading `-1.93` pp on clean prompts (`91.53%` vs `93.47%`) for `+4.24` pp under `20%` damage.

## Raw Seed-0 Results (`1500` Held-Out English IOI Prompts, `20` Damage Draws = `30,000` Evals)

| File | Tier (`pf`) | Circuit | Kept Heads | In Wang (`26`) | Backup Movers (`8`) | Clean Loss | Clean Acc | `p=0.20` Loss | `p=0.20` Acc | `p=0.20` Logit Diff |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pf0.02_s0.json` | 0.02 | `aware` | 17 | 15 (`88.2%`) | 4 | 0.87835 | 0.91533 | 2.15624 | 0.65067 | 0.9680 |
| `pf0.02_s0.json` | 0.02 | `blind` (`= blind_same_k`) | 17 | 16 (`94.1%`) | 4 | 0.87956 | 0.93467 | 2.39279 | 0.60827 | 0.7907 |
| `pf0.05_s0.json` | 0.05 | `aware` | 4 | 4 (`100.0%`) | 2 | 4.19680 | 0.05467 | 4.61622 | 0.08543 | -2.0242 |
| `pf0.05_s0.json` | 0.05 | `blind` | 10 | 10 (`100.0%`) | 1 | 2.31844 | 0.68000 | 3.67864 | 0.40437 | -0.3273 |
| Reference | — | `wang_26` | 26 | 26 (`100.0%`) | 8 | 1.64800 | 0.99000 | 2.67217 | 0.86380 | 1.8231 |
| Reference | — | `full_144` | 144 | 26 (`18.1%`) | 8 | 0.74826 | 0.99267 | 1.48490 | 0.91877 | 2.4782 |

## Role Breakdown (`pf = 0.02`, Seed 0)

| Role (Wang Total) | `aware` (`17`) | `blind` (`17`) | Difference (`aware - blind`) |
|---|---|---|---|
| Name mover (`3`) | `3` (`9.6, 9.9, 10.0`) | `3` (`9.6, 9.9, 10.0`) | `0` |
| Backup name mover (`8`) | `4` (`10.2, 10.6, 10.10, 11.2`) | `4` (`10.2, 10.6, 10.10, 11.2`) | `0` |
| Negative name mover (`2`) | `0` | `0` | `0` |
| S-inhibition (`4`) | `3` (`7.9, 8.6, 8.10`) | `3` (`7.9, 8.6, 8.10`) | `0` |
| Induction (`4`) | `1` (`5.5`) | `3` (`5.5, 5.9, 6.9`) | `-2` (`5.9, 6.9` dropped) |
| Duplicate token (`3`) | `3` (`0.1, 0.10, 3.0`) | `2` (`0.1, 3.0`) | `+1` (`0.10` kept) |
| Previous token (`2`) | `1` (`4.11`) | `1` (`4.11`) | `0` |
| Outside Wang (`118`) | `2` (`11.3, 11.6`) | `1` (`11.3`) | `+1` (`11.6` kept) |

## Caveats & Interpretation
- Only Seed `0` ran because the pre-registered Seed-0 gate terminated before Seeds `1`–`2`.
- Using the exact clean `price` in nats (`pf * (L_empty_clean - L_full_clean)`) without adjusting for `(1 - p)` dropout attenuation across sequential layers caused `aware` to over-prune at `pf = 0.05` (`4` heads) and stay at `17` heads at `pf = 0.02`, rather than retaining extra heads (`> 17`) or recruiting more backup name movers (`4/8` in both arms).
- Even so, `pf = 0.02` demonstrates real-data bottleneck insurance at matched size (`17` heads): `aware` prioritized the redundant early duplicate-token stage (`3/3` vs `2/3`) over downstream induction copies, cutting `p = 0.20` loss from `2.393` to `2.156` and raising `p = 0.20` accuracy by `+4.24` pp (`65.07%` vs `60.83%`). Meanwhile `wang_26` reached `86.38%` at `p = 0.20` because all `8/8` backups remained open (`upkeep < 0.01`).
