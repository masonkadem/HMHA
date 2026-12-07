# Pre-Registered Predictions — Backup Head Retention on Frozen GPT-2 Small IOI (`gpt2_ioi_backups`)

Date: 2026-11-16 (written prior to running any GPU jobs)

## Question
On pretrained frozen GPT-2 small performing Indirect Object Identification (Wang et al. 2023), does evaluating head collateral value under random whole-head failure (`p = 0.20`, `aware`) selectively retain published backup heads (backup name movers and redundant circuit heads) that damage-blind evaluation (`p = 0.0`, `blind`) closes at the exact same upkeep cost, and does that retained circuit protect accuracy on held-out English IOI prompts when heads fail at test time?

## Setup & Locked Hyperparameters
- **Model & Task**: Frozen GPT-2 small (`12` layers × `12` heads = `144` heads) on `task_ioi_wang` (`30` templates: `15` BABA + `15` ABBA; `fit = 300` prompts = `10`/template, `test = 1500` prompts = `50`/template; closed heads replaced by template-matched `ABC` mean head output `zmean`).
- **Upkeep Tiers (`pf` in `{0.02, 0.05}`)**:
  - For each `(pf, seed)`, both `aware` and `blind` use the **exact same absolute upkeep `price` in nats** (`d_blind["price"] = pf * (L_empty_clean - L_full_clean)` loaded from `results/gpt2_ioi_wang/ioiwang_pf{pf}_s{seed}.pkl`), reopen bar `2.0 * price`, one single-head change per greedy step starting from all `144` heads open.
- **Arms & Controls**:
  - `blind`: `p = 0.0` (existing `results/gpt2_ioi_wang/ioiwang_pf{pf}_s{seed}.pkl`).
  - `aware`: `p = 0.20` independent per-head failure (`M = 2` deterministic `Bernoulli(0.80)` survival masks per fit prompt = `600` rows, seeded by `10_000 + seed`, fixed across all greedy iterations so the rule minimizes `E[loss] + price * |S|`).
  - `blind_same_k`: size-matched control reconstructed by replaying `ioiwang_pf0.05_s{seed}.pkl["log"]` until `open_heads == len(aware_kept)`.
- **Held-Out Evaluation (`1500` test prompts, `seeds = [0, 1, 2]`)**:
  - Clean (`p_test = 0.0`): cross-entropy loss and `IO > S` accuracy.
  - Damaged (`p_test = 0.20`): `K_test = 20` independent `Bernoulli(0.80)` masks per prompt (`30,000` prompt-mask evaluations, identical masks across `aware`, `blind`, `blind_same_k`, `wang_26`, and `full_144`, seeded by `20_000 + seed`).

## Predictions (written before running)
1. **Circuit backup retention**: At both `pf = 0.02` and `pf = 0.05` (and by `>= 2` heads on at least one tier), `aware` keeps strictly more total heads and strictly more heads in Wang et al. (2023)'s `26`-head circuit than `blind` at the same `price`, while keeping `>= 75%` of its kept heads inside Wang et al.'s `26`-head circuit.
2. **Failure protection on held-out English sentences**: Under `p_test = 0.20` failure on the `1500` test prompts, `aware` achieves strictly lower damaged cross-entropy loss and higher damaged `IO > S` accuracy than `blind` (`+3.0` percentage points or more at `pf = 0.05`, and `+1.5` percentage points or more at `pf = 0.02`). We also report `blind_same_k` to separate stopping-point protection (same `price`) from head-order selection (same `k`).

## Seed-0 Gate & Failure Criteria
- **Seed-0 Gate**: Proceed to Seeds `1` and `2` only if at least one tier in `{0.02, 0.05}` satisfies all four conditions without collapsing on the other tier:
  1. `len(aware_in_wang) > len(blind_in_wang)`
  2. `len(aware_in_wang) / len(aware_kept) >= 0.75`
  3. `aware_p20_loss < blind_p20_loss`
  4. `aware_p20_acc >= blind_p20_acc + 0.02`
- **Failure**: If Seed 0 fails the gate, or if `aware` fails to outperform `blind` under `p_test = 0.20` on held-out prompts or recruits off-circuit heads instead of published circuit backups, stop and report failure plainly.
