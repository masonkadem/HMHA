# Pre-Registered Predictions — Pilot 3 (Selective Backups for Core vs. Peripheral Offsets)

Date: 2026-11-16 (written prior to creating or running the experiment script)

## Question
Under random training-time head failure and hemodynamic upkeep weighting expected collateral value over damage masks, does a transformer automatically retain redundant backup heads for high-demand shared core offsets while pruning low-demand peripheral offsets to singletons?

## Setup & Locked Hyperparameters
- **Tasks (`4` simultaneous retrieval tasks packed into `DOUT = 160` = `10` blocks of `d = 16`)**:
  - Core offset `1`: blocks `0..3` (`4` blocks = `64` dims, used across 4 tasks) -> undamaged value `0.40 * L_triv`.
  - Core offset `5`: blocks `4..7` (`4` blocks = `64` dims, used across 4 tasks) -> undamaged value `0.40 * L_triv`.
  - Peripheral offset `9`: block `8` (`1` block = `16` dims, used by 1 task) -> undamaged value `0.10 * L_triv`.
  - Peripheral offset `13`: block `9` (`1` block = `16` dims, used by 1 task) -> undamaged value `0.10 * L_triv`.
- **Architecture & Optimizer**:
  - Single-layer `CrossAttn` (`H = 32`, `DK = 32`, `DM = 128`, `N = 16`, `M = 16`, `DOUT = 160`).
  - Mean-element loss `F.mse_loss(pred, T)` so `L_triv ~ 1.0` and collateral value `V[h]` matches `src/hemo/model.py` (`trace / d_out`) scaling directly (`V1 = 0.10 * L_triv`).
  - `batch_size = 128`, `steps = 5000`, `lr = 2e-3`, AdamW (`weight_decay = 0.0`), linear warmup `200` steps + cosine decay to `0.1`, grad clip `1.0`.
- **Self-Sizing & Damage Rule (locked before running)**:
  - `price = 0.03 * L_triv` (`0.30 * V1`).
  - Analytical marginal backup value under `p = 0.15` failure: `p * (1 - p) * V_offset`, giving `0.51 * V1 = 0.051 * L_triv > price` for a core offset's 2nd copy, vs `0.1275 * V1 = 0.01275 * L_triv < price` for a peripheral offset's 2nd copy.
  - `warm = 0.20` (step `1000`), `stop = 0.90` (step `4500`), `every = 25`, `taper = 100`.
  - `probe_batch = 512`, `probe_masks = 256` (batched over `k_work` and verified `< 1e-8` against sequential `_probe_under_damage` via `--self_test`).
- **Arms & Seeds (`[0, 1, 2]`)**:
  - `aware`: `head_dropout = 0.15`, `damage_blind = 0` (values averaged across training-time random head failures).
  - `blind`: `head_dropout = 0.15`, `damage_blind = 1` (training-time head dropout present, but collateral value probed without damage masks).
  - `lean`: `head_dropout = 0.0`, `damage_blind = 0` (no training-time head dropout).
- **Evaluation**:
  - Fixed 1024-example validation batch: undamaged `rel_loss`, `rel_loss_core`, `rel_loss_periph`, head offset counts `[n_1, n_5, n_9, n_13]`, `core_copies = (n_1 + n_5) / 2`, `periph_copies = (n_9 + n_13) / 2`.
  - Test-time random knockout (`p_test = 0.20`, `400` Bernoulli masks on validation batch) with closed-form `W_O` ridge readout refit (`1e-6 * mean(diag)`), reporting `rel_loss_core` and `rel_loss_periph` separately.

## Predictions (written before running)
1. **Selective backup allocation in `aware`**: Across all 3 seeds, `aware` keeps redundant backups for core offsets (`n_1 >= 2` and `n_5 >= 2`, so `core_copies >= 2.0`) while pruning peripheral offsets down to singletons (`n_9 == 1` and `n_13 == 1`, `periph_copies == 1.0`), finishing with `6` to `8` heads total.
2. **Comparison against `blind` and `lean`**: Both `blind` and `lean` prune core offsets down toward singletons (`core_copies < aware`'s `core_copies`, predicted `~ 1.0` to `1.5`), and under `p_test = 0.20` test-time knockout `aware` attains strictly lower `rel_loss_core` than both `blind` and `lean` in `3/3` seeds while `rel_loss_periph` remains comparable across all three arms.

## Failure Criteria
- `aware` fails to allocate extra backups to core offsets (`mean core_copies < 1.5`), or indiscriminately retains backups on peripheral offsets (`mean periph_copies > 1.0`).
- `blind` allocates as many core backups as `aware`, or `aware` fails to reduce `rel_loss_core` relative to both `blind` and `lean` under `p_test = 0.20` knockout.
