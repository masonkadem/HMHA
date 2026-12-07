# Pre-Registered Predictions — Pilot 1 (Shared Core vs. Task-Specific Units)

Date: 2026-11-16 (written prior to creating or running the experiment script)

## Question
When training a single transformer (`CrossAttn` + ReLU MLP) from scratch with hemodynamic attenuation on three overlapping composite tasks at once, does a shared attention core emerge while task-specific MLP neurons specialize per task, and does the shared attention core solidify earlier in training than the private MLP neurons?

## Setup & Locked Hyperparameters
- **Tasks (`3` simultaneous tasks, `DOUT = 99`)**:
  - Three planted offsets: `d1 = 1`, `d2 = 6`, `d3 = 11`.
  - Task `0` reads `(d1, d2)`, Task `1` reads `(d1, d3)`, Task `2` reads `(d2, d3)`.
  - Each task `t in {0, 1, 2}` has `33` target coordinates: `[c_a (16), c_b (16), |c_a[..., t] - c_b[..., t]| / sqrt(2) (1)]`.
- **Architecture & Optimizer**:
  - `H = 32`, `NN = 64`, `DM = 128`, `DK = 32`, `N = 16`, `M = 16`, `DOUT = 99`.
  - `batch_size = 128`, `steps = 5000`, `lr = 1e-3`, AdamW (`weight_decay = 0.0`), linear warmup `200` steps + cosine decay to `0.1`, grad clip `1.0`.
- **Self-Sizing Rule (locked before running)**:
  - `alpha = 0.08` (`price_head = 0.08 * L_triv`, `price_neuron = price_head * ((2 * DM + 1) / (4 * DM * DK))`, matching `planted_spotlight.py`).
  - Under summed-coordinate MSE (`L_triv ~ 3 * (32 + (1 - 2/pi)) ~ 97.1`), `price_head ~ 7.77` (`< 32.0` per shared offset) and `price_neuron ~ 0.122` (`< 0.3634` per nonlinear comparison coordinate).
  - `warm = 0.25`, `stop = 0.90`, `every = 20`, `fade = 100`.
  - Reopen threshold `> 2 * price`, hysteresis check with one unit changed per check and all values recomputed each check.
- **Conditions & Seeds**:
  - `rule`: self-sizing rule (`alpha = 0.08`), `seeds = [0, 1, 2]`.
  - `dense`: no pruning baseline starting at `(32h, 64n)`, `seeds = [0, 1, 2]`.

## Predictions (written before running)
1. **Final size & accuracy**: All `3/3` `rule` seeds converge to `(3 kept heads, 3 kept neurons)` and solve all 3 tasks (`rel_loss_t < 0.01` for `t in {0, 1, 2}` on a fixed 1024-example validation batch).
2. **Modularity & sharedness**:
   - Each of the 3 kept heads specializes on a single planted offset (`1`, `6`, or `11`), and single-head knockout raises `rel_loss_t` by `> 0.20` on the `2` tasks using that offset and `< 0.02` on the `1` remaining task (both without and with per-task linear readout refit).
   - Each of the 3 kept neurons raises `abs_mse_t` by `> 0.20` on `1` task and `< 0.02` on the other `2` tasks (even with per-task linear readout refit).
   - The `dense` `(32h, 64n)` model distributes computation across many active heads (`>= 10` heads with no-refit `delta_rel_loss > 0.01` on at least one task) rather than isolating 3 shared heads.
3. **Emergence order**: Across trajectory checks (every 50 steps from step 50), the 3rd highest-valued head crosses `V_head > price_head` strictly earlier than the 3rd highest-valued neuron crosses `V_neuron > price_neuron` in at least `2/3` seeds (predicted gap `>= 200` steps).

## Failure Criteria
- Any `rule` seed keeps `!= (3h, 3n)` or fails to solve any task (`rel_loss_t >= 0.01`).
- Kept heads are not shared 2-to-1 across tasks (e.g., private copies form or `< 2` tasks exceed `delta_rel_loss_t > 0.20`), or kept neurons do not separate 1-to-1 across tasks.
- The 3rd neuron clears its upkeep before or simultaneously with the 3rd head in `2/3` or more seeds.
