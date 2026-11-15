# LM self-sizing: results against PREDICTIONS.md (sweep finished 2026-11-14, log: results/lm_sizing_sweep.log)

| arm | heads kept (s0,s1,s2) | best held-out loss | final held-out loss |
|---|---|---|---|
| dense | 32, 32, 32 | 1.573, 1.569, 1.579 | 1.615, 1.614, 1.626 |
| rule, upkeep 0.001 | 31, 32, 31 | 1.573, 1.569, 1.578 | 1.618, 1.614, 1.627 |
| rule, upkeep 0.003 | 26, 29, 27 | 1.569, 1.568, 1.577 | 1.601, 1.604, 1.603 |
| rule, upkeep 0.01 | 15, 17, 15 | 1.577, 1.575, 1.579 | 1.577, 1.583, 1.603 |

Losses in nats per character, L_triv = 3.345. Held-out loss checked every 250 steps.

1. Count within 2 across seeds at each upkeep: **fails at 0.003** (26, 29, 27, spread 3). Holds at 0.001 and 0.01.
2. Count falls as the upkeep rises: **yes** (31-32, 26-29, 15-17).
3. Upkeep 0.001 within 0.02 nats of dense: **yes** (differences 0.000-0.003).
4. Rule's per-layer allocation trained from scratch no worse than uniform (within 0.005) in 2 of 3 seeds per upkeep:
   **yes, narrowly** (3/3, 2/3, 2/3). The differences go both ways (-0.012 to +0.026), so there is no evidence that the
   allocation beats an even spread. We do not claim it does.

Reading. Dense models overfit after about 3250 steps (best 1.57, final 1.62). At upkeep 0.01 the rule halved the heads
(15-17 of 32) with the same best held-out loss as dense (1.575-1.579 vs 1.569-1.579), and its final loss is lower
because the smaller model overfits less, not because it models the text better. A language model has no minimal head
count, and the upkeep sets the trade between heads and loss. Single small model, 3 seeds, one dataset.
