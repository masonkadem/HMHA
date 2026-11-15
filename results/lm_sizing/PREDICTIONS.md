# LM self-sizing: predictions written before any full run finished (2026-11-14)

Setup: experiments/lm_sizing/lm_size.py, char-level tiny Shakespeare, 4 layers x 8 heads (32), trained from scratch
6000 steps. The paper's plain rule (value after read-out re-fit, close below upkeep, reopen above twice the upkeep, fade 100
steps, from 25% to 80% of training). Upkeep = 0.001 / 0.003 / 0.01 x L_triv (unigram loss, about 3.35 nats). 3 seeds.
Only a smoke test (800 steps, upkeep 0.003) had been seen: 18 of 32 heads, per layer 4,5,5,4.

1. At each upkeep the number of heads kept differs by at most 2 across the 3 seeds.
2. Unlike the retrieval task, a language model has no known minimal count, so the number kept falls as the upkeep rises.
3. At upkeep 0.001 the rule's final held-out loss is within 0.02 nats of the dense 32-head model.
4. A model trained from scratch with the rule's per-layer allocation is no worse than a uniform allocation with the same
   number of heads (loss lower or within 0.005 nats) in at least 2 of 3 seeds at each upkeep.

Failure: if 1 or 3 fails, the rule does not yet size a language model stably and the paper says so as a limitation.
