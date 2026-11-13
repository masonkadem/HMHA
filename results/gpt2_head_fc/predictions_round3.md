# Head activity, round 3: predictions for prompt seed 1

Status (added after the runs): exploratory. All three predictions passed on seed 1, but seed 1 only rules out
sampling noise (same model, templates and task). 'Partners drop' follows from known causal flow in the IOI circuit;
the heads that rise have r near the all-pairs baseline (+0.03), and some rises may come from layer-norm rescaling
rather than backups. Untested: an attention-pattern baseline, frozen layer-norm scale, other tasks and models.

Written 2026-11-13, after the exploratory run on prompt seed 0 (`round3_s0.npz`, analysed with a short script
that splits later heads into those whose mean activity drops or rises by more than 0.3 of their spread when a kept
head is replaced by its mean output) and before `python experiments/gpt2_head_fc3.py --seed 1` was run. Nothing in
the analysis changes between seeds. Not yet committed.

Seed 0 found: task map AUC 0.70, top-19 heads by |r| with the logit difference include 8 kept heads (chance 2.5);
heads that drop when a kept head is removed have mean r +0.26 with it (n = 23); heads that rise have mean r -0.01
(n = 32).

## Predictions for seed 1

1. Task map: the 19 heads whose activity correlates most (|r|) with the logit difference include at least 5 of
   the 19 kept heads, and the AUC of |r| for kept against other heads is above 0.6.
2. Partners drop: heads whose activity drops by more than 0.3 SD when a kept head is removed have a mean
   co-activation r with it above 0.15.
3. Backups are quiet: heads whose activity rises by more than 0.3 SD have a mean co-activation r with the removed
   head below 0.10, and at least 0.15 below the droppers' mean.

Failure of 2 or 3 means the 'partners drop, quiet backups rise' pattern does not replicate and is not reported.
