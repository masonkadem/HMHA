# Head functional connectivity, round 2: predictions for prompt seed 1

Status (added after the runs): exploratory. Seed 1 is the same model, templates and task with new names, so passing
these predictions rules out sampling noise only; it does not test whether anything generalises. Correlations of
head output size in a deterministic model are signal correlations (shared response to the input), not connectivity.

Written 2026-11-13, after the exploratory run on prompt seed 0 (`round2_s0.json`) and before
`python experiments/gpt2_head_fc2.py --seed 1` was run. Seed 1 uses held-out IOI prompts that differ from
seed 0's (task_ioi_wang, test prompts drawn with seed 2001 instead of 2000). Nothing about the analysis changes
between the two runs. This file is not yet committed; its order relative to the run is recorded here and in the
session that produced it.

Seed 0 found: role gap 0.28 (p < 0.0001); variants 0.30 / 0.25 / 0.12; unsupervised ARI 0.29 (p = 0.0005);
modularity of the kept heads 0.24 in the full model, 0.15 with only the kept heads open.

## Predictions for seed 1

1. Role structure: the role gap (mean r of same-role minus different-role pairs among the 19 kept heads) is
   above 0.15, with permutation p < 0.01.
2. Robustness: all three variants (no global-signal removal, no template removal, all positions) give a
   positive role gap, each above 0.05.
3. Roles without labels: clustering the 26 published-circuit heads by co-activation gives ARI above the
   95th percentile of the shuffled-role null (p < 0.05).
4. Pruning: modularity of the kept heads is lower with only the kept heads open than in the full model.

Failure of 1 or 3 means the seed-0 pattern does not replicate and is not reported as a finding.
