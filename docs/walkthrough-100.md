# Walkthrough 100: Offline augmented-score mixer splice credits; 96–100 synthesis

## Major design choices

1. **Refit only the trajectory regressor from saved factual episodes.** Reuse the walkthrough-93 supplemental 8x8 3p2f MACA snapshot (seed 2875, step 1,902,154) and main 10x10 3p3f MACA snapshot (seed 1587, step 3,805,140). Both retain 1,000 buffered episodes, full state histories, terminal food, raw trajectories, signatures, reward moments and the 16-donor bank. Frozen critics supply fresh values. No environment is instantiated or stepped; no policy or critic is trained. Original checkpoint hashes are checked before and after the calculation.
2. **Implement the exact undiscounted augmentation discussed in chat.** The target is mean pre-action V plus the prefix sum of prior environment rewards transformed into the saved critic's reward units. The prefix excludes the current transition's reward. Reconstruct native raw team reward from removed food level divided by initial total food level; verify every episode total against its saved return. This is an experimental score: the frozen critic still uses gamma .99 and its original shaped-return training history, so this does not claim an exact environment-only, discount-consistent total-return decomposition.
3. **Preserve historical features and intervention semantics.** Keep the original 128/64 Linear/BatchNorm/ReLU regressor, Adam lr .001, 20 epochs and batch 64. The 8x8 source has agent/food levels; the selected 10x10 source does not. Reuse all original 16 donors, replacing one position/action occupancy block at a time while keeping partner occupancy and initial/terminal food/level context factual. A splice has no simulated reward sequence: no zero-CF-reward assumption is imposed.
4. **Separate fit diagnostics from final table fits.** Relabel all 1,000 saved episodes consistently. For each task, use three fresh initializations (0/1/2) on a board-disjoint, outcome-stratified 800/200 split (split seed 42) to diagnose held-out error. Independently fit three final mixers on all 1,000 episodes using the same fixed settings, without model/epoch selection. The table averages these three final fits over five archived layouts per scenario. Scripted probe boards are absent from the training buffer, and no probe or native-CF trajectory is used as fitting data.
5. **Report raw credit, not applied shaping or policy improvement.** Credit is predicted factual score minus the mean of 16 predicted donor-splice scores. Existing eligibility, beta, EMA credit normalization and temporal injection are not applied. Saved positive-return episodes would remain ineligible under the old nonpositive-return-only gate. Offline fitting and factual holdout error cannot establish accuracy of out-of-distribution splice predictions or policy-learning benefit.

## Score and results

For pre-action states and the reward on transition t:

```text
r_scaled[t] = (r_env[t] - saved_reward_mean) / saved_reward_std
target = mean_t(V_frozen(s[t]) + sum_{k<t} r_scaled[k])
credit[i] = mixer(factual_signature) - mean_donor mixer(spliced_signature[i, donor])
```

CF and credit triples are ordered (A0, A1, A2). Values are in each task's own critic units and cannot be compared directly across tasks. These are new offline regressors, not the old negative-GAE mixer with an algebraic reward correction.

| Task | Scenario | Mixer factual | Mixer CF | Raw credit |
| --- | --- | ---: | --- | --- |
| 3p2f | All near F1, no LOAD | 1.5058 | 1.5309, 1.4026, 1.5388 | -0.0252, +0.1032, -0.0330 |
| 3p2f | A0+A1 collect; A2 wanders | 1.7249 | 1.8143, 1.6613, 1.7651 | -0.0895, +0.0636, -0.0402 |
| 3p2f | Essential A2 missing | 1.4771 | 1.3213, 1.4750, 1.6010 | +0.1557, +0.0021, -0.1239 |
| 3p2f | Insufficient 2+1 split | 1.7319 | 1.5566, 1.7369, 1.6266 | +0.1753, -0.0050, +0.1053 |
| 3p3f | One agent per food, insufficient | 1.2002 | 1.2356, 1.1026, 1.0639 | -0.0354, +0.0976, +0.1364 |
| 3p3f | All LOAD; any pair suffices | 2.2130 | 2.3041, 2.2407, 2.0317 | -0.0910, -0.0276, +0.1814 |
| 3p3f | Pair and solo collect | 3.2049 | 3.2088, 3.3874, 2.9994 | -0.0039, -0.1825, +0.2056 |
| 3p3f | A1 bridges two coalitions | 2.8537 | 2.8855, 3.0219, 2.8349 | -0.0318, -0.1682, +0.0187 |

The augmentation does not reliably recover the role-based credit pattern under donor splicing. A0 receives negative mean credit when it is an essential pair collector in 3p2f. In 3p3f the pair's A1 receives negative credit, and the indispensable bridge A1 has the most negative credit. These are averages over the sampled layouts and three initializations, not universal signs. Across-initialization SDs for those three credits are .0866, .0308 and .0745 respectively; all per-fit/per-layout predictions are retained.

## Fit quality and limits

| Task | Buffered zero / partial / full | Mean held-out MSE | Mean held-out MAE | Training-mean baseline held-out MSE |
| --- | --- | ---: | ---: | ---: |
| 3p2f | 500 / 5 / 495 | 0.4936 | 0.5498 | 6.4206 |
| 3p3f | 500 / 19 / 481 | 1.3587 | 0.9159 | 7.7096 |

These are the separate 800/200 diagnostics averaged across three initializations. The final full-buffer fitting MSEs span .0178–.0644 for 3p2f and .0408–.3149 for 3p3f. Good training fit does not prevent factual generalization errors: for example, the scattered-failure 3p3f frozen target averages -.3285 while the fitted factual prediction averages 1.2002. Spliced inputs add further distribution shift, and factual food outcomes remain fixed. Partial outcomes are sparse in the saved data. Occupancy marginals omit ordering and synchronized LOAD behavior, so the target need not be identifiable from the signature. This experiment does not separate these causes or show that more epochs alone would repair credit.

## Artifacts and validation

Output directory: [augmented mixer scenario refits](../results/augmented_mixer_scenarios/lbf2tasks__augmented-mixer-splice-offline__reward-norm__1902154-3805140__2seeds__20261029T200450Z_6w2uerp6/).

- `scenario_summary.csv`: the eight rows, frozen factual targets, old mixer credits, initialization SDs and new factual/CF/credit predictions.
- `case_predictions.csv`: all scripted factual/control layouts and three fit initializations.
- `fit_diagnostics.csv`: six independent held-out fits and training-mean baselines.
- `*_dataset.npz`, `*_evaluation_cases.json`: exact frozen-target fitting data, board IDs, split indices, factual/spliced evaluation signatures and row mapping. These preserve reproducibility if historical checkpoints are subsequently pruned.
- `*_full_seed*.th`, `*_holdout_seed*.th`, `*_predictions_seed*.npy`: final and diagnostic weights and all final evaluation predictions.
- `metadata.json`: source identities, reward moments, file hashes, counts, representation schemas and fitting/intervention semantics.
- `validation.json`: independent reload of all six final models reproduced every saved prediction array exactly and reconstructed all eight CSV factual/CF/credit rows within 1e-12.

Three focused accounting tests pass: reward collection preserves collected-plus-remaining progress, reward units/prefix timing are correct, and food removal recovers graded native rewards. Dataset assertions additionally verify reconstructed reward totals, exact historical input signatures, finite targets, board-disjoint fitting/holdout/probe data, unchanged factual splice context, table identities and unchanged source checkpoint files. Compilation and whitespace checks pass. Learner code and live training settings are unchanged.

```bash
cd /scratch/cluster/sooraj/epymarl-maca
MPLCONFIGDIR=/tmp/maca-augmented-matplotlib ../.TPCA/bin/python scripts/refit_augmented_mixer_scenarios.py
MPLCONFIGDIR=/tmp/maca-augmented-matplotlib ../.TPCA/bin/python -m pytest tests/test_augmented_mixer_scenarios.py -q
```

## Walkthroughs 96–100 synthesis

This is the five-walkthrough consolidation index. The linked detailed records remain intact so their full tables, scientific provenance, artifacts and reproduction instructions are preserved.

- **[96](walkthrough-96.md): CF/score campaign.** Seven cohorts × four seeds × 3M policy steps; retain environment normalization, levels and dynamic beta. Groups 1–3 lower beta with zero-return negative-GAE splice credit; groups 4/7 use reactive native CF without a mixer; groups 5/6/7 switch score sign using each trajectory's own return and shape nonperfect episodes. Preserve extra-CF step accounting and baseline reuse. Recorded teammate-action CF probes in 93 are a different intervention from these reactive CFs.
- **[97](walkthrough-97.md): Completed groups 1–6 AUCs.** Forty-four unique source runs, exact piecewise-linear normalized evaluation/training AUC over common observed windows capped at 3M, four-seed sample SD/variance and same-seed below-vanilla counts using a .01 tolerance. Experiment 7 is excluded. All original result tables and source hashes remain in 97.
- **[98](walkthrough-98.md): Best completed MACA on five tasks.** Select each task's best observed compatible four-seed cohort and compare with vanilla over common 2M/3M support. Mean AUC improves on each task, but paired sign-flip p-values are .125–.250, not confirmatory significance. Preserve candidate selection bias, imported CUDA-baseline provenance, all per-seed deltas, variant identities and complete comparison tables in 98.
- **[99](walkthrough-99.md): 10x10 signed-V follow-up.** Four MACA-only 2M-step seeds at beta .07, splice sign-switch mean V, levels and nonperfect shaping; reuse pinned vanilla, retain latest checkpoints, export comparisons after completion, support dry-run/tmux/resume. No additional vanilla training.
- **100, this document:** Relabel two original 1,000-episode buffers with frozen augmented scores, diagnose fit independently, refit only mixers and evaluate the archived eight scenarios with original donor splices. Collection-sensitive augmentation alone does not repair observed splice attribution. No new environment rollouts or policy/critic updates.
