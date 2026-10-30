# Walkthrough 103: Previous-best ±V overlay and per-seed plateau diagnosis

## Major design choices

1. **Identify the previous best from its recorded selection.** The prior walkthrough-98 winner on 15x15 4p3f was group 6, splice sign-switch mean V, beta .08 and ramp .35, with levels and nonperfect shaping. Resolve its original four Sacred records (49–52) from that saved metadata. Do not confuse it with the previous initial-TD beta .075 run or the 10x10 ±V beta .07 cohort.
2. **Overlay without altering prior figures or training.** Add the old ±V cohort in purple alongside current ±V beta .05 (red), current initial-TD beta .05 (green), and vanilla (blue). Both aggregate and per-seed figures include training/evaluation returns, original points and aggregate mean ± sample SD. Compare on shared observed support, capped at step 2,962,590. Save the four-cohort overlay in a new descriptive directory and retain the earlier three-cohort figures.
3. **Inspect outcomes rather than interpreting a mean return as a strategy.** Stream the original episode ledgers for all four seeds of each of the three MACA cohorts. Separate zero-return, partial-return and full-return episodes; full means raw return >= 1−1e−6. Native normalized food rewards depend on food levels, so a return around .5 does not itself identify how many foods were collected. Use episode-weighted 250k-step bins, with the final bin including the normal one-batch training-budget overshoot. Keep outcome-specific mixer errors and shaping statistics.
4. **Treat the mechanism as an observational inference.** Examine logged evaluation/training returns, maximum action probability, actor gradient norm, critic loss/TD error, beta, scored fraction and applied credit. `pi_max` is an average maximum probability, not entropy. Logs lack action trajectories and per-board evaluation outcomes at the plateau; they cannot establish a local optimum, a specific food/role strategy, or the causal effect of shaping. The 1–1.5M phase is selected descriptively after viewing the curves, not a prespecified test.
5. **Keep all source records unchanged.** No environment rollout, policy training, critic update or checkpoint write occurs. Hash source metrics and streamed ledgers; retain exact source identities, phase summaries and plot data. Validate episode aggregation against independent recounts for a fast and a slow seed.

## Updated plots and comparison

Output: [four-cohort overlay and diagnostics](../results/seed_diagnostics/15x15_4p_3f__best-scores+prev-v__reward-norm__3m__4seeds__20261030T150848Z_2g075iys/).

- `plots/comparison.png` / `.pdf`: consolidated training/evaluation overlay.
- `plots/comparison_per_seed.png` / `.pdf`: four matched seed columns, training and evaluation rows.
- `plots/seed_diagnostics.png` / `.pdf`: current ±V evaluation curves, episode outcome fractions, maximum action probability and critic loss for every seed.
- `per_seed_auc.csv`, `episode_bins.csv`, `metric_bins.csv`, `sustained_crossings.csv`, `plateau_summary.csv`: numerical evidence.
- `comparison_sources.json`, `diagnostic_metadata.json`, `validation.json`: exact sources, definitions, hashes, limitations and checks.

Evaluation normalized AUC on 500–2,962,590 steps:

| Method | Mean AUC ± sample SD |
| --- | ---: |
| Vanilla | .4330 ± .1504 |
| Current ±V, beta .05 | .5899 ± .0844 |
| Current initial-TD, beta .05 | .5175 ± .0772 |
| Previous ±V, beta .08 | .5883 ± .0685 |

The current and previous ±V cohorts are close in mean AUC. The current .05 setting has more cross-seed variation; it does not show a uniform improvement over the previous winner. Narrowing the common window by 406 steps explains the last-digit difference from the prior current-best table's .5900.

## What the four current ±V histories show

The visually slower seeds are 1587 and 3370. At **1–1.5M steps**, their training episodes are predominantly partial wins:

| Seed | Episodes | Mean raw return | Zero | Partial | Full clear | Full clear at 2.5–3M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1587 | 10,320 | .486 | 17.6% | 71.7% | 10.7% | 64.8% |
| 2398 | 13,070 | .829 | 3.7% | 28.7% | 67.6% | 82.6% |
| 2875 | 13,010 | .833 | 3.4% | 28.5% | 68.1% | 82.5% |
| 3370 | 10,330 | .591 | 5.6% | 83.3% | 11.1% | 66.0% |

This is a difference in completion, not merely a mix of perfect wins and zero returns. Seeds 2398/2875 make an abrupt transition to frequent full clears; 1587/3370 spend longer obtaining partial progress and gradually improve completion. Their late mean raw returns reach .827/.832, versus .903/.899 for the fast seeds. The slower cohorts therefore do improve beyond the intermediate plateau.

As a less noise-sensitive timing diagnostic, the first of three consecutive logged evaluation means >= .7 occurs at .907M (2398), .906M (2875), 1.811M (1587) and 1.661M (3370). This is a descriptive threshold convention, not proof that performance remains above .7 forever.

The overlay also changes the relative timing across settings: previous beta .08 improves earlier than current .05 for seed 1587, whereas current .05 improves earlier for 2875. Thus the observed grouping is not an immutable good-seed/bad-seed classification independent of the learning setup. Initial policy/critic weights, exploration, donor bank and sampled experience vary with seed; these logs do not separate their effects.

## Optimizer, critic and shaping evidence

During 1–1.5M steps, logged observations averaged within that interval show:

| Seed | Mean pi_max | Actor gradient norm | Critic loss | Mean effective beta | Episodes shaped |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1587 | .670 | 1.527 | 8.126 | .0472 | 89.3% |
| 2398 | .720 | 1.090 | 2.799 | .0500 | 32.4% |
| 2875 | .733 | 1.184 | 2.536 | .0500 | 31.9% |
| 3370 | .697 | 1.026 | 3.199 | .0500 | 88.9% |

The beta and shaped fractions are episode-weighted; optimizer metrics are averages of their logged observations. The source actor gradient norm is measured before gradient clipping. These are not cross-seed confidence intervals.

- **No training interruption is visible.** All four trainer logs finish normally, with no ERROR/Traceback lines, and actor gradients remain nonzero. The plots are not explained by stopped learning.
- **No obvious population-average deterministic collapse is visible.** The slow seeds' mean maximum action probabilities are .67/.70 rather than near one. Individual agents/states can still be overconfident, and entropy is not logged; this does not rule out exploration limitations.
- **The beta ramp is not withholding shaping once the partial plateau is established.** Seed 3370 is already at .05 throughout this phase; seed 1587 averages .0472 and is at .05 by approximately 1.25M. Changes in early ramping may affect discovery but do not explain the entire plateau as a disabled schedule.
- **Critic difficulty is uneven.** Seed 1587 has higher critic loss than the fast seeds, while seed 3370 is closer. Losses also use evolving normalized reward units. This correlation alone is not a common causal explanation for both slow seeds.
- **Partial episodes receive shaping, often negative on average.** Conditional on partial wins, mean applied per-agent episode credit is -.0194 for 1587 and -.0187 for 3370, compared with -.0143 for 2398 and -.0044 for 2875. Partial-only factual mixer MSE is 2.674/2.333 versus 1.304/1.248. These do not prove incorrect causal credit: factual regression error is not splice-credit error. They identify a possible source of interference worth distinguishing from the ordinary difficulty of learning complete coordination. Their net negative means also do not show that the intrinsic reward simply pays the team for remaining partially successful.

**Interpretation:** the histories support a prolonged partial-success phase, consistent with learning useful collection behavior before reliable complete coordination. They do not establish a local optimum. Both slow seeds later increase full-clear rates substantially, which argues against permanent trapping during the plotted intermediate plateau. The exact behavior and whether shaping causes any delay remain unresolved without plateau-time trajectory or checkpoint-based counterfactual evidence.

## Reproduction and validation

```bash
cd /scratch/cluster/sooraj/epymarl-maca
MPLCONFIGDIR=/tmp/maca-plateau-matplotlib ../.TPCA/bin/python scripts/analyze_signed_v_seed_plateaus.py
```

Optional `--current`, `--previous` and `--output` arguments select the recorded input manifests and destination. The script resolves the previous winner from its saved selection rather than searching for a new best using today's results.

Assertions verify four matched seeds, complete compatible sources, finite episode returns/credits and mixer residuals, chronological contiguous episode IDs, outcome fractions summing to one, and complete aggregation of each ledger. Independent direct recounts of raw 1–1.5M records matched every phase count/fraction and return mean within 1e-12 for seeds 2398 and 3370. All 16 per-seed evaluation AUCs are retained. Aggregate/per-seed/diagnostic PNGs were visually inspected and PDF exports exist. Python compilation and whitespace checks pass. No tests that mirror the aggregation implementation were added, and no live training settings changed.
