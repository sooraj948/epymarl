# Walkthrough 98: Vanilla versus best completed MACA on five LBF tasks

## Major design choices

1. **Use normalized evaluation-return AUC and four matched training seeds.** Tasks are 8x8 2p2f-coop, 8x8 3p2f (non-coop), 10x10 3p3f, 15x15 4p3f and 15x15 3p5f. Seeds are 1587/2398/2875/3370. Cap the first two tasks at 2M and the remaining tasks at 3M, using common observed support across all eligible cohorts for each task. Integrate all logged piecewise-linear knots with no smoothing or extrapolation. Divide area by window length so the result is average evaluation return.
2. **Select the highest observed mean AUC among completed compatible four-seed MACA cohorts.** Search shared recurrent MAPPO/MACA records with reward normalization enabled, matching policy/critic/environment parameters and enough steps. MACA beta, representation, score, CF and reward-standardization variants may differ. Exclude short smoke tests, incomplete or unreadable runs, 1M no-normalization runs and experiment 7. This extends the search beyond the six recent CF groups. Saved candidate rankings and source hashes expose every included cohort.
3. **Label the selected method MACA in the main table but retain its actual settings.** This is a best-of-available comparison, not one fixed MACA configuration used unchanged on all tasks. Selection uses the same seeds later tested, so p-values are exploratory and unadjusted for selecting the maximum or comparing five tasks. They are not confirmatory evidence from a held-out seed set.
4. **Use an exact two-sided paired sign-flip permutation test of the mean AUC difference.** Enumerate all 16 sign assignments of the four same-seed differences. The p-value is the fraction whose absolute mean is at least the observed absolute mean. With four nonzero pairs the smallest attainable two-sided value is 2/16=.125. Do not treat evaluation episodes or logged time points as independent training seeds. The test uses full continuous differences, without the practical tie threshold.
5. **Keep the previous seed-count and variance definitions.** A seed is below vanilla only if its normalized MACA AUC minus same-seed vanilla AUC is less than −.01. Values within ±.01 are approximately tied. SD and variance are sample statistics across the four AUCs (ddof=1); bold variance marks the lower value within the displayed vanilla/MACA pair, not the minimum among all candidate variants.
6. **Retain the imported vanilla baseline transparently.** The 8x8 2p2f-coop seed-1587 vanilla record is the historically imported CUDA run with preserved provenance; its other vanilla seeds and the current campaigns use CPU. The same baseline was used in the existing plots. Source runtime differences remain a limitation of that historical comparison.

## Main comparison

| Task | Method | Mean AUC ± sample SD | Cross-seed variance | Seeds below vanilla | Two-sided paired p |
| --- | --- | ---: | ---: | ---: | ---: |
| 8x8-2p-2f-coop | Vanilla | 0.8901 ± 0.0279 | 0.000779 | — | — |
| 8x8-2p-2f-coop | MACA | **0.9139 ± 0.0235** | **0.000550** | 0/4 | 0.250 |
| 8x8-3p-2f | Vanilla | 0.8882 ± 0.0059 | **0.000034** | — | — |
| 8x8-3p-2f | MACA | **0.8978 ± 0.0143** | 0.000205 | 0/4 | 0.250 |
| 10x10-3p-3f | Vanilla | 0.7536 ± 0.0681 | 0.004631 | — | — |
| 10x10-3p-3f | MACA | **0.7907 ± 0.0506** | **0.002565** | 0/4 | 0.250 |
| 15x15-4p-3f | Vanilla | 0.4330 ± 0.1504 | 0.022607 | — | — |
| 15x15-4p-3f | MACA | **0.5883 ± 0.0685** | **0.004692** | 0/4 | 0.125 |
| 15x15-3p-5f | Vanilla | 0.1585 ± 0.0552 | **0.003047** | — | — |
| 15x15-3p-5f | MACA | **0.2333 ± 0.1107** | 0.012259 | 1/4 | 0.250 |

MACA has a higher mean AUC on each task; none of the five comparisons reaches p<.05 under this four-seed exact test. This does not establish equivalence or absence of an effect.

## Selected variants and observed windows

| Task | Completed candidates | Selected MACA | Level inputs | Integration window |
| --- | ---: | --- | --- | --- |
| 8x8-2p-2f-coop | 3 | Splice negative mean GAE, beta=.08 | No | 500–1,953,473 |
| 8x8-3p-2f | 1 | Splice negative mean GAE, beta=.1 | Yes | 500–1,954,134 |
| 10x10-3p-3f | 11 | Splice negative mean GAE, beta=.1 | No | 500–2,959,354 |
| 15x15-4p-3f | 7 | Splice sign-switch mean V, beta=.08 (new group 6) | Yes | 500–2,962,590 |
| 15x15-3p-5f | 2 | Splice negative mean GAE, beta=.075 (new group 1) | Yes | 500–2,951,455 |

All five selected variants use the existing environment-reward-normalization mode; beta values are the existing performance-ramp maxima. The 10x10 winner is the earlier 4M beta=.1 run evaluated only through the common 3M window. Two selected variants predate capability inputs; this table should not be described as an all-level-aware ablation.

## Per-seed paired differences

Positive numbers favor MACA. P-values use these full-precision differences; below-vanilla counts use the ±.01 practical tie tolerance.

| Task | Seed 1587 | Seed 2398 | Seed 2875 | Seed 3370 |
| --- | ---: | ---: | ---: | ---: |
| 8x8-2p-2f-coop | +0.03466 | +0.01398 | -0.00263 | +0.04947 |
| 8x8-3p-2f | +0.00823 | +0.01282 | -0.00247 | +0.01999 |
| 10x10-3p-3f | +0.10743 | -0.00482 | +0.03048 | +0.01506 |
| 15x15-4p-3f | +0.31265 | +0.23862 | +0.00754 | +0.06260 |
| 15x15-3p-5f | +0.11682 | +0.12504 | +0.11916 | -0.06184 |

## Artifacts and reproduction

- [Main summary CSV](../results/auc_comparisons/lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds__20261029T135800Z_6074b35q/summary.csv).
- [40 per-seed AUCs](../results/auc_comparisons/lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds__20261029T135800Z_6074b35q/per_seed.csv).
- [All 24 eligible MACA candidate rankings](../results/auc_comparisons/lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds__20261029T135800Z_6074b35q/candidate_ranking.csv).
- [Settings, exact windows, 116 source identities and metric hashes](../results/auc_comparisons/lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds__20261029T135800Z_6074b35q/metadata.json).
- [Independent validation](../results/auc_comparisons/lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds__20261029T135800Z_6074b35q/validation.json).

```bash
cd /scratch/cluster/sooraj/epymarl-maca
../.TPCA/bin/python scripts/summarize_best_maca_auc.py
```

The script creates a descriptive directory under `results/auc_comparisons/`. Use `--output <existing-summary-directory>` to reproduce these exports in place. Historical cohort paths are resolved through the directory index; original Sacred identities and imported provenance remain unchanged.

## Validation

Eleven focused tests passed: five AUC integration/window tests and six exact-permutation tests, including all-improving, balanced, zero and invalid differences. All five observed permutation p-values match `scipy.stats.permutation_test` using exact paired sample swaps and a two-sided alternative. Independently integrated all 40 selected per-seed curves with `scipy.integrate.quad`, splitting at original logged knots; normalized AUC differences were below 1e-12. Python `statistics.variance` independently verified all ten sample variances. Source statuses and four-seed completeness were checked; no experiment-7 results are included. `git diff --check` passed. No policy training was launched.
