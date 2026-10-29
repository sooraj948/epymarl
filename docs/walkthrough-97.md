# Walkthrough 97: Completed CF campaign AUCs, seed variation and paired vanilla comparisons

## Major design choices

1. **Scope is the completed groups 1–6 of the new CF campaign, their vanilla baselines, and completed historical level-aware beta=.1 references present in the comparison plots.** Do not read or summarize experiment 7 results, even if its status changes. Deduplicate repeated source runs from cumulative comparison manifests. There are 44 unique runs: four matched seeds for each of 11 task/method combinations. The interrupted historical 10x10 beta=.1 cohort is not included.
2. **Primary measure is evaluation return AUC; also report raw-environment training return AUC.** For each seed integrate the logged piecewise-linear return curve and divide by the observed window length. This normalized AUC is the time-average return, in return units. Compute AUC per seed first, then average across seeds. Do not average temporal SD bands to obtain AUC SD. Both return metrics are unshaped environment returns.
3. **Use a common observed window per environment and metric across all included methods and seeds, capped at 3M.** This keeps every paired comparison on identical support. Baselines and historical MACA references may have trained for 4M, but their later points do not contribute. There is no extrapolation to step zero or to an unobserved 3M endpoint, and no smoothing. Integrate at every original interior knot and linearly interpolated boundaries, not on the plots’ 401-point display grid.
4. **Cross-seed SD and variance use the four per-seed AUCs, with sample correction ddof=1.** Variance is SD squared and is in normalized-return-squared units. It is not the variance of the learning curve across time, a standard error, or a variance across evaluation episodes.
5. **Define “approximately the same” as an absolute normalized-AUC difference of at most .01.** Count a MACA seed below vanilla only if its AUC minus the same-seed vanilla AUC is strictly less than −.01, using full precision before rounding. A tie includes both slightly better and slightly worse outcomes within ±.01. This is a declared practical tolerance, not a statistical significance test. The script exposes `--tie-tolerance` so it can be recomputed.
6. **Preserve the original scientific records and make the summary reproducible.** Read Sacred metric/config/status files selected by saved comparison manifests, confirm task/seed/completion/budget, hash the metric sources, and save summaries plus per-seed normalized and unnormalized areas. All training data and plots remain unchanged.

## Results

**Bold variance entries mark the lowest cross-seed AUC variance within each environment and metric, including vanilla.**

Each MACA mixer includes factual agent and initial food levels. `−GAE` uses negative mean GAE with zero-return shaping; `±GAE` and `±V` switch to the positive score on positive-return trajectories and shape nonperfect episodes. Beta values are ramp maxima. Native true CF uses direct joint-trajectory teacher scores, no mixer, and three rollouts per ego. Seeds are **1587, 2398, 2875, 3370**. Historical rows are the prior level-aware beta=.1 zero-return controls, not another new group.

### Evaluation

| Task | Group | Method | Mean AUC ± SD | Cross-seed variance | Below vanilla |
| --- | --- | --- | ---: | ---: | ---: |
| 10x10_3p_3f | baseline | Vanilla MAPPO | 0.7536 ± 0.0681 | 0.004631 | — |
| 10x10_3p_3f | 3 | Splice −GAE β=.075 · Zero returns | 0.7550 ± 0.0474 | **0.002251** | 1/4 |
| 15x15_3p_5f | baseline | Vanilla MAPPO | 0.1585 ± 0.0552 | 0.003047 | — |
| 15x15_3p_5f | historical | Splice −GAE β=.1 · Zero returns | 0.0995 ± 0.0248 | **0.000613** | 3/4 |
| 15x15_3p_5f | 1 | Splice −GAE β=.075 · Zero returns | 0.2333 ± 0.1107 | 0.012259 | 1/4 |
| 15x15_4p_3f | baseline | Vanilla MAPPO | 0.4330 ± 0.1504 | 0.022607 | — |
| 15x15_4p_3f | historical | Splice −GAE β=.1 · Zero returns | 0.5099 ± 0.1044 | 0.010906 | 0/4 |
| 15x15_4p_3f | 2 | Splice −GAE β=.075 · Zero returns | 0.5675 ± 0.1066 | 0.011358 | 0/4 |
| 15x15_4p_3f | 4 | True CF −GAE β=.1 · Zero returns | 0.4213 ± 0.0495 | **0.002447** | 2/4 |
| 15x15_4p_3f | 5 | Splice ±GAE β=.1 · R < 1 | 0.5131 ± 0.0690 | 0.004767 | 0/4 |
| 15x15_4p_3f | 6 | Splice ±V β=.08 · R < 1 | 0.5883 ± 0.0685 | 0.004692 | 0/4 |

Common observed windows (environment steps):

- 10x10_3p_3f: 500–2,959,584
- 15x15_3p_5f: 500–2,951,455
- 15x15_4p_3f: 500–2,962,590

### Training

| Task | Group | Method | Mean AUC ± SD | Cross-seed variance | Below vanilla |
| --- | --- | --- | ---: | ---: | ---: |
| 10x10_3p_3f | baseline | Vanilla MAPPO | 0.7534 ± 0.0655 | 0.004291 | — |
| 10x10_3p_3f | 3 | Splice −GAE β=.075 · Zero returns | 0.7583 ± 0.0488 | **0.002379** | 1/4 |
| 15x15_3p_5f | baseline | Vanilla MAPPO | 0.1615 ± 0.0565 | 0.003188 | — |
| 15x15_3p_5f | historical | Splice −GAE β=.1 · Zero returns | 0.1010 ± 0.0252 | **0.000636** | 3/4 |
| 15x15_3p_5f | 1 | Splice −GAE β=.075 · Zero returns | 0.2351 ± 0.1094 | 0.011978 | 1/4 |
| 15x15_4p_3f | baseline | Vanilla MAPPO | 0.4414 ± 0.1488 | 0.022133 | — |
| 15x15_4p_3f | historical | Splice −GAE β=.1 · Zero returns | 0.5113 ± 0.1037 | 0.010760 | 0/4 |
| 15x15_4p_3f | 2 | Splice −GAE β=.075 · Zero returns | 0.5676 ± 0.1061 | 0.011263 | 0/4 |
| 15x15_4p_3f | 4 | True CF −GAE β=.1 · Zero returns | 0.4230 ± 0.0550 | **0.003029** | 2/4 |
| 15x15_4p_3f | 5 | Splice ±GAE β=.1 · R < 1 | 0.5124 ± 0.0676 | 0.004563 | 1/4 |
| 15x15_4p_3f | 6 | Splice ±V β=.08 · R < 1 | 0.5912 ± 0.0672 | 0.004512 | 0/4 |

Common observed windows (environment steps):

- 10x10_3p_3f: 500–2,991,256
- 15x15_3p_5f: 500–2,991,455
- 15x15_4p_3f: 500–2,990,667


## Per-seed evaluation AUC differences relative to matched vanilla

Positive values favor MACA; negative values favor vanilla. Classifications use unrounded deltas. A printed +.0100 may still be a tie if the full-precision value is within the threshold.

| Task | Group / method | Seed 1587 | Seed 2398 | Seed 2875 | Seed 3370 | Below / tied / above |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 10x10_3p_3f | 3: Splice −GAE β=.075 · Zero returns | +0.0878 | +0.0178 | -0.0027 | -0.0974 | 1 / 1 / 2 |
| 15x15_3p_5f | historical: Splice −GAE β=.1 · Zero returns | -0.1214 | +0.0510 | -0.1005 | -0.0651 | 3 / 0 / 1 |
| 15x15_3p_5f | 1: Splice −GAE β=.075 · Zero returns | +0.1168 | +0.1250 | +0.1192 | -0.0618 | 1 / 0 / 3 |
| 15x15_4p_3f | historical: Splice −GAE β=.1 · Zero returns | +0.1654 | +0.0164 | +0.0449 | +0.0811 | 0 / 0 / 4 |
| 15x15_4p_3f | 2: Splice −GAE β=.075 · Zero returns | +0.2164 | +0.1711 | +0.1043 | +0.0465 | 0 / 0 / 4 |
| 15x15_4p_3f | 4: True CF −GAE β=.1 · Zero returns | +0.1974 | +0.0351 | -0.1593 | -0.1200 | 2 / 0 / 2 |
| 15x15_4p_3f | 5: Splice ±GAE β=.1 · R < 1 | +0.2117 | +0.1005 | +0.0100 | -0.0015 | 0 / 2 / 2 |
| 15x15_4p_3f | 6: Splice ±V β=.08 · R < 1 | +0.3127 | +0.2386 | +0.0075 | +0.0626 | 0 / 1 / 3 |

## Interpretation

- On **15x15 4p3f**, splice sign-switch mean V at beta=.08 has the highest evaluation mean AUC (.5883), followed by lower-beta splice negative GAE (.5675), compared with vanilla .4330. Both have zero seeds materially below vanilla at tolerance .01. The V cohort has three above and one tied; lower-beta GAE has all four above.
- Direct true-CF negative GAE averages .4213 versus vanilla .4330, with two seeds above and two below. Its smaller cross-seed variance reflects more similar AUCs across seeds, not a higher mean AUC.
- On **15x15 3p5f**, reducing beta from .1 to .075 raises mean evaluation AUC from .0995 to .2333; vanilla is .1585. This improvement has substantial seed variation: the lower-beta cohort beats vanilla on three seeds and falls below on seed 3370.
- On **10x10 3p3f**, lower-beta MACA (.7550) and vanilla (.7536) are close in aggregate mean. Paired results still differ: two seeds above, one approximately tied, and one below vanilla.
- Evaluation and training broadly agree. The below-vanilla count for signed splice GAE on 15x15 4p3f is 0/4 in evaluation and 1/4 in training; these metrics must not be conflated. No experiment-7 comparison or partial AUC is reported.

## Artifacts and reproduction

Campaign: `results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0`.

- [Summary CSV](../results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0/auc_summary_completed_exp1_to6/auc_summary.csv): all 22 training/evaluation rows, normalized mean/SD/variance, common windows, paired mean differences and below/tied/above counts.
- [Per-seed CSV](../results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0/auc_summary_completed_exp1_to6/auc_per_seed.csv): 88 AUCs, paired deltas and classifications; includes raw area in return × environment-step units.
- [Metadata and source hashes](../results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0/auc_summary_completed_exp1_to6/auc_metadata.json): exact windows, tolerance, 44 source run identities/labels and metric hashes.
- [Rendered tables](../results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0/auc_summary_completed_exp1_to6/auc_tables.md).
- [Independent validation](../results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0/auc_summary_completed_exp1_to6/validation.json).

```bash
cd /scratch/cluster/sooraj/epymarl-maca
../.TPCA/bin/python scripts/summarize_lbf_cf_auc.py \
  --campaign results/lbf_cf_experiments/maca-levels-cf-b0p075-0p1-0p08__lbf3tasks__multi-method-comparison__reward-norm__3m__4seeds__20261028T213831Z_xi0d65g0 \
  --tie-tolerance .01
```

## Validation

Five focused mathematical tests passed: exact nonuniform-knot integration with clipped endpoints, and rejection of extrapolation/empty or reversed windows. Independently re-integrated all 88 curves with `scipy.integrate.quad`, splitting at logged knots; every normalized area agreed within 1e-12. Independently checked all 22 summary means, sample SDs and sample variances using Python `statistics`, and verified all paired counts from the full-precision differences. All rows have four matched seeds; no experiment-7 source occurs. `git diff --check` passed. No policy training was launched for this analysis.
