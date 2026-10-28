# Walkthrough 94: Mixer prediction error by training stage and episode return

## Major design choices

1. **Use the complete training histories behind the selected MACA snapshots.** Reuse 8x8 3p2f seed 2875 (beta 0.1, 2M-step budget) and 10x10 3p3f seed 1587 (beta 0.05, 4M-step budget) from walkthrough 93. Read all factual prediction/target pairs from their existing episode ledgers, including steps after the snapshots selected for the scenario probe. No training, checkpoint writes, fresh rollouts or learner modifications occur.
2. **Measure predictions before the episode can enter a refit.** Use `prediction_before_fit` against `target`, the factual negative mean GAE from the then-current online critic and reward normalization. Do not use the scored-episode-only `prediction_minus_factual_target`, which can follow a current-episode refit. Include eligible and ineligible shaping episodes alike. Each run's first 101 records have no fitted-model prediction and are excluded explicitly; 112,229 and 153,819 finite predictions remain.
3. **Define stages by environment steps, not episode counts.** Early, Middle and Late are equal thirds of each run's full nominal budget. Exact boundaries enter the following stage. Keep the final collection batch in Late when it slightly overruns the nominal budget. The ranges are 0–666,666.67–1,333,333.33–2M for 8x8, and 0–1,333,333.33–2,666,666.67–4M for 10x10. Variable episode lengths make episode-count thirds a different comparison.
4. **Classify normalized team returns with a small numerical tolerance.** Zero means abs(G)<=1e-6; Full means abs(G-1)<=1e-6; Partial contains the other values between zero and one. Reject out-of-range or nonfinite returns. Do not infer outcome from the sign of the critic target.
5. **Show every score pair and compute metrics on the full group.** Each task's figure has three stage rows, three return-group density panels, and one MSE-bar panel per row. Logarithmic hexagon colors expose dense clouds without subsampling. Each score panel uses equal x/y scales, all observed values, a dashed exact-prediction line, n and MSE; axis ranges differ across panels. MSE bars share one scale within each task. Also export a compact two-task MSE summary, full per-episode CSVs, grouped MSE/RMSE/MAE/bias/target variance/normalized MSE, source paths and ledger digests.

## Results

MSE decreases from early to late in all six task/return groups. Full-return episodes retain the largest late-stage MSE. These are factual fit errors against an evolving teacher and changing target/episode distributions, not validation against one fixed frozen critic and not CF prediction errors. Raw MSE magnitudes are in squared logged teacher-score units; normalization and target variance can change during training. Exported target variance and normalized MSE support that distinction.

| Task | Return group | Early MSE (n) | Middle MSE (n) | Late MSE (n) |
| --- | --- | --- | --- | --- |
| 8x8 3p2f | Zero | 0.519384 (3,045) | 0.160341 (1,063) | 0.101853 (565) |
| 8x8 3p2f | Partial | 0.598385 (3,302) | 0.158783 (1,249) | 0.140045 (600) |
| 8x8 3p2f | Full | 1.226767 (18,602) | 0.349363 (36,838) | 0.235609 (46,965) |
| 10x10 3p3f | Zero | 0.994433 (4,438) | 0.409245 (852) | 0.262197 (494) |
| 10x10 3p3f | Partial | 1.207224 (8,683) | 0.227154 (2,975) | 0.207192 (1,515) |
| 10x10 3p3f | Full | 1.416570 (24,988) | 0.545796 (51,283) | 0.420059 (58,591) |

## Artifacts and reproduction

- [8x8 factual vs predicted and stage MSE](../results/mixer_prediction_errors/lbf2tasks__mixer-prediction-error__reward-norm__2m-4m__2seeds__20261028T194154Z_ppww9bks/8x8_3p2f_prediction_errors.png)
- [10x10 factual vs predicted and stage MSE](../results/mixer_prediction_errors/lbf2tasks__mixer-prediction-error__reward-norm__2m-4m__2seeds__20261028T194154Z_ppww9bks/10x10_3p3f_prediction_errors.png)
- [Two-task MSE summary](../results/mixer_prediction_errors/lbf2tasks__mixer-prediction-error__reward-norm__2m-4m__2seeds__20261028T194154Z_ppww9bks/mse_by_stage_and_return.png)
- [Grouped metrics](../results/mixer_prediction_errors/lbf2tasks__mixer-prediction-error__reward-norm__2m-4m__2seeds__20261028T194154Z_ppww9bks/metrics.csv)
- [Source and method metadata](../results/mixer_prediction_errors/lbf2tasks__mixer-prediction-error__reward-norm__2m-4m__2seeds__20261028T194154Z_ppww9bks/metadata.json)
- [Independent validation](../results/mixer_prediction_errors/lbf2tasks__mixer-prediction-error__reward-norm__2m-4m__2seeds__20261028T194154Z_ppww9bks/validation.json)

Every PNG has a standalone PDF next to it. The same directory includes `8x8_3p2f_episode_predictions.csv` and `10x10_3p3f_episode_predictions.csv`. Source ledger paths and SHA-256 digests are recorded in metadata; original training artifacts remain unchanged.

```bash
# Default: the two MACA source runs from the scenario analysis.
../.TPCA/bin/python scripts/plot_mixer_prediction_errors.py
# Use another scenario metadata file or specify an output folder.
../.TPCA/bin/python scripts/plot_mixer_prediction_errors.py --metadata <scenario-metadata.json> --output <output-directory>
```

Validation: independently streamed both original ledgers and reproduced all 18 group counts, MSEs and biases to 1e-12 relative/absolute tolerance. Counts partition all 266,048 usable predictions, excluding exactly 101 unavailable predictions in each run. Source hashes match after processing. Checked exact stage boundaries, final-batch overruns and near-zero/near-one return classification; compiled the utility and visually inspected both task figures and the combined MSE summary. Every exported PNG/PDF is nonempty. No extra implementation-mirroring plot tests were added.
