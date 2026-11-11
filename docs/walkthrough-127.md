# Additional delivery-aware standard Overcooked evaluation report

## Major design choices

- Report sparse delivery return as the task-performance metric, consistent with Overcooked-AI's documented `ep_returns` convention: https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/src/overcooked_ai_py/mdp/overcooked_trajectory.py . Also report partial-only return and the supplementary sum of delivery plus partial reward.
- Reconstruct reward means from existing evaluation logs, not new training or evaluation runs. Linear addition of means is exact when they refer to the same episodes; the script requires matching evaluation timestamps across the streams and confirms the original evaluation return equals partial reward. Report standard deviations across four seed means, not inferred within-evaluation episode variability.
- All existing experiment metrics, source plots, and checkpoints remain untouched. `scripts/report_overcooked_delivery.py` creates new artifacts under `results/overcooked_reports/`. Standard policies were trained with partial reward alone; postprocessing does not change their training objective.
- Retain source metrics history for the standard MACA 3M-to-5M continuations. AUC is the trapezoidal evaluation area divided by recorded step range. Combined plots average seeds only over shared time support. Per-seed curves are unsmoothed.

## Output and validation

- Executed `MPLCONFIGDIR=/tmp/mpl-overcooked .venv-smac/bin/python scripts/report_overcooked_delivery.py` successfully.
- Source: `results/overcooked_episodic/cramped_room-K2__maca-b0p1+mappo+qmix__reward-norm__5msteps__4seeds__20261110T195110Z_8fopyv95/commands.json` (standard jobs only).
- New output: `results/overcooked_reports/cramped_room__maca-b0p1+mappo+qmix__reward-norm__5m-delivery-eval__4seeds__20261111T155751Z_4yu98x9h/`.
- Files: `sources.json`, `comparison.csv`, `per_seed_metrics.csv`, `combined_delivery_comparison.png`, `per_seed_delivery_comparison.png`.
- Final delivery-only mean ± seed SD: MACA 71.50 ± 127.25; MAPPO 1.00 ± 1.41; QMIX 0.00 ± 0.00. Final combined return: MACA 223.76 ± 193.84; MAPPO 88.25 ± 93.94; QMIX 4.01 ± 4.70.
- MACA per-seed delivery returns are 19, 0, 5, and 262 for seeds 1587, 2398, 2875, 3370 respectively. Large seed variance makes a universal algorithm-ranking claim unsupported by these four seeds.
