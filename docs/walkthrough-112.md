# Walkthrough 112: first implementation step for walkthrough 111, plus review findings

## Major design choices

1. **Checkpoint retention is opt-in.** `checkpoint_retention=latest|all` (default `latest`, unchanged behavior). `all` keeps every published snapshot and also saves the untrained step-0 model, so time-course analysis needs only one setting. Atomic save-before-publish is unchanged.
2. **Calibration reproduces walkthrough 111 exactly** from the pinned ledgers (all eight SHA-256 hashes verified): 8x8 k = 1.1321441068, direct beta stays .08 (reduction-only cap binds); 15x15 k = .7741949417, direct beta .0387097471.
3. **Pure gradient estimators live in `src/analysis/gradient_alignment.py`.** They use ascent, episode-mean/time-sum reduction, float64 CPU accumulation, unique actor parameters, and the learner's exact valid-action mask. Cosine is NaN with a status (exact zero, below guard, nonfinite) and never 0. Raw-unit baselines use the fixed time limit `L`. The module also has disjoint reference halves and uniform derangements.
4. **Not yet implemented:** read-only MACA inference path, checkpoint/teacher loaders, the analysis CLI, plotting, ablation signal modes and launcher.

## Review findings that affect the plan

- **Surviving checkpoints cannot support the requested time course.** 15x15 controls keep only 3M. 8x8 controls keep 1.8M and 1.9M (the 2026-10-28 cleanup kept the latest two).
- **8x8 shaping is essentially over by then.** Ledgers show 22–74% of episodes scored in the first 10% of training, then 0.1–0.2% after 60%. At 1.8M/1.9M, 1,000 intrinsic episodes yield about 1–2 scored episodes, so g_delta is near-zero or noise. 15x15 still scores 16–34% of episodes at 3M, so a final-checkpoint analysis is informative there.
- **The 15x15 vanilla teacher is complete** (3M, `results/lbf_frozen_true_cf/...z25wfq5q/teacher.th`). The 8x8 MAPPO checkpoints predate teacher export and lack reward moments, so the planned 500k 8x8 teacher is still needed for a raw-unit baseline.
- **The vanilla critic is only a variance reducer for the primary MC metric.** Any action-independent baseline leaves `g_env` unbiased, and it cancels in `g_delta`.
- **8x8 ablation AUC over the full 2M dilutes the effect**, because shaping acts almost entirely in the first ~200k steps. An early-window AUC should be primary for 8x8.
- The existing `model_save_time == 0` save is the first post-update checkpoint, not initialization; retention `all` adds a true step-0 save.

## Commands

```bash
../.TPCA/bin/python scripts/calibrate_intrinsic_score.py [--output PATH]
../.TPCA/bin/python -m pytest -q tests/test_gradient_alignment.py tests/test_checkpoint_retention.py tests/test_calibrate_intrinsic_score.py
```

Full suite: 221 passed.
