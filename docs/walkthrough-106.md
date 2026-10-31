# Walkthrough 106: Four-environment MACA sweep

## Major design choices

1. Use one global eight-trainer process pool with the established four seeds
   (1587, 2398, 2875, 3370). Keep stock MAPPO/PPO settings and environment reward
   normalization. MACA uses existing level-aware splice mixing and shapes
   nonperfect episodes; no learner/scorer changes are introduced.
2. Draw six distinct beta/ramp pairs once from the requested 32-pair grid using
   a separate reproducible draw seed, 20261030. Reuse the same pairs for all
   three larger environments. Store them alongside the immutable command plan.
3. Reuse completed, validated historical vanilla for both 15x15 tasks. Train
   fresh vanilla for sight-2 10x10 and full-sight 20x20. Pin baseline Sacred paths
   before training and check their policy, reward normalization and environment.
4. Register 20x20 locally from native 15x15 4p3f rules, changing only board size
   and sight. Preserve the existing local five-food task registration.
5. Generate aggregate and matched-seed plots for every task and each individual
   MACA-versus-vanilla comparison. Publish the text AUC comparison only after all
   training and plots succeed. Integrate original logged curves exactly over
   common observed support across all methods/seeds within each task/metric.

## Matrix and output

Entry points: `scripts/run_large_lbf_sweep.sh` and `.py`.

- 10x10 3p3f, sight 2: vanilla plus ±V and cumulative reward + mean V, beta .08,
  ramp .35, 3M steps; 12 new runs.
- 15x15 4p3f: six cumulative reward + mean V variants, 3M; 24 new runs.
- 15x15 3p5f: the same six variants, 4M; 24 new runs.
- 20x20 4p3f: vanilla, the same six variants and ±V beta .06/ramp .35, 5M;
  32 new runs.

Total: **92 new seeded jobs, 364M policy steps**. Vanilla data for both 15x15
tasks are unchanged. Selected beta/ramp pairs are (.065,.7), (.1,.2), (.03,.7),
(.3,.35), (.065,.2), (.008,.2). Cumulative scoring uses
`score_kind=cumulative_value_mean, return_sign_switch=False`; ±V uses
`score_kind=mean_value, return_sign_switch=True`. All MACA variants set
`shape_nonperfect=True, counterfactual_mode=splice`.

Outputs follow `experiment_paths.create_run_directory()` and `describe_jobs()`
under `results/large_lbf_sweep/`, including task count, methods/betas,
normalization, budgets, seed count and UTC/unique suffix. Dry runs do not create
experiment directories. Global pool log identities include task names to avoid
cross-task method/seed collisions while keeping Sacred identities unchanged.

The plan and command manifest preserve identities; resume checks the original
matrix and skips only completed Sacred runs with matching planned names/seeds
and sufficient budgets. Incomplete seeds restart from scratch. Failure or
cancellation records campaign status; trainers are managed by the existing
process-pool cleanup. A campaign lock prevents duplicate work in the same cohort.

Per-task and per-variant comparison directories contain source manifests,
training/evaluation aggregate and per-seed PNG/PDF figures, numerical exports
and metadata identifying source metric hashes. Campaign-root final artifacts:
`auc_comparisons.txt`, `auc_summary.csv`, `auc_per_seed.csv`. AUC reports include
normalized exact trapezoidal AUC, sample SD across seeds, paired deltas and
per-seed values for training and evaluation. Windows are shared across every
method/seed within a task/metric and clipped to the requested budget, with no
extrapolation. Rankings are descriptive on these training seeds.

## Validation

- 27 tests passed across `test_large_lbf_sweep.py`,
  `test_lbf_level_experiments.py`, and `test_lbf_cf_auc.py`.
- Coverage includes the exact matrix/budgets/seeds, shared random pairs, one
  global eight-job pool, unique log identities, partial and completed resume,
  failure status without final report, real plot generation, per-seed text AUC
  and exact integration of nonuniform synthetic knots.
- Native preflight validates all four tasks, including partial-sight board
  transport and local 20x20 registration; existing five-food registration tests
  pass unchanged.
- Real dry runs from the repository and `/tmp` both passed, locating and
  validating all eight reused 15x15 baseline runs. No campaign directory or
  training jobs were created. Shell syntax and diff whitespace checks passed.
- Optional PettingZoo/VMAS warnings do not affect these LBF tasks. Full training
  was not launched as a smoke test.
