# Walkthrough 87: Two-million-step vanilla baseline with automatic MACA comparison

## Major design choices

1. **Use the exact requested task.** Run vanilla shared recurrent MAPPO on standard, non-forced, full-sight `lbforaging:Foraging-10x10-3p-2f-v3`. Existing vanilla 10x10 3p3f results are a different task and are not used as this baseline.
2. **Train four matching seeds concurrently for 2M steps each.** Seeds are 1587, 2398, 2875 and 3370; the total budget is 8M environment steps. Stock MAPPO settings, summed team rewards, environment reward standardization, horizon 50 and ten fresh episode workers per trainer match the completed MACA cohort. Full-run evaluation remains 100 episodes every 50k steps, diagnostics every 10k, and checkpoints every 100k.
3. **Make plotting part of the same launcher.** After the existing bounded process pool reports all four jobs successful, discover and validate all eight completed Sacred records, then generate the comparison. A failed/cancelled training pool never triggers a finished-run comparison. `comparison_status.json` distinguishes training, plotting, completed, failed and cancelled states; training-only `summary.json` cannot silently stand in for plot success.
4. **Cap comparison at the baseline budget.** Preserve the original completed 4M-step MACA records. Display individual curves and export raw points only through 2M. Align means on 401 linearly interpolated points inside support shared by all eight runs, capped at 2M; never extrapolate. Interpolation uses original observed brackets, while the plotted/exported evaluation range stays capped. If the last evaluation is before 2M, stop the mean curve at that observed shared endpoint.
5. **Retain established scientific presentation.** Separate training and evaluation panels, raw summed environment returns, blue vanilla versus orange level-aware MACA beta 0.1, faint original seed curves, and mean ±1 sample standard deviation across four matched seeds (`ddof=1`). Include PNG/PDF, raw/mean/summary CSV files and metadata with source paths, Sacred labels, metric hashes and observed support. This is an across-seed SD band, not a confidence interval.
6. **Use a dedicated, reproducible entry point.** Add `scripts/run_vanilla_10x10_comparison.py`, leaving existing launchers unchanged. Create the experiment folder with `experiment_paths.py`, resolve archived source paths and recorded labels, and launch a new `vanilla-10x10-2m` window in the existing `epymarl-maca` tmux session. No actor, critic, MACA or environment implementation changes are introduced.

## Commands and artifacts

From the repository root:

```bash
../.TPCA/bin/python scripts/run_vanilla_10x10_comparison.py --dry-run
../.TPCA/bin/python scripts/run_vanilla_10x10_comparison.py --smoke
../.TPCA/bin/python scripts/run_vanilla_10x10_comparison.py --tmux

# Rebuild figures from the completed baseline without retraining.
../.TPCA/bin/python scripts/run_vanilla_10x10_comparison.py \
  --plot-only --suite results/vanilla_comparison/<baseline-suite>
```

The default MACA source is the finished level-aware cohort ending in
`20261027T161615Z_3u9jwu1b`; `--maca-suite <path>` selects another completed,
compatible four-seed source. All selected MACA records must use the exact 3p2f
task and beta 0.1. Baseline/MACA algorithm and environment configurations are
checked per seed, allowing deliberate run-budget, output-name and smoke logging
differences. Incomplete or duplicate/missing source records are rejected.

Results are stored under
`results/vanilla_comparison/10x10_3p2f__mappo__reward-norm__2m__4seeds__<UTC>_<id>/`.
The root contains `commands.json`, `comparison_inputs.json`, progress/status JSON,
four trainer logs, model checkpoints and `plots/`. The plot stem is
`10x10_3p2f_vanilla_vs_maca_truncated`; Sacred retains original run IDs/configs
and metrics under `results/sacred/mappo/lbforaging:Foraging-10x10-3p-2f-v3/`.
The permanent outer console log reports the suite path, started jobs and final
plot path. `--plot-only` can rebuild a completed comparison after a plotting
failure without launching more training.

## Validation

- **Six targeted tests pass**, including the existing plotting checks. New tests
  verify the exact four-seed/8M-step baseline matrix, source completion checks,
  algorithm matching, short/long-series alignment, no extrapolation, capped
  raw and aggregate exports, actual image/CSV/metadata generation, and automatic
  plotting only after successful training.
- An initial 6k-step smoke completed training but had insufficient evaluation
  support for plotting. Smoke evaluation now runs every 1k steps; the full
  experiment retains the prescribed 50k interval.
- The corrected **four-job 6k-step smoke completed both training and automatic
  plotting** under
  `results/vanilla_comparison/10x10_3p2f__mappo__reward-norm__6k__4seeds__20261027T192751Z_jqt5h7qn/`.
  `comparison_status.json` reports completed, metadata contains all eight source
  records, support ends at 5,910 steps, and neither CSV export exceeds the 6k
  cap. The two-panel PNG was visually inspected. This tests execution and
  automatic export, not full-budget learning results.
- The dry run lists four stock MAPPO commands with `t_max=2000000`, exact 3p2f
  task, matching seed IDs and automatic comparison capped at 2M. Git whitespace
  checks pass.
