# Operational scripts

Major choices: keep launchers, plots and maintenance tools here; derive repository paths from script locations; create descriptively named experiment folders; preserve historical scientific records.

All future training launches through `src/main.py` retain **only the latest
successfully saved model checkpoint per run** when `save_model=True`. Each save
is written to a temporary directory and published before older numeric snapshot
directories are removed. The final trained state is also saved at completion.
This applies to MAPPO, MACA, COMA, QMIX and the other registered learners, plus
local W&B model mirrors. No additional launcher flag is required; save intervals
still control the frequency of recovery snapshots. Plots, metrics, logs and
credit histories are independent of checkpoint retention.

Run the commands below from the repository root. Shell wrappers choose `../.TPCA/bin/python` unless `MACA_PYTHON` is set. They also work when invoked by absolute path from another directory.

| Script | Purpose |
| --- | --- |
| `run_shared_suite.sh` | Shared MAPPO/MACA/COMA matrix; task, beta, normalization and step-budget selectors |
| `run_maca_10x10.sh` | MACA-only 10×10 beta sweep |
| `run_maca_10x10_shaped_norm.sh` | 10×10 MACA with post-shaping reward moments |
| `run_maca_beta_sweep_tmux.sh` | Four-beta 10×10 sweep followed by 15×15 MAPPO/MACA |
| `run_shared_no_reward_norm.sh` | 8×8 2p2f cooperative MAPPO/MACA β=0.1, 1M steps, four seeds, no reward standardization |
| `run_maca_comparison.sh` | Earlier separate/feedforward MAPPO/MACA/COMA comparison |
| `run_qmix_suite.sh`, `run_qmix_3agent_lbf.sh` | QMIX and both MACA variants |
| `run_maca_levels_suite.py` | Level-aware MACA on the two three-player/two-food tasks |
| `run_lbf_level_experiments.sh`, `.py` | Six requested level-aware MAPPO/MACA comparisons; reuse baselines, resume completed jobs, and automatically plot every group |
| `plot_lbf_experiment.py` | Rebuild aggregate and combined per-seed plots from a group's `comparison_sources.json` |
| `run_vanilla_10x10_comparison.py` | Four parallel 2M-step vanilla 10×10 3p2f seeds; automatically plot against completed level-aware MACA, truncated to 2M |
| `check_reproducibility.py` | Fresh-process exact rollout/learner comparisons |
| `plot_return_comparison.py` | Completed single-task MAPPO/MACA mean/SD figure; `--per-seed` adds one figure containing all seed curves |
| `plot_10x10_beta_sweep.py` | Seven-beta 10×10 comparison with vanilla |
| `analyze_reward_standardization.py` | Reconstruct raw environment, signed intrinsic, shaped and standardized training returns from existing ledgers; exports first/full/last windows and progression curves |
| `diagnose_original_reward_effect.py` | Run the historical MACA trainer with observational same-batch GAE and actor-gradient comparisons; historical source stays untouched |
| `diagnose_epymarl_reward_effect.py` | Fresh 10k-step shared MACA probe comparing shaped/unshaped n-step advantages and actor gradients; supports environment/shaped/no reward normalization and an uninstrumented reference |
| `summarize_reward_effect.py` | Export the latest validated original/environment/shaped probes as a comparison CSV and gradient-effect figure |
| `probe_frozen_scenarios.py` | Rank saved MAPPO/MACA value-critic checkpoints on common boards; probe native 8x8 3p2f and 10x10 3p3f scenarios, random-ego replays, and saved mixer shaping without training |
| `plot_mixer_prediction_errors.py` | Plot factual critic targets vs pre-refit mixer predictions and MSE by full-run training thirds and zero/partial/full return; export all prediction pairs and grouped metrics |
| `compare_mixer_level_inputs.py` | Compare historical MAPPO mixer prediction errors with/without agent and food levels on matched seeds, beta and a common completed step window; export per-seed metrics and representative score plots |
| `diagnose_mixer_fit_limits.py` | Relabel saved buffers with frozen critics and compare held-out fit with levels, more epochs, fewer records at matched optimizer steps, and wider networks; no policy training |
| `plot_shared_suite.py`, `plot_qmix_suite.py` | Original complete comparison exports |
| `plot_results.py` | Upstream generic Sacred plotting utility |
| `rename_result_directories.py` | Preview/apply descriptive names for legacy experiment folders |
| `run.sh`, `run_interactive.sh`, `runalgo.sh`, `install_sc2.sh` | Upstream Docker/SC2 utilities |

```bash
./scripts/run_shared_no_reward_norm.sh --dry-run
./scripts/run_shared_no_reward_norm.sh --tmux
../.TPCA/bin/python scripts/plot_return_comparison.py --suite results/shared_suite/<experiment>
../.TPCA/bin/python scripts/run_vanilla_10x10_comparison.py --dry-run
../.TPCA/bin/python scripts/run_vanilla_10x10_comparison.py --tmux
./scripts/run_lbf_level_experiments.sh --dry-run
./scripts/run_lbf_level_experiments.sh --tmux
../.TPCA/bin/python scripts/rename_result_directories.py
../.TPCA/bin/python scripts/rename_result_directories.py --apply
```

Names follow `<task-or-group>__<methods/betas>__<reward-mode>__<budget>__<seed-count>__<UTC>_<id>`. Multi-task cohorts use `lbfNtasks`; `commands.json` contains the exact task matrix. Long descriptors are bounded to keep model-token filenames within filesystem limits.

Legacy results are resolved through `results/directory_index.json`. Original command manifests and Sacred labels remain authoritative. Active cohorts retain a usable old path; a descriptive symlink is used on filesystems without atomic directory/symlink exchange. Rerun the rename tool after they complete to finalize that directory move.

The vanilla 10×10 comparison runs seeds 1587, 2398, 2875 and 3370 concurrently on
`Foraging-10x10-3p-2f-v3`, with stock shared recurrent MAPPO, environment reward
standardization and a 50-step horizon. After all four complete successfully, it
saves training/evaluation PNG/PDF figures and CSV/metadata exports in the new
suite's `plots/` directory. MACA's existing 4M-step records remain unchanged;
displayed/exported curves stop at 2M and aggregate curves use common observed
support without extrapolation. `--smoke` validates the complete pipeline with
four 6k-step jobs; `--plot-only --suite <baseline-suite>` regenerates the plot.
`--maca-suite <path>` selects the completed MACA source cohort explicitly.

The six-experiment launcher uses the same four seeds and stock shared MAPPO
parameters, environment reward normalization, level-aware MACA and maximum beta
0.1 with its existing performance ramp. Groups run sequentially; up to eight
trainers run concurrently inside a group. Its full matrix is:

| Experiment | Task | New training | Steps per run |
| --- | --- | --- | ---: |
| 1 | 15x15 3p5f | MAPPO + MACA | 4M |
| 2 | 15x15 4p3f | MACA; reuse existing MAPPO | 4M |
| 3 | 10x10 3p3f | MACA; reuse MAPPO, display through 3M | 3M |
| 4 | 8x8 3p2f-coop | MAPPO + MACA, forced cooperation | 3M |
| 5 | 10x10 3p3f | MACA with `maca.shape_nonperfect=True`; reuse MAPPO | 3M |
| 6 | 15x15 4p3f | MACA with `maca.shape_nonperfect=True`; reuse MAPPO | 4M |

Experiments 1–4 keep zero-return-only shaping. The new flag includes positive
partial returns below 1 and excludes perfect cleared-board wins, including
floating-point near-one sums. Every MACA input includes agent and initial food
levels. The unregistered five-food task is registered locally from the native
four-food template with only the food count changed.

```bash
# Select groups; keep the prescribed four seeds and budgets.
./scripts/run_lbf_level_experiments.sh --experiments 3 5 --max-parallel 4 --tmux
# Only the additional 15x15 nonperfect-shaping comparison.
./scripts/run_lbf_level_experiments.sh --experiments 6 --tmux
# Short execution/plot checks, not full-budget runs.
./scripts/run_lbf_level_experiments.sh --smoke
# Continue an interrupted campaign, reusing completed jobs and regenerating plots.
./scripts/run_lbf_level_experiments.sh --resume results/lbf_level_experiments/<campaign> --tmux
# Rebuild one finished comparison without training.
../.TPCA/bin/python scripts/plot_lbf_experiment.py \
  --sources results/lbf_level_experiments/<campaign>/<experiment>/comparison_sources.json
```

Each group saves aggregate and per-seed training/evaluation PNG/PDF figures,
CSV exports and source metadata under `plots/`. In group 5, group 3's completed
MACA curve is added when group 3 is included in the same campaign.
Group 6 similarly includes group 2's zero-return MACA when group 2 is selected.
The full six-group campaign contains 32 new runs and 112M budgeted steps. Existing
baseline data are unchanged; displays/exports stop at the group's budget and
means use only shared observed support. Campaign and per-group status files
distinguish training/plotting completion. Resume retries unfinished jobs from
scratch and does not restore simulator state; an active campaign lock prevents
duplicate launchers for the same output.
