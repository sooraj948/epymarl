# Operational scripts

`./scripts/run_smac_killreward.sh` runs the pseudo-sparse ("kill-only") SMAC
campaign (`env_args.reward_kill_only=True` via `src/config/envs/sc2_killreward.yaml`,
paying `reward_death_value=10` per enemy killed + `reward_win=200` on victory with
zero HP/shield damage reward, scaled so a flawless win sums to 20) across `3m`
and `2s3z` for **5,000,000 steps** over seeds `1587, 2398, 2875, 3370` (32 jobs),
queued algorithm-major in the order **`mappo` → `qmix` → `maca` → `coma`** with
**6 concurrent trainers** (`--max-parallel 6`, `beta=0.1`, `beta_ramp=0.35`,
`beta_threshold=-0.01`, `score_kind=cumulative_value_mean`, `counterfactual_mode=splice`).
Supports `--tmux`, `--start-at HH:MM`, `--delay`, `--smoke`, `--plot-only`, and `--output`.

`plot_smac_consolidated.py` reads completed dense, sparse, and MACA suite status
and Sacred records, then creates per-map/reward PNG/PDF comparisons (mean ± sample
SD), a common-support AUC table and `sources.json` under `results/smac_comparisons/`.
It skips incomplete runs and rejects duplicates. Run `.venv-smac/bin/python
scripts/plot_smac_consolidated.py` to refresh, or supply `--suites` with explicit
suite paths. The original per-seed plots and run records are preserved.

`./scripts/run_smac_maca.sh` runs MACA (`counterfactual_mode=splice`,
`score_kind=cumulative_value_mean`) on native SMAC `3m` and `2s3z` across both
dense (2.05M steps) and sparse (+1/-1 terminal, 4M steps) reward variants using
seeds 1587/2398/2875/3370 (16 jobs). Supports `--tmux`, `--start-at HH:MM`,
`--delay 2h30m`, and `--wait-for-baselines`, and automatically overlays completed
vanilla MAPPO baselines in `learning_curves.png` and `auc_summary.{csv,txt}`.

Sparse MAPPO on both SMAC maps: `./scripts/run_smac_benchmark.sh --algorithms mappo
--reward-mode sparse --steps 4000000 --device cpu --max-parallel 4` (one shell
command). Uses the usual four seeds, +1/-1 terminal rewards with environment
scaling disabled, and stock learner reward standardization. Curves, per-seed
AUCs and `auc_summary.{csv,txt}` (mean/sample SD) regenerate after completed seeds.

`./scripts/run_smac_benchmark.sh` runs native SMAC `3m` and `2s3z` with stock
MAPPO/COMA/QMIX, seeds 1587/2398/2875/3370 and 2,050,000 steps each (24 jobs). It caps concurrency
at three trainers and further limits it using detected CPU/memory capacity.
Use `--dry-run`, `--max-parallel N`, `--device cuda`, or
`--output <suite>` with the original options to resume. Completed matching runs
are reused; model checkpoints, logs, resource summary, plots and AUCs are saved.
CUDA requires a working GPU host and uses the devices selected by
`CUDA_VISIBLE_DEVICES`. Detailed choices and handoff: [walkthrough 117](../docs/walkthrough-117.md).

`run_smac_baselines.py` runs stock MAPPO/COMA/QMIX on SMAC and SMAClite
(`2s3z` by default), reuses matching completed runs, and exports learning curves
and `auc.csv`. Use `--smoke --seeds 1` for a short integration check,
`--dry-run` to preview, or `--output <suite>` to resume. Setup and results:
[walkthrough 117](../docs/walkthrough-117.md).

Major choices: keep launchers, plots and maintenance tools here; derive repository paths from script locations; create descriptively named experiment folders; preserve historical scientific records.

All future training launches through `src/main.py` retain **only the latest
successfully saved model checkpoint per run** when `save_model=True`. Each save
is written to a temporary directory and published before older numeric snapshot
directories are removed. The final trained state is also saved at completion.
This applies to MAPPO, MACA, COMA, QMIX and the other registered learners, plus
local W&B model mirrors. No additional launcher flag is required; save intervals
still control the frequency of recovery snapshots. Plots, metrics, logs and
credit histories are independent of checkpoint retention. Set
`checkpoint_retention=all` to keep every snapshot plus the untrained step-0
model (for time-course analyses); the default `latest` is unchanged. MACA runs then
slim older snapshots to analysis-only ones (no mixer replay buffer, ~5% of the size);
only the newest checkpoint stays resumable.

Run the commands below from the repository root. Shell wrappers choose `../.TPCA/bin/python` unless `MACA_PYTHON` is set. They also work when invoked by absolute path from another directory.

| Script | Purpose |
| --- | --- |
| `run_20x20_linear_mixer_ablation.sh`, `.py` | LBF 20×20 4p3f linear-mixer vs non-linear MLP mixer MACA ablation (`maca.mixer_type=linear`, `beta=.065`, `beta_ramp=.2`, `score_kind=cumulative_value_mean`, `shape_nonperfect=True`, `counterfactual_mode=splice`, 5M steps, seeds 1587/2398/2875/3370). Reuses completed non-linear MACA and vanilla MAPPO runs; exports 3-way, 2-way MACA-only, and panel plots plus final performance and normalized AUC tables (`auc_and_final_summary.csv`, `final_and_auc_table.md`, `auc_comparisons.txt`). `--tmux`, `--dry-run`, `--smoke`, `--resume`, `--plot-only`. |
| `run_cumulative_v_signal_ablations.py` | Factual-score and shuffled-CF ablations with the cumulative-value score (mean of cumulative reward + V) on 15x15 4p3f, against the pinned splice control at beta .05 / ramp .35 (`manifests/credit_signal_controls_cumulative_v.json`). Reuses vanilla and CF-credit runs, trains only the two new arms (8 runs), writes plots and AUC tables. `--tmux`, `--dry-run`, `--smoke`, `--max-parallel`. |
| `run_gradient_ablation_campaign.py` | One entry point for walkthroughs 111–113: (A) gradient analysis of the pinned controls, whose first step trains the missing 8x8 vanilla critic, runs alongside (B) the ablations with a CF control rerun at full checkpoint retention; then (C) analyses the rerun checkpoints. `--tmux`, `--dry-run`, `--smoke` (15x15 only), `--no-rerun-control`, `--max-parallel`, `--workers`. Logs in `results/gradient_ablation_campaigns/`. |
| `calibrate_intrinsic_score.py` | Offline direct-score beta calibration from the pinned control ledgers in `manifests/credit_signal_controls.json`. Verifies ledger hashes, uses the training convention (CF credit is unclipped, so the direct score is too), prints k and direct beta; `--output` writes JSON. No rollouts. |
| `analyze_checkpoint_gradients.py` | Gradient alignment of MACA's injected rewards. Step 1 trains any missing frozen vanilla critic (`manifests/gradient_alignment.json`; 8x8: 500k steps, seed 1587, saved to `results/gradient_alignment/teachers/8x8_2p2f_coop__mappo__reward-norm__500k__1seeds_seed1587/teacher.th`). Step 2 analyses every retained checkpoint of the pinned CF controls read-only. Step 3 writes CSVs and figures to `results/gradient_alignment/<descriptive>`. Results are cached by source hashes and settings. Use `--dry-run`, `--smoke`, `--prepare-only`, `--checkpoints final`, `--tasks`, `--seeds`, `--per-agent-tasks` (per-agent gradients, default all tasks, ~1.5x cost), `--control-campaign`, `--workers`. |
| `plot_gradient_alignment.py` | Regenerates the three alignment figures from a saved analysis directory (`--analysis DIR`). Shows only checkpoints whose reference gradient is reliable (median half-split cosine ≥ `--reliability-threshold`, default 0.5) and omits tasks where most checkpoints are unreliable (override with `--tasks`); writes `reliability_summary.csv` and `aggregate_reliable.csv`. |
| `run_credit_signal_ablations.py` | Factual-score and shuffled-CF ablations. Each arm copies the pinned control's command, changing only the signal, beta and run identity; vanilla and CF controls are reused. `--rerun-control` also retrains the CF control with `checkpoint_retention=all` for gradient time courses. Writes plots plus full-window and early-window AUC tables with paired seed deltas. `--dry-run`, `--smoke`, `--resume`. |
| `run_frozen_true_cf.py` | Seed 1587: vanilla MAPPO 3M, export `teacher.th` with reward moments, then fresh true CF 3M with frozen teacher; plots and AUC CSV. Use `--tmux` for a detached window, `--dry-run`, `--smoke`, or `--resume PATH`. |
| `run_shared_suite.sh` | Shared MAPPO/MACA/COMA matrix; task, beta, normalization and step-budget selectors |
| `run_maca_10x10.sh` | MACA-only 10×10 beta sweep |
| `run_maca_10x10_shaped_norm.sh` | 10×10 MACA with post-shaping reward moments |
| `run_maca_beta_sweep_tmux.sh` | Four-beta 10×10 sweep followed by 15×15 MAPPO/MACA |
| `run_shared_no_reward_norm.sh` | 8×8 2p2f cooperative MAPPO/MACA β=0.1, 1M steps, four seeds, no reward standardization |
| `run_maca_comparison.sh` | Earlier separate/feedforward MAPPO/MACA/COMA comparison |
| `run_qmix_suite.sh`, `run_qmix_3agent_lbf.sh` | QMIX and both MACA variants |
| `run_maca_levels_suite.py` | Level-aware MACA on the two three-player/two-food tasks |
| `run_lbf_level_experiments.sh`, `.py` | Six requested level-aware MAPPO/MACA comparisons; reuse baselines, resume completed jobs, and automatically plot every group |
| `run_lbf_cf_experiments.sh`, `.py` | Seven 3M-step cohorts: lower beta on three tasks, direct native CF, return-conditioned GAE and mean-V scores; reuse vanilla, compare after each cohort |
| `run_10x10_signed_v.sh`, `.py` | Four 2M-step 10x10 3p3f splice ±V MACA seeds at beta .07, with levels; reuse existing vanilla and automatically export aggregate/per-seed comparisons capped at 2M |
| `run_15x15_initial_td.sh`, `.py` | Four 3M-step 15x15 4p3f mixer-splice MACA seeds at beta .075; initial-value plus one-step-target score, levels and nonperfect shaping; reuse vanilla and export comparisons capped at 3M |
| `run_15x15_cumulative_v.sh`, `.py` | Four 3M-step 15x15 4p3f mixer-splice seeds at beta .05, ramp .35; mean of critic V plus already-collected reward prefix, without a sign switch; reuse vanilla and plot automatically |
| `run_15x15_true_cf_cumulative_v.sh`, `.py` | Four 3M-step 15x15 4p3f native true-CF seeds, K=8 reactive rollouts per agent (`maca.true_cf_samples=8`), cumulative reward + mean V, β .065, ramp .7, nonperfect shaping; matches the best walkthrough-106 splice cohort except the CF mode; reuse vanilla and plot automatically |
| `run_15x15_score_sweep.sh`, `.py` | Thirteen 15x15 4p3f beta/ramp/true-CF configurations, four seeds each and 3M per seed; one global pool of eight trainers; reuse vanilla and export per-configuration and group comparisons |
| `summarize_lbf_cf_auc.py` | Exact normalized training/evaluation AUCs for completed CF groups 1–6 and their plotted references; per-seed deltas, sample SD/variance and paired below-vanilla counts, excluding group 7 |
| `summarize_best_maca_auc.py` | Five-task vanilla versus best completed compatible MACA comparison; normalized evaluation AUC, sample variance, paired seed counts and exact permutation p-values; excludes group 7 |
| `plot_lbf_experiment.py` | Rebuild aggregate and combined per-seed plots from a group's `comparison_sources.json` |
| `run_vanilla_10x10_comparison.py` | Four parallel 2M-step vanilla 10×10 3p2f seeds; automatically plot against completed level-aware MACA, truncated to 2M |
| `run_vanilla_lbf_partial.py` | Stock MAPPO on the paper's 8×8 2p2f forced-cooperation task with sight 2; four parallel seeds, 2M steps each; `--dry-run` previews commands |
| `check_reproducibility.py` | Fresh-process exact rollout/learner comparisons |
| `plot_return_comparison.py` | Completed single-task MAPPO/MACA mean/SD figure; `--per-seed` adds one figure containing all seed curves |
| `plot_10x10_beta_sweep.py` | Seven-beta 10×10 comparison with vanilla |
| `analyze_reward_standardization.py` | Reconstruct raw environment, signed intrinsic, shaped and standardized training returns from existing ledgers; exports first/full/last windows and progression curves |
| `diagnose_original_reward_effect.py` | Run the historical MACA trainer with observational same-batch GAE and actor-gradient comparisons; historical source stays untouched |
| `diagnose_epymarl_reward_effect.py` | Fresh 10k-step shared MACA probe comparing shaped/unshaped n-step advantages and actor gradients; supports environment/shaped/no reward normalization and an uninstrumented reference |
| `summarize_reward_effect.py` | Export the latest validated original/environment/shaped probes as a comparison CSV and gradient-effect figure |
| `probe_frozen_scenarios.py` | Rank saved MAPPO/MACA value-critic checkpoints on common boards; probe native 8x8 3p2f and 10x10 3p3f scenarios, random-ego replays, and saved mixer shaping without training |
| `refit_augmented_mixer_scenarios.py` | Relabel the two saved 1,000-episode buffers with frozen V plus previously collected rewards; refit offline mixers, check held-out factual error, and export the eight-scenario donor-splice credit table without environment rollouts |
| `visualize_mixer_counterfactuals.py` | Factual, donor-splice and native-CF position–action occupancy for the eight walkthrough-93 scenario families: spatial atlases, signed differences, state–action matrices, action-conditioned maps, timing rasters, mixer/teacher score and distance tables, HTML report; rebuilds and checks every archived score, no rollouts or training (`--all-layouts`, `--native-sample k`) |
| `build_cf_sample_explorer.py` | Write `explorer.html` into a visualization output folder: step through one donor splice and one native CF at a time (paths, occupancy, action timelines, context), each scored individually by mean(V + already-collected standardized reward): frozen-critic direct score for real episodes and the three walkthrough-100 regressors for every sample; template `cf_sample_explorer.html` |
| `analyze_signed_v_seed_plateaus.py` | Overlay the previous best 15x15 ±V cohort on the current best-score comparison; stream per-seed episode outcomes, shaping and fit errors, and plot learning/optimizer diagnostics without training |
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
./scripts/run_lbf_cf_experiments.sh --dry-run
./scripts/run_lbf_cf_experiments.sh --tmux
../.TPCA/bin/python scripts/summarize_lbf_cf_auc.py --campaign results/lbf_cf_experiments/<campaign>
../.TPCA/bin/python scripts/rename_result_directories.py
../.TPCA/bin/python scripts/rename_result_directories.py --apply
```

Names follow `<task-or-group>__<methods/betas>__<reward-mode>__<budget>__<seed-count>__<UTC>_<id>`. Multi-task cohorts use `lbfNtasks`; `commands.json` contains the exact task matrix. Long descriptors are bounded to keep model-token filenames within filesystem limits.

Legacy results are resolved through `results/directory_index.json`. Original command manifests and Sacred labels remain authoritative. Active cohorts retain a usable old path; a descriptive symlink is used on filesystems without atomic directory/symlink exchange. Rerun the rename tool after they complete to finalize that directory move.

The CF/score launcher runs **28 new jobs, 3M policy environment steps each**, with
seeds 1587, 2398, 2875 and 3370. Groups run sequentially with four trainers by
default (`--max-parallel` changes this). All mixer inputs contain factual agent
and initial food levels. Existing vanilla baselines are reused and truncated to
3M. The seven group numbers belong to this new script:

| Group | Task | CF / score | Maximum beta | Shaped episodes |
| --- | --- | --- | ---: | --- |
| 1 | 15x15 3p5f | Mixer + splice, negative mean GAE | .075 | R = 0 |
| 2 | 15x15 4p3f | Mixer + splice, negative mean GAE | .075 | R = 0 |
| 3 | 10x10 3p3f | Mixer + splice, negative mean GAE | .075 | R = 0 |
| 4 | 15x15 4p3f | Native true CF, negative mean GAE, no mixer | .1 | R = 0 |
| 5 | 15x15 4p3f | Mixer + splice, return-conditioned mean GAE | .1 | R < 1 |
| 6 | 15x15 4p3f | Mixer + splice, return-conditioned mean V | .08 | R < 1 |
| 7 | 15x15 4p3f | Native true CF, return-conditioned mean V, no mixer | .08 | R < 1 |

Return-conditioned scoring means **negative** mean GAE/V when the scored
trajectory's raw return is zero and **positive** mean GAE/V above zero. Each
true-CF trajectory uses its own return for this decision; splice mixers learn
signed factual targets and predict hybrid scores. Perfect wins are excluded
from shaping but remain training targets for mixers. Mean V averages pre-action
joint-state critic values across time and agent identities. GAE uses the existing
environment reward normalization, gamma and lambda; the sign condition always
uses unstandardized return. Beta retains its existing performance ramp.

True CF reconstructs the factual initial board in a separate native simulator,
randomizes one agent over all six requested actions, and runs the other agents'
current stochastic recurrent policy on counterfactual observations. It scores
three full joint rollouts per ego directly, with local recurrent state and no
mixer or donor bank. CF simulator steps are additional to the 3M training budget
and are recorded in the credit ledger. The native terminal or 50-step limit ends
each rollout, independently of the factual episode length.

Every completed group writes aggregate/per-seed PNG/PDF, CSV and source metadata
under `results/lbf_cf_experiments/<campaign>/<experiment>/plots/`. Plots include
vanilla, earlier completed new variants on the same task, and a complete
level-aware beta=.1 zero-return reference when available. Interrupted historical
records are skipped explicitly. `--experiments 4 7` selects a subset, `--smoke`
uses 6k per job, and `--resume <campaign> --tmux` reuses completed jobs and
restarts unfinished jobs from scratch. Model saves retain only the latest
successful checkpoint, including the final trained model.

The vanilla 10×10 comparison runs seeds 1587, 2398, 2875 and 3370 concurrently on
`Foraging-10x10-3p-2f-v3`, with stock shared recurrent MAPPO, environment reward
standardization and a 50-step horizon. After all four complete successfully, it
saves training/evaluation PNG/PDF figures and CSV/metadata exports in the new
suite's `plots/` directory. MACA's existing 4M-step records remain unchanged;
displayed/exported curves stop at 2M and aggregate curves use common observed
support without extrapolation. `--smoke` validates the complete pipeline with
four 6k-step jobs; `--plot-only --suite <baseline-suite>` regenerates the plot.
`--maca-suite <path>` selects the completed MACA source cohort explicitly.

The cumulative-value launcher selects `maca.score_kind=cumulative_value_mean`:

```text
score = mean_t(V(s[t]) + sum_{k<t} r_scaled[k])
```

The prefix contains rewards already collected before the current pre-action
state; it starts at zero and excludes the current transition reward. Rewards
use the critic's teacher normalization, with no additional prefix discount or
return sign switch. The launcher uses beta max .05, ramp .35, 15x15 4p3f, four
matched seeds and 3M policy steps each. Zero/partial episodes with food left
receive shaping. Vanilla is reused and comparisons are exported on completion.

```bash
./scripts/run_15x15_cumulative_v.sh --dry-run
./scripts/run_15x15_cumulative_v.sh --tmux
./scripts/run_15x15_cumulative_v.sh --resume results/lbf_cumulative_v/<campaign> --tmux
```

The initial-TD launcher selects the alternate `maca.score_kind=initial_td_mean`:

```text
score = (V(s[0]) + sum_t(r_scaled[t] + gamma * V(s[t+1]))) / (T+1)
```

Rewards use the critic's current teacher reward units; completed finite episodes
use terminal value zero. The initial value is included and each transition reward
appears once. Existing `negative_mean_gae` and `mean_value` choices retain their
behavior and the YAML default remains `negative_mean_gae`. The new launcher uses
the exact positive formula without a return sign switch, beta max .075 with the
existing performance ramp, and shaping on zero/partial returns with food left.
Seeds are 1587/2398/2875/3370; each receives a 3M policy-step budget. It reuses
vanilla and any complete historical level-aware beta=.1 reference for plots.

```bash
./scripts/run_15x15_initial_td.sh --dry-run
./scripts/run_15x15_initial_td.sh --tmux
./scripts/run_15x15_initial_td.sh --resume results/lbf_initial_td/<campaign> --tmux
./scripts/run_15x15_initial_td.sh --smoke --max-parallel 4
```

Outputs use `results/lbf_initial_td/<descriptive-campaign>/`. The launcher writes
the command manifest and experiment plan, supports locked resume without
retraining completed seeds, and exports aggregate/per-seed PNG/PDF and CSV
comparisons after all MACA seeds complete. `--smoke` uses 6k-step budgets and
does not start full training. The shell wrapper works outside the repository.

The 13-configuration sweep compares splice ±V and initial-TD scores at beta
.05/.01/.1 (experiments 1–6), then both scores at beta .075 and ramp .5/.7
(7–10), then true-CF ±V at beta .06/.03/.01 (11–13). All use 3M policy steps
per seed, including true CF. Unspecified ramps retain .35. Initial-TD keeps its
exact positive formula without a sign switch; ±V uses the existing raw-return
sign switch. Zero/partial episodes with remaining food receive shaping.

```bash
./scripts/run_15x15_score_sweep.sh --dry-run
./scripts/run_15x15_score_sweep.sh --tmux
./scripts/run_15x15_score_sweep.sh --resume results/lbf_15x15_score_sweep/<campaign> --tmux
./scripts/run_15x15_score_sweep.sh --smoke --experiments 1 4 11
```

The default is **52 seeded jobs and 156M configured policy steps**, with **eight
trainers total across all configurations**, rather than eight per configuration.
Native reactive-CF simulator steps are additional and logged. Existing vanilla
is reused without new baseline training. `--experiments 1 ... 13` selects a
subset; `--max-parallel` defaults to 8. Outputs use descriptively named folders
under `results/lbf_15x15_score_sweep/`. Resume skips completed seeds and restarts
incomplete seeds from scratch. After the shared queue finishes, individual
configuration and beta/ramp/true-CF group comparisons are exported as aggregate
and per-seed PNG/PDF with source metadata and CSVs. Full specification and
validation: [walkthrough 102](../docs/walkthrough-102.md).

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

### Four-environment beta/ramp sweep

```bash
./scripts/run_large_lbf_sweep.sh --dry-run
./scripts/run_large_lbf_sweep.sh --tmux
./scripts/run_large_lbf_sweep.sh --resume results/large_lbf_sweep/<campaign> --tmux
```

`run_large_lbf_sweep.py` schedules **92 new runs / 364M policy steps** in one
shared pool of **eight trainers**, using seeds **1587, 2398, 2875, 3370**:

| Environment | Steps/run | New methods | New runs |
| --- | ---: | --- | ---: |
| 10x10 3p3f, sight 2 | 3M | Vanilla + MACA ±V and cumulative reward + mean V, β=.08, ramp=.35 | 12 |
| 15x15 4p3f | 3M | Six cumulative reward + mean V configurations; reuse vanilla | 24 |
| 15x15 3p5f | 4M | Same six configurations; reuse vanilla | 24 |
| 20x20 4p3f | 5M | Vanilla + same six configurations + ±V β=.06, ramp=.35 | 32 |

A reproducible random draw (`20261030`) selects six distinct `(beta, ramp)` pairs
from the requested 8×4 grid: `(.065,.7), (.1,.2), (.03,.7), (.3,.35),
(.065,.2), (.008,.2)`. These pairs are shared across the three larger tasks and
saved in `random_pairs.json`. MACA uses the existing splice mixer, level inputs,
nonperfect episode shaping and environment reward normalization. The 20x20 task
is registered locally using native LBF rules, with board size and sight set to 20.

`experiment_plan.json` pins both historical 15x15 vanilla cohorts and all commands.
Preflight checks native task dimensions/rules and baseline policy/normalization.
`--resume` skips completed seeds and restarts incomplete runs from scratch;
there is no simulator-state checkpoint resume. An exclusive campaign lock guards
against concurrent launchers. `--smoke` uses 6k steps, all four seeds and shorter
logging/evaluation intervals; it still runs the entire configuration matrix.

After training, every environment exports aggregate and per-seed training and
evaluation PNG/PDF figures and CSVs, both across its whole sweep and separately
for each MACA-versus-vanilla pair. The last analysis step writes
`auc_comparisons.txt`, `auc_summary.csv` and `auc_per_seed.csv` at the campaign
root. AUC uses exact integration of the unsmoothed piecewise-linear logged
curves on a shared observed window within each task/metric, capped at its budget,
without extrapolation. The report includes sample SD, paired differences versus
vanilla and every seed's AUC. See [walkthrough 106](../docs/walkthrough-106.md).

### Additional unused beta/ramp pairs

`./scripts/run_fresh_beta_ramp.sh --dry-run` previews six unused cumulative reward
+ mean V pairs per task. Run without `--dry-run` to train, or use
`--resume <campaign>` after interruption. Default: eight concurrent trainers,
seeds 1587/2398/2875/3370. Full-sight 15x15 4p3f (3M), 15x15 3p5f (4M), and
20x20 4p3f (5M) finish before sight-4 15x15 4p3f (4M) and sight-2 10x10 3p3f
(3M) begin. Historical vanilla is reused. Pair selection excludes the original
six-pair draw and every pair recorded in the task's existing Sacred configs.
Each completed four-seed variant immediately exports aggregate/per-seed PNG/PDF,
AUC CSVs and `auc_comparisons.txt` in its own directory.
# Overcooked integration smoke summary

`scripts/run_overcooked_comparison.sh` launches four seeds in parallel for
MACA, MAPPO, and QMIX on `cramped_room` with common intermediate shaped reward
for 3M steps by default. MAPPO/MACA use reference lr=0.0005 and entropy=0.01;
QMIX uses the reference recurrent network; previous-action inputs are disabled
for all three methods for a matched input comparison.
It writes per-seed logs and comparison panels, a return plot, and an AUC table
under `results/overcooked_comparison/`. Use `--dry-run` to inspect the 12 commands,
`--output PATH` to resume, or `--reward-modes sparse partial` to request both modes.

`python scripts/plot_overcooked_maca_smoke.py` reads the Overcooked MACA
credit ledgers and writes episode return, applied credit, and AUC summaries
under `results/overcooked_maca/`.

`python scripts/plot_overcooked_smoke.py` reads the short QMIX and MAPPO
`cramped_room` Sacred runs and writes a return plot and AUC comparison under
`results/overcooked_smoke/`.


`python scripts/run_overcooked_episodic_suite.py` runs the K=2 episodic
Cramped Room comparison at 5M steps, followed by standard Overcooked MACA
checkpoint continuation and fresh MAPPO/QMIX baselines. Four seeds run per
stage, concurrently. Use `--dry-run` to inspect commands and `--output PATH`
to reuse the suite directory. Combined and per-seed return/win-rate figures
and `auc_comparison.csv` update after each completed run; per-trainer logs
are under the suite's `logs/` directory. Standard Overcooked has no terminal
win condition, so its win-rate panel is marked not applicable.

`python scripts/report_overcooked_delivery.py` reads the completed standard
Overcooked 5M suite and creates a separate delivery-only, partial-only, and
combined evaluation report. It preserves original metrics/plots, aligns reward
streams by evaluation step, includes the source history for continued MACA runs,
and writes per-seed and aggregate CSV tables and plots under
`results/overcooked_reports/`. Select another compatible suite with `--suite`.

`python scripts/extend_standard_overcooked.py` continues the standard 5M
Overcooked suite to 10M with four parallel seeds per algorithm. It verifies
checkpoint paths from the source logs, restores saved PPO reward moments,
synchronizes restored target/old-policy networks, and records separate
continuation artifacts under `results/overcooked_extensions/`. QMIX's old
checkpoints omit replay and normalization state, so those are initialized
fresh. Training rewards remain partial-only; reports include delivery-only,
partial-only, and combined evaluation returns with the full source history.
Use `--dry-run` for the exact commands or `--output PATH` to resume a suite.

`python scripts/run_overcooked_delivery_shaped.py` launches fresh corrected
standard Overcooked runs for 5M steps, with a common reward of +20 per delivered
soup plus both agents' partial rewards. It runs four seeds per algorithm,
four concurrently, and writes separate delivery/partial/combined plots and AUCs.
The final checkpoint includes `continuation.th.gz` and inspectable
`continuation.json` in addition to native model files: target networks, reward
moments, update counters, replay buffer, and parent RNG state are retained.
`overcooked_checkpointing.py` scopes this extra persistence to these trainers.
Continue later with `--resume-suite PATH --steps 10000000`; use `--output PATH`
to reuse the same launcher directory after interruption. Full continuation state
is saved at the final budget checkpoint; periodic checkpoints remain native.

`python scripts/run_episodic_overcooked_10m.py` starts eight fresh episodic
Cramped Room runs: MACA and MAPPO, four seeds each, 10M steps, 100 stochastic
evaluation episodes at every 50k-step evaluation. No old checkpoint or metric
history is imported. K=2 and the 500-step limit are retained. Reports include
combined/per-seed total return, delivery-only return, win rate and AUC tables.
The final checkpoints use the complete continuation-state support. Use
`--dry-run` to inspect commands and `--output PATH` to reuse a suite directory.

`python scripts/run_overcooked_beta005.py` repeats the corrected standard
Cramped Room MACA runs at beta 0.05, cloning the original four-seed 5M command
manifest and changing only beta and output metadata. Four seeds run concurrently.
Outputs go into a descriptive subdirectory of the original results folder;
existing MACA beta 0.1 and MAPPO runs are reused for combined/per-seed delivery,
partial and total-return plots, per-seed AUCs and aggregate comparison tables.
Training rewards remain +20 per soup plus common partial rewards, and the
existing trainer saves complete final continuation checkpoints. Use `--dry-run`
to inspect or `--output PATH` to restart the launcher for an existing batch.

`python scripts/run_overcooked_layout_beta_sweep.py` runs standard Cramped Room
and Coordination Ring with MACA beta 0.1, 0.01, 0.2 and 0.5, plus vanilla MAPPO.
Each uses seeds 1587/2398/2875/3370, 5M steps, common delivery-plus-partial rewards,
and the original 20-episode evaluation protocol. Four seeds run concurrently per
layout/method group. Exact matching completed Sacred configurations are reused;
matching externally running jobs are awaited instead of duplicated. New trainers
retain full final continuation checkpoints. Per-layout combined/per-seed total,
delivery and partial-return plots, `auc_per_seed.csv`, `auc_aggregate.csv` and
`run_status.json` update after each completion. Completed AUCs integrate from
5k to 5M steps (interpolating the endpoint, excluding batch overshoot); normalized
AUC divides by that interval. Partial-run tables record their actual end step.
Use `--dry-run`, `--output PATH` to restart, or `--output PATH --report-only`.

`python scripts/run_overcooked_baselines_beta_refinement.py` adds QMIX and COMA
on both standard Overcooked layouts, followed by MACA beta 0.15/0.25/0.3/0.35.
It retains four seeds, 5M steps, four concurrent runs, shared delivery-plus-partial
rewards and 20 evaluation episodes. QMIX uses the earlier prescribed settings;
COMA uses lr=0.0003, entropy=0.001, recurrent hidden size 64, 10-step returns,
batch size 10 and hard target interval 200. Previous-action observations stay
disabled for both, per the comparison protocol. Exact completed configurations
are reused. Reports combine the new jobs with all 40 completed jobs from the
previous beta sweep and MAPPO comparison; original outputs remain untouched.
Final continuation checkpoints now support COMA as well. Use `--dry-run`,
`--output PATH` to restart, or `--output PATH --report-only` for updated figures.

`python scripts/run_episodic_overcooked_beta02.py` launches fresh MACA-MAPPO
beta 0.2 on episodic Cramped Room and Coordination Ring: 5M steps, seeds
1587/2398/2875/3370, four seeds concurrently, one layout after the other.
It retains K=2 soups, the 500-step horizon, remaining quota in observations/state,
+20 per delivery plus common event-time partial rewards, and the latest episodic
protocol of 100 stochastic evaluation episodes every 50k steps. MACA retains
the prior ramp/threshold and shapes unsuccessful episodes (shape_wins=False).
Exact completed settings are reused. Per-layout combined/per-seed total return,
delivery return and win-rate plots plus pooled AUC CSVs are generated at each
completion. Final continuation checkpoints are saved through the existing trainer.
Use `--dry-run`, `--output PATH` to restart, or `--output PATH --report-only`.

## Verified lossless model folder archives

`../.venv-jax/bin/python scripts/archive_model_folders.py` lists model folders
without changing them. Add `--apply` to archive only `results/**/models` as
sibling `models.tar.gz` files. The tool checks every file's SHA-256, archive
completeness, sizes, modes and modification times before replacing originals.
A second source hash pass precedes removal. Active trainers, changed sources,
symlinks and insufficient disk reserve cause a stop with original data retained.

Run the same command to resume after interruption. Check
`results/model_archival_status.json` and `results/model_archival.log` for progress.
Archive paths are recorded in `results/directory_index.json`. To load or resume
archived checkpoints, first restore their original directory from its parent:

```bash
tar -xzf models.tar.gz
```

Keep the archive and checksum manifest until the restored files are confirmed.
