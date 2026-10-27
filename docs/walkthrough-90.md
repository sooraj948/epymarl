# Walkthrough 90: Five level-aware LBF experiments and consolidated experiment tooling

## Major design choices

1. **Implement the final requested five-group matrix.** Four seeds (1587, 2398, 2875, 3370), MACA maximum beta 0.1, native 50-step horizons and full observations. Experiment 4 uses the corrected **3M-step** budget. The full plan has 28 new runs and 96M budgeted environment steps; existing baseline runs are reused.
2. **Use the prescribed shared MAPPO configuration.** Load `mappo.yaml` and `maca_mappo.yaml`, retaining 128-unit recurrent shared actors, agent-conditioned centralized critics, learning rate 0.0003, entropy 0.001, gamma 0.99, five-step policy targets, four PPO epochs, clipping 0.2, target tau 0.01, common summed rewards, environment reward standardization and no return standardization. MACA retains negated mean GAE with lambda 0.95, 16 donor samples, fitting every 100 episodes for 20 epochs, signed credit and uniform injection. No task-specific optimizer tuning is added.
3. **Keep capabilities in every new MACA scorer.** The existing level-aware MAPPO adapter automatically conditions on factual agent levels and initial food levels, including collected food. Counterfactuals replace only occupancy behavior. Beta remains performance-ramped: `0.1 * clip((last_100_mean_raw_return + 0.01) / 0.35, 0, 1)`.
4. **Add a narrow nonperfect-episode flag.** `maca.shape_nonperfect=True` enables strict raw return `< 1` eligibility, including partial collections. A cleared final food grid excludes perfect wins even if normalized float32 rewards sum slightly below 1. Defaults preserve the historical `R <= 0` rule; `shape_wins=True` retains its legacy all-episode behavior, and setting both flags is rejected. Readiness, beta scheduling, donor selection, scoring and buffers are unchanged.
5. **Extend registration, not environment dynamics.** The installed LBF package only registers one through four foods. `maca.lbf_registration.ensure_lbf_task()` registers `Foraging-15x15-3p-5f-v3` by copying the native full-sight 15x15 3p4f template and changing only `max_num_food` to 5. Gymma workers, MACA parent construction and launcher preflight call the helper. Installed packages and other task registrations are unchanged; an existing native five-food registration is respected.
6. **Plot after every successful group.** Generate training/evaluation mean ±1 sample SD (`ddof=1`) across matched seeds and one 2-by-4 per-seed figure. Include PNG/PDF, raw/aggregate/summary CSVs, original paths/labels and metric hashes. Display/export caps follow the group's budget; means use 401 shared-observed-support points without extrapolation or smoothing. Group 5 additionally overlays group 3's zero-return MACA if both are selected.
7. **Keep execution bounded and resumable.** Groups run in order with at most eight concurrent trainers by default (ten environment workers each, single-threaded BLAS/OpenMP per trainer). `--max-parallel` changes only resource concurrency. Resume reuses completed Sacred jobs, retries unfinished jobs from scratch, and regenerates plots; an advisory campaign lock prevents two live launchers using the same output. This is not exact checkpoint/simulator continuation.
8. **Persist semantics and preserve history.** Manifests record the shaping eligibility mode. Checkpoints without the new flag mean `False`; changing eligibility mode is rejected on load. Existing labels, Sacred records, baselines, metrics and active output paths are preserved. New directories use `experiment_paths.py`; scripts and their catalog stay under `scripts/`.

This consolidates walkthroughs **86–90** under the five-walkthrough rule. The
historical sections below retain organization, vanilla comparison and reward
analysis details. Their full original versions remain in Git at `b1cef203`, for
example `git show b1cef203:docs/walkthrough-89.md`. Earlier MAPPO/QMIX architecture,
seeding and plotting history remains in [walkthrough 85](walkthrough-85.md).

## Experiment matrix and baseline provenance

| Group | Native task | New methods | Steps/run | Existing MAPPO source |
| --- | --- | --- | ---: | --- |
| 1 | `Foraging-15x15-3p-5f-v3` | MAPPO + level-aware MACA | 4M | Train four new seeds |
| 2 | `Foraging-15x15-4p-3f-v3` | Level-aware MACA | 4M | `20261027T133022Z_x3wfvax9` |
| 3 | `Foraging-10x10-3p-3f-v3` | Level-aware MACA | 3M | `20261025T224414Z_wwvf5p9f`, capped at 3M |
| 4 | `Foraging-8x8-3p-2f-coop-v3` | MAPPO + level-aware MACA | **3M** | Train four new seeds |
| 5 | `Foraging-10x10-3p-3f-v3` | Level-aware MACA with nonperfect shaping | 3M | Same source as group 3, capped at 3M |

Groups 1–4 keep zero-return-only eligibility. All four seeds are included for
each newly trained method; groups have 8, 4, 4, 8 and 4 new jobs respectively.
Baseline lookup resolves archived suite paths, reads recorded command labels,
selects the exact native environment and validates four completed, sufficiently
long seeds before training. The plotter checks algorithm/environment settings
per seed, allowing only output metadata, deliberate budgets and smoke logging
differences. Cases 3 and 5 compare three-food tasks; no two-food baseline is used.

## Entry points and operational behavior

```bash
# Review the final 96M-step plan without training or creating experiment folders.
./scripts/run_lbf_level_experiments.sh --dry-run
# Run the prescribed full matrix in a new existing-session tmux window.
./scripts/run_lbf_level_experiments.sh --tmux
# Only selected groups; default plotting/reuse rules still apply.
./scripts/run_lbf_level_experiments.sh --experiments 3 5 --max-parallel 4 --tmux
# All five groups, 6k steps per new run; execution/plot validation only.
./scripts/run_lbf_level_experiments.sh --smoke
# Retry incomplete jobs and rebuild finished figures from a saved campaign.
./scripts/run_lbf_level_experiments.sh --resume results/lbf_level_experiments/<campaign> --tmux
# Replot a completed group, with no training.
../.TPCA/bin/python scripts/plot_lbf_experiment.py \
  --sources results/lbf_level_experiments/<campaign>/<group>/comparison_sources.json
```

The shell wrapper works from outside the repository and honors `MACA_PYTHON`.
The Python entry point is `scripts/run_lbf_level_experiments.py`. To use the new
eligibility independently of the campaign, pass `maca.shape_nonperfect=True`
with `--config=maca_mappo` (or the separate MAPPO preset). Defaults remain false;
the flag controls which training episodes receive intrinsic credit and does
not change raw environment rewards, logged returns or the beta ramp.

New results live under `results/lbf_level_experiments/levels__lbf5tasks__mappo+maca-b0p1__reward-norm__3m-4m__4seeds__<UTC>_<id>/`.
`experiment_plan.json` stores stage budgets, seeds, flags and all new commands;
`commands.json` lists the complete new job matrix. `campaign_status.json` records
phase, active group, completed groups and failure/cancellation. Each group has
trainer logs, the existing process pool's resource/status summary, model and
MACA artifacts, `comparison_sources.json` and `plots/`. The source JSON also
permits independent plot rebuilding after a plotting failure. Stage completion
is recorded only after plotting succeeds. A failed pool stops the campaign
and cleans up its process groups.

## Validation on 2026-10-27

- **All 95 repository tests pass.** New checks cover the exact corrected matrix
  and 96M-step budget, the same four seeds for every method, native five-food
  registration/Gymma observation dimensions, idempotent registration, strict
  partial-return eligibility, perfect cleared-board exclusion near floating-point
  one, legacy rules, checkpoint flag defaults/mismatches, aggregate/per-seed
  exports, capped raw/aggregate ranges, run-then-plot ordering, failure handling
  and reuse of completed jobs on resume. Existing MAPPO/QMIX tests still pass.
- The full dry run passes preflight for all tasks and reuses the correct completed
  baselines. Experiment 4's Python entry point and executable shell wrapper also
  pass dry runs from `/tmp`. Shell syntax and Git whitespace checks pass.
- **All 28 six-thousand-step smoke jobs completed**, followed by all five aggregate
  and combined per-seed figures. The campaign is
  `results/lbf_level_experiments/levels__lbf5tasks__mappo+maca-b0p1__reward-norm__6k__4seeds__20261027T220931Z_5r9_znx3/`.
  Every new MACA manifest enables levels; context dimensions are 28, 19, 18, 13
  and 18 for groups 1–5. All variants fit their regressors and apply nonzero credit.
- Group 3 recorded 184 positive partial-success episodes, none eligible under its
  default rule. Group 5 recorded 184 positive partial successes and all were
  eligible under the new flag. Cleared perfect-board exclusion is additionally
  verified numerically in tests. Smoke source counts are eight per comparison,
  with twelve in group 5's three-method overlay. Export support is capped at
  each smoke budget and the final three-curve figure was visually inspected.
- These short runs validate execution, data reuse and automatic plotting. They
  are not evidence of full-budget training performance. The full matrix is an
  explicit launcher command, not a launcher/path smoke test.


## Preserved history: walkthrough 86

## Major design choices

1. **Collect operational scripts under `scripts/`.** All twelve root shell scripts and the upstream root plotting script moved there. Wrappers derive the repository root from their new location; Docker and legacy training wrappers also set their working directory explicitly. Root README commands and the script catalog use the new paths.
2. **Name new cohorts from their experiment.** Shared MAPPO/MACA/COMA, earlier comparison, QMIX, level-aware and reproducibility launchers use one `experiment_paths.py` utility. Training directories identify task/group, methods/betas, reward normalization, step budget and seed count, followed by UTC time and a unique suffix. Preview commands use the same pattern without creating result directories. Long descriptors are bounded because EPyMARL includes the cohort label in model-token filenames.
3. **Keep recorded scientific identity intact.** Existing Sacred IDs, labels, resolved configs, numerical data and `commands.json` contents are not rewritten. `results/directory_index.json` maps old cohort prefixes to new paths, including descendants. Plotters use labels from command manifests rather than the renamed directory basename. Shared-suite resume validates training arguments independently of display paths/names, then preserves the original planned run names and labels.
4. **Keep active writers working.** The rename utility attempts an atomic directory/symlink exchange. This filesystem returned `EINVAL`, so the active 15×15 cohort retains its physical timestamp directory and gains a descriptive alias. Its original path remains usable throughout training. Running the same rename command after completion finalizes that move. Completed cohorts move directly. No active trainer is stopped or restarted.
5. **Plot the completed normalization ablation from saved data.** The new single-task comparison exporter validates all eight planned runs against completed Sacred records, uses raw environment returns, and plots training/evaluation means with ±1 sample SD across four seeds. Curves align on 401 points inside shared observed support, with no extrapolation or smoothing. No training settings or recorded measurements change.

## Results and locations

The migration organized 21 experiment directories across `shared_suite`, `qmix_suite`, `comparisons`, `reproducibility`, and `level_suite`: 20 physical moves and one live descriptive alias. Task subdirectories, models, ledgers, plots and command artifacts move with their cohort. `results/sacred` keeps its algorithm/task/numeric-ID storage, and direct-run MACA/model directories already have descriptive method/task/seed names.

The completed ablation is now:

```text
results/shared_suite/8x8_2p2f_coop__mappo+maca-b0p1__no-reward-norm__1m__4seeds__20261027T150513Z_p0xotkju/
```

Its `plots/mappo_vs_maca_no_reward_standardization.png` and `.pdf` show the shared recurrent 8×8 2p2f cooperative comparison. Near the last common evaluation step, vanilla is 0.8529 ± 0.2313 and MACA β=0.1 is 0.9702 ± 0.0226 (sample SD across seeds). These endpoint summaries do not establish statistical significance. CSV curves, summaries and source metadata accompany the figure.

The seven-beta 10×10 sweep is under:

```text
results/shared_suite/10x10_3p3f__maca-b0p02-0p05-0p12-0p18__reward-norm__4m__4seeds__20261027T032119Z_wvu5_ho5/
```

Other original-to-new mappings are in `results/directory_index.json`. Historical documentation and embedded run paths retain their original values for provenance; pass those paths to tools that use `resolve_result_path()` or consult the index. Old root shell entry points have moved; invoke them through `scripts/`.

## Validation

- All 78 tests passed, including four new checks for relocated descendant paths, active-path write preservation, descriptive ablation names without command changes, and resuming a renamed completed cohort without retraining or losing its original label.
- All nine launch entry points passed dry-run checks and generated descriptive folder names. Generated model-token names fit the filesystem filename limit. All moved shell scripts passed `bash -n`; no Python or shell utilities remain in the repository root.
- Before/after SHA-256 checks matched all 668 captured command manifests and completed Sacred config/metric/run records. The audit is saved in `results/directory_cleanup_verification.json`.
- Original shared plotting discovery still finds all 36 records including the historical transferred seed; original QMIX discovery still finds all 24 records after relocation.
- The ablation exporter regenerated its figure using the legacy cohort path through the index; the PNG was visually inspected. The active 15×15 logs continued updating through their preserved path.

These are organization and plotting changes. They do not start new training, alter MACA/PPO/QMIX behavior, or demonstrate new trajectory-reproducibility guarantees.

## Preserved history: walkthrough 87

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

## Preserved history: walkthrough 88

## Major design choices

1. **Reuse recorded training data.** All requested returns are reconstructible from existing MACA ledgers and Sacred normalization metrics. No new training was necessary; no trainer or reward behavior changed. Analyze seed 1587, six shared recurrent MAPPO/MACA runs: 8×8 2p2f cooperative β=0.1 with environment normalization and without normalization; 10×10 3p3f β=0.08/0.1 with environment and shaped normalization.
2. **Compare the first 10k steps and retain the longer context.** Early summaries include complete training batches with `t_env <= 10000` (200 episodes each, ending at 9953–10000). Also export full observed runs and their final 10k-step windows. Full budgets differ: 8×8 normalized 2M, unnormalized 1M, and 10×10 4M. These are separate learned policies, not alternative transforms of one fixed trajectory set. This is a one-seed diagnostic, not evidence of a causal learning advantage.
3. **Use undiscounted episode sums and average across agents.** Environment reward is the common team reward, broadcast to each agent. Intrinsic contributions differ by agent. Average agents rather than summing duplicate environment rewards, then average episodes equally; include skipped episodes as zero intrinsic credit. Discounted n-step critic targets are a downstream, different quantity. No smoothing beyond nonoverlapping 10k-step plotting bins; final partial bins retain their counts.
4. **Use the exact policy moments for each batch.** Environment mode's ledger moments are current. Shaped mode's ledger moments belong to the teacher's previous batch; join `maca/policy_reward_mean` and `maca/policy_reward_std` from Sacred by exact training step instead. Never estimate moments from episode returns or normalize an already-summed return. Without normalization use mean=0/std=1.
5. **Center once and expose signed cancellation.** Report both intrinsic-only credit and total shaped reward, before and after standardization. CSVs also include mean absolute intrinsic credit and positive/negative agent-credit fractions; a near-zero signed mean need not imply no shaping.

## Exact definitions

For episode length T, environment sum R, applied episode credit C_i, and the policy's current running moments μ and σ:

- Raw environment return: R.
- Raw intrinsic-only return: C_i.
- Raw shaped total return: R + C_i.
- Standardized environment return: (R − Tμ)/σ.
- Standardized intrinsic contribution: C_i/σ.
- Standardized total: (R − Tμ + C_i)/σ.

The environment diagnostic uses the same policy normalizer in both modes. In shaped mode it is the environment component under shaped moments, not a separately fitted environment-only normalizer. Intrinsic credit is scaled but not separately centered. Reconstruction is algebraically exact for the uniform injection rule, up to the original float32 stepwise arithmetic.

## Existing intrinsic reward design

The intrinsic signal is signed counterfactual credit, not novelty. A regressor learns the online critic's **negative mean GAE** teacher score from joint state/action occupancy and food/agent-level context. For agent i, raw credit is the predicted factual score minus the mean prediction after replacing that agent's trajectory signature with one of 16 random-donor signatures; this is a signature splice, not a simulated causal rollout.

Divide credit by an exponential moving scale of the per-episode maximum absolute agent credit: initial scale=max(1, current maximum), then scale=0.99×previous+0.01×current. There is no clipping, and this scale is not a strict running maximum or hard bound. Multiply by effective β = β×clip((last-100-episode mean environment return + 0.01)/0.35, 0, 1), then distribute the resulting C_i uniformly across T transitions. Credit also requires a ready regressor. With `shape_wins=False`, **every episode with R>0 receives zero credit**, including partial food collection; “wins” is broader than full task success here.

The selected stock settings use regressor fitting every 100 episodes, 20 fit epochs, no additional warmup, γ=0.99 and teacher GAE λ=0.95. PPO retains its five-step targets, four epochs, recurrent shared actor and 128 hidden units. `standardise_returns=False`: reward standardization is not value-target/return standardization.

## Standardization differences that matter

**Environment mode:** update pooled scalar running moments once per PPO batch from environment rewards, then transform each agent's raw shaped rewards with those moments. The inherited PPO implementation includes padded zero rewards in this moments update.

**Shaped mode:** compute credit using the teacher's previous-batch moments; fit the policy's current pooled scalar moments from shaped rewards over valid transitions and agents only; transform shaped rewards once and reuse them for all PPO epochs. Teacher rewards remain environment rewards expressed in the previous shaped units.

Both use the existing `RunningMeanStd`: float32 moments, initial mean=0/variance=1/count=1e-4, `torch.var` sample batch variance, and division by sqrt(variance). Therefore these runs vary both the source of the moments **and padding inclusion**. Differences cannot be attributed solely to fitting moments before versus after shaping. Running moments span training history, so current-window standardized returns need not average zero. Variable episode lengths also change the centering subtraction Tμ.

## Results

All values below are means per episode, with agent means for intrinsic and shaped quantities. “Intrinsic” means applied credit after its EMA scale and β, before policy standardization.

### First 10k environment steps

| Run | Episodes | Env raw | Intrinsic raw | Shaped raw total | Env standardized | Total standardized | Mean absolute standardized intrinsic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8_beta0.1_environment | 200 | 0.022500 | -0.000018 | 0.022482 | 0.168586 | 0.167224 | 0.007086 |
| 8x8_beta0.1_none | 200 | 0.012500 | -0.000016 | 0.012484 | 0.012500 | 0.012484 | 0.000041 |
| 10x10_beta0.08_environment | 200 | 0.102478 | 0.000308 | 0.102786 | 0.728415 | 0.740982 | 0.013405 |
| 10x10_beta0.1_environment | 200 | 0.104236 | 0.000368 | 0.104604 | 0.784232 | 0.799146 | 0.016651 |
| 10x10_beta0.08_shaped | 200 | 0.106755 | 0.000346 | 0.107102 | 0.823619 | 0.837453 | 0.015172 |
| 10x10_beta0.1_shaped | 200 | 0.103700 | 0.000426 | 0.104126 | 0.728804 | 0.745939 | 0.019043 |

### Full observed run

| Run | Episodes | Env raw | Intrinsic raw | Shaped raw total | Env standardized | Total standardized | Mean absolute standardized intrinsic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8_beta0.1_environment | 137210 | 0.973300 | 0.000511 | 0.973811 | 4.824561 | 4.836552 | 0.022210 |
| 8x8_beta0.1_none | 27440 | 0.581523 | 0.001404 | 0.582928 | 0.581523 | 0.582928 | 0.003656 |
| 10x10_beta0.08_environment | 150890 | 0.910257 | 0.000168 | 0.910425 | 6.434061 | 6.437088 | 0.033507 |
| 10x10_beta0.1_environment | 147260 | 0.887241 | 0.000475 | 0.887716 | 6.652572 | 6.664491 | 0.050774 |
| 10x10_beta0.08_shaped | 154640 | 0.910117 | 0.000146 | 0.910263 | 3.699670 | 3.700383 | 0.032272 |
| 10x10_beta0.1_shaped | 151640 | 0.897083 | 0.000048 | 0.897130 | 3.909631 | 3.910238 | 0.046344 |

### Final 10k-step window

| Run | Episodes | Env raw | Intrinsic raw | Shaped raw total | Env standardized | Total standardized | Mean absolute standardized intrinsic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8x8_beta0.1_environment | 810 | 0.996296 | 0.000025 | 0.996321 | 3.532066 | 3.532249 | 0.001149 |
| 8x8_beta0.1_none | 430 | 0.950000 | 0.000846 | 0.950846 | 0.950000 | 0.950846 | 0.001476 |
| 10x10_beta0.08_environment | 480 | 0.988693 | 0.000091 | 0.988784 | 6.097092 | 6.098126 | 0.001116 |
| 10x10_beta0.1_environment | 460 | 0.967590 | 0.000000 | 0.967590 | 6.146093 | 6.146093 | 0.000000 |
| 10x10_beta0.08_shaped | 490 | 0.987212 | 0.000051 | 0.987263 | 2.342186 | 2.342643 | 0.003114 |
| 10x10_beta0.1_shaped | 500 | 0.994842 | 0.000000 | 0.994842 | 2.775724 | 2.775724 | 0.000000 |

At 10×10 β=0.1, the first-10k intrinsic increment in standardized units is +0.014914 (environment moments) and +0.017135 (shaped moments). Credit is scored on 29.0% and 28.5% of early episodes, respectively. Across the full runs the signed intrinsic means are +0.011919 and +0.000607, while mean absolute intrinsic magnitudes are 0.050774 and 0.046344: signed cancellation matters. In their final 10k windows both have zero intrinsic credit; raw environment returns are 0.967590 and 0.994842, while standardized totals are 6.146093 and 2.775724. The normalization scale and centering substantially affect the displayed units. Standardized total return is a learning-signal diagnostic, not a task-performance metric or a fixed reward scale across runs.

## Artifacts and reproduction

Output directory: `results/reward_analysis/lbf2tasks__maca-b0.1-0.08__shaped-reward-norm__10k__1seeds__20261027T192940Z_61_6if2s`.

`summary.csv` contains early/full/late summaries, credit signs, absolute magnitudes and moment averages. Six `*_episodes.csv` files contain each episode’s reconstructed components. `progression_10k_bins.csv` and `reward_progression.png`/`.pdf` show full-run trajectories. `sources.json` maps every curve to its original manifest and, where needed, Sacred metrics. Recorded logs and configs are preserved.

Reproduce from any working directory:

```bash
/scratch/cluster/sooraj/.TPCA/bin/python /scratch/cluster/sooraj/epymarl-maca/scripts/analyze_reward_standardization.py --seed 1587
```

Validation: reconstructed 769,080 recorded episodes; checked each per-agent affine decomposition and applied-credit identity; verified all 1,906 plotted bins against exported episode data. A synthetic signed-credit example verifies one-time centering. The exporter compiles, diff whitespace checks pass, and the PNG was visually inspected. No new statistical significance or multi-seed performance claim is made.

## Preserved history: walkthrough 89

## Major design choices

1. **Measure the update, not just signed returns.** Collect a shaped training batch, then compute an unshaped comparison with exactly the same trajectories, actor, critic predictions, bootstrap targets, normalization moments and PPO epoch. Report advantage sign flips, gradient cosine and relative gradient-vector perturbation. This measures the immediate marginal effect of credit at the current learned state; it does not erase earlier shaping effects on the critic or future state visitation.
2. **Run fresh short probes because matching historical original run files are absent.** Use 8×8 2p2f cooperative, seed 1587, 200 episodes / exactly 10,000 training environment steps in each condition: original online random-donor Pipeline 5.5; current shared recurrent EPyMARL with environment moments; current shared recurrent EPyMARL with shaped moments. Beta cap=0.1, threshold=−0.01, ramp=0.35, uniform injection, 16 donors, fit every 100 episodes, 20 mixer epochs, no extra warmup, no credit clipping, no shaping positive-return episodes. Retain the respective native optimization settings rather than claiming these are matched architecture ablations. Evaluation rollouts in EPyMARL are separate from the 10k training-step count.
3. **Keep historical source unchanged.** The original repository remains a historical reference, as requested in its integration plan. The maintained fork's `scripts/diagnose_original_reward_effect.py` imports its trainer and adds runtime observation hooks. Each agent's original environment rewards and rollout values supply its unshaped GAE. The actual original shaped training update is delegated unchanged. The original repository's pre-existing untracked walkthrough is untouched.
4. **Respect different standardization stages.** Original MAPPO does not standardize rewards: it standardizes each agent's GAE advantages over its episode batch before actor optimization. EPyMARL standardizes rewards and uses five-step TD advantages without batch advantage standardization. Environment/shaped EPyMARL comparisons hold each condition's current policy normalizer fixed; they isolate explicit credit injection, not an alternative reward-moment history.
5. **Measure epoch one, before clipping and Adam.** For EPyMARL, shared parameters produce one gradient vector per update; for original MAPPO, separate actors produce one per agent/update. Include entropy in the main actor-gradient metric and export policy-only gradients separately. Use float64 norm/dot reductions to resolve nearly parallel vectors. These are loss gradients, not final Adam parameter displacements or multi-epoch cumulative updates.
6. **Validate that observation does not alter training.** Check that diagnostics consume no Torch training RNG. Rerun each condition without diagnostics and require exact recorded reward/credit histories. For original MAPPO all trackers match exactly; for both EPyMARL conditions every recorded episode ledger matches exactly. Initial float32 metric-reduction probes are retained, but reported figures use the validated float64-reduction reruns.

## How to tell whether a reward is large enough

Let g_plain and g_shaped be actor-loss gradients computed on the same batch with environment-only and shaped advantages. Report:

- Relative gradient perturbation: ‖g_shaped − g_plain‖₂ / ‖g_plain‖₂. This captures both magnitude and direction changes; the ratio of gradient norms alone can miss a rotated vector.
- Gradient cosine: dot(g_plain,g_shaped)/(‖g_plain‖₂‖g_shaped‖₂). Values near one indicate aligned directions; zero is orthogonal, negative indicates opposition. Zero-norm comparisons are undefined and excluded, never replaced with artificial finite values.
- Advantage sign flips: fraction of valid transitions whose actor advantage changes sign. Original MAPPO uses the separately standardized shaped/plain GAE advantages that its actor would actually consume. EPyMARL uses its actual unstandardized n-step advantages.
- Report all updates and shaping-affected updates separately, plus signed and absolute credit. Otherwise startup batches and cancellation can hide effects.

There is no universal reward-return or gradient-percentage threshold that proves usefulness. A measurable change can be helpful, harmful or below ordinary sampling variability. To establish a learning benefit, compare matched vanilla versus MACA across seeds using raw environment evaluation return and learning-curve area/steps to target. A magnitude/coverage-matched shuffled-credit control can test whether the counterfactual assignment adds useful information. Keep architectures, moments/padding rules, budgets and evaluation seeds matched. Adam and future policy/critic feedback can amplify small local changes, so these diagnostics cannot prove a zero long-term effect.

## Measured immediate effects

The table conditions on updates with nonzero shaping influence. It averages agent/update records equally; original MAPPO contributes two actors per batch. It is not a causal comparison between standardization methods because the historical and current trainers also differ in architecture, learning rate, batching, credit context and advantage estimator.

| Trainer | Affected / total updates | Mean actor-gradient change | Maximum change | Mean gradient cosine | Advantage sign flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| EPyMARL: environment reward standardization | 10 / 20 | 0.7631% | 3.4240% | 0.999932701 | 0.1000% |
| EPyMARL: shaped reward standardization | 10 / 20 | 0.9147% | 4.2128% | 0.999904507 | 0.1600% |
| Original: advantage standardization | 14 / 26 | 0.0485% | 0.1268% | 0.999999833 | 0.0357% |

Thus the small early shaping signal is also present in the original implementation, and its measured immediate actor effect is especially weak: about 0.049% average gradient perturbation on affected updates. Current EPyMARL probes show about 0.76–0.91% average changes with a few larger 3.4–4.2% updates. All mean gradient directions remain very close to the unshaped direction. This is evidence of weak early influence, not proof of no learning effect and not evidence that a particular method learns better.

### Reward scale and the performance gate

| Trainer | Mean raw environment return | Mean signed intrinsic return | Mean absolute intrinsic return | Scored episodes |
| --- | ---: | ---: | ---: | ---: |
| EPyMARL: environment reward standardization | 0.022500 | 0.00003345 | 0.00012665 | 47.5% |
| EPyMARL: shaped reward standardization | 0.022500 | 0.00006666 | 0.00015276 | 47.5% |
| Original: advantage standardization | 0.002500 | -0.00000471 | 0.00002269 | 50.0% |

Intrinsic entries are per-agent episode contributions after intrinsic scale normalization and effective beta, before policy reward standardization. They are not unnormalized counterfactual score differences. The original trainer's mean shaped total is 0.00249529 versus 0.00250000 environment-only. Reward standardization columns would be inapplicable to that trainer; advantage standardization does not define a standardized episode reward return.

The first scorer-ready episode is ledger index 100 (the 101st episode) in all conditions. The nominal beta 0.1 is only a cap: among scored episodes, original effective beta averages **0.00327143** (range 0.00285714–0.00428571), and both current EPyMARL probes average **0.00833083** (range 0.00714286–0.01142857). Most of the beta cap is therefore unused in this early regime. The original trainer uses separate 64-unit feedforward actors/critics, learning rate 0.001 and batch size 16; current EPyMARL uses the shared 128-unit recurrent stock configuration, learning rate 0.0003 and batch size 10. Differences in these probes cannot isolate reward standardization as the cause.

The full later-training decline of intrinsic rewards observed in earlier EPyMARL logs is **not empirically established for the original trainer by this 10k-step probe**: it has almost no successful episodes. Both code paths skip positive-return episodes, so an increasing positive-return fraction would structurally reduce shaping coverage. A long original run is needed to check its actual later trajectory. No long run was started for this analysis.

These are fresh probes of current code, not reconstructions of the historical runs in walkthrough 88. Differences in their early raw credits should not be interpreted as contradictions or as a controlled change to one hyperparameter.

## Artifacts and reproduction

Combined output: `results/reward_effect/8x8_2p2f_coop__epy-env-b0p1+epy-shaped-b0p1+orig-b0p1__shaped-reward-norm__10k__1seeds__20261027T195505Z_rdep_4jo`. It contains `comparison.csv`, `sources.json`, and `gradient_effect.png`/`.pdf`. Source directories retain raw results, episode ledgers, per-update diagnostics, configs, seed, original revision and observational validation records.

- EPyMARL: environment reward standardization: `results/reward_effect/8x8_2p2f_coop__maca-b0p1__reward-norm__10k__1seeds__20261027T195148Z_vpjz2jdr`.
- EPyMARL: shaped reward standardization: `results/reward_effect/8x8_2p2f_coop__maca-b0p1__shaped-reward-norm__10k__1seeds__20261027T195148Z_c9sgzmd9`.
- Original: advantage standardization: `results/reward_effect/8x8_2p2f_coop__original_maca_beta_0p1__no-reward-norm__10k__1seeds__20261027T195148Z_53mepcwz`.

Run from the maintained fork:

```bash
../.TPCA/bin/python scripts/diagnose_original_reward_effect.py --episodes 200 --seed 1587
../.TPCA/bin/python scripts/diagnose_epymarl_reward_effect.py --normalization environment
../.TPCA/bin/python scripts/diagnose_epymarl_reward_effect.py --normalization shaped
```

For EPyMARL references, repeat with `--without-diagnostics`. For the original reference, pass the recorded manifest's arguments to its unmodified trainer with a new save path. Compare the original histories/all trackers, or EPyMARL complete episode ledgers, then save `observational_validation.json`. `scripts/summarize_reward_effect.py` selects the latest validated probes and exports their comparison.

Validation also included synthetic identical, orthogonal, opposite and zero-gradient cases; constant-advantage standardization; compilation of the three utilities; whitespace checks; and visual inspection of the exported plot. The original and current probes each completed exactly 200 episodes / 10,000 training steps. No source changes were made in the historical repository, and no optimization/reward behavior was changed in the maintained learner.
