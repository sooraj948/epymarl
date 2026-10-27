# Walkthrough 86 — Descriptive experiment folders and script organization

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
