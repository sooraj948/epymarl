# Walkthrough 131: LBF 20×20 4p3f Linear Mixer vs Non-linear MLP Mixer Ablation

## Major design choices

1. **Opt-in linear mixer (`maca.mixer_type=linear`) with full backward compatibility.** Added `mixer_type: str = "mlp"` to `TrajectoryReturnRegressor` (`src/maca/reducers.py`). When `mixer_type="linear"`, `self.net` is a single linear layer `nn.Sequential(nn.Linear(input_dim, 1))` trained with the identical Adam optimizer (`lr=0.001`), mini-batch size (`64`), epochs (`20`), MSE loss, and isolated DataLoader RNG (`self._generator`).
2. **Zero-mutation default path.** Declared `"mixer_type": "mlp"` in `DEFAULT_ABLATION_SETTINGS` (`src/modules/maca_adapter.py`) and in the MACA YAML configs (`maca_mappo.yaml`, `maca_mappo_ns.yaml`, `maca_mappo_smac.yaml`). When `mixer_type` is at its default `"mlp"`, `without_default_ablation_settings` drops the key before populating `MACAConfig`, so default runs, checkpoints, `state_dict`/`load_state_dict`, and manifests remain byte-for-byte identical to historical runs. Non-default `mixer_type="linear"` is recorded in `MACAConfig`, checkpoints, and `manifest.json`, preventing cross-loading between linear and MLP checkpoints.
3. **Matched LBF 20×20 4p3f ablation launcher (`scripts/run_20x20_linear_mixer_ablation.sh`, `.py`).** Clones the canonical 5M-step 20×20 4p3f MACA configuration (`maca_cumulative_v_b0p065_r0p2`: `score_kind=cumulative_value_mean`, `beta=0.065`, `beta_ramp=0.2`, `counterfactual_mode=splice`, `shape_nonperfect=True`, `return_sign_switch=False`, seeds `1587, 2398, 2875, 3370`) and asserts that the scientific overrides differ solely in `maca.mixer_type=linear`. Reuses the completed Non-linear MLP MACA runs (`results/sacred/maca_mappo/lbforaging:Foraging-20x20-4p-3f-v3/{17,18,19,20}`), completed Vanilla MAPPO runs (`results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/{1,2,3,4}`), and any already-completed Linear-mixer MACA seeds.
4. **Comparative plots and final performance + AUC tables.** Upon completion (or `--plot-only`), the launcher automatically exports:
   - 3-way training & evaluation return plots (`plots/comparison.{png,pdf}`, `plots/comparison_per_seed.{png,pdf}`) comparing Non-linear MLP MACA, Linear Mixer MACA, and Vanilla MAPPO.
   - Direct 2-way MACA-only comparison plots (`plots/maca_linear_vs_nonlinear_only.{png,pdf}`, `plots/maca_linear_vs_nonlinear_per_seed.{png,pdf}`).
   - Combined + 4-seed evaluation panel figures (`plots/linear_vs_nonlinear_eval_{sd,sem}.{png,pdf}`).
   - Final performance (both common-window endpoint and last logged return) and exact piecewise-linear normalized AUC tables with paired seed deltas and exact paired sign-flip p-values (`auc_and_final_summary.csv`, `auc_and_final_per_seed.csv`, `final_and_auc_table.md`, `auc_comparisons.txt`).

## Commands

```bash
# Preview output path and exact 4-seed commands without training
./scripts/run_20x20_linear_mixer_ablation.sh --dry-run

# Launch in detached tmux window (session: epymarl-maca)
./scripts/run_20x20_linear_mixer_ablation.sh --tmux

# Run directly in foreground (4 parallel trainers by default)
./scripts/run_20x20_linear_mixer_ablation.sh --max-parallel 4

# Resume an existing campaign or regenerate plots/tables
./scripts/run_20x20_linear_mixer_ablation.sh --resume results/lbf_linear_mixer_ablation/<campaign> --tmux
./scripts/run_20x20_linear_mixer_ablation.sh --plot-only --suite results/lbf_linear_mixer_ablation/<campaign>
```

