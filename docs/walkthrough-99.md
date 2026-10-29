# Walkthrough 99: 10x10 3p3f splice sign-switch V, beta .07, 2M follow-up

## Major design choices

1. **Launch only MACA; reuse vanilla.** Four matched seeds 1587/2398/2875/3370 train for 2M policy environment steps each on non-cooperative `Foraging-10x10-3p-3f-v3`. There are no vanilla jobs. Reuse the four completed 4M vanilla records from the original shared suite (`20261025T224414Z_wwvf5p9f`, Sacred MAPPO IDs 4–7), resolving archived paths and original labels.
2. **Use the existing mixer + splice sign-switch mean-V path.** Set `maca.score_kind=mean_value`, `return_sign_switch=True`, `shape_nonperfect=True`, `counterfactual_mode=splice` and maximum beta .07. Scores are negative mean V at raw return zero and positive mean V above zero. Shape factual episodes below return 1 with food remaining, excluding cleared-board perfect wins. Agent and initial food levels remain in mixer context. This is the existing signed-V method, not true CF.
3. **Keep prescribed parameters and retention.** Shared recurrent MAPPO, environment reward normalization, 50-step horizon, 16 donor samples, unchanged fit cadence/epochs and uniform credit placement. Beta retains the existing performance ramp toward .07. The common runner retains only the latest successful checkpoint and saves the final trained model.
4. **Plot automatically after all MACA seeds complete.** Reuse pinned vanilla records and export aggregate mean ± sample SD plus combined per-seed training/evaluation PNG/PDF, CSV and source metadata. Cap vanilla and MACA displays at 2M and aggregate only over common observed support, with no extrapolation. Label red curves MACA and blue curves Vanilla MAPPO.
5. **Make launch and recovery explicit.** New script creates descriptive experiment directories, records exact commands, and supports tmux, dry runs and resume. Resume reuses completed MACA jobs; unfinished MACA jobs restart from scratch. A campaign lock prevents duplicate use of an existing output folder. Status updates are atomic; SIGINT/SIGTERM delegate cleanup to the existing trainer pool.

## Entry points

- `scripts/run_10x10_signed_v.py`
- `scripts/run_10x10_signed_v.sh` (executable; interpreter defaults to `../.TPCA/bin/python`)

```bash
cd /scratch/cluster/sooraj/epymarl-maca
./scripts/run_10x10_signed_v.sh --tmux
```

This creates a window named `10x10-signed-v-b0p07` in tmux session `epymarl-maca`, with four concurrent MACA trainers. Output is under:

`results/lbf_signed_v/10x10_3p3f__maca_signed_v_b0p07__reward-norm__2m__4seeds__<UTC>_<id>`

Console log is printed at launch. Exact job commands and plan are in `commands.json` and `experiment_plan.json`. Final figures are `plots/comparison.png` and `plots/comparison_per_seed.png`, with PDFs and associated CSV/metadata. Latest model checkpoints are under `models/`.

```bash
./scripts/run_10x10_signed_v.sh --dry-run
./scripts/run_10x10_signed_v.sh --resume results/lbf_signed_v/<campaign> --tmux
```

## Validation

The dry run validated the native environment and found all four existing completed vanilla seeds before launching. Two focused checks passed: all four job commands are MACA-only with the requested task/score/sign flags/beta/budget, and a completed resumed cohort triggers no training pool calls while still plotting against reused vanilla at a 2M limit. The signed-V scorer and level context are the previously tested existing implementation; no scoring or learner code changed. `git diff --check` passed. No vanilla retraining or additional smoke training was performed.
