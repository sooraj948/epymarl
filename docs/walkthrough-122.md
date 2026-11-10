# Partial-only Overcooked comparison with reference learning settings

## Major design choices

- Updated `scripts/run_overcooked_comparison.py` to default to partial common environmental reward only, 3,000,000 steps per run. The selected reward modes are explicit through `--reward-modes`; the current launch requests only `partial`. The wrapper returns the sum of environmental intermediate shaping components as one team scalar, excluding sparse delivery reward.
- Both MAPPO and MACA now receive explicit `lr=0.0005` and `entropy_coef=0.01` overrides from the PyMARLZoo+ reference configuration. Their existing target-update setting (0.01), hidden size (128), and previous-action setting (False) remain as in the fork; this is not a full reference MAPPO reproduction.
- QMIX receives the reference `use_rnn=True`, `obs_last_action=True`, `lr=0.0005`, `hidden_dim=64`, and target update interval 200. Its other algorithm settings already matched the reference, excluding reference-only prioritized-replay options that are disabled there.
- The MACA beta schedule remains beta=0.1, threshold=-0.01, ramp=0.35, with cumulative-value scoring and splice credit. Four seeds (1587, 2398, 2875, 3370) run concurrently per method, in order MACA, MAPPO, QMIX: 12 runs total.
- The launcher now automatically writes separate per-seed comparison figures for each selected reward mode, with dashed red markers for MACA so overlaps remain visible. Plots and AUC reports update after completed runs.

## Launch and validation

- Tmux session: `overcooked-partial-3m-ref`.
- Suite: `results/overcooked_comparison/cramped_room__maca-b0p1+mappo+qmix__reward-norm__3m-partial-ref-lr-ent__4seeds__20261110T155154Z_8zl3e0ke/`.
- Command: `scripts/run_overcooked_comparison.sh --reward-modes partial --output <suite>`.
- The interrupted sparse+partial launch did not start; its proposed directory was empty. The corrected suite manifest contains exactly 12 jobs and only partial rewards.
- Config construction verified the requested MAPPO/MACA lr and entropy, QMIX recurrent/action inputs, and 3M step budgets. The shell wrapper dry-run also succeeded from `/tmp`, outside the repository.
- At handoff, all four active MACA Sacred runs were RUNNING with return metrics at 5,000 environment steps. Their saved configurations confirmed lr=0.0005 and entropy=0.01. MAPPO and QMIX remain queued. Full results are pending.
- Inspect `launcher.log` and `logs/partial/<method>/` within the suite. Use the same command with `--output` to resume after interruption; completed matching runs are reused.
