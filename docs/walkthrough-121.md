# Four-seed Overcooked comparison suite: live handoff

## Major design choices

- `scripts/run_overcooked_comparison.sh` starts `scripts/run_overcooked_comparison.py`. It runs `maca_mappo`, `mappo`, and `qmix` on `cramped_room`, with four fixed seeds (1587, 2398, 2875, 3370) per condition. It completes sparse conditions before partial conditions. Each condition runs four seeds concurrently; there are at most four trainers at any time.
- Partial means `env_args.reward_type=shaped`: the Overcooked wrapper sums all intermediate shaping rewards into **one scalar team reward**. `common_reward=True` and `reward_scalarisation=sum` are passed explicitly. Both agents receive that scalar in their policy batch. As in PyMARLZoo+, shaped mode excludes sparse delivery reward; the sparse stream remains separately logged in environment info. The launcher checks both reward modes before starting.
- MACA uses the SMAC suite's β=0.1, threshold=−0.01, ramp=0.35, and cumulative-value score. Its existing splice pipeline and 50-episode mixer fit threshold remain unchanged. MAPPO and QMIX use their stock algorithm configurations.
- Budgets match the SMAC launcher defaults: 4,000,000 environment steps for sparse and 2,050,000 for partial, with a 500-step Overcooked horizon. Checkpoints are enabled. No CUDA is available here, so trainers use CPU. The suite uses `scripts/experiment_paths.py` for its descriptive directory, a manifest of all 24 exact commands, per-seed logs, and an AUC CSV/plot updated after each completed run. Completed Sacred runs with matching fingerprinted labels are reused on resume.

## Live run

- Tmux session: `overcooked-cramped-4seed`.
- Suite directory: `results/overcooked_comparison/cramped_room__maca-b0p1+mappo+qmix__reward-norm__4000000sparse-2050000partial__4seeds__20261109T222506Z_84dc8fjl/`.
- Orchestrator log: `launcher.log` in that directory. Per-seed logs: `logs/<reward_mode>/<algorithm>/`. The first stage is `sparse/maca_mappo`.
- At handoff, all four first-stage trainers started and logged at least 5,000 environment steps; Sacred runs 4–7 each had `return_mean` metrics through 15,000 steps. Tmux was confirmed alive. The suite remains active in the background.
- Check status with `tmux list-sessions`, `tail -30 <suite>/launcher.log`, and `tail -20 <suite>/logs/sparse/maca_mappo/sparse_maca_mappo_seed_1587.log`. Resume after interruption with `scripts/run_overcooked_comparison.sh --output <suite>`; the launcher skips completed matching runs. Use `--dry-run` to inspect commands without creating a suite.

## Validation and limits

- Dry-run generated all 24 commands. The live preflight checked that both sparse and shaped modes return a scalar common reward. All four active seeds reached training and wrote Sacred metrics.
- The plot and AUC table begin empty and populate as runs finish. They are `return_plot.png` and `auc_comparison.csv` in the suite directory. AUC uses logged evaluation returns when available, otherwise training returns, and records the number and range of points so the metric source is visible from Sacred.
- A 500-step horizon and multi-million-step budgets mean this suite will continue for a substantial time. This handoff records its launch and initial health, not completed learning results.
