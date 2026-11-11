# Standard Overcooked continuation from 5M to 10M

## Major design choices

- Added `scripts/extend_standard_overcooked.py`. It continues all three standard Overcooked algorithms for the same four seeds (1587, 2398, 2875, 3370), four trainers concurrently, with t_max=10M. Original hyperparameters and partial-only environmental training rewards are retained. Old run artifacts remain untouched; new continuation records and checkpoints are separate.
- Checkpoints are selected from the final save paths recorded in source standard-run logs, avoiding the similarly named episodic checkpoint directories. MACA/MAPPO resume from 5,005,000; QMIX resumes from 5,000,500.
- Scoped resume hooks run only in this entry point's trainer subprocesses. They synchronize PPO's old policy with its restored actor, restore vanilla MAPPO reward moments from teacher.th with metadata validation, and synchronize QMIX's target mixer with its loaded mixer. MACA's native loader restores its target critic, update counters, reward moments, mixer, credit buffers, and adapter RNG.
- Legacy QMIX checkpoints did not save replay or reward moments. Its continuation restores networks/mixer/optimizer but initializes replay and reward normalization fresh. MAPPO's saved checkpoint omits its old target critic and update counters, so the target starts at the restored critic. These are continuations from learned parameters, not bitwise reproductions of uninterrupted 10M runs. All trainers restart environment and policy sampling streams from their configured seeds.
- Reports merge the full recorded source history (including MACA's earlier 3M segment) with completed continuation evaluations. Combined and per-seed plots show sparse delivery reward, partial reward, and their sum; normalized evaluation AUC is written to auc_comparison.csv. The sum is a supplementary evaluation metric, not a change to training rewards.

## Validation and live handoff

- Dry-run validated 12 jobs and located complete expected checkpoint files for every seed and method.
- Instantiated and loaded actual seed-1587 MACA, MAPPO, and QMIX learners on CPU before launch. All loads succeeded. Verified PPO restored old actor equals loaded actor, reward-moment counts exceed one, and QMIX target mixer equals loaded mixer. No training experiments were rerun for this restoration check.
- Tmux session: `overcooked-standard-10m`.
- Suite: `results/overcooked_extensions/cramped_room__maca-b0p1+mappo+qmix__reward-norm__10msteps__4seeds__20261111T161048Z_6zjj07aw/`.
- At handoff all four first-stage MACA Sacred runs were RUNNING and had fresh training metrics at 5,010,000 steps, confirming progress beyond the source checkpoint. MAPPO and QMIX are queued.
- Source suite: `results/overcooked_episodic/cramped_room-K2__maca-b0p1+mappo+qmix__reward-norm__5msteps__4seeds__20261110T195110Z_8fopyv95/` (standard tasks only).
- Resume launcher with `MPLCONFIGDIR=/tmp/mpl-overcooked .venv-smac/bin/python scripts/extend_standard_overcooked.py --output <suite>` from the repository. Per-seed logs are in `logs/<method>/`. Reports update after individual continuations complete.
