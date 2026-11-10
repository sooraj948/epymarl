# Episodic Overcooked 5M suite launched

## Major design choices

- Launched `scripts/run_overcooked_episodic_suite.py` with 24 staged jobs: episodic MACA, MAPPO, QMIX first, then standard Overcooked MACA, MAPPO, QMIX. Each stage has four concurrent seeds: 1587, 2398, 2875, 3370. Episodic runs start fresh for the augmented 97/194 observation/state schema and use K=2, a 500-step horizon, and common +20 delivery plus intermediate rewards.
- The standard MACA stage uses the latest saved 3M all-episodes MACA checkpoints and trains to a total t_env budget of 5M. Its plotted history incorporates the source Sacred metrics. Standard MAPPO/QMIX start fresh for 5M because their checkpoint loaders omit state required for equivalent continuation, including reward moments and QMIX replay. Resume is not claimed to reproduce an uninterrupted RNG stream.
- The suite saves combined and per-seed return and win-rate plots, plus normalized evaluation AUC tables, after individual runs complete. Win rate means K soups delivered for the episodic task; standard Overcooked has no terminal win metric. Live per-seed logs and Sacred metrics are available before runs finish.

## Live handoff

- Tmux session: `overcooked-episodic-5m`.
- Suite directory: `results/overcooked_episodic/cramped_room-K2__maca-b0p1+mappo+qmix__reward-norm__5msteps__4seeds__20261110T195110Z_8fopyv95/`.
- Exact launch: `MPLCONFIGDIR=/tmp/mpl-overcooked .venv-smac/bin/python scripts/run_overcooked_episodic_suite.py --output <suite>` from the repository root.
- Preflight checked 24 planned commands, all with t_max=5M: 12 episodic jobs, four standard MACA checkpoint continuations, and eight fresh standard baselines. The preceding environment/adapter verification passed 17 tests (walkthrough-125).
- Live validation confirmed all four first-stage MACA Sacred runs RUNNING. Seed 2398 logged 10,000 steps; seeds 1587, 3370, 2875 logged 14,854, 15,000, 14,958 respectively. Training returns were present for every seed and first evaluation win rates were recorded. The MACA manifest confirms obs_dim_flat=97, state_dim=194, and shaping_eligibility=quota_not_reached.
- Trainer PIDs at launch: 2045094–2045097. Inspect `launcher.log` and `logs/episodic/maca_mappo/` within the suite. Four running trainers are the expected active stage; remaining methods and the standard environment stage are queued.
