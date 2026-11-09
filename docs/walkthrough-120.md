# MACA on Overcooked-AI: implementation and handoff

## Major design choices

- Added `OvercookedEnvAdapter` in `src/maca/env_adapters.py`. It validates the layout, reward mode, two-agent six-action interface, horizon, finite vector observations, and concatenated critic state. It keeps Overcooked's environment reward stream separate from MACA's individual credit, as the existing MACA learner does for LBF and SMAC.
- Reused MACA's existing vector trajectory, online critic, random joint-policy donor, and splice-mixer pipeline. The Overcooked family receives its own metadata and agent encoder behavior. Action 0 is **north**, so it counts as an active action; zero-padded post-episode donor observations remain inactive. This prevents SMAC's action-0 death convention from suppressing Overcooked behavior.
- Overcooked uses return-based eligibility and beta gating: a positive environmental episode return is a success; by default, MACA shapes episodes with nonpositive return. This is appropriate for the default sparse delivery reward. `shape_wins: true` can include successful episodes. There is no `battle_won` field or SMAC win-rate gating.
- The supported MACA counterfactual mode is `splice`. Native true counterfactual rollout, LBF `shape_nonperfect`, LBF occupancy levels, and return-sign switching are rejected explicitly. No changes were made to the PPO/QMIX learners or their reward updates.
- The existing MACA mixer requires 50 recorded episodes before fitting. A short run can complete with valid MACA preparation yet apply zero credit. This is an existing threshold, not an Overcooked-specific parameter.

## Verification and results

- `PYTHONPATH=src .venv-smac/bin/python -m pytest tests/test_maca_overcooked.py tests/test_overcooked.py -q`: **12 passed**. The new test covers sparse and shaped Overcooked adapters and verifies that action 0 counts as active.
- Short MACA run: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-smac/bin/python src/main.py --config=maca_mappo --env-config=overcooked with env_args.time_limit=8 t_max=16 test_interval=100000 test_nepisode=2 batch_size_run=2 batch_size=2 buffer_size=2 epochs=1 maca.n_samples=2 maca.mixer_epochs=1 maca.fit_freq=1 use_cuda=False seed=21 label=overcooked_maca_integration`. Completed, four episodes recorded; no mixer fit yet.
- Scoring run: same command with `t_max=416`, `maca.fit_freq=10`, `seed=22`, `label=overcooked_maca_scoring_smoke`. Completed, 54 episodes recorded, one mixer fit, four scored episodes, and nonzero applied per-agent credit. Its Sacred run is `results/sacred/maca_mappo/cramped_room/3`; episode ledgers are under `results/maca/maca_mappo_seed22_cramped_room_2026-11-09 16:12:46.150781/`. Sacred run 1 was the initial failed configuration attempt; run 2 is the completed short run.
- `scripts/plot_overcooked_maca_smoke.py` wrote the return/credit plot and AUC table to `results/overcooked_maca/cramped_room__maca-mappo__reward-norm__16-416steps__2seeds__20261109T221327Z_h2b7stof/`. The 416-step run's absolute-credit AUC was about 0.000331; zero delivery return at this tiny horizon says nothing about learning quality.
- `tests/test_smac_maca.py` had 11 passing tests and three failures because those tests requested CUDA while this workspace has no GPU. The failures occurred before MACA environment logic. Existing LBF/SMAC files with unrelated pre-existing worktree edits were left untouched.

## Running a real study

Use `--config=maca_mappo --env-config=overcooked`, set `env_args.key` to a ported layout, and choose `env_args.reward_type=sparse` (default) or `shaped`. Keep `maca.counterfactual_mode=splice`. A useful learning experiment needs a much longer horizon and budget than the smoke runs; Overcooked's default horizon is 500. Compare against stock MAPPO with the same layout, environmental reward mode, seed, horizon, and training budget. The previous Overcooked environment integration is described in `docs/walkthrough-119.md`.
