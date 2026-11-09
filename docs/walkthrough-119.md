# Overcooked-AI integration handoff

## Major design choices

- Ported the PyMARLZoo+ Overcooked-AI environment and its layout assets into `src/envs/overcooked_ai_py/`, with package imports retargeted to this fork. The source is [PyMARLZoo+](https://github.com/AILabDsUnipi/pymarlzooplus), Apache-2.0; its license is retained beside the port.
- Added `src/envs/overcooked_wrapper.py` as the only runner adapter. It returns `(observations, reward, terminated, truncated, info)` from `step`, matches the existing `MultiAgentEnv` interface, and registers as `overcooked` in `src/envs/__init__.py`. MAPPO, QMIX, learners, and existing reward logic were left alone.
- Retained the source's randomized policy-agent assignment, while using a local seeded RNG for the adapter's stable agent order. State is the concatenation of the two featurized observations, as in the reference.
- `reward_type: sparse` passes through the original team delivery reward. `reward_type: shaped` returns only the sum of intermediate shaping rewards, matching PyMARLZoo+; it does **not** add delivery reward. Both streams, per-agent sparse rewards, and the three nonzero-capable intermediate shaping components are reported separately in `info`. `episode_*` values accumulate each stream for the existing runner loggers; per-step values remain available to future credit-assignment consumers.
- `time_limit` is the Overcooked horizon and the EPyMARL episode limit. Horizon expiry returns `truncated=True`, `terminated=False`, and `info['episode_limit']=True`. PyMARLZoo+ reports a terminal `done` at this point and discards the distinction. The fork's runners use the distinction to bootstrap correctly.
- No dependency version was upgraded. The source's optional PettingZoo class is importable without PettingZoo, and rendering returns its image without requiring OpenCV. The five requested layouts and every `.layout` supplied by the port are accepted.

## Files and validation

- Config: `src/config/envs/overcooked.yaml`; default is `cramped_room`, sparse reward, and 500 steps. Select another layout with `env_args.key` and reward mode with `env_args.reward_type`.
- Test: `PYTHONPATH=src .venv-smac/bin/python -m pytest tests/test_overcooked.py -q` — 10 passed. It covers five layouts in both reward modes, dimensions, state, action masks, reward components, reset, horizon truncation, and absence of natural termination before the horizon.
- QMIX smoke training: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-smac/bin/python src/main.py --config=qmix --env-config=overcooked with env_args.time_limit=8 t_max=16 test_interval=100000 test_nepisode=1 batch_size=2 buffer_size=4 use_cuda=False seed=11 label=overcooked_qmix_smoke` — completed under `results/sacred/qmix/cramped_room/1`.
- MAPPO smoke training: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-smac/bin/python src/main.py --config=mappo --env-config=overcooked with env_args.time_limit=8 t_max=16 test_interval=100000 test_nepisode=2 batch_size_run=2 batch_size=2 buffer_size=2 epochs=1 use_cuda=False seed=12 label=overcooked_mappo_smoke` — completed under `results/sacred/mappo/cramped_room/1`.
- Plot and AUC table: `scripts/plot_overcooked_smoke.py` wrote `results/overcooked_smoke/cramped_room__qmix+mappo__reward-norm__16steps__2seeds__20261109T220837Z_w8fx0qft/`. Both smoke runs have one logged training-return point and zero observed return, so the trapezoid AUC is zero and does not indicate learning quality.

## Takeover state

The implementation and requested validation are complete. Existing unrelated worktree edits were present before this task and were not changed. The only remaining optional work is a longer learning study; the short runs here verify runner and learner execution, not convergence.
