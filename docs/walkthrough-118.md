# Walkthrough 118: MACA Port to SMAC and SMAClite (MAPPO)

## Major design choices

1. **MAPPO only (`maca_ppo_learner`), splice mode (`counterfactual_mode: "splice"`, Pipeline 5).** QMIX MACA (`qmix_lbf_learner` and `qmix_maca_adapter.py`) remains untouched. True counterfactual mode, action replay, and reset-oracle mixer CF are rejected during SMAC validation because StarCraft II does not support mid-episode state snapshot and restoration.
2. **Uniform-random legal-action donor bank by default (`random_donor_bank`).** Just like LBF, SMAC caches `n_samples` random-policy donor trajectories in `random_donors.json` (with isolated RNG seeded at `seed + 3_000_003`). Because SMAC rejects unavailable actions, the random donor policy samples uniformly from `np.flatnonzero(avail_actions[i])` for each agent `i` at each step. If a random donor episode ends early by team wipeout (`terminated and not battle_won`), its in-memory trajectory is padded up to `max_ep_len` with dead steps `(zeros(obs_dim_flat), 0)` so that truncating a donor trajectory to a factual episode of length $T_{\text{win}}$ accurately reflects that the donor unit was dead after wipeout.
3. **Environment-adapter seam (`src/maca/env_adapters.py`) with bit-identical LBF behavior.** `LBFEnvAdapter` and `SMACEnvAdapter` encapsulate environment validation, state extraction, encoder construction, and outcome extraction. On `gymma` (LBF), `MACAConfig`, `scheme`, RNG consumption, and `pipeline.process` call signatures remain 100% unchanged.
4. **Raw-state critic scoring on SMAC.** When `getattr(config, "env_family", "lbf") == "smac"`, `EPyMARLScorer.values` feeds the recorded global states (`state["critic_state"]`, shape `(1, T, config.state_dim)`) directly into `self.critic`, instead of reconstructing LBF food/player observations.
5. **Win/loss from `battle_won`.** For `args.env in {"sc2", "smaclite"}`, `MACAPPOLearner.extend_scheme` adds an episode-constant `battle_won` field populated from the terminal step's `env_info["battle_won"]`. This boolean drives `shaping_eligible` (`not won` unless `shape_wins=True`), `JointEpisodeBuffer.store` (`win_buffer` vs `loss_buffer`), and `return_sign_switch`.
6. **Layout-free `SMACBehaviourEncoder` and `occupancy_goal_context`.**
   - Each agent's trajectory signature has fixed dimension `per_agent_dim = action_dim + 2 * obs_dim_flat + 2`: normalized action histogram over `0 .. action_dim - 1`, alive-masked mean observation, final observation, and `[alive_fraction, final_alive]`. In both `smac` and `smaclite`, action `0` (no-op) is legal if and only if the unit is dead, and dead units receive all-zero observations.
   - The factual episode goal context concatenates the initial and terminal global state vectors (`[states[0]["critic_state"], final_state["critic_state"]]`, dimension `2 * state_dim`).
7. **Win-rate gating and return-std credit scaling (zero new hyperparameters).** On SMAC, `beta_threshold` and `beta_ramp` gate on the 100-episode running win rate (`in [0, 1]`), and `effective_weight = beta * fraction * return_scale`, where `return_scale` is the population standard deviation of the last 100 episode returns (`self.returns`) once at least 2 episodes are recorded and `std > 1e-8` (otherwise `1.0`).

---

## Changes Implemented

1. **Plumbing & Scheme (`src/run.py`, `src/runners/episode_runner.py`, `src/runners/parallel_runner.py`, `src/learners/maca_ppo_learner.py`):**
   - In `run.py`, set `args.episode_limit = env_info["episode_limit"]`.
   - In `episode_runner.py` and `parallel_runner.py`, populate `batch["battle_won"]` from `env_info["battle_won"]` (indexed by worker `bs=idx` in parallel runner).
   - In `maca_ppo_learner.py`, add `battle_won` to `scheme` when `beta > 0 and args.env in {"sc2", "smaclite"}`. LBF full-sight runs leave `scheme` untouched.
2. **Config, Encoders, Buffers & Pipeline (`src/maca/config.py`, `src/maca/encoders.py`, `src/maca/buffers.py`, `src/maca/credit_pipelines.py`):**
   - `MACAConfig.from_smac(...)` creates SMAC configurations without adding new dataclass fields.
   - `SMACBehaviourEncoder` implements fixed-dimension signatures (`action_dim + 2 * obs_dim_flat + 2`) with alive-masked mean observations and dead-unit detection.
   - `JointEpisodeBuffer.store` accepts `is_win: Optional[bool] = None`.
   - `shaping_eligible` routes eligibility based on `is_win` (`not won` unless `shape_wins=True`).
   - `occupancy_goal_context` and `occupancy_goal_context_dim` concatenate initial and terminal global states (`2 * state_dim`).
   - `load_random_trajectory_bank` samples legal actions from `avail_actions` and caches in `random_donors.json`.
   - `CreditPipeline.__init__` pads post-wipeout steps up to `max_ep_len` with dead steps `(zero_obs, 0)`.
   - `CreditPipeline.process` handles `is_win` routing for buffer storage, eligibility, and return sign switch.
3. **Environment Adapters & Adapter Seam (`src/maca/env_adapters.py`, `src/modules/maca_adapter.py`):**
   - Implemented `LBFEnvAdapter` and `SMACEnvAdapter`.
   - Updated `EPyMARLScorer.trajectory_score` and `values` to evaluate raw global states directly when `getattr(config, "env_family", "lbf") == "smac"`.
   - `MACAAdapter.prepare` uses `env_adapter.extract_episode`, tracks running win rate and return standard deviation, and updates ledgers with `battle_won`, `running_win_rate`, and `return_scale`.
   - Checkpoint state dictionaries save and restore `wins` only when `is_smac` is True.
4. **Configuration & Tests (`src/config/algs/maca_mappo_smac.yaml`, `tests/test_smac_maca.py`):**
   - Created `maca_mappo_smac.yaml` matching stock `mappo.yaml` with `maca_ppo_learner` and splice MACA hyperparameters.
   - Created `tests/test_smac_maca.py` covering encoder dead-agent handling, alive stats, variable lengths, scheme extension, runner `battle_won` population, random donor bank caching/padding, buffer routing, win-rate gating, training cycle fit, checkpoint roundtrips, and the SMAC MACA launcher.
5. **Launcher & Scheduling (`scripts/run_smac_maca.py`, `scripts/run_smac_maca.sh`):**
   - Runs 16 MACA jobs (`counterfactual_mode=splice`, `score_kind=cumulative_value_mean`, `return_sign_switch=False`, `beta=0.1`, `beta_ramp=0.35`, `beta_threshold=-0.01`) on `3m` and `2s3z` across both **dense** (2.05M steps) and **sparse** (`reward_sparse=True`, `reward_scale=False`, 4M steps) reward variants over seeds `1587, 2398, 2875, 3370`.
   - Automatically reuses completed vanilla `mappo` baselines from `results/sacred/mappo/<map>` in `learning_curves.png` and `auc_summary.{csv,txt}` (plus `dense/` and `sparse/` subfolders).
   - Supports `--tmux`, `--start-at "HH:MM"`, `--delay "2h30m"`, and `--wait-for-baselines`.

---

## Verification Results

Full test suite verification command:
```bash
pytest -q tests/test_smac_maca.py tests/test_maca_integration.py tests/test_maca_partial.py tests/test_qmix_lbf.py tests/test_credit_signal_ablation.py tests/test_smac_baselines.py tests/test_smac_benchmark.py
```
Output:
**74 passed** (100% pass rate, including `test_smac_wrapper_seed_and_reset_compatibility`, `test_smac_wrapper_kill_only_reward`, `test_smac_killreward_launcher_jobs`, and end-to-end native `sc2` smoke verification).

---

## Pseudo-Sparse ("Kill-Only") SMAC Wrapper & Campaign Launcher (`run_smac_killreward.sh`)

- **Wrapper (`src/envs/smac_wrapper.py`, `src/config/envs/sc2_killreward.yaml`):**
  - Added `reward_kill_only: bool = False` to `SMACWrapper`. When enabled (`--env-config=sc2_killreward`), step-by-step HP/shield damage rewards are suppressed; agents receive `reward_death_value` (`10`) per enemy unit killed (`delta dead_enemies`) plus `reward_win` (`200`) on victory (and `reward_defeat` on defeat), normalized by `(n_enemies * reward_death_value + reward_win) / reward_scale_rate` so a flawless win sums to `20.0`.
- **Campaign Launcher (`scripts/run_smac_killreward.py`, `scripts/run_smac_killreward.sh`):**
  - Queues 32 jobs algorithm-major in the order **`mappo` → `qmix` → `maca` (`maca_mappo_smac`) → `coma`** across `3m` and `2s3z` for **5,000,000 steps** each over seeds `1587, 2398, 2875, 3370`, with `--max-parallel 6` and MACA settings `beta=0.1`, `beta_ramp=0.35`, `beta_threshold=-0.01`, `score_kind=cumulative_value_mean`, `counterfactual_mode=splice`.
  - Automatically generates `learning_curves.png`, `per_seed_win_rate.png`, `auc.csv`, and `auc_summary.{csv,txt}` as runs complete.

---

## Native `sc2` Seed Bug Fix & Live Campaign (2026-11-06 11:00 CST / 17:00 UTC)

- **Root Cause of Initial 22:00 Failure:** In `smac` (`StarCraft2Env`), `StarCraft2Env.seed(self)` is a zero-argument getter returning `self._seed`. When `load_random_trajectory_bank` called `env.reset(seed=...)`, `SMACWrapper.reset(seed=...)` called `self.env.seed(seed)` (`src/envs/smac_wrapper.py:51`), raising `TypeError: StarCraft2Env.seed() takes 1 positional argument but 2 were given`.
- **Fix:**
  - Updated `SMACWrapper.reset(seed=...)` and `SMACWrapper.seed(seed=None)` in `src/envs/smac_wrapper.py` to set `self.env._seed = seed` rather than passing `seed` to `self.env.seed()`.
  - Updated `load_random_trajectory_bank` in `src/maca/credit_pipelines.py` to call `env.reset()` without `seed=` when `config.smac_env == "sc2"` (since the `sc2` instance is seeded at construction with `config.seed + 3_000_003`).
  - Added `--smoke` flag to `scripts/run_smac_maca.py` and verified a complete native `sc2` smoke run (`results/smac_maca/smac-dense-3m__maca-splice-cumv-b0p1__reward-norm__240__1seeds__20261106T165922Z_vqkc4v0l`).
- **Live Full Campaign:**
  - **Command:** `./scripts/run_smac_maca.sh --tmux --max-parallel 4`
  - **Tmux Window:** `epymarl-maca:5` (`smac-maca-cumv`, `remain-on-exit on`)
  - **Launcher Log:** `results/smac_maca/launch_smac_maca_20261106T110039_m4b3e65f.log`
  - **Output Directory:** `results/smac_maca/smac-dense+sparse-3m+2s3z__maca-splice-cumv-b0p1__reward-norm__2050k-4m__4seeds__20261106T170040Z_ep88ic1m`
  - **Resume Command (if interrupted):**
    ```bash
    ./scripts/run_smac_maca.sh --tmux --max-parallel 4 --output results/smac_maca/smac-dense+sparse-3m+2s3z__maca-splice-cumv-b0p1__reward-norm__2050k-4m__4seeds__20261106T170040Z_ep88ic1m
    ```




