# SMACv2 + MACA + Kill-Only Reward Implementation Plan

## Executive Summary

1. **Does EPyMARL support SMACv2?**
   **Yes, natively** (`--env-config=sc2v2`, `src/envs/smacv2_wrapper.py`, `src/config/envs/sc2v2.yaml`, and 18 scenario configs under `src/config/envs/smacv2_configs`). However, two setup steps and one wrapper bug fix are needed before running:
   - `smacv2` is listed in `env_requirements.txt` but is not yet installed in `.venv-smac`, and the 3 procedural generator maps (`10gen_protoss.SC2Map`, `10gen_terran.SC2Map`, `10gen_zerg.SC2Map`) need to be copied into `3rdparty/StarCraftII/Maps/SMAC_Maps/`.
   - Stock `src/envs/smacv2_wrapper.py` merges `kwargs` into the top-level YAML dictionary instead of `scenario_args["env_args"]`, which silently drops `seed`, `game_version`, and reward flags, and calls `self.env.seed(seed)` (which fails on `StarCraft2Env`'s 0-arg `seed()` getter).

2. **Will MACA work without too many changes?**
   **Yes — with ~10 lines of code across 4 files.**
   - Within any SMACv2 scenario (e.g., `protoss_5_vs_5`, `terran_5_vs_5`, `zerg_5_vs_5`), `n_agents`, `n_enemies`, `obs_shape`, `state_shape`, `n_actions`, and `episode_limit` are constant across episodes even though unit types and spawn positions are procedurally sampled per episode.
   - `SMACBehaviourEncoder` (`action_dim + 2 * obs_dim_flat + 2`) and `occupancy_goal_context` (`[initial_state, terminal_state]`, dimension `2 * state_dim`) work out-of-the-box. Because `states[0]["critic_state"]` encodes the procedurally sampled ally/enemy unit types and initial positions, the splice mixer is automatically conditioned on each episode's procedural draw.
   - Only the environment-name whitelists (`{"sc2", "smaclite"}` -> `{"sc2", "sc2v2", "smaclite"}`) and `register_smacv2()` in the random donor bank need to be updated.

3. **Can we implement the same kill+victory (`reward_kill_only`) rewards?**
   **Yes, identically to SMACv1.**
   - `StarCraftCapabilityEnvWrapper` wraps `smacv2`'s `StarCraft2Env` as `self.env`, exposing the exact same `info["dead_enemies"]`, `info["battle_won"]`, `reward_death_value` (`10`), `reward_win` (`200`), `reward_defeat` (`0`), `n_enemies`, and `reward_scale_rate` (`20`).
   - Adding `_kill_only_reward` to `SMACv2Wrapper` yields the exact same pseudo-sparse reward (0 for HP/shield damage, scaled death bonus per enemy killed + victory bonus summing to `20.0` on a flawless win).

---

## Stage-by-Stage Implementation Plan

### Stage 1: Install `smacv2` and Procedural Map Files in `.venv-smac`

1. **Install `smacv2` into `.venv-smac`** (without upgrading pinned `pysc2==3.0.0` / `protobuf==3.20.3`):
   - Install `git+https://github.com/oxwhirl/smacv2.git` into `.venv-smac` and record the pinned commit in `requirements-smac.txt`.
2. **Install SMACv2 `.SC2Map` files:**
   - Copy/extract `10gen_protoss.SC2Map`, `10gen_terran.SC2Map`, and `10gen_zerg.SC2Map` into `3rdparty/StarCraftII/Maps/SMAC_Maps/`.
   - Verify with `.venv-smac/bin/python -c "from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper"`.

---

### Stage 2: Fix `SMACv2Wrapper` and Add `reward_kill_only` Support

#### 2.1 `src/envs/smacv2_wrapper.py`
Update `load_scenario` and `SMACv2Wrapper` to fix kwargs forwarding, seeding, and add `reward_kill_only`:

- **Properly forward `kwargs` into `scenario_args["env_args"]`:**
  - Strip or consume wrapper-only/EPyMARL-only kwargs (`reward_kill_only`, and ignore `time_limit` from `sc2v2.yaml` if present so `StarCraftCapabilityEnvWrapper` does not raise `TypeError` on unexpected `time_limit`, while respecting `episode_limit` from the scenario config).
  - Merge remaining `kwargs` (such as `seed`, `game_version`, `reward_sparse`, `reward_scale`) into `scenario_args["env_args"]` instead of top-level `scenario_args`.
- **Fix `seed()` and `reset(seed=...)`:**
  - Set `self.env.env._seed = seed` instead of calling the zero-argument `self.env.seed(seed)`.
- **Implement `reward_kill_only` (`_kill_only_reward`):**
  - Mirror `smac_wrapper.py` using the underlying `StarCraft2Env` (`base_env = self.env.env`):
    ```python
    def _kill_only_reward(self, info):
        env = self.env.env
        dead_enemies = int(info.get("dead_enemies", self._prev_dead_enemies))
        reward = (dead_enemies - self._prev_dead_enemies) * env.reward_death_value
        self._prev_dead_enemies = dead_enemies
        if info.get("battle_won", False):
            reward += env.reward_win
        elif env.defeat_counted and not self._defeat_rewarded:
            reward += env.reward_defeat
            self._defeat_rewarded = True
        if env.reward_scale:
            max_reward = env.n_enemies * env.reward_death_value + env.reward_win
            reward /= max_reward / env.reward_scale_rate
        return float(reward)
    ```
  - Reset `self._prev_dead_enemies = 0` and `self._defeat_rewarded = False` in `reset()`.
  - Raise `ValueError` if both `reward_kill_only=True` and `reward_sparse=True` are set.

#### 2.2 `src/config/envs/sc2v2_killreward.yaml` (New)
Create `src/config/envs/sc2v2_killreward.yaml` mirroring `sc2v2.yaml` with `reward_kill_only: True`:
```yaml
# SMACv2 with kill-only ("pseudo-sparse") reward: reward_death_value per enemy killed + reward_win on
# victory; no HP/shield damage reward. Implemented in src/envs/smacv2_wrapper.py.
env: "sc2v2"

env_args:
  map_name: "protoss_5_vs_5"
  reward_kill_only: True

test_greedy: True
test_nepisode: 100
test_interval: 50000
log_interval: 50000
runner_log_interval: 10000
learner_log_interval: 10000
t_max: 5000000
```

---

### Stage 3: Enable `sc2v2` in MACA Adapter & Credit Pipeline

Only 4 files in `src/` need `"sc2v2"` added to their SMAC checks:

1. **`src/learners/maca_ppo_learner.py`:**
   - Update `extend_scheme`:
     ```python
     if args.maca["beta"] > 0 and getattr(args, "env", "") in {"sc2", "sc2v2", "smaclite", "Overcooked-episodic"}:
         scheme["battle_won"] = {"vshape": (1,), "dtype": torch.uint8, "episode_const": True}
     ```
2. **`src/modules/maca_adapter.py`:**
   - In `MACAAdapter.__init__`:
     ```python
     elif args.env in {"sc2", "sc2v2", "smaclite"}:
         self.env_adapter = SMACEnvAdapter(args, scheme)
     ```
   - In `_write_manifest`: add `"smacv2"` to the optional package version tuple.
3. **`src/maca/credit_pipelines.py`:**
   - In `load_random_trajectory_bank`:
     ```python
     from envs import REGISTRY as env_REGISTRY, register_smac, register_smacv2
     ...
     if config.smac_env == "sc2":
         register_smac()
     elif config.smac_env == "sc2v2":
         register_smacv2()
     ```
   - In the donor rollout loop:
     ```python
     if config.smac_env in {"sc2", "sc2v2"}:
         env.reset()
     else:
         env.reset(seed=config.seed + 3_000_003 + episode)
     ```
4. **`src/maca/true_counterfactual.py`:**
   - Register `sc2v2` via `register_smacv2()` and include `"sc2v2"` in `if config.smac_env in {"sc2", "sc2v2"}:` for completeness.

---

### Stage 4: SMACv2 Kill-Reward Benchmark Launcher & Tests

1. **Launcher (`scripts/run_smacv2_killreward.py` & `scripts/run_smacv2_killreward.sh`):**
   - Modeled directly on `scripts/run_smac_killreward.py`.
   - Supports the 18 scenarios in `smacv2_configs` (defaulting to `protoss_5_vs_5`, `terran_5_vs_5`, `zerg_5_vs_5`).
   - Supports `--algorithms` (`mappo`, `qmix`, `maca`, `coma`), `--seeds` (`1587, 2398, 2875, 3370`), `--steps` (default `5000000`), `--beta` (`0.1`), `--beta-ramp` (`0.35`), `--score-kind` (`cumulative_value_mean`), `--smoke`, `--dry-run`, and `--tmux`.
   - Preflight check verifies SC2 4.10 binary, `10gen_{protoss,terran,zerg}.SC2Map` map files, and `smacv2` import before spawning workers.
2. **Unit & Smoke Tests (`tests/test_smacv2_maca.py`):**
   - Test `SMACv2Wrapper` kwargs merging, `reset(seed=...)` compatibility, and `_kill_only_reward` math (0 reward on HP/shield damage, scaled kill + win reward summing to `20.0`).
   - Test `MACAPPOLearner.extend_scheme` and `SMACEnvAdapter` with `env="sc2v2"`.
   - End-to-end `--smoke` test (240 steps) for `mappo`, `qmix`, and `maca` on `protoss_5_vs_5` with `reward_kill_only=True`.

