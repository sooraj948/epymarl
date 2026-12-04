# MACA on SMAC (MAPPO): Flash-Executable Implementation Specification

## Major design choices

1. **MAPPO only (`maca_ppo_learner`), splice mode (`counterfactual_mode: "splice"`, Pipeline 5).** Skip QMIX MACA (`qmix_lbf_learner` and `qmix_maca_adapter.py` remain untouched). True counterfactual mode (`counterfactual_mode: "true"`), action replay, and reset-oracle mixer CF are rejected during SMAC validation because StarCraft II does not support mid-episode state snapshot/restore.
2. **Uniform-random legal-action donor bank by default (`random_donor_bank`).** Just like LBF, SMAC caches `n_samples` random-policy donor trajectories in `random_donors.json` (with isolated RNG seeded at `seed + 3_000_003`). Because SMAC rejects unavailable actions, the random donor policy samples uniformly from `np.flatnonzero(avail_actions[i])` for each agent `i` at each step. If a random donor episode ends early by team wipeout (`terminated and not battle_won`), its in-memory trajectory is padded up to `max_ep_len` with dead steps `(zeros(obs_dim_flat), 0)` so that truncating a donor trajectory to a factual episode of length `T_win` accurately reflects that the donor unit was dead after wipeout.
3. **Environment-adapter seam (`src/maca/env_adapters.py`) with bit-identical LBF behavior.** `LBFEnvAdapter` and `SMACEnvAdapter` encapsulate environment validation, state extraction, encoder construction, and outcome extraction. On `gymma` (LBF), `MACAConfig`, `scheme`, RNG consumption, and `pipeline.process` call signatures remain 100% unchanged.
4. **Raw-state critic scoring on SMAC.** When `getattr(config, "env_family", "lbf") == "smac"`, `EPyMARLScorer.values` feeds the recorded global states (`state["critic_state"]`, shape `(1, T, config.state_dim)`) directly into `self.critic`, instead of reconstructing LBF food/player observations.
5. **Win/loss from `battle_won`.** For `args.env in {"sc2", "smaclite"}`, `MACAPPOLearner.extend_scheme` adds an episode-constant `battle_won` field populated from the terminal step's `env_info["battle_won"]`. This boolean drives `shaping_eligible` (`not won` unless `shape_wins=True`), `JointEpisodeBuffer.store` (`win_buffer` vs `loss_buffer`), and `return_sign_switch`.
6. **Layout-free `SMACBehaviourEncoder` and `occupancy_goal_context`.**
   - Each agent's trajectory signature has fixed dimension `per_agent_dim = action_dim + 2 * obs_dim_flat + 2`: normalized action histogram over `0 .. action_dim - 1`, alive-masked mean observation, final observation, and `[alive_fraction, final_alive]`. In both `smac` and `smaclite`, action `0` (no-op) is legal if and only if the unit is dead, and dead units receive all-zero observations.
   - The factual episode goal context concatenates the initial and terminal global state vectors (`[states[0]["critic_state"], final_state["critic_state"]]`, dimension `2 * state_dim`).
7. **Win-rate gating and return-std credit scaling (zero new hyperparameters).** On SMAC, `beta_threshold` and `beta_ramp` gate on the 100-episode running win rate (`in [0, 1]`), and `effective_weight = beta * fraction * return_scale`, where `return_scale` is the population standard deviation of the last 100 episode returns (`self.returns`) once at least 2 episodes are recorded and `std > 1e-8` (otherwise `1.0`).

---

## Hard invariants (do not violate)

A model implementing this spec **must** preserve these four invariants or existing tests will fail:

1. **Do not modify `scheme` on full-sight LBF.** `tests/test_maca_partial.py::test_full_sight_scheme_and_existing_batches_unchanged` asserts that `MACAPPOLearner.extend_scheme(args, scheme)` leaves `scheme` untouched when `args.env == "gymma"` and sight is full. Only add `scheme["battle_won"]` when `args.env in {"sc2", "smaclite"}`.
2. **Do not add new keys to `vars(self.config)` on LBF runs.** `tests/test_maca_integration.py::test_nonperfect_mode_manifest_and_checkpoint_compatibility` checks `recorded != expected` over `vars(self.config)` in `MACAAdapter.load_state_dict`. Do **not** add new dataclass fields to `MACAConfig` or set new attributes on `self.config` when `args.env == "gymma"`. Only set `c.env_family`, `c.smac_env`, `c.smac_env_args`, and `c.state_dim` inside `MACAConfig.from_smac(...)`.
3. **Do not pass `is_win` to `self.pipeline.process(...)` on LBF runs.** `tests/test_maca_integration.py` monkeypatches `adapter.pipeline.process` with a strict 11-argument function `signed_credit(ep, trajectories, states, final_state, env_return, running_avg, env, snapshot, initial_obs, agents, team_rewards)` that does not accept `**kwargs`. Only pass `is_win=won` when `self.is_smac` is `True` (`**({"is_win": won} if self.is_smac else {})`).
4. **In `ParallelRunner.run()`, index `battle_won` by worker index `bs=idx`, never `final_env_infos`.** `final_env_infos` is appended in order of episode termination, which scrambles batch order when parallel episodes finish at different steps. Call `self.batch.update({"battle_won": [(int(bool(data["info"].get("battle_won", False))),)]}, bs=idx, mark_filled=False)` immediately inside `if data["terminated"]:`.

---

## Stage-by-stage implementation instructions

Execute the stages in order. Run the verification command at the end of Stage 4 when complete.
Do **not** modify `src/learners/qmix_lbf_learner.py` or `src/modules/qmix_maca_adapter.py`.

---

### Stage 1: Runner `episode_limit` and `battle_won` scheme plumbing

#### 1.1 `src/run.py`
In `run_sequential` (around line 131–136), record `args.episode_limit` from `env_info`:

```python
    # Set up schemes and groups here
    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.episode_limit = env_info["episode_limit"]
```

#### 1.2 `src/runners/episode_runner.py`
In `EpisodeRunner.run`, right after `self.batch.update({"actions": actions}, ts=self.t)` (around line 125), record `battle_won` if present in `self.batch.scheme`:

```python
        # Select actions in the last stored state
        actions = self.mac.select_actions(
            self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
        )
        self.batch.update({"actions": actions}, ts=self.t)
        if "battle_won" in self.batch.scheme:
            self.batch.update(
                {"battle_won": [(int(bool(env_info.get("battle_won", False))),)]},
                mark_filled=False,
            )
```

#### 1.3 `src/runners/parallel_runner.py`
In `ParallelRunner.run`, inside `if data["terminated"]:` (around line 193–195), update `battle_won` at batch index `bs=idx`:

```python
                    env_terminated = False
                    if data["terminated"]:
                        final_env_infos.append(data["info"])
                        if "battle_won" in self.scheme:
                            self.batch.update(
                                {"battle_won": [(int(bool(data["info"].get("battle_won", False))),)]},
                                bs=idx,
                                mark_filled=False,
                            )
```

#### 1.4 `src/learners/maca_ppo_learner.py`
In `MACAPPOLearner.extend_scheme` (around line 52–59), add `battle_won` **only** for SMAC environments when `beta > 0`:

```python
    @staticmethod
    def extend_scheme(args, scheme):
        from maca.config import MACAConfig, has_limited_sight
        if args.maca["beta"] > 0 and getattr(args, "env", "") in {"sc2", "smaclite"}:
            scheme["battle_won"] = {"vshape": (1,), "dtype": torch.uint8, "episode_const": True}
        # Full-sight runs retain their historical scheme and reconstruction path.
        if args.maca["beta"] > 0 and has_limited_sight(args.env_args.get("key", "")):
            c = MACAConfig.from_env_name(args.env_args["key"])
            scheme["maca_board"] = {"vshape": c.grid_size ** 2 + 3 * c.n_agents}
```

---

### Stage 2: `MACAConfig.from_smac`, `SMACBehaviourEncoder`, SMAC random donor bank, and goal context

#### 2.1 `src/maca/config.py`
At the bottom of `MACAConfig` (after `from_env_name`, around line 149), add `from_smac` **without** adding new dataclass fields to `MACAConfig`:

```python
    @classmethod
    def from_smac(cls, smac_env: str, smac_env_args: dict, n_agents: int,
                  action_dim: int, obs_dim_flat: int, state_dim: int, max_ep_len: int):
        map_name = str(smac_env_args["map_name"])
        clean_env_args = {k: v for k, v in smac_env_args.items() if k != "seed"}
        c = cls(
            env_name=f"{smac_env}:{map_name}",
            grid_size=0,
            n_agents=int(n_agents),
            n_food=0,
            max_ep_len=int(max_ep_len),
            obs_dim_flat=int(obs_dim_flat),
            action_dim=int(action_dim),
        )
        c.env_family = "smac"
        c.smac_env = str(smac_env)
        c.smac_env_args = clean_env_args
        c.state_dim = int(state_dim)
        return c
```

#### 2.2 `src/maca/encoders.py`
After `StateActionOccupancyEncoder` (around line 208), add `SMACBehaviourEncoder`:

```python
class SMACBehaviourEncoder(BaseTrajectoryEncoder):
    """Fixed-length per-agent behavioral signature for SMAC and SMAClite episodes."""

    def __init__(self, obs_dim_flat: int, action_dim: int):
        self.obs_dim_flat = int(obs_dim_flat)
        self.action_dim = int(action_dim)

    @property
    def per_agent_dim(self) -> int:
        return self.action_dim + 2 * self.obs_dim_flat + 2

    def _create_behavioral_signature(self, trajectory: List[Tuple], agent_id: int, config: MACAConfig) -> np.ndarray:
        if not trajectory:
            return np.zeros(self.per_agent_dim, dtype=np.float32)
        action_hist = np.zeros(self.action_dim, dtype=np.float32)
        obs_list = []
        alive_flags = []
        for obs, action in trajectory:
            obs_arr = np.asarray(obs, dtype=np.float32).ravel()
            a = int(action[0]) if isinstance(action, (np.ndarray, list)) else int(action)
            if 0 <= a < self.action_dim:
                action_hist[a] += 1.0
            # In SMAC and SMAClite, action 0 (no-op) is only legal when dead,
            # and dead agents receive an all-zero observation vector.
            alive = float(a != 0 and np.any(obs_arr != 0))
            alive_flags.append(alive)
            obs_list.append(obs_arr)
        action_hist /= float(len(trajectory))
        obs_stack = np.stack(obs_list, axis=0)
        alive_mask = np.asarray(alive_flags, dtype=np.float32)
        if alive_mask.sum() > 0:
            mean_obs = (obs_stack * alive_mask[:, None]).sum(axis=0) / alive_mask.sum()
        else:
            mean_obs = np.zeros(self.obs_dim_flat, dtype=np.float32)
        final_obs = obs_stack[-1].astype(np.float32, copy=True)
        alive_stats = np.array([alive_mask.mean(), alive_mask[-1]], dtype=np.float32)
        return np.concatenate([action_hist, mean_obs, final_obs, alive_stats]).astype(np.float32)

    def encode_per_agent(self, episode_trajectories: List[List[Tuple]], n_agents: int, config: MACAConfig) -> List[np.ndarray]:
        return [self._create_behavioral_signature(episode_trajectories[i], i, config)
                for i in range(n_agents)]

    def encode(self, episode_trajectories: List[List[Tuple]], n_agents: int, config: MACAConfig) -> np.ndarray:
        return np.concatenate(self.encode_per_agent(episode_trajectories, n_agents, config))
```

#### 2.3 `src/maca/buffers.py`
Update `JointEpisodeBuffer.store` (lines 33–40) to accept an optional `is_win: Optional[bool] = None`:

```python
    def store(self, raw_trajectories: List[List], 
              joint_signature: np.ndarray, env_reward: float,
              is_win: Optional[bool] = None):
        """Route episode to win or loss buffer based on outcome or reward."""
        record = EpisodeRecord(raw_trajectories, joint_signature, env_reward)
        won = (env_reward > 0) if is_win is None else bool(is_win)
        if won:
            self.win_buffer.append(record)
        else:
            self.loss_buffer.append(record)
```

#### 2.4 `src/maca/credit_pipelines.py`
Make six targeted edits in `src/maca/credit_pipelines.py`:

1. **`shaping_eligible` (lines 23–28):**
   ```python
   def shaping_eligible(config, env_return, final_state, is_win=None):
       if getattr(config, "shape_nonperfect", False):
           # A fully cleared board is a perfect win even if float32 normalized
           # rewards sum to slightly less than 1. Partial boards use strict R < 1.
           return bool(env_return < 1 and np.any(np.asarray(final_state["food_grid"]) > 0))
       won = (env_return > 0) if is_win is None else bool(is_win)
       return bool((not won) or getattr(config, "shape_wins", False))
   ```

2. **`occupancy_goal_context_dim` and `occupancy_goal_context` (lines 193–224):**
   ```python
   def occupancy_goal_context_dim(config):
       """Size of food coordinates (LBF) or initial/terminal global state (SMAC)."""
       if getattr(config, "env_family", "lbf") == "smac":
           return 2 * int(config.state_dim)
       return 4 * config.n_food + (config.n_agents + config.n_food
                                   if getattr(config, "occupancy_level_input", False) else 0)


   def occupancy_goal_context(states, final_state, config):
       """Factual initial and terminal context held fixed during donor splicing."""
       if not states:
           raise ValueError("Goal context needs at least one pre-action state")
       if getattr(config, "env_family", "lbf") == "smac":
           initial = np.asarray(states[0]["critic_state"], dtype=np.float32).ravel()
           terminal = np.asarray(final_state["critic_state"], dtype=np.float32).ravel()
           if initial.shape != (config.state_dim,) or terminal.shape != (config.state_dim,):
               raise ValueError("SMAC goal context state dimension mismatch")
           return np.concatenate([initial, terminal]).astype(np.float32)
       slots = []
       for state in (states[0], final_state):
           coords = np.argwhere(np.asarray(state["food_grid"]) > 0)
           if len(coords) > config.n_food:
               raise ValueError("State contains more food than goal context supports")
           block = np.full((config.n_food, 2), -1., dtype=np.float32)
           block[:len(coords)] = coords / max(1, config.grid_size - 1)
           slots.append(block.ravel())
       if getattr(config, "occupancy_level_input", False):
           initial = states[0]
           slots.append(np.asarray([p["level"] for p in initial["players"]], dtype=np.float32))
           food_grid = np.asarray(initial["food_grid"])
           food_levels = np.zeros(config.n_food, dtype=np.float32)
           coords = np.argwhere(food_grid > 0)
           food_levels[:len(coords)] = food_grid[tuple(coords.T)]
           slots.append(food_levels)
       return np.concatenate(slots)
   ```

3. **SMAC support in `load_random_trajectory_bank` (lines 419–467):**
   Add a branch at the top of `load_random_trajectory_bank` for `getattr(config, "env_family", "lbf") == "smac"`:
   ```python
   def load_random_trajectory_bank(config, path, require_actions=False):
       """Cache uniform joint-policy donor states/actions without disturbing training RNG."""
       path = Path(path)
       if getattr(config, "env_family", "lbf") == "smac":
           from envs import REGISTRY as env_REGISTRY, register_smac
           metadata = {
               "schema": "smac-uniform-avail-pre-action-v1",
               "seed": config.seed,
               "env_name": config.env_name,
               "smac_env": config.smac_env,
               "smac_env_args": config.smac_env_args,
               "episodes": config.n_samples,
               "horizon": config.max_ep_len,
               "n_agents": config.n_agents,
               "action_dim": config.action_dim,
               "obs_dim_flat": config.obs_dim_flat,
           }
           if path.exists():
               saved = json.loads(path.read_text())
               episodes = saved.get("episodes", [])
               if saved.get("metadata") == metadata and len(episodes) == config.n_samples:
                   return episodes
               raise ValueError(f"Incompatible SMAC random trajectory bank: {path}")
           rng = np.random.default_rng(config.seed + 3_000_003)
           np_state, torch_state = np.random.get_state(), torch.random.get_rng_state()
           if config.smac_env == "sc2":
               register_smac()
           env_kwargs = dict(config.smac_env_args)
           env_kwargs["seed"] = config.seed + 3_000_003
           env_kwargs["common_reward"] = True
           env_kwargs["reward_scalarisation"] = "sum"
           env = env_REGISTRY[config.smac_env](**env_kwargs)
           episodes = []
           try:
               for episode in range(config.n_samples):
                   env.reset(seed=config.seed + 3_000_003 + episode)
                   steps = []
                   for _ in range(config.max_ep_len):
                       obs = [np.asarray(o, dtype=np.float32).tolist() for o in env.get_obs()]
                       avail = env.get_avail_actions()
                       actions = []
                       for i in range(config.n_agents):
                           legal = np.flatnonzero(np.asarray(avail[i]))
                           if len(legal) == 0:
                               raise ValueError(f"SMAC agent {i} has no legal actions")
                           actions.append(int(rng.choice(legal)))
                       steps.append({"obs": obs, "actions": actions})
                       _, _, terminated, truncated, _ = env.step(actions)
                       if bool(np.all(terminated)) or bool(np.all(truncated)):
                           break
                   episodes.append(steps)
           finally:
               env.close()
               np.random.set_state(np_state)
               torch.random.set_rng_state(torch_state)
           path.parent.mkdir(parents=True, exist_ok=True)
           temporary = path.with_suffix(".tmp")
           temporary.write_text(json.dumps({"metadata": metadata, "episodes": episodes}))
           temporary.replace(path)
           return episodes
   ```
   *(Keep the existing LBF body of `load_random_trajectory_bank` unchanged right after this `if` block.)*

4. **SMAC random donor trajectory construction in `CreditPipeline.__init__` (lines 524–540):**
   Update the `if self.pipeline in (2, 5) and self.random_bank is not None and not config.terminal_goal_input:` block:
   ```python
        if self.pipeline in (2, 5) and self.random_bank is not None and not config.terminal_goal_input:
            self.random_donor_trajectories = []
            self.random_donor_signatures = []
            if getattr(config, "env_family", "lbf") == "smac":
                zero_obs = np.zeros(config.obs_dim_flat, dtype=np.float32)
                for donor in self.random_bank:
                    per_agent = [[] for _ in range(config.n_agents)]
                    for step in donor:
                        for agent in range(config.n_agents):
                            per_agent[agent].append((
                                np.asarray(step["obs"][agent], dtype=np.float32),
                                int(step["actions"][agent]),
                            ))
                    # Pad post-termination steps up to max_ep_len with dead steps (zero_obs, 0)
                    # so truncating to any factual length T_win reflects post-wipeout death.
                    for _ in range(len(donor), config.max_ep_len):
                        for agent in range(config.n_agents):
                            per_agent[agent].append((zero_obs.copy(), 0))
                    self.random_donor_trajectories.append(per_agent)
                    self.random_donor_signatures.append(
                        np.concatenate(encoder.encode_per_agent(per_agent, config.n_agents, config)))
            else:
                for donor in self.random_bank:
                    per_agent = [[] for _ in range(config.n_agents)]
                    for step in donor:
                        # Food fields do not enter the occupancy encoder; zero food
                        # slots preserve the native observation offsets for players.
                        donor_state = {"food_grid": np.zeros((config.grid_size, config.grid_size)),
                                       "players": step["players"]}
                        donor_obs = observations_from_state(donor_state, config)
                        for agent in range(config.n_agents):
                            per_agent[agent].append((donor_obs[agent], int(step["actions"][agent])))
                    self.random_donor_trajectories.append(per_agent)
                    self.random_donor_signatures.append(
                        np.concatenate(encoder.encode_per_agent(per_agent, config.n_agents, config)))
            self.random_donor_signatures = np.asarray(self.random_donor_signatures, dtype=np.float32)
   ```

5. **`CreditPipeline.target` (lines 557–565):**
   ```python
   def target(self, states, final_state, team_rewards=None, is_win=None):
       if hasattr(self.frozen, "trajectory_score"):
           if is_win is None:
               return self.frozen.trajectory_score(states, team_rewards)
           return self.frozen.trajectory_score(states, team_rewards, is_win=is_win)
       if self.pipeline in (1, 2):
           return (average_pbrs_score(states, self.config) if self.config.average_pbrs_score
                   else terminal_score(final_state, self.config))
       if self.mean_advantage_score:
           return self.frozen.advantage_score(states, team_rewards)
       return self.frozen.score(states)
   ```

6. **`CreditPipeline.process` (lines 579–660):**
   Add `is_win=None` as the last keyword parameter of `process`:
   ```python
   def process(self, ep, trajectories, states, final_state, env_return, running_avg,
               env, initial_snapshot, initial_obs, agents, team_rewards=None,
               episode_score=None, is_win=None):
   ```
   Inside `process`:
   - Pass `is_win=is_win` to `self.target`:
     ```python
     raw_target = (self.target(states, final_state, team_rewards, is_win=is_win)
                   if episode_score is None else float(episode_score))
     ```
   - Use `won = (env_return > 0) if is_win is None else bool(is_win)` for buffer storage, eligibility, and `score_sign`:
     ```python
     won = (env_return > 0) if is_win is None else bool(is_win)
     if store_episode:
         self.buffer.store(trajectories, joint, env_return, is_win=is_win)
         record = (self.buffer.win_buffer if won else self.buffer.loss_buffer)[-1]
         record.states, record.final_state, record.target, record.episode = states, final_state, raw_target, ep
     ```
     and on line 626:
     ```python
     eligible = shaping_eligible(c, env_return, final_state, is_win=is_win)
     ```
     and on lines 652–655:
     ```python
     if hasattr(self.frozen, "trajectory_score"):
         ledger.update(score_type=c.score_kind, return_sign_switch=c.return_sign_switch,
                       score_sign=(-1 if not won else 1) if c.return_sign_switch else
                                  (-1 if c.score_kind == "negative_mean_gae" else 1))
     ```

---

### Stage 3: Environment adapters (`src/maca/env_adapters.py`) and `MACAAdapter`

#### 3.1 Create `src/maca/env_adapters.py`
Create `src/maca/env_adapters.py` with `LBFEnvAdapter` and `SMACEnvAdapter`:

```python
"""Environment-specific validation, state extraction, and encoder construction for MACA."""

import re
import gymnasium as gym
import numpy as np

from .config import MACAConfig, has_limited_sight
from .credit_pipelines import observations_from_state
from .encoders import SMACBehaviourEncoder, StateActionOccupancyEncoder
from .lbf_registration import ensure_lbf_task


class LBFEnvAdapter:
    is_smac = False

    def __init__(self, args, scheme, state_from_observations_fn, state_from_board_fn):
        self._state_from_observations = state_from_observations_fn
        self._state_from_board = state_from_board_fn
        if args.env_args.get("pretrained_wrapper"):
            raise ValueError("MACA currently supports native full-sight LBF through gymma")
        allowed_env = {"key", "time_limit", "pretrained_wrapper", "seed", "global_state"}
        if set(args.env_args) - allowed_env:
            raise ValueError("Additional environment constructor settings are not supported by the MACA donor bank")
        key = args.env_args["key"]
        match = re.fullmatch(r"(?:lbforaging:)?Foraging-(?:\d+s-)?(\d+)x(\d+)-(\d+)p-(\d+)f(?:-coop)?-v3", key)
        if match is None or match[1] != match[2]:
            raise ValueError("MACA requires a square native Foraging v3 task")
        self.key = key
        self.config = c = MACAConfig.from_env_name(key)
        self.limited_sight = has_limited_sight(key)
        c.global_critic_state = bool(args.env_args.get("global_state", False))
        if self.limited_sight and "maca_board" not in scheme:
            raise ValueError("Limited-sight MACA requires training-only maca_board rollout data")
        c.seed, c.gamma = args.seed, args.gamma
        c.max_ep_len = int(args.env_args["time_limit"])
        c.n_agents, c.action_dim, c.batch_size = args.n_agents, args.n_actions, args.batch_size
        if (c.n_agents != int(match[3]) or c.action_dim != 6
                or scheme["obs"]["vshape"] != c.obs_dim_flat
                or scheme["state"]["vshape"] != c.n_agents * c.obs_dim_flat):
            raise ValueError("MACA environment dimensions do not match native LBF observations")

    def configure_donor_bank(self, output_dir):
        c = self.config
        c.random_donor_bank = (str(output_dir / "random_donors.json")
                               if c.counterfactual_mode == "splice" else None)

    def probe_and_make_encoder(self):
        c = self.config
        ensure_lbf_task(self.key)
        env = gym.make(self.key)
        try:
            obs, _ = env.reset(seed=c.seed)
            if not self.limited_sight:
                if env.unwrapped.sight < c.grid_size:
                    raise ValueError("Unspecified limited-sight LBF task")
                self._state_from_observations(obs, c)
        finally:
            env.close()
        return StateActionOccupancyEncoder(c.grid_size, c.action_dim)

    def extract_episode(self, batch, b, count):
        c = self.config
        obs = batch["obs"][b, :count].detach().cpu().numpy()
        critic_state = batch["state"][b, :count].detach().cpu().numpy()
        if not (self.limited_sight and c.global_critic_state) and not np.array_equal(
                critic_state, obs.reshape(count, -1)):
            raise ValueError("MACA critic expects concatenated native observations as global state")
        if self.limited_sight:
            boards = batch["maca_board"][b, :count].detach().cpu().numpy()
            states = [self._state_from_board(board, o, c) for board, o in zip(boards, obs)]
            occupancy_obs = np.asarray([observations_from_state(state, c) for state in states])
            if c.global_critic_state:
                if not np.array_equal(critic_state, occupancy_obs.reshape(count, -1)):
                    raise ValueError("Global critic state does not match the privileged board")
                for state in states:
                    del state["critic_obs"]
        else:
            states = [self._state_from_observations(o, c) for o in obs]
            occupancy_obs = obs
        return states, occupancy_obs, None


class SMACEnvAdapter:
    is_smac = True
    limited_sight = False

    def __init__(self, args, scheme):
        map_name = args.env_args.get("map_name")
        if not map_name or not isinstance(map_name, str):
            raise ValueError("SMAC MACA requires a string env_args.map_name")
        if "battle_won" not in scheme:
            raise ValueError("SMAC MACA requires battle_won in the episode scheme")
        max_ep_len = int(getattr(args, "episode_limit", 0) or args.env_args.get("time_limit", 0))
        if max_ep_len < 1:
            raise ValueError("SMAC MACA requires a positive episode_limit or env_args.time_limit")
        obs_dim = int(scheme["obs"]["vshape"])
        state_dim = int(scheme["state"]["vshape"])
        if args.n_agents < 2 or args.n_actions <= 6 or obs_dim < 1 or state_dim < 1:
            raise ValueError("Invalid SMAC MACA agent, action, observation, or state dimensions")
        if args.maca.get("occupancy_level_input") is not None:
            raise ValueError("SMAC MACA does not support LBF occupancy_level_input")
        self.config = c = MACAConfig.from_smac(
            smac_env=args.env,
            smac_env_args=dict(args.env_args),
            n_agents=args.n_agents,
            action_dim=args.n_actions,
            obs_dim_flat=obs_dim,
            state_dim=state_dim,
            max_ep_len=max_ep_len,
        )
        c.seed, c.gamma, c.batch_size = args.seed, args.gamma, args.batch_size

    def validate_post_config(self):
        c = self.config
        if c.counterfactual_mode != "splice":
            raise ValueError("SMAC MACA only supports counterfactual_mode='splice'")
        if c.shape_nonperfect:
            raise ValueError("SMAC MACA does not support LBF shape_nonperfect")

    def configure_donor_bank(self, output_dir):
        c = self.config
        c.random_donor_bank = (str(output_dir / "random_donors.json")
                               if c.counterfactual_mode == "splice" else None)

    def probe_and_make_encoder(self):
        c = self.config
        return SMACBehaviourEncoder(c.obs_dim_flat, c.action_dim)

    def extract_episode(self, batch, b, count):
        c = self.config
        obs = batch["obs"][b, :count].detach().cpu().numpy()
        critic_state = batch["state"][b, :count].detach().cpu().numpy()
        if obs.shape != (count, c.n_agents, c.obs_dim_flat) or not np.isfinite(obs).all():
            raise ValueError("Invalid or nonfinite SMAC observations")
        if critic_state.shape != (count, c.state_dim) or not np.isfinite(critic_state).all():
            raise ValueError("Invalid or nonfinite SMAC global state")
        states = [{"critic_state": critic_state[t].copy()} for t in range(count)]
        won = bool(int(batch["battle_won"][b, 0].item()))
        return states, obs, won
```

#### 3.2 Update `src/modules/maca_adapter.py`
Make these exact changes in `src/modules/maca_adapter.py`:

1. **Import `LBFEnvAdapter` and `SMACEnvAdapter`:**
   ```python
   from maca.env_adapters import LBFEnvAdapter, SMACEnvAdapter
   ```

2. **Update `EPyMARLScorer.trajectory_score` and `EPyMARLScorer.values` (lines 103–142):**
   ```python
       def trajectory_score(self, states, team_rewards, is_win=None):
           """Score in critic units; optional sign decisions use raw returns or win outcome."""
           won = (float(np.sum(team_rewards)) > 0) if is_win is None else bool(is_win)
           if self.config.score_kind in {"initial_td_mean", "cumulative_value_mean"}:
               if team_rewards is None:
                   raise ValueError("Value/reward scoring requires the environment reward sequence")
               rewards = (np.asarray(team_rewards, dtype=np.float64) - self.reward_mean) / self.reward_std
               values = self.values(states)
               value = (cumulative_value_mean_score(values, rewards)
                        if self.config.score_kind == "cumulative_value_mean"
                        else initial_td_mean_score(values, rewards, self.config.gamma))
               return -value if self.config.return_sign_switch and not won else value
           if self.config.score_kind == "mean_value":
               value = float(np.mean(self.values(states)))
               if self.config.return_sign_switch and not won:
                   value = -value
               return value
           value = self.advantage_score(states, team_rewards)
           if self.config.return_sign_switch and won:
               value = -value
           return value

       def values(self, states):
           if getattr(self.config, "env_family", "lbf") == "smac":
               critic_states = np.asarray([state["critic_state"] for state in states], dtype=np.float32)
               device = next(iter(self.critic.parameters())).device
               values_batch = EpisodeBatch(
                   {"state": {"vshape": self.config.state_dim}},
                   {}, 1, len(states), device=device,
               )
               values_batch.update({"state": torch.as_tensor(
                   critic_states.reshape(1, len(states), self.config.state_dim), device=device,
               )})
               with torch.no_grad():
                   values = self.critic(values_batch)[0, :, :, 0].mean(dim=-1)
               return values.cpu().numpy()
           if (has_limited_sight(self.config.env_name) and not self.config.global_critic_state
                   and any("critic_obs" not in state for state in states)):
               raise ValueError("Limited-sight critic scoring requires recorded observations")
           observations = np.asarray([
               state["critic_obs"] if "critic_obs" in state else observations_from_state(state, self.config)
               for state in states
           ], dtype=np.float32)
           device = next(iter(self.critic.parameters())).device
           values_batch = EpisodeBatch(
               {"state": {"vshape": self.config.n_agents * self.config.obs_dim_flat}},
               {}, 1, len(states), device=device,
           )
           values_batch.update({"state": torch.as_tensor(
               observations.reshape(1, len(states), -1), device=device,
           )})
           with torch.no_grad():
               values = self.critic(values_batch)[0, :, :, 0].mean(dim=-1)
           return values.cpu().numpy()
   ```

3. **Update `MACAAdapter._configure_algorithm` and `MACAAdapter.__init__` (lines 172–291):**
   - In `_configure_algorithm`:
     ```python
     def _configure_algorithm(self, c, args):
         c.online_critic_score = c.mean_advantage_score = c.gae_advantage_score = True
         c.online_critic_score = not bool(args.maca.get("teacher_checkpoint"))
         c.negate_mean_advantage_score = c.occupancy_goal_input = True
         c.occupancy_level_input = (args.env == "gymma")
         c.centralized_critic, c.shared_critic = True, args.critic_type == "cv_critic"
     ```
   - In `__init__`, replace lines 189–209 with the `env_adapter` dispatch:
     ```python
         if args.env == "gymma":
             self.env_adapter = LBFEnvAdapter(args, scheme, state_from_observations, state_from_board)
         elif args.env in {"sc2", "smaclite"}:
             self.env_adapter = SMACEnvAdapter(args, scheme)
         else:
             raise ValueError("MACA currently supports native full-sight LBF through gymma or SMAC/SMAClite")
         self.is_smac = self.env_adapter.is_smac
         self.config = c = self.env_adapter.config
         self.limited_sight = self.env_adapter.limited_sight
     ```
   - After `c.return_sign_switch` validation (around line 231), call:
     ```python
         if self.is_smac:
             self.env_adapter.validate_post_config()
         elif c.return_sign_switch and not c.shape_nonperfect:
             raise ValueError("return_sign_switch requires shape_nonperfect=True")
     ```
   - Replace lines 254–278 (`c.random_donor_bank = ...` and the `with self.isolated_rng():` probe/encoder block) with:
     ```python
         self.env_adapter.configure_donor_bank(self.output)
         self.logger = logger
         self.episodes = 0
         self.returns = deque(maxlen=100)
         if self.is_smac:
             self.wins = deque(maxlen=100)
         self.last_ledgers = []
         self.rng = (
             np.random.RandomState(args.seed + 4_000_003).get_state(),
             torch.Generator().manual_seed(args.seed + 4_000_003).get_state(),
             random.Random(args.seed + 4_000_003).getstate(),
         )
         with self.isolated_rng():
             encoder = self.env_adapter.probe_and_make_encoder()
             reducer = TrajectoryReturnRegressor(
                 encoder.joint_dim(c.n_agents) + occupancy_goal_context_dim(c),
                 lr=c.mixer_lr, epochs=c.mixer_epochs, batch_size=c.mixer_batch_size, seed=c.seed,
             ) if c.counterfactual_mode == "splice" else None
     ```

4. **Update `_write_manifest` (lines 314–317):**
   Make optional environment packages safe to query:
   ```python
         versions = {}
         for name in ("torch", "numpy", "gymnasium", "lbforaging", "smac", "smaclite", "pysc2", "scikit-learn", "sacred"):
             try:
                 versions[name] = importlib.metadata.version(name)
             except importlib.metadata.PackageNotFoundError:
                 if name in ("torch", "numpy", "gymnasium", "scikit-learn", "sacred"):
                     raise
   ```

5. **Update `MACAAdapter.prepare` (lines 387–438):**
   Use `self.env_adapter.extract_episode` and SMAC win-rate gating / return-std scaling:
   ```python
                 actions = batch["actions"][b, :length, :, 0].detach().cpu().numpy()
                 if (actions < 0).any() or (actions >= c.action_dim).any():
                     raise ValueError("Invalid requested LBF action")
                 states, occupancy_obs, won = self.env_adapter.extract_episode(batch, b, count)
                 trajectories = [[(occupancy_obs[t, i].copy(), int(actions[t, i])) for t in range(length)]
                                 for i in range(c.n_agents)]
                 rewards = batch["reward"][b, :length, 0].detach().cpu().numpy()
                 if not np.isfinite(rewards).all():
                     raise ValueError("MACA received nonfinite environment rewards")
                 env_return = float(rewards.sum())
                 self.returns.append(env_return)
                 running_avg = float(np.mean(self.returns))
                 if self.is_smac:
                     self.wins.append(float(won))
                     gating_avg = float(np.mean(self.wins))
                     return_std = float(np.std(self.returns)) if len(self.returns) >= 2 else 0.0
                     return_scale = return_std if return_std > 1e-8 else 1.0
                     extra_process_kwargs = {"is_win": won}
                 else:
                     gating_avg = running_avg
                     return_scale = 1.0
                     extra_process_kwargs = {}
                 credit, ledger = self.pipeline.process(
                     self.episodes, trajectories, states[:-1], states[-1], env_return,
                     gating_avg, None, None, None, self.policy_mac, team_rewards=rewards,
                     **extra_process_kwargs,
                 )
                 fraction = (float(gating_avg > c.beta_threshold) if c.beta_ramp == 0 else
                             float(np.clip((gating_avg - c.beta_threshold) / c.beta_ramp, 0, 1)))
                 weight = c.beta * fraction * return_scale
                 for i in range(c.n_agents):
                     agent_rewards = self.pipeline.shaper.spread_reward(
                         rewards, float(credit[i]), mode="uniform", dynamic_beta=weight,
                     )
                     shaped[b, :length, i] = torch.as_tensor(agent_rewards, device=shaped.device)
                 ledger.update(
                     t_env=t_env, episode_length=length, env_return=env_return,
                     running_return=running_avg, effective_weight=weight,
                     applied_credit=(np.asarray(credit) * weight).tolist(),
                     reward_mean=self.pipeline.frozen.reward_mean,
                     reward_std=self.pipeline.frozen.reward_std,
                     **({"battle_won": bool(won), "running_win_rate": gating_avg, "return_scale": return_scale}
                        if self.is_smac else {}),
                 )
   ```

6. **Update `state_dict` and `load_state_dict` (lines 456–491):**
   Only include `"wins"` in `state_dict` when `self.is_smac` is `True`:
   ```python
         result = copy.deepcopy({
             "version": 1,
             "standardise_rewards": self.standardise_rewards,
             "reward_standardization": self.reward_standardization,
             "reward_moments": (self.pipeline.frozen.reward_mean, self.pipeline.frozen.reward_std),
             "config": {k: v for k, v in vars(self.config).items() if k != "random_donor_bank"},
             "episodes": self.episodes, "returns": list(self.returns), "rng": self.rng,
             "pipeline": {k: v for k, v in vars(self.pipeline).items() if k not in excluded},
             "buffer": self.pipeline.buffer, "shaper": vars(self.pipeline.shaper),
             "density": vars(self.pipeline.density),
             "mixer": self.pipeline.reducer.net.state_dict() if self.pipeline.mixer else None,
             "mixer_rng": self.pipeline.reducer._generator.get_state() if self.pipeline.mixer else None,
         })
         if self.is_smac:
             result["wins"] = list(self.wins)
         return result
   ```
   And in `load_state_dict`:
   ```python
         if self.is_smac:
             self.wins = deque(state.get("wins", []), maxlen=100)
   ```

---

### Stage 4: MAPPO SMAC config and unit/integration tests

#### 4.1 Create `src/config/algs/maca_mappo_smac.yaml`
Matches stock `mappo.yaml` settings with `maca_ppo_learner`:

```yaml
# Stock shared MAPPO settings for SMAC/SMAClite, augmented with online random-donor MACA.
action_selector: "soft_policies"
mask_before_softmax: True
runner: "parallel"
buffer_size: 10
batch_size_run: 10
batch_size: 10
target_update_interval_or_tau: 0.01
lr: 0.0003
hidden_dim: 128
obs_agent_id: True
obs_last_action: False
obs_individual_obs: False
agent_output_type: "pi_logits"
learner: "maca_ppo_learner"
entropy_coef: 0.001
use_rnn: True
standardise_returns: False
standardise_rewards: True
q_nstep: 5
critic_type: "cv_critic"
epochs: 4
eps_clip: 0.2
name: "maca_mappo_smac"
t_max: 20050000
maca:
  teacher_checkpoint: ""
  counterfactual_mode: splice
  true_cf_samples: 3
  score_kind: negative_mean_gae
  return_sign_switch: False
  reward_standardization: environment
  beta: 0.1
  beta_threshold: -0.01
  beta_ramp: 0.35
  ppo_gae_lambda: 0.95
  n_samples: 16
  fit_freq: 100
  mixer_epochs: 20
  warmup_episodes: 0
  shape_wins: False
  shape_nonperfect: False
  intrinsic_signal: cf_credit
  occupancy_level_input: null
```

#### 4.2 Create `tests/test_smac_maca.py`
Write unit and integration tests covering:
1. `SMACBehaviourEncoder`:
   - Dead agent (`action == 0`, all-zero `obs`) produces zero `mean_obs`, `alive_fraction == 0.0`, `final_alive == 0.0`, and `action_hist[0] == 1.0`.
   - Variable episode lengths normalize `action_hist` and `alive_fraction` to `[0, 1]` with fixed output length `action_dim + 2 * obs_dim_flat + 2`.
2. `MACAPPOLearner` on `smaclite` (`2s3z`):
   - `extend_scheme` adds `battle_won`.
   - `EpisodeRunner` and `ParallelRunner` populate `batch["battle_won"]`.
   - `MACAAdapter` generates and caches `random_donors.json` with legal actions (`donor_source == "uniform_random_bank"`), and pads wiped-out donor trajectories to `max_ep_len` with dead steps `(zeros, 0)` in memory.
   - `adapter.prepare` routes `battle_won=1` episodes to `win_buffer` (ineligible when `shape_wins=False`) and `battle_won=0` episodes to `loss_buffer` (eligible even when `env_return > 0`).
   - After 50 episodes, the regressor fits (`fit_version > 0`), `donor_source == "uniform_random_bank"`, `scored` is `True` on losing episodes, `applied_credit` is finite and non-zero, and `save_models` / `load_models` round-trips identically.
3. Config parity:
   - `maca_mappo_smac.yaml` matches `mappo.yaml` on all non-MACA keys.

#### 4.3 Verification gate
Run all existing LBF tests and the new SMAC MACA tests:

```bash
pytest -q tests/test_smac_maca.py tests/test_maca_integration.py tests/test_maca_partial.py tests/test_qmix_lbf.py tests/test_credit_signal_ablation.py tests/test_smac_baselines.py tests/test_smac_benchmark.py
```

All tests must pass with zero regressions before launching any training run.
