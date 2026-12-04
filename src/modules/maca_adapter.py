"""Online random-donor MACA credit with separate board and critic inputs."""

from collections import deque
from contextlib import contextmanager
import copy
import importlib.metadata
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import gymnasium as gym
import numpy as np
import torch

from components.episode_buffer import EpisodeBatch
from maca.config import MACAConfig, has_limited_sight
from maca.credit_pipelines import (
    CreditPipeline, FrozenPPOScorer, TotalEpisodeBuffer, observations_from_state,
    occupancy_goal_context_dim, initial_td_mean_score, cumulative_value_mean_score,
)
from maca.density import PassthroughDensityEstimator
from maca.encoders import StateActionOccupancyEncoder
from maca.env_adapters import LBFEnvAdapter, SMACEnvAdapter, OvercookedEnvAdapter
from maca.reducers import TrajectoryReturnRegressor
from maca.shaper import CounterfactualRewardShaper
from maca.trajectory_logging import to_jsonable
from maca.lbf_registration import ensure_lbf_task


def state_from_board(board, observations, config):
    """Decode privileged rollout data while retaining the critic's actual input."""
    board = np.asarray(board, dtype=np.float32)
    n_cells = config.grid_size ** 2
    if (board.shape != (n_cells + 3 * config.n_agents,) or not np.isfinite(board).all()
            or not np.equal(board, np.round(board)).all()):
        raise ValueError("Invalid MACA global board data")
    grid = board[:n_cells].reshape(config.grid_size, config.grid_size).astype(np.int32)
    players = board[n_cells:].reshape(config.n_agents, 3).astype(int)
    if ((grid < 0).any() or np.count_nonzero(grid) > config.n_food
            or (players[:, :2] < 0).any() or (players[:, :2] >= config.grid_size).any()
            or (players[:, 2] <= 0).any()):
        raise ValueError("Invalid MACA global board entities")
    obs = np.asarray(observations, dtype=np.float32)
    if obs.shape != (config.n_agents, config.obs_dim_flat) or not np.isfinite(obs).all():
        raise ValueError("Invalid MACA recorded critic observations")
    return {"food_grid": grid, "players": [
        {"position": [int(y), int(x)], "level": int(level)} for y, x, level in players
    ], "critic_obs": obs.copy()}


def state_from_observations(observations, config):
    """Reconstruct the public board; reject partial or reordered observations."""
    obs = np.asarray(observations, dtype=np.float32)
    if obs.shape != (config.n_agents, config.obs_dim_flat) or not np.isfinite(obs).all():
        raise ValueError("MACA needs finite native flat full-sight LBF observations")
    if not np.equal(obs, np.round(obs)).all():
        raise ValueError("MACA needs unnormalized native LBF coordinates and levels")
    foods = obs[0, :3 * config.n_food].reshape(-1, 3)
    grid = np.zeros((config.grid_size, config.grid_size), dtype=np.int32)
    for row, col, level in foods.astype(int):
        if (row, col, level) == (-1, -1, 0):
            continue
        if not (0 <= row < config.grid_size and 0 <= col < config.grid_size and level > 0):
            raise ValueError("Invalid food slot in LBF observation")
        if grid[row, col]:
            raise ValueError("Duplicate food in LBF observation")
        grid[row, col] = level
    players = []
    for agent in range(config.n_agents):
        row, col, level = obs[agent, 3 * config.n_food:3 * config.n_food + 3].astype(int)
        if not (0 <= row < config.grid_size and 0 <= col < config.grid_size and level > 0):
            raise ValueError("MACA requires full-sight observations of every player")
        players.append({"position": [int(row), int(col)], "level": int(level)})
    # Native LBF can overlap players after a blocked movement chain. Preserve
    # that observed board exactly; no-replay splice does not require a reset.
    state = {"food_grid": grid, "players": players}
    if not np.array_equal(np.asarray(observations_from_state(state, config)), obs):
        raise ValueError("Observation does not match native full-sight LBF ordering")
    return state


class EPyMARLScorer(FrozenPPOScorer):
    """Reuse MACA score formulas, with values supplied by the live EPyMARL critic."""

    def __init__(self, critic, config):
        self.critic, self.config = critic, config
        self.reward_mean, self.reward_std = 0.0, 1.0

    def set_reward_normalization(self, mean, std):
        """Freeze the teacher reward transform for this batch."""
        if not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError("MACA needs finite reward moments and a positive standard deviation")
        self.reward_mean, self.reward_std = float(mean), float(std)

    def advantage_score(self, states, team_rewards, bootstrap_state=None):
        if team_rewards is None:
            raise ValueError("MACA teacher requires the environment reward sequence")
        rewards = (np.asarray(team_rewards, dtype=np.float64) - self.reward_mean) / self.reward_std
        return super().advantage_score(states, rewards, bootstrap_state=bootstrap_state)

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
        if getattr(self.config, "env_family", "lbf") in ("smac", "overcooked"):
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


# Opt-in ablation keys declared in the YAML; at these values they are dropped so
# default runs see exactly the historical settings (see modules.maca_signal_adapter).
DEFAULT_ABLATION_SETTINGS = {
    "intrinsic_signal": "cf_credit",
    "occupancy_level_input": None,
    "mixer_type": "mlp",
}


def without_default_ablation_settings(maca):
    return {k: v for k, v in maca.items()
            if not (k in DEFAULT_ABLATION_SETTINGS and v == DEFAULT_ABLATION_SETTINGS[k])}


class MACAAdapter:
    options = {
        "teacher_checkpoint",
        "beta", "beta_threshold", "beta_ramp", "fit_freq", "mixer_epochs",
        "mixer_batch_size", "n_samples", "buffer_capacity", "warmup_episodes",
        "shape_wins", "shape_nonperfect", "ppo_gae_lambda", "reward_standardization",
        "counterfactual_mode", "score_kind", "return_sign_switch", "true_cf_samples",
        "mixer_type",
    }

    def _validate_algorithm(self, args):
        if (args.critic_type not in {"cv_critic", "cv_critic_ns"}
                or args.mac not in {"basic_mac", "non_shared_mac"}
                or args.obs_last_action or args.obs_individual_obs):
            raise ValueError("MACA supports state-only centralized MAPPO critics and basic/non-shared actors")
        if not (args.buffer_size == args.batch_size == args.batch_size_run):
            raise ValueError("MACA requires buffer_size=batch_size=batch_size_run for fresh episode batches")

    def _configure_algorithm(self, c, args):
        c.online_critic_score = c.mean_advantage_score = c.gae_advantage_score = True
        c.online_critic_score = not bool(args.maca.get("teacher_checkpoint"))
        c.negate_mean_advantage_score = c.occupancy_goal_input = True
        c.occupancy_level_input = (args.env == "gymma")
        c.centralized_critic, c.shared_critic = True, args.critic_type == "cv_critic"

    def _make_scorer(self, critic, config):
        return EPyMARLScorer(critic, config)

    def __init__(self, args, scheme, critic, logger, policy_mac=None):
        args.maca = without_default_ablation_settings(args.maca)
        if not args.common_reward or args.reward_scalarisation != "sum":
            raise ValueError("MACA requires common_reward=True and reward_scalarisation=sum")
        if args.standardise_returns:
            raise ValueError("MACA currently requires standardise_returns=False")
        self._validate_algorithm(args)
        if args.env == "gymma":
            self.env_adapter = LBFEnvAdapter(args, scheme, state_from_observations, state_from_board)
        elif args.env in {"sc2", "sc2v2", "smaclite"}:
            self.env_adapter = SMACEnvAdapter(args, scheme)
        elif args.env in {"overcooked", "Overcooked-episodic"}:
            self.env_adapter = OvercookedEnvAdapter(args, scheme)
        else:
            raise ValueError("MACA currently supports native full-sight LBF, SMAC/SMAClite, or Overcooked")
        self.is_smac = self.env_adapter.is_smac
        self.config = c = self.env_adapter.config
        self.limited_sight = self.env_adapter.limited_sight
        allowed = self.options
        if set(args.maca) - allowed:
            raise ValueError(f"Unknown MACA settings: {sorted(set(args.maca) - allowed)}")
        for name, value in args.maca.items():
            if name != "reward_standardization":
                setattr(c, name, value)
        c.shape_wins = bool(args.maca.get("shape_wins", False))
        if not isinstance(c.shape_nonperfect, bool):
            raise ValueError("shape_nonperfect must be a boolean")
        if c.shape_nonperfect and c.shape_wins:
            raise ValueError("Choose shape_nonperfect or shape_wins, not both")
        if c.counterfactual_mode not in {"splice", "true"}:
            raise ValueError("counterfactual_mode must be splice or true")
        mixer_type = getattr(c, "mixer_type", "mlp")
        if mixer_type not in {"mlp", "linear"}:
            raise ValueError("maca.mixer_type must be mlp or linear")
        if mixer_type != "mlp" and c.counterfactual_mode != "splice":
            raise ValueError("maca.mixer_type requires counterfactual_mode=splice")
        if self.limited_sight and c.counterfactual_mode != "splice":
            raise ValueError("Limited-sight MACA currently supports splice-mixer mode only")
        if c.score_kind not in {"negative_mean_gae", "mean_value", "initial_td_mean", "cumulative_value_mean"}:
            raise ValueError("score_kind must be negative_mean_gae, mean_value, initial_td_mean or cumulative_value_mean")
        if not isinstance(c.return_sign_switch, bool):
            raise ValueError("return_sign_switch must be a boolean")
        if self.is_smac or args.env in {"overcooked", "Overcooked-episodic"}:
            self.env_adapter.validate_post_config()
        elif c.return_sign_switch and not c.shape_nonperfect:
            raise ValueError("return_sign_switch requires shape_nonperfect=True")
        if c.counterfactual_mode == "true" and (policy_mac is None or args.mac != "basic_mac"
                                                or args.action_selector != "soft_policies"):
            raise ValueError("True CF requires a shared basic_mac with soft_policies")
        self.policy_mac = policy_mac
        for name in ("fit_freq", "mixer_epochs", "mixer_batch_size", "n_samples", "buffer_capacity",
                     "true_cf_samples"):
            value = getattr(c, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"MACA {name} must be a positive integer")
        if c.mixer_batch_size < 2 or c.buffer_capacity < 50:
            raise ValueError("MACA needs mixer_batch_size>=2 and buffer_capacity>=50")
        if (not np.isfinite([c.beta, c.beta_threshold, c.beta_ramp, c.ppo_gae_lambda]).all()
                or c.beta < 0 or c.beta_ramp < 0 or not 0 <= c.ppo_gae_lambda <= 1
                or c.warmup_episodes < 0 or c.max_ep_len < 1):
            raise ValueError("Invalid MACA reward schedule or teacher GAE settings")
        c.pipeline = 3 if c.counterfactual_mode == "true" else 5
        c.encoder_type, c.reducer_type = "occupancy", "trajectory_return"
        c.baseline_mode, c.beta_mode, c.r_int_injection = "multi_sample", "dynamic", "uniform"
        self._configure_algorithm(c, args)
        self.standardise_rewards = args.standardise_rewards
        self.reward_standardization = args.maca.get("reward_standardization", "environment")
        self.output = Path(args.local_results_path) / "maca" / args.unique_token
        self.output.mkdir(parents=True, exist_ok=True)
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
                mixer_type=mixer_type,
            ) if c.counterfactual_mode == "splice" else None
            self.pipeline = CreditPipeline(
                c, encoder, reducer, PassthroughDensityEstimator(),
                CounterfactualRewardShaper(
                    baseline_mode=c.baseline_mode, per_agent_dim=encoder.per_agent_dim,
                    n_agents=c.n_agents, clip_val=None, n_samples=c.n_samples,
                ),
                TotalEpisodeBuffer(buffer_capacity=c.buffer_capacity),
                scorer=self._make_scorer(critic, c),
            )
        self._write_manifest(args)

    @contextmanager
    def isolated_rng(self):
        policy_rng = (np.random.get_state(), torch.random.get_rng_state(), random.getstate())
        np.random.set_state(self.rng[0])
        torch.random.set_rng_state(self.rng[1])
        random.setstate(self.rng[2])
        try:
            yield
        finally:
            self.rng = (np.random.get_state(), torch.random.get_rng_state(), random.getstate())
            np.random.set_state(policy_rng[0])
            torch.random.set_rng_state(policy_rng[1])
            random.setstate(policy_rng[2])

    def _write_manifest(self, args):
        repo = Path(__file__).resolve().parents[2]
        def git(*command):
            try:
                return subprocess.check_output(["git", "-C", str(repo), *command], text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                return None
        versions = {}
        for name in ("torch", "numpy", "gymnasium", "lbforaging", "smac", "smacv2", "smaclite", "pysc2", "scikit-learn", "sacred"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                if name in ("torch", "numpy", "gymnasium", "scikit-learn", "sacred"):
                    raise
        manifest = {
            **self._manifest_details(args),
            "python": sys.version,
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "versions": versions, "device": args.device, "config": vars(args),
            "maca_config": vars(self.config),
        }
        (self.output / "manifest.json").write_text(json.dumps(to_jsonable(manifest), indent=2) + "\n")

    def _manifest_details(self, args):
        details = {
            "board_source": "privileged_rollout_channel" if self.limited_sight else "full_sight_observations",
            "critic_input_source": ("recorded_observations" if self.limited_sight and not self.config.global_critic_state
                                    else "reconstructed_full_sight_observations"),
            "variant": ("frozen_native_true_cf" if args.maca.get("teacher_checkpoint")
                        else "online_native_true_cf" if self.config.counterfactual_mode == "true"
                        else "online_random_donor_splice"), "policy_advantages": "epymarl_nstep",
            "signature_schema": ("occupancy_food_coordinates_levels_v2" if self.pipeline.mixer
                                 else "native_joint_states_no_mixer"),
            **({"mixer_type": self.config.mixer_type}
               if getattr(self.config, "mixer_type", "mlp") != "mlp" else {}),
            "signature_context_dim": occupancy_goal_context_dim(self.config) if self.pipeline.mixer else 0,
            "counterfactual_levels": ("factual_agent_and_initial_food_levels_fixed" if self.pipeline.mixer
                                      else "native_dynamics_from_factual_initial_board"),
            "shaping_eligibility": ("return_below_one_and_food_remaining" if self.config.shape_nonperfect
                                    else "all_episodes" if self.config.shape_wins else "nonpositive_return"),
            "teacher_score": ("negative_mean_gae_without_advantage_standardization"
                              if self.config.score_kind == "negative_mean_gae" and not self.config.return_sign_switch
                              else self.config.score_kind + ("_negative_at_zero_positive_above_zero"
                                                             if self.config.return_sign_switch else "")),
            **({"teacher_score_formula": "(V(s0) + sum_t(r_scaled[t] + gamma*V(s[t+1]))) / (T+1)",
                "teacher_terminal_value": 0.0,
                "teacher_boundary": "native terminal or configured finite episode horizon"}
               if self.config.score_kind == "initial_td_mean" else {}),
            **({"teacher_score_formula": "mean_t(V(s[t]) + sum_{k<t} r_scaled[k])",
                "teacher_reward_prefix": "strictly before current pre-action state; zero at s0",
                "teacher_terminal_state": "excluded from pre-action average",
                "teacher_discount": "none in cumulative prefix"}
               if self.config.score_kind == "cumulative_value_mean" else {}),
            "sign_condition": "each_scored_trajectory_raw_return",
            "true_cf": ({"rollouts_per_agent": self.config.true_cf_samples,
                         "ego_policy": ("uniform_available_actions" if self.is_smac else "uniform_all_six_actions"),
                         "teammates": "reactive_current_stochastic_policy", "mixer": False,
                         "horizon": "native_terminal_or_configured_limit",
                         "initial_board": ("native_episode_reset" if self.is_smac else "factual")}
                        if self.config.counterfactual_mode == "true" else None),
            "teacher_reward_units": (
                "environment_rewards_in_previous_shaped_reward_units" if self.reward_standardization == "shaped"
                else "standardized_environment_rewards" if args.standardise_rewards else "raw_environment_rewards"),
            "teacher_moments_timing": "previous_batch" if self.reward_standardization == "shaped" else "current_batch",
            "policy_shaping": (
                "raw_individual_credit_then_pooled_shaped_reward_transform" if self.reward_standardization == "shaped"
                else "add_individual_credit_in_raw_units_then_apply_environment_reward_transform"),
            "reward_moments_source": (
                "shaped_rewards_pooled_over_agents_and_valid_transitions_once_per_ppo_batch"
                if self.reward_standardization == "shaped" else "environment_rewards_only_once_per_ppo_batch"),
        }
        if args.env in {"overcooked", "Overcooked-episodic"}:
            details.update(
                board_source="featurized_agent_observations",
                critic_input_source="recorded_concatenated_agent_observations",
                signature_schema="action_histogram_mean_and_final_observation_v1",
                counterfactual_levels="not_applicable_to_overcooked",
                shaping_eligibility=("all_episodes" if self.config.shape_wins else
                                     "quota_not_reached" if args.env == "Overcooked-episodic" else
                                     "nonpositive_environment_return"),
            )
        return details

    def prepare(self, batch, t_env):
        c = self.config
        shaped = torch.zeros(
            (batch.batch_size, batch.max_seq_length - 1, c.n_agents),
            dtype=batch["reward"].dtype, device=batch["reward"].device,
        )
        ledgers = []
        with self.isolated_rng():
            for b in range(batch.batch_size):
                filled = batch["filled"][b, :, 0].detach().cpu().numpy()
                count = int(filled.sum())
                if count < 2 or not np.array_equal(filled, np.r_[np.ones(count), np.zeros(len(filled) - count)]):
                    raise ValueError("MACA requires complete contiguous episodes and their final observation")
                length = count - 1
                if length > c.max_ep_len or bool(batch["terminated"][b, :length - 1].any()):
                    raise ValueError("MACA received an invalid episode boundary")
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
                    extra_process_kwargs = ({"is_win": won} if getattr(c, "smac_env", None) == "Overcooked-episodic" else {})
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
                ledgers.append(ledger)
                self.episodes += 1
            self.pipeline.finish_score_batch()
        if not torch.isfinite(shaped).all():
            raise ValueError("MACA produced nonfinite shaped rewards")
        self.last_ledgers = ledgers
        with (self.output / "credit_episodes.jsonl").open("a") as stream:
            stream.writelines(json.dumps(to_jsonable(row)) + "\n" for row in ledgers)
        for name, value in {
            "episodes": self.episodes, "fit_version": self.pipeline.fit_version,
            "scored_fraction": np.mean([r["scored"] for r in ledgers]),
            "effective_beta": np.mean([r["effective_weight"] for r in ledgers]),
        }.items():
            self.logger.log_stat("maca/" + name, float(value), t_env)
        for agent in range(c.n_agents):
            self.logger.log_stat(f"maca/applied_credit_agent_{agent}", float(np.mean([
                r["applied_credit"][agent] for r in ledgers
            ])), t_env)
        return shaped

    def state_dict(self):
        excluded = {"config", "frozen", "encoder", "reducer", "density", "shaper", "buffer"}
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

    def load_state_dict(self, state):
        expected = {k: v for k, v in vars(self.config).items() if k != "random_donor_bank"}
        recorded = {"occupancy_level_input": False, "shape_nonperfect": False,
                    "counterfactual_mode": "splice", "score_kind": "negative_mean_gae",
                    "return_sign_switch": False, "true_cf_samples": 3, **state["config"]}
        if (state["version"] != 1 or recorded != expected
                or state.get("standardise_rewards", False) != self.standardise_rewards
                or state.get("reward_standardization", "environment") != self.reward_standardization):
            raise ValueError("MACA checkpoint configuration does not match this run")
        state = copy.deepcopy(state)
        self.episodes, self.rng = state["episodes"], state["rng"]
        self.returns = deque(state["returns"], maxlen=100)
        if self.is_smac:
            self.wins = deque(state.get("wins", []), maxlen=100)
        self.pipeline.__dict__.update(state["pipeline"])
        self.pipeline.buffer = state["buffer"]
        self.pipeline.shaper.__dict__.update(state["shaper"])
        self.pipeline.density.__dict__.update(state["density"])
        if self.pipeline.mixer:
            self.pipeline.reducer.net.load_state_dict(state["mixer"])
            self.pipeline.reducer._generator.set_state(state["mixer_rng"])
        self.pipeline.frozen.set_reward_normalization(*state.get("reward_moments", (0.0, 1.0)))
