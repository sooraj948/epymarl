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
        if c.counterfactual_mode not in {"splice", "true"}:
            raise ValueError("SMAC MACA only supports counterfactual_mode='splice' or 'true'")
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



class OvercookedEnvAdapter(SMACEnvAdapter):
    """Vector trajectory path with Overcooked reward and horizon semantics."""

    is_smac = False

    def __init__(self, args, scheme):
        from envs.overcooked_ai_py.static import LAYOUTS_DIR
        from pathlib import Path

        key = args.env_args.get("key")
        if key not in {path.stem for path in Path(LAYOUTS_DIR).glob("*.layout")}:
            raise ValueError("MACA requires a valid Overcooked layout")
        if args.env_args.get("reward_type", "sparse") not in {"sparse", "shaped", "delivery_shaped"}:
            raise ValueError("MACA requires sparse, shaped, or delivery_shaped Overcooked reward")
        if args.maca.get("occupancy_level_input") is not None:
            raise ValueError("Overcooked has no LBF occupancy levels")
        horizon = int(args.env_args.get("time_limit", 0))
        obs_dim = int(scheme["obs"]["vshape"])
        state_dim = int(scheme["state"]["vshape"])
        if horizon < 1 or args.n_agents != 2 or args.n_actions != 6 or state_dim != 2 * obs_dim:
            raise ValueError("MACA Overcooked dimensions or horizon do not match the environment")
        self.config = c = MACAConfig.from_smac(
            smac_env=args.env, smac_env_args=dict(args.env_args),
            n_agents=2, action_dim=6, obs_dim_flat=obs_dim,
            state_dim=state_dim, max_ep_len=horizon,
        )
        c.env_family = "overcooked"
        c.seed, c.gamma, c.batch_size = args.seed, args.gamma, args.batch_size

    def validate_post_config(self):
        c = self.config
        if c.counterfactual_mode != "splice":
            raise ValueError("Overcooked MACA supports counterfactual_mode='splice'")
        if c.shape_nonperfect:
            raise ValueError("Overcooked MACA does not support LBF shape_nonperfect")
        if c.return_sign_switch:
            raise ValueError("Overcooked MACA does not support return_sign_switch")

    def extract_episode(self, batch, b, count):
        c = self.config
        obs = batch["obs"][b, :count].detach().cpu().numpy()
        critic_state = batch["state"][b, :count].detach().cpu().numpy()
        if obs.shape != (count, 2, c.obs_dim_flat) or not np.isfinite(obs).all():
            raise ValueError("Invalid Overcooked observations")
        if (critic_state.shape != (count, c.state_dim) or not np.isfinite(critic_state).all()
                or not np.allclose(critic_state, obs.reshape(count, -1))):
            raise ValueError("Overcooked critic state must concatenate agent observations")
        states = [{"critic_state": critic_state[t].copy()} for t in range(count)]
        won = (bool(batch["battle_won"][b, 0].item())
               if c.smac_env == "Overcooked-episodic" else None)
        return states, obs, won
