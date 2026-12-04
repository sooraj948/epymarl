"""MACA reward preparation with the unchanged EPyMARL n-step PPO update."""

from pathlib import Path
from hashlib import sha256
import os
import time

import torch

from .ppo_learner import PPOLearner


SLIM_MARKER = "ANALYSIS_SNAPSHOT"
# Large training-only caches that analysis never reads (mixer refits and baseline updates).
SLIM_SHAPER_KEYS = ("_X_win", "last_reward_diagnostics")


class SlimEpisodeBuffer:
    """Episode counts of the mixer replay buffer, without the stored episodes."""

    def __init__(self, buffer):
        self.win_buffer = [None] * len(buffer.win_buffer)
        self.loss_buffer = [None] * len(buffer.loss_buffer)


def slim_checkpoint(directory):
    """Turn an older retained snapshot into an analysis-only one (actor, critics, mixer, donors, scale kept).

    Atomic: the slim state replaces the full one in a single rename, then the marker is written.
    """
    directory = Path(directory)
    path = directory / "maca_state.th"
    if (directory / SLIM_MARKER).exists() or not path.exists():
        return False
    state = torch.load(path, map_location="cpu", weights_only=False)
    adapter = state.get("adapter")
    if adapter is not None:
        adapter["buffer"] = SlimEpisodeBuffer(adapter["buffer"])
        adapter["shaper"] = {k: (None if k in SLIM_SHAPER_KEYS else v) for k, v in adapter["shaper"].items()}
    state["slim"] = True
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    (directory / SLIM_MARKER).write_text("Analysis-only snapshot: mixer replay buffer removed; not resumable.\n")
    return True


class MACAPPOLearner(PPOLearner):
    slim_checkpoint = staticmethod(slim_checkpoint)
    allow_slim_checkpoint = False  # analysis sets True; training never resumes from a slim snapshot

    @staticmethod
    def extend_scheme(args, scheme):
        from maca.config import MACAConfig, has_limited_sight
        if args.maca["beta"] > 0 and getattr(args, "env", "") in {"sc2", "sc2v2", "smaclite", "Overcooked-episodic"}:
            scheme["battle_won"] = {"vshape": (1,), "dtype": torch.uint8, "episode_const": True}
        # Full-sight runs retain their historical scheme and reconstruction path.
        if args.maca["beta"] > 0 and has_limited_sight(args.env_args.get("key", "")):
            c = MACAConfig.from_env_name(args.env_args["key"])
            scheme["maca_board"] = {"vshape": c.grid_size ** 2 + 3 * c.n_agents}

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.reward_standardization = args.maca.get("reward_standardization", "environment")
        if self.reward_standardization not in {"environment", "shaped"}:
            raise ValueError("MACA reward_standardization must be environment or shaped")
        if self.reward_standardization == "shaped" and not args.standardise_rewards:
            raise ValueError("Shaped reward standardization requires standardise_rewards=True")
        beta = args.maca["beta"]
        if beta < 0 or not torch.isfinite(torch.tensor(beta)):
            raise ValueError("MACA beta must be finite and nonnegative")
        self.adapter = None
        self.teacher = None
        self.teacher_sha256 = None
        self.shaped_rewards = None
        self._preparation_seconds = 0.0
        if beta > 0:
            from modules.maca_signal_adapter import adapter_class, opt_in_settings
            # Default-valued ablation keys are dropped, so default runs keep the original
            # adapter and settings; signal ablations opt in with non-default values.
            args.maca = opt_in_settings(args.maca)
            self.adapter = adapter_class(args.maca)(args, scheme, self.critic, logger, policy_mac=self.mac)
        teacher_path = args.maca.get("teacher_checkpoint", "")
        if teacher_path:
            if self.adapter is None:
                raise ValueError("Frozen teacher requires positive MACA beta")
            from .teacher_checkpoint import load_teacher
            from modules.maca_adapter import EPyMARLScorer
            self.teacher, mean, std = load_teacher(teacher_path, args, self.critic)
            self.teacher_sha256 = sha256(Path(teacher_path).read_bytes()).hexdigest()
            scorer = EPyMARLScorer(self.teacher, self.adapter.config)
            scorer.set_reward_normalization(mean, std)
            self.adapter.pipeline.frozen = scorer

    def cuda(self):
        super().cuda()
        if self.teacher is not None:
            self.teacher.cuda()

    def train(self, batch, t_env, episode_num):
        if self.adapter is None:
            return super().train(batch, t_env, episode_num)
        start = time.perf_counter()
        self._preparation_seconds = 0.0
        self._t_env = t_env
        try:
            result = super().train(batch, t_env, episode_num)
        finally:
            self.shaped_rewards = None
        self.logger.log_stat("maca/prepare_seconds", self._preparation_seconds, t_env)
        self.logger.log_stat("maca/learner_seconds", time.perf_counter() - start - self._preparation_seconds, t_env)
        return result

    def _standardise_rewards(self, rewards):
        if self.adapter is not None and self.reward_standardization == "shaped":
            # These moments must be estimated from shaped rewards, not updated
            # a second time with environment rewards by the base learner.
            return rewards
        return super()._standardise_rewards(rewards)

    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask):
        if self.adapter is not None:
            if self.shaped_rewards is None:
                # Environment mode uses the base learner's current moments.
                # Shaped mode freezes previous moments for teacher scoring:
                # current moments cannot be known until credit is computed.
                start = time.perf_counter()
                if self.args.standardise_rewards:
                    mean, std = self.rew_ms.mean, torch.sqrt(self.rew_ms.var)
                    if self.teacher is None:
                        self.adapter.pipeline.frozen.set_reward_normalization(mean.item(), std.item())
                self.shaped_rewards = self.adapter.prepare(batch, self._t_env)
                if self.args.standardise_rewards:
                    if self.reward_standardization == "shaped":
                        samples = self.shaped_rewards[mask.bool()].reshape(-1, 1)
                        self.rew_ms.update(samples)
                        mean, std = self.rew_ms.mean, torch.sqrt(self.rew_ms.var)
                        self.logger.log_stat("maca/policy_reward_mean", mean.item(), self._t_env)
                        self.logger.log_stat("maca/policy_reward_std", std.item(), self._t_env)
                        self.logger.log_stat("maca/normalization_samples", samples.numel(), self._t_env)
                    self.shaped_rewards = (self.shaped_rewards - mean) / std
                self._preparation_seconds = time.perf_counter() - start
            rewards = self.shaped_rewards
        return super().train_critic_sequential(critic, target_critic, batch, rewards, mask)

    def save_models(self, path):
        super().save_models(path)
        torch.save({
            "teacher_sha256": self.teacher_sha256,
            "adapter": self.adapter.state_dict() if self.adapter is not None else None,
            "reward_standardization": self.reward_standardization,
            "target_critic": self.target_critic.state_dict(),
            "critic_training_steps": self.critic_training_steps,
            "last_target_update_step": self.last_target_update_step,
            "reward_normalization": {
                "mean": self.rew_ms.mean, "var": self.rew_ms.var, "count": self.rew_ms.count,
            } if self.args.standardise_rewards else None,
        }, Path(path) / "maca_state.th")

    def load_models(self, path):
        super().load_models(path)
        self.old_mac.load_state(self.mac)
        state = torch.load(Path(path) / "maca_state.th", map_location="cpu", weights_only=False)
        if state.get("slim") and not self.allow_slim_checkpoint:
            raise ValueError("Analysis-only snapshot (no replay buffer) cannot resume training; use the latest checkpoint")
        if state.get("teacher_sha256") != self.teacher_sha256:
            raise ValueError("MACA checkpoint frozen teacher does not match this run")
        if state.get("reward_standardization", "environment") != self.reward_standardization:
            raise ValueError("MACA checkpoint reward standardization mode does not match this run")
        if (state["adapter"] is None) != (self.adapter is None):
            raise ValueError("MACA checkpoint beta mode does not match this run")
        if self.adapter is not None:
            self.adapter.load_state_dict(state["adapter"])
        self.target_critic.load_state_dict(state["target_critic"])
        self.critic_training_steps = state["critic_training_steps"]
        self.last_target_update_step = state["last_target_update_step"]
        moments = state.get("reward_normalization")
        if self.args.standardise_rewards:
            if moments is None:
                raise ValueError("Standardized MACA checkpoint is missing reward moments")
            for name, value in moments.items():
                setattr(self.rew_ms, name, value.to(self.rew_ms.mean.device) if torch.is_tensor(value) else value)
