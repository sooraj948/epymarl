"""Portable, validated EPyMARL teacher weights and their reward units."""

import copy
from pathlib import Path

import torch


def metadata(args, critic):
    return {
        "schema_version": 1, "seed": args.seed, "env": args.env,
        "env_args": {k: v for k, v in args.env_args.items() if k != "seed"},
        **{key: getattr(args, key) for key in (
            "gamma", "critic_type", "hidden_dim", "n_agents", "n_actions",
            "obs_last_action", "obs_individual_obs", "common_reward",
            "reward_scalarisation", "standardise_rewards", "standardise_returns")},
        "shapes": {key: list(value.shape) for key, value in critic.state_dict().items()},
    }


def save_teacher(path, args, critic, moments):
    if args.standardise_returns:
        return  # Return-normalized values need an additional inverse transform.
    payload = {"metadata": metadata(args, critic),
               "critic": {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()},
               "reward_normalization": {
                   k: copy.deepcopy(getattr(moments, k)) for k in ("mean", "var", "count")
               } if args.standardise_rewards else None}
    torch.save(payload, Path(path) / "teacher.th")


def load_teacher(path, args, critic):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["metadata"] != metadata(args, critic):
        raise ValueError("Frozen teacher metadata does not match task, seed or critic configuration")
    if args.standardise_returns:
        raise ValueError("Frozen teacher does not support standardized returns")
    moments = payload["reward_normalization"]
    mean, std = 0.0, 1.0
    if args.standardise_rewards:
        if moments is None:
            raise ValueError("Frozen teacher is missing reward normalization")
        mean, var = torch.as_tensor(moments["mean"]), torch.as_tensor(moments["var"])
        if (mean.numel() != 1 or var.numel() != 1 or not torch.isfinite(mean).all()
                or not torch.isfinite(var).all() or var.item() <= 0
                or not float(moments["count"]) > 0):
            raise ValueError("Invalid frozen teacher reward moments")
        mean, std = mean.item(), var.sqrt().item()
    frozen = copy.deepcopy(critic)
    frozen.load_state_dict(payload["critic"], strict=True)
    frozen.eval().requires_grad_(False)
    return frozen, mean, std
