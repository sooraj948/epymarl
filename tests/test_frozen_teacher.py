import copy

import pytest
import torch

from learners.teacher_checkpoint import load_teacher, save_teacher
from learners.ppo_learner import PPOLearner
from test_maca_integration import arguments, rollout_batch, learner


def test_frozen_teacher_keeps_weights_and_units_during_training(tmp_path):
    args = arguments(tmp_path, shared=True)
    batch = rollout_batch(args)
    vanilla = learner(args, batch, cls=PPOLearner)
    vanilla.train(batch, 10, 2)
    save_teacher(tmp_path, args, vanilla.critic, vanilla.rew_ms)
    args.maca.update(teacher_checkpoint=str(tmp_path / "teacher.th"),
                     counterfactual_mode="true", score_kind="cumulative_value_mean",
                     true_cf_samples=1)
    model = learner(args, batch)
    before = copy.deepcopy(model.teacher.state_dict())
    scorer = model.adapter.pipeline.frozen
    moments = scorer.reward_mean, scorer.reward_std
    model.train(batch, 20, 4)
    assert (scorer.reward_mean, scorer.reward_std) == moments
    assert all(torch.equal(before[k], v) for k, v in model.teacher.state_dict().items())
    assert all(not p.requires_grad and p.grad is None for p in model.teacher.parameters())
    assert model.teacher is not model.critic
    assert not model.adapter.config.online_critic_score
    args.seed += 1
    with pytest.raises(ValueError, match="metadata"):
        load_teacher(tmp_path / "teacher.th", args, vanilla.critic)


def test_missing_reward_units_rejected(tmp_path):
    args = arguments(tmp_path, shared=True)
    batch = rollout_batch(args)
    model = learner(args, batch)
    save_teacher(tmp_path, args, model.critic, model.rew_ms)
    payload = torch.load(tmp_path / "teacher.th", weights_only=True)
    payload["reward_normalization"] = None
    torch.save(payload, tmp_path / "teacher.th")
    with pytest.raises(ValueError, match="missing reward normalization"):
        load_teacher(tmp_path / "teacher.th", args, model.critic)
