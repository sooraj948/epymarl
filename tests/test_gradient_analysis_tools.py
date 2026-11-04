import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis import checkpoint_stack as cs
from analysis import frozen_shaping
from analysis.checkpoint_analysis import stream_seed

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze = load_script("analyze_checkpoint_gradients")
ablations = load_script("run_credit_signal_ablations")


def test_aggregate_pools_seeds_on_save_grid_and_keeps_undefined_counts():
    rows = [{"task": "t", "step_bin": 3_000_000, "definition": "mc_delta", "cosine": c, "self_cosine": 0.5,
             "actor_seed": s, "training_step": step}
            for s, step, c in ((1, 3_000_084, 0.2), (2, 3_000_222, 0.4), (3, 3_000_118, float("nan")))]
    (agg,) = analyze.aggregate(rows, n_boot=2000)
    assert agg["seeds"] == 3 and agg["valid_seeds"] == 2 and agg["undefined_seeds"] == 1
    assert agg["mean_cosine"] == pytest.approx(0.3)
    assert 0.2 <= agg["ci_low"] <= agg["ci_high"] <= 0.4
    (single,) = analyze.aggregate(rows[:1])
    assert math.isnan(single["ci_low"])  # one seed: no cross-seed interval


def test_stream_seeds_are_deterministic_and_independent():
    a = stream_seed(1, "task", 1587, 100, "reference_env")
    assert a == stream_seed(1, "task", 1587, 100, "reference_env")
    assert a != stream_seed(1, "task", 1587, 100, "intrinsic_env")
    assert a != stream_seed(2, "task", 1587, 100, "reference_env")


def test_ablation_jobs_change_only_identity_signal_and_beta(tmp_path):
    control = {"method": "control", "seed": 7, "budget_steps": 100, "command": [
        "python", "-u", "main.py", "--config=maca_mappo", "--env-config=gymma", "with", "seed=7",
        "env_args.key=lbforaging:Foraging-8x8-2p-2f-coop-v3", "t_max=100", "maca.beta=0.08",
        "name=old", "label=old", "local_results_path=/old"]}
    job = ablations.make_job(control, "factual_score", tmp_path, "8x8", "camp",
                             {"maca.intrinsic_signal": "factual_score", "maca.beta": "0.02"}, smoke=False)
    old = ablations.scientific_settings(control)
    new = ablations.scientific_settings(job)
    assert {k for k in set(old) | set(new) if old.get(k) != new.get(k)} == {"maca.intrinsic_signal", "maca.beta"}
    assert "--config=maca_mappo" in job["command"] and job["budget_steps"] == 100
    assert ablations.settings_for(job)["local_results_path"] == str(tmp_path / "8x8" / "factual_score")


def test_freeze_blocks_every_state_changing_path():
    critic = torch.nn.Linear(2, 1)
    reducer = SimpleNamespace(fit=lambda *a: None)
    pipeline = SimpleNamespace(process=lambda *a: None, mixer=True, reducer=reducer)
    adapter = SimpleNamespace(prepare=lambda *a: None, pipeline=pipeline)
    learner = SimpleNamespace(
        agent_optimiser=torch.optim.Adam(critic.parameters()), critic_optimiser=torch.optim.Adam(critic.parameters()),
        train=lambda *a: None, train_critic_sequential=lambda *a: None,
        rew_ms=SimpleNamespace(update=lambda *a: None), adapter=adapter,
        critic=critic, target_critic=torch.nn.Linear(2, 1))
    cs.freeze(SimpleNamespace(learner=learner))
    for call in (learner.agent_optimiser.step, learner.critic_optimiser.step, learner.train,
                 learner.train_critic_sequential, learner.rew_ms.update, adapter.prepare,
                 pipeline.process, reducer.fit):
        with pytest.raises(RuntimeError, match="must not"):
            call()
    assert not any(p.requires_grad for p in learner.critic.parameters())


def test_frozen_inference_rejects_unsupported_pipelines():
    config = SimpleNamespace(env_name="lbforaging:Foraging-8x8-2p-2f-coop-v3", occupancy_goal_input=True,
                             terminal_goal_input=False)
    pipeline = SimpleNamespace(mixer=True, action_replay_mixer_cf=False, reset_oracle_mixer_cf=False,
                               intrinsic_signal="factual_score", shaper=SimpleNamespace(_loss_trajs=[1]))
    adapter = SimpleNamespace(limited_sight=False, config=config, pipeline=pipeline)
    with pytest.raises(NotImplementedError, match="CF-credit"):
        frozen_shaping.check_supported(adapter)
    pipeline.intrinsic_signal = "cf_credit"
    frozen_shaping.check_supported(adapter)
    pipeline.mixer = False
    with pytest.raises(NotImplementedError, match="splice-mixer"):
        frozen_shaping.check_supported(adapter)


def test_cumulative_v_manifest_pins_best_cohort_and_matches_its_ledgers():
    import json
    manifest = json.loads((ROOT / "scripts/manifests/credit_signal_controls_cumulative_v.json").read_text())
    (env, spec), = manifest["tasks"].items()
    assert env == "lbforaging:Foraging-15x15-4p-3f-v3" and manifest["tag"] == "cumv"
    assert (spec["beta"], spec["beta_ramp"]) == (0.05, 0.35)
    controls = ablations.control_jobs(env, spec)
    assert sorted(controls) == [1587, 2398, 2875, 3370]
    settings = ablations.settings_for(controls[1587])
    assert settings["maca.score_kind"] == "cumulative_value_mean" and settings["maca.counterfactual_mode"] == "splice"
    assert settings["maca.return_sign_switch"] == "False" and settings["maca.shape_nonperfect"] == "True"


def test_step_zero_snapshot_uses_the_loaded_random_donor_bank():
    config = SimpleNamespace(env_name="lbforaging:Foraging-8x8-2p-2f-coop-v3", occupancy_goal_input=True,
                             terminal_goal_input=False)
    bank = [["donor"]]
    pipeline = SimpleNamespace(mixer=True, action_replay_mixer_cf=False, reset_oracle_mixer_cf=False,
                               shaper=SimpleNamespace(_loss_trajs=None), random_donor_trajectories=bank)
    adapter = SimpleNamespace(limited_sight=False, config=config, pipeline=pipeline)
    frozen_shaping.check_supported(adapter)  # step 0: shaper list unset, bank present
    assert frozen_shaping.donor_trajectories(pipeline) is bank
    pipeline.shaper._loss_trajs = [["set"]]
    assert frozen_shaping.donor_trajectories(pipeline) == [["set"]]
    pipeline.shaper._loss_trajs, pipeline.random_donor_trajectories = None, None
    with pytest.raises(ValueError, match="no donor trajectories"):
        frozen_shaping.check_supported(adapter)


def test_per_agent_gradients_sum_to_team_and_isolate_agents():
    from analysis.checkpoint_analysis import score_gradients
    from test_gradient_alignment import ToyRecurrentMAC, toy_batch
    mac = ToyRecurrentMAC()
    batch, mask = toy_batch()
    terms = SimpleNamespace(batch=batch, actions=batch["actions"], steps=7, mask=mask,
                            mask_n=mask.unsqueeze(-1).expand(-1, -1, 2))
    stack = SimpleNamespace(mac=mac)
    adv = torch.randn(6, 7, 2)
    (total,), (per_agent,) = score_gradients(stack, terms, [adv], 6, None, agent_advantages=[adv])
    assert len(per_agent) == 2
    assert torch.allclose(total, sum(per_agent), atol=1e-10)
    # Changing only agent 1's advantages must not change agent 0's gradient.
    changed = adv.clone()
    changed[:, :, 1] *= -3
    (_,), (other,) = score_gradients(stack, terms, [changed], 6, None, agent_advantages=[changed])
    assert torch.allclose(per_agent[0], other[0], atol=1e-10)
    assert not torch.allclose(per_agent[1], other[1])
