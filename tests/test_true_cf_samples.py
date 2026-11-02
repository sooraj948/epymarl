"""maca.true_cf_samples sets native rollouts per agent; old checkpoints keep K=3."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_15x15_true_cf_cumulative_v as launcher
from experiment_paths import settings_for
from test_maca_integration import arguments, rollout_batch, learner


def test_configured_sample_count_reaches_rollouts_ledger_and_manifest(tmp_path):
    args = arguments(tmp_path, shared=True, token="k5")
    args.maca.update(counterfactual_mode="true", score_kind="cumulative_value_mean",
                     return_sign_switch=False, true_cf_samples=5)
    batch = rollout_batch(args)
    model = learner(args, batch)
    model.adapter.prepare(batch, 8)
    for row in model.adapter.last_ledgers:
        assert row["requested_samples"] == row["actual_samples"] == 5
        assert np.asarray(row["cf_scores"]).shape == (2, 5)
        np.testing.assert_allclose(row["raw_credit"], row["target"] - np.mean(row["cf_scores"], axis=1))
    manifest = json.loads((model.adapter.output / "manifest.json").read_text())
    assert manifest["true_cf"]["rollouts_per_agent"] == 5


def test_checkpoint_without_sample_count_loads_only_with_default(tmp_path):
    args = arguments(tmp_path, shared=True, token="old")
    args.maca.update(counterfactual_mode="true")
    batch = rollout_batch(args)
    model = learner(args, batch)
    state = model.adapter.state_dict()
    state["config"].pop("true_cf_samples")  # Checkpoint written before the option existed.
    learner(args, batch).adapter.load_state_dict(state)
    args.maca["true_cf_samples"] = 8
    with pytest.raises(ValueError, match="configuration does not match"):
        learner(args, batch).adapter.load_state_dict(state)


@pytest.mark.parametrize("value", [0, -1, 2.5, True])
def test_invalid_sample_count_is_rejected(tmp_path, value):
    args = arguments(tmp_path, shared=True, token="bad")
    args.maca.update(counterfactual_mode="true", true_cf_samples=value)
    with pytest.raises(ValueError, match="true_cf_samples"):
        learner(args, rollout_batch(args))


def test_launcher_matches_best_splice_cohort_except_cf_mode(tmp_path):
    stage = launcher.make_stage(tmp_path)
    assert [j["seed"] for j in stage["jobs"]] == [1587, 2398, 2875, 3370]
    for job in stage["jobs"]:
        s = settings_for(job)
        assert s["env_args.key"] == "lbforaging:Foraging-15x15-4p-3f-v3" and s["t_max"] == "3000000"
        assert (s["maca.beta"], s["maca.beta_ramp"]) == ("0.065", "0.7")
        assert s["maca.score_kind"] == "cumulative_value_mean" and s["maca.return_sign_switch"] == "False"
        assert s["maca.shape_nonperfect"] == "True" and s["use_cuda"] == "False"
        assert s["maca.counterfactual_mode"] == "true" and s["maca.true_cf_samples"] == "8"
        assert s["seed"] == str(job["seed"])
