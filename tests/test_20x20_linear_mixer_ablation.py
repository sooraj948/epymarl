import json
from pathlib import Path
import sys
import pytest
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from maca.reducers import TrajectoryReturnRegressor
from modules.maca_adapter import DEFAULT_ABLATION_SETTINGS, MACAAdapter, without_default_ablation_settings
from modules.maca_signal_adapter import adapter_class
from test_maca_integration import arguments, rollout_batch, learner, rng_snapshot, assert_rng_equal
import run_20x20_linear_mixer_ablation as ablation


def test_linear_mixer_architecture_and_backward_compatibility(tmp_path):
    assert DEFAULT_ABLATION_SETTINGS["mixer_type"] == "mlp"
    assert without_default_ablation_settings({"beta": 0.1, "mixer_type": "mlp"}) == {"beta": 0.1}
    assert without_default_ablation_settings({"beta": 0.1, "mixer_type": "linear"}) == {
        "beta": 0.1,
        "mixer_type": "linear",
    }
    assert adapter_class({"beta": 0.1, "mixer_type": "mlp"}) is MACAAdapter
    assert adapter_class({"beta": 0.1, "mixer_type": "linear"}) is MACAAdapter

    # Default run keeps exact historical MLP architecture and config keys.
    args_mlp = arguments(tmp_path, token="mlp_default", shared=True)
    batch = rollout_batch(args_mlp)
    torch.manual_seed(42)
    model_mlp = learner(args_mlp, batch)
    assert "mixer_type" not in vars(model_mlp.adapter.config)
    mlp_net = model_mlp.adapter.pipeline.reducer.net
    assert len(mlp_net) == 7

    # Linear mixer run builds a single nn.Linear(input_dim, 1) layer.
    args_lin = arguments(tmp_path, token="linear_optin", shared=True)
    args_lin.maca["mixer_type"] = "linear"
    torch.manual_seed(42)
    model_lin = learner(args_lin, batch)
    assert model_lin.adapter.config.mixer_type == "linear"
    lin_net = model_lin.adapter.pipeline.reducer.net
    assert len(lin_net) == 1
    assert isinstance(lin_net[0], torch.nn.Linear)
    assert lin_net[0].out_features == 1

    # Verify linear mixer counterfactual cancellation of teammate and context blocks:
    # For a linear mixer psi(Z) = sum_j w_j^T p_j + w_c^T c + b, replacing agent i's block
    # depends only on agent i's block difference, invariant to teammate/context values.
    reg = TrajectoryReturnRegressor(input_dim=12, lr=0.01, epochs=5, batch_size=4, seed=7, mixer_type="linear")
    X_train = np.random.RandomState(0).randn(16, 12).astype(np.float32)
    y_train = np.random.RandomState(1).randn(16).astype(np.float32)
    reg.fit(X_train, y_train)

    z1 = np.random.RandomState(2).randn(1, 12).astype(np.float32)
    z1_cf = z1.copy()
    z1_cf[0, :4] = 0.25  # replace agent 0 block (first 4 dims)

    z2 = z1.copy()
    z2[0, 4:] = np.random.RandomState(3).randn(8).astype(np.float32) * 10.0  # change teammates + context
    z2_cf = z2.copy()
    z2_cf[0, :4] = 0.25

    diff1 = float(reg.transform(z1)[0, 0] - reg.transform(z1_cf)[0, 0])
    diff2 = float(reg.transform(z2)[0, 0] - reg.transform(z2_cf)[0, 0])
    np.testing.assert_allclose(diff1, diff2, rtol=1e-5, atol=1e-6)


def test_linear_mixer_checkpoint_roundtrip_and_mismatch_guard(tmp_path):
    args_lin = arguments(tmp_path, token="lin_ckpt", shared=True)
    args_lin.maca["mixer_type"] = "linear"
    batch = rollout_batch(args_lin)
    model_lin = learner(args_lin, batch)
    for step in range(26):
        model_lin.adapter.prepare(batch, step)

    ckpt_dir = tmp_path / "ckpt_lin"
    ckpt_dir.mkdir()
    model_lin.save_models(ckpt_dir)

    args_restored = arguments(tmp_path, token="lin_restored", shared=True)
    args_restored.maca["mixer_type"] = "linear"
    restored = learner(args_restored, batch)
    restored.load_models(ckpt_dir)
    torch.testing.assert_close(
        restored.adapter.prepare(batch, 99),
        model_lin.adapter.prepare(batch, 99),
        rtol=0,
        atol=0,
    )

    # Mismatched mixer_type checkpoints are rejected.
    args_mlp = arguments(tmp_path, token="mlp_mismatch", shared=True)
    model_mlp = learner(args_mlp, batch)
    with pytest.raises(ValueError, match="configuration"):
        model_mlp.adapter.load_state_dict(model_lin.adapter.state_dict())
    with pytest.raises(ValueError, match="configuration"):
        model_lin.adapter.load_state_dict(model_mlp.adapter.state_dict())


def test_invalid_mixer_type_settings(tmp_path):
    args_bad = arguments(tmp_path, token="bad_mixer", shared=True)
    args_bad.maca["mixer_type"] = "quadratic"
    with pytest.raises(ValueError, match="mixer_type"):
        learner(args_bad, rollout_batch(args_bad))

    args_true_cf = arguments(tmp_path, token="true_cf_lin", shared=True)
    args_true_cf.maca["counterfactual_mode"] = "true"
    args_true_cf.maca["mixer_type"] = "linear"
    with pytest.raises(ValueError, match="splice"):
        learner(args_true_cf, rollout_batch(args_true_cf))


def test_20x20_linear_mixer_ablation_stage_and_dry_run(tmp_path, capsys):
    stage = ablation.make_stage(tmp_path / "preview")
    assert stage["environment"] == "lbforaging:Foraging-20x20-4p-3f-v3"
    assert stage["budget_steps"] == 5_000_000
    assert stage["seeds"] == [1587, 2398, 2875, 3370]
    assert len(stage["jobs"]) == 4
    for job in stage["jobs"]:
        cfg = ablation.settings_for(job)
        assert cfg["maca.mixer_type"] == "linear"
        assert float(cfg["maca.beta"]) == 0.065
        assert float(cfg["maca.beta_ramp"]) == 0.2
        assert cfg["maca.score_kind"] == "cumulative_value_mean"
        assert cfg["maca.return_sign_switch"] == "False"
        assert cfg["maca.shape_nonperfect"] == "True"
        assert cfg["maca.counterfactual_mode"] == "splice"

    rc = ablation.main(["--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "maca.mixer_type=linear" in out
    assert "20x20_4p_3f__maca_linear_cumulative_v_b0p065_r0p2__reward-norm__5m__4seeds" in out


def test_export_all_comparisons_and_tables(tmp_path):
    stage = ablation.make_stage(tmp_path / "exp")
    # Build synthetic completed Sacred run folders for the 4 seeds to test plotting & AUC/final tables.
    cohorts = {m: {} for m in (ablation.VANILLA_METHOD, ablation.NONLINEAR_METHOD, ablation.LINEAR_METHOD)}
    for m_idx, method in enumerate(cohorts):
        for s_idx, seed in enumerate(stage["seeds"]):
            folder = tmp_path / "runs" / method / str(seed)
            folder.mkdir(parents=True)
            (folder / "run.json").write_text(json.dumps({"status": "COMPLETED"}))
            cfg = {
                "seed": seed,
                "t_max": 5_000_000,
                "label": "test_label",
                "common_reward": True,
                "reward_scalarisation": "sum",
                "env_args": {"key": ablation.ENVIRONMENT, "time_limit": 50, "pretrained_wrapper": None},
            }
            (folder / "config.json").write_text(json.dumps(cfg))
            steps = [500, 1_000_000, 3_000_000, 5_000_000]
            base_val = 0.1 * (m_idx + 1) + 0.01 * s_idx
            vals = [base_val * 0.2, base_val * 0.6, base_val * 0.9, base_val]
            metrics = {
                "return_mean": {"steps": steps, "values": vals},
                "test_return_mean": {"steps": steps, "values": [v + 0.02 for v in vals]},
            }
            (folder / "metrics.json").write_text(json.dumps(metrics))
            cohorts[method][str(seed)] = str(folder)

    summary_rows, per_seed_rows, text_report = ablation.export_all_comparisons(
        stage, cohorts, tmp_path / "exp"
    )
    assert len(summary_rows) == 6  # 3 methods x 2 metrics
    assert len(per_seed_rows) == 24  # 3 methods x 4 seeds x 2 metrics
    assert (tmp_path / "exp/plots/comparison.png").exists()
    assert (tmp_path / "exp/plots/comparison_per_seed.png").exists()
    assert (tmp_path / "exp/plots/maca_linear_vs_nonlinear_only.png").exists()
    assert (tmp_path / "exp/plots/maca_linear_vs_nonlinear_per_seed.png").exists()
    assert (tmp_path / "exp/plots/linear_vs_nonlinear_eval_sd.png").exists()
    assert (tmp_path / "exp/plots/linear_vs_nonlinear_eval_sem.png").exists()
    assert (tmp_path / "exp/auc_and_final_summary.csv").exists()
    assert (tmp_path / "exp/auc_and_final_per_seed.csv").exists()
    assert (tmp_path / "exp/final_and_auc_table.md").exists()
    assert (tmp_path / "exp/auc_comparisons.txt").exists()
    assert "MACA (Linear Mixer)" in text_report
    assert "MACA (Non-linear MLP Mixer)" in text_report
    assert "Vanilla MAPPO" in text_report

