"""Requested sweep matrix, global resume queue, native 20x20 task and exact AUC."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_large_lbf_sweep as sweep
from experiment_paths import settings_for


def test_matrix_and_shared_random_pairs(tmp_path):
    stages = sweep.stages_for(tmp_path)
    assert [len(s["jobs"]) for s in stages] == [12, 24, 24, 32]
    assert sum(j["budget_steps"] for s in stages for j in s["jobs"]) == 364_000_000
    assert [s["budget_steps"] for s in stages] == [3_000_000, 3_000_000, 4_000_000, 5_000_000]
    assert [bool(s["baseline_suite"]) for s in stages] == [False, True, True, False]
    pairs = sweep.sample_pairs()
    assert len(set(pairs)) == 6 and pairs == sweep.sample_pairs()
    assert all(b in sweep.BETAS and r in sweep.RAMPS for b, r in pairs)
    identities = set()
    for i, stage in enumerate(stages):
        if i:
            cumulative = [v for v in stage["methods"].values() if not v["return_sign_switch"]]
            assert [(v["beta"], v["beta_ramp"]) for v in cumulative] == pairs
        for method in {j["method"] for j in stage["jobs"]}:
            assert {j["seed"] for j in stage["jobs"] if j["method"] == method} == set(sweep.SEEDS)
        for job in stage["jobs"]:
            settings = settings_for(job)
            identities.add((settings["name"], job["seed"]))
            assert settings["local_results_path"] == stage["output"]
            assert settings["t_max"] == str(stage["budget_steps"])
            if job["method"] != "mappo":
                assert settings["maca.shape_nonperfect"] == "True"
                assert settings["maca.counterfactual_mode"] == "splice"
    assert len(identities) == 92
    ten = list(stages[0]["methods"].values())
    assert {v["score_kind"] for v in ten} == {"mean_value", "cumulative_value_mean"}
    assert all(v["beta"] == .08 and v["beta_ramp"] == .35 for v in ten)
    twenty = list(stages[-1]["methods"].values())[-1]
    assert twenty == dict(score_kind="mean_value", return_sign_switch=True, beta=.06, beta_ramp=.35)


def test_one_pool_unique_logs_partial_resume_and_report_last(tmp_path, monkeypatch):
    stages = sweep.stages_for(tmp_path)
    done = {(stages[0]["task"], "mappo", sweep.SEEDS[0])}
    calls, events = [], []
    def discover(stage, method, required=True):
        return {seed: f"result-{stage['task']}-{method}-{seed}" for seed in sweep.SEEDS
                if (method == "mappo" and stage["baseline_suite"])
                or (stage["task"], method, seed) in done}
    def pool(jobs, output, parallel):
        calls.append(jobs)
        assert parallel == 8 and len(jobs) == 91
        assert len({(j.method, j.seed) for j in jobs}) == 91
        for job in jobs:
            task, method = job.method.split("__", 1)
            done.add((task, method, job.seed))
        events.append("pool")
    monkeypatch.setattr(sweep, "discover", discover)
    monkeypatch.setattr(sweep, "run_pool", pool)
    monkeypatch.setattr(sweep, "plot_experiment", lambda *a: events.append("plot"))
    monkeypatch.setattr(sweep, "write_auc", lambda *a: events.append("auc"))
    sweep.run_stages(stages, tmp_path)
    assert events[0] == "pool" and events[-1] == "auc"
    assert events.count("plot") == 25  # Four task plots plus 21 MACA-vs-vanilla plots.
    assert json.loads((tmp_path / "campaign_status.json").read_text())["status"] == "completed"
    sweep.run_stages(stages, tmp_path)
    assert len(calls) == 1


def test_auc_exact_common_support_and_real_plot(tmp_path):
    stage = sweep.stages_for(tmp_path)[0]
    stage["budget_steps"] = 100
    method = next(iter(stage["methods"]))
    cohorts = {"mappo": {}, method: {}}
    for name in cohorts:
        for seed in sweep.SEEDS:
            path = tmp_path / f"{name}-{seed}"
            path.mkdir()
            config = dict(seed=seed, env_args=dict(key=stage["environment"]), t_max=100, label="synthetic")
            (path / "config.json").write_text(json.dumps(config))
            (path / "run.json").write_text(json.dumps(dict(status="COMPLETED")))
            # Nonuniform knots: exact normalized AUC is .5 for vanilla, .6 for MACA.
            points = [0, 1, 99, 100]
            values = np.array(points) / 100 + (0 if name == "mappo" else .1)
            metrics = {metric: dict(steps=points, values=values.tolist())
                       for metric in ("return_mean", "test_return_mean")}
            (path / "metrics.json").write_text(json.dumps(metrics))
            cohorts[name][seed] = str(path)
    sweep.plot_experiment(stage, cohorts, tmp_path)
    sweep.write_auc([stage], {stage["task"]: cohorts}, tmp_path)
    text = (tmp_path / "auc_comparisons.txt").read_text()
    assert "AUC 0.600000" in text and "paired Δ +0.100000" in text
    assert all(f"seed {seed}:" in text for seed in sweep.SEEDS)
    assert (tmp_path / "auc_per_seed.csv").exists()
    assert (tmp_path / "plots/comparison_per_seed.png").exists()
    assert (tmp_path / "plots/comparison.png").exists()


def test_twenty_registration_and_native_preflight(tmp_path):
    stages = sweep.stages_for(tmp_path)
    # Keep this test portable: real historical baselines are checked by launcher dry runs.
    for stage in stages:
        stage["baseline_suite"] = ""
    sweep.preflight(stages)
    import gymnasium as gym
    from maca.lbf_registration import ensure_lbf_task
    ensure_lbf_task(stages[-1]["environment"])
    template = gym.spec("Foraging-15x15-4p-3f-v3")
    extension = gym.spec("Foraging-20x20-4p-3f-v3")
    assert extension.kwargs == dict(template.kwargs, field_size=(20, 20), sight=20)
    assert extension.entry_point == template.entry_point


def test_failed_queue_does_not_publish_report(tmp_path, monkeypatch):
    stages = sweep.stages_for(tmp_path)
    monkeypatch.setattr(sweep, "discover", lambda *a, **kw: {})
    def fail(*args):
        raise RuntimeError("trainer failed")
    monkeypatch.setattr(sweep, "run_pool", fail)
    monkeypatch.setattr(sweep, "write_auc", lambda *a: pytest.fail("Must not summarize incomplete training"))
    with pytest.raises(RuntimeError, match="trainer failed"):
        sweep.run_stages(stages, tmp_path)
    assert json.loads((tmp_path / "campaign_status.json").read_text())["status"] == "failed"
    assert not (tmp_path / "auc_comparisons.txt").exists()


def test_dry_run_no_directories(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "preflight", lambda stages: None)
    assert sweep.main(["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "92 new runs, 364,000,000 policy steps; one pool of 8" in printed
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("options", [["--max-parallel", "0"], ["--dry-run", "--tmux"]])
def test_invalid_options(options):
    with pytest.raises(SystemExit):
        sweep.main(options)
