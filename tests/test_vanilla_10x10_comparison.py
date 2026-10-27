import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_vanilla_10x10_comparison as comparison


def test_four_matched_vanilla_jobs_have_two_million_step_budget(tmp_path):
    jobs = comparison.jobs_for(tmp_path)
    assert [j.seed for j in jobs] == [1587, 2398, 2875, 3370]
    assert sum(j.budget_steps for j in jobs) == 8_000_000
    for job in jobs:
        assert "--config=mappo" in job.command
        assert f"env_args.key={comparison.ENVIRONMENT}" in job.command
        assert "env_args.time_limit=50" in job.command
        assert "t_max=2000000" in job.command
        assert "test_nepisode=100" in job.command
        assert not any(x.startswith("maca.") for x in job.command)
    assert all("test_interval=1000" in job.command for job in comparison.jobs_for(tmp_path, smoke=True))


def test_alignment_truncates_longer_maca_without_extrapolation():
    runs = {
        ("mappo", 1587): {"metrics": {"return_mean": {"steps": [100, 1_000_000, 1_990_000],
                                                     "values": [.1, .5, .9]}}},
        ("maca", 1587): {"metrics": {"return_mean": {"steps": [0, 1_000_000, 2_000_000, 4_000_000],
                                                    "values": [0, .5, 1., 100.]}}},
    }
    grid, values, _ = comparison.aligned_comparison(runs, "return_mean", 2_000_000)
    assert grid[0] == 100 and grid[-1] == 1_990_000
    assert np.max(values["maca", 1587]) < 1
    grid, _, _ = comparison.aligned_comparison(runs, "return_mean", 1_000_000)
    assert grid[-1] == 1_000_000
    with pytest.raises(ValueError, match="No shared"):
        comparison.aligned_comparison(runs, "return_mean", 50)


def test_auto_plot_occurs_only_after_successful_pool(tmp_path, monkeypatch):
    calls = []
    jobs = comparison.jobs_for(tmp_path)
    def pool(jobs, output, parallel):
        assert len(jobs) == parallel == 4
        calls.append("train")
    def plot(output, maca_suite, limit):
        assert calls == ["train"] and limit == 2_000_000
        calls.append("plot")
        return output / "plots/comparison.png"
    monkeypatch.setattr(comparison, "run_pool", pool)
    monkeypatch.setattr(comparison, "plot_comparison", plot)
    comparison.train_and_plot(jobs, tmp_path, tmp_path / "maca")
    assert calls == ["train", "plot"]
    assert json.loads((tmp_path / "comparison_status.json").read_text())["status"] == "completed"
    def failed(*args):
        raise RuntimeError("training failed")
    monkeypatch.setattr(comparison, "run_pool", failed)
    with pytest.raises(RuntimeError, match="training failed"):
        comparison.train_and_plot(jobs, tmp_path, tmp_path / "maca")
    assert calls == ["train", "plot"]
    assert json.loads((tmp_path / "comparison_status.json").read_text())["status"] == "failed"


def test_export_uses_only_completed_matched_runs_and_caps_every_curve(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    baseline, maca = tmp_path / "baseline", tmp_path / "maca"
    for folder in (baseline, maca):
        folder.mkdir()
        (folder / "commands.json").write_text(json.dumps([{"command": [f"label={folder.name}"]}]))
    for algorithm, suite, budget in [("mappo", baseline, 2_000_000), ("maca_mappo", maca, 4_000_000)]:
        for seed in comparison.SEEDS:
            folder = tmp_path / "results/sacred" / algorithm / comparison.ENVIRONMENT / str(seed)
            folder.mkdir(parents=True)
            config = {"label": suite.name, "seed": seed, "t_max": budget,
                      "env_args": {"key": comparison.ENVIRONMENT}, "standardise_rewards": True}
            if algorithm == "maca_mappo":
                config["maca"] = {"beta": .1}
            (folder / "config.json").write_text(json.dumps(config))
            (folder / "run.json").write_text(json.dumps({"status": "COMPLETED"}))
            series = {"steps": [0, 1_000_000, budget], "values": [.1, .6, .9]}
            (folder / "metrics.json").write_text(json.dumps({
                "return_mean": series, "test_return_mean": series}))
    plot = comparison.plot_comparison(baseline, maca, 2_000_000)
    assert plot.is_file() and plot.with_suffix(".pdf").is_file()
    meta = json.loads(plot.with_name(plot.stem + "_metadata.json").read_text())
    assert len(meta["sources"]) == 8
    assert all(bounds[-1] <= 2_000_000 for bounds in meta["support"].values())
    for suffix in ("raw", "mean_std"):
        import csv
        with plot.with_name(plot.stem + f"_{suffix}.csv").open() as stream:
            assert max(float(r["step"]) for r in csv.DictReader(stream)) <= 2_000_000
    run_file = tmp_path / "results/sacred/mappo" / comparison.ENVIRONMENT / "1587/run.json"
    run_file.write_text(json.dumps({"status": "RUNNING"}))
    with pytest.raises(ValueError, match="not completed"):
        comparison.plot_comparison(baseline, maca, 2_000_000)
