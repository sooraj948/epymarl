"""Requested matrix, one global queue, and safe resume of the 13-config sweep."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_15x15_score_sweep as sweep
from experiment_paths import settings_for


def test_exact_thirteen_configuration_matrix_and_52_distinct_jobs(tmp_path):
    stages = sweep.stages_for(tmp_path)
    assert len(stages) == 13
    assert sum(len(s["jobs"]) for s in stages) == 52
    assert sum(j["budget_steps"] for s in stages for j in s["jobs"]) == 156_000_000
    expected = [
        ("splice", "mean_value", True, b, .35) for b in (.05, .01, .1)
    ] + [
        ("splice", "initial_td_mean", False, b, .35) for b in (.05, .01, .1)
    ] + [
        ("splice", "mean_value", True, .075, r) for r in (.5, .7)
    ] + [
        ("splice", "initial_td_mean", False, .075, r) for r in (.5, .7)
    ] + [
        ("true", "mean_value", True, b, .35) for b in (.06, .03, .01)
    ]
    names = set()
    for stage, (mode, kind, switch, beta, ramp) in zip(stages, expected):
        assert stage["environment"] == "lbforaging:Foraging-15x15-4p-3f-v3"
        assert stage["budget_steps"] == 3_000_000
        assert {j["seed"] for j in stage["jobs"]} == set(sweep.SEEDS)
        for job in stage["jobs"]:
            settings = settings_for(job)
            assert "--config=maca_mappo" in job["command"]
            assert settings["t_max"] == "3000000"
            assert settings["maca.counterfactual_mode"] == mode
            assert settings["maca.score_kind"] == kind
            assert settings["maca.return_sign_switch"] == str(switch)
            assert float(settings["maca.beta"]) == beta
            assert float(settings["maca.beta_ramp"]) == ramp
            assert settings["maca.shape_nonperfect"] == "True"
            assert settings["local_results_path"] == stage["output"]
            assert len([a for a in job["command"] if a.startswith("maca.beta=")]) == 1
            names.add((settings["name"], job["seed"]))
    assert len(names) == 52


def test_all_configurations_share_one_eight_slot_pool_then_plot_and_resume(tmp_path, monkeypatch):
    stages = sweep.stages_for(tmp_path)
    finished = set()
    vanilla = {s: f"vanilla-{s}" for s in sweep.SEEDS}
    calls, plots = [], []
    monkeypatch.setattr(sweep, "existing_baseline", lambda stage: vanilla)
    def discover(stage, maca, required=True):
        found = {s: f"maca-{stage['number']}-{s}" for s in sweep.SEEDS
                 if (stage["method"], s) in finished}
        if required:
            assert len(found) == 4
        return found
    def pool(jobs, output, parallel):
        calls.append((list(jobs), output, parallel))
        assert len(jobs) == 52 and parallel == 8
        finished.update((j.method, j.seed) for j in jobs)
    monkeypatch.setattr(sweep, "new_runs", discover)
    monkeypatch.setattr(sweep, "run_pool", pool)
    monkeypatch.setattr(sweep, "plot_experiment", lambda s, c, o: plots.append((s, c, o)))
    sweep.run_stages(stages, tmp_path)
    assert len(calls) == 1
    assert len(plots) == 16  # 13 individual comparisons and three group comparisons.
    assert all(c["mappo"] == vanilla for _, c, _ in plots)
    assert len(plots[-3][1]) == 7 and len(plots[-2][1]) == 5 and len(plots[-1][1]) == 4
    state = json.loads((tmp_path / "campaign_status.json").read_text())
    assert state["status"] == "completed" and state["pending_jobs"] == 0
    assert sorted(state["completed_experiments"]) == list(range(1, 14))
    assert all((Path(s["output"]) / "comparison_sources.json").exists() for s in stages)
    calls.clear()
    sweep.run_stages(stages, tmp_path)
    assert not calls  # Existing vanilla and completed MACA are never retrained.


def test_partial_resume_queues_only_missing_seeds_across_experiments(tmp_path, monkeypatch):
    stages = sweep.stages_for(tmp_path, [1, 4, 11], smoke=True)
    assert [s["number"] for s in stages] == [1, 4, 11]
    assert all(j["budget_steps"] == 6000 for s in stages for j in s["jobs"])
    done = {stages[0]["method"]: set(sweep.SEEDS), stages[1]["method"]: {1587}}
    queued = []
    monkeypatch.setattr(sweep, "existing_baseline", lambda s: {i: f"vanilla-{i}" for i in sweep.SEEDS})
    def discover(stage, maca, required=True):
        return {s: f"result-{s}" for s in done.get(stage["method"], set())}
    def pool(jobs, output, parallel):
        queued.extend(jobs)
        for j in jobs:
            done.setdefault(j.method, set()).add(j.seed)
    monkeypatch.setattr(sweep, "new_runs", discover)
    monkeypatch.setattr(sweep, "run_pool", pool)
    monkeypatch.setattr(sweep, "plot_experiment", lambda *a: None)
    sweep.run_stages(stages, tmp_path, 8)
    assert len(queued) == 7
    assert not any(j.method == stages[0]["method"] for j in queued)
    assert not any(j.method == stages[1]["method"] and j.seed == 1587 for j in queued)


def test_dry_run_defaults_to_eight_without_creating_experiment_dirs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "preflight", lambda stages: None)
    assert sweep.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "13 experiments, 52 MACA jobs, 156,000,000" in output
    assert "one pool of 8" in output
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("args", [["--max-parallel", "0"], ["--experiments", "1", "1"],
                                  ["--experiments", "14"], ["--dry-run", "--tmux"]])
def test_invalid_launch_options_rejected(args):
    with pytest.raises(SystemExit):
        sweep.main(args)
