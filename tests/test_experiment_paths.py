import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import experiment_paths as paths
from rename_result_directories import rename_active_directory
import run_shared_suite as suite


def test_old_result_descendants_resolve_after_directory_rename(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "INDEX", tmp_path / "results/directory_index.json")
    target = tmp_path / "results/shared_suite/8x8_mappo_maca_raw_1m"
    (target / "plots").mkdir(parents=True)
    (target / "plots/figure.png").write_bytes(b"preserved")
    paths.INDEX.write_text(json.dumps({"renames": {
        "results/shared_suite/old_timestamp": "results/shared_suite/8x8_mappo_maca_raw_1m"
    }}))
    old = tmp_path / "results/shared_suite/old_timestamp/plots/figure.png"
    assert not old.exists()
    assert paths.resolve_result_path(old).read_bytes() == b"preserved"


def test_active_result_path_keeps_working_during_relocation(tmp_path):
    original, destination = tmp_path / "old", tmp_path / "descriptive"
    original.mkdir()
    (original / "before.txt").write_text("before")
    rename_active_directory(original, destination)
    assert (original / "before.txt").read_text() == "before"
    assert (destination / "before.txt").read_text() == "before"
    (original / "after.txt").write_text("after")
    assert (destination / "after.txt").read_text() == "after"


def test_descriptive_names_capture_ablation_without_changing_training_commands(tmp_path):
    args = suite.parse_args(["--tasks", "8x8_2p2f_coop", "--methods", "mappo", "maca",
                             "--betas", "0.1", "--t-max", "1000000", "--no-reward-standardization"])
    stage = suite.stages_for(args, tmp_path)[0]
    before = [job.command[:] for job in stage["jobs"]]
    description = paths.describe_jobs(stage["jobs"], [stage["task"]])
    for text in ("8x8_2p2f_coop", "mappo", "maca-b0p1", "no-reward-norm", "1m", "4seeds"):
        assert text in description
    assert [job.command for job in stage["jobs"]] == before
    output = paths.create_run_directory(tmp_path, description, dry_run=True)
    assert not output.exists()


def test_completed_suite_resumes_after_rename_without_losing_original_labels(tmp_path, monkeypatch):
    arguments = ["--tasks", "10x10_3p3f", "--methods", "maca", "--betas", "0.1", "--seeds", "1587"]
    old = tmp_path / "timestamp_only"
    old.mkdir()
    stage = suite.stages_for(suite.parse_args(arguments), old)[0]
    (old / "commands.json").write_text(json.dumps(suite.serialized_stages([stage])))
    (old / stage["task"]).mkdir()
    (old / stage["task"] / "summary.json").write_text(json.dumps({"status": "completed"}))
    renamed = tmp_path / "descriptive_experiment"
    old.rename(renamed)
    assert paths.suite_labels(renamed) == {"timestamp_only"}
    monkeypatch.setattr(suite, "preflight", lambda: None)
    def unexpected_pool(*args, **kwargs):
        raise AssertionError("A completed experiment must not be retrained after relocation")
    monkeypatch.setattr(suite, "run_pool", unexpected_pool)
    assert suite.main([*arguments, "--resume", str(renamed)]) == 0
    assert paths.suite_labels(renamed) == {"timestamp_only"}
