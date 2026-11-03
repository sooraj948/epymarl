from pathlib import Path
from types import SimpleNamespace

import pytest

from utils.checkpointing import save_latest_checkpoint
import run as training


def writer(value):
    def save(directory):
        path = Path(directory)
        (path / "agent.th").write_text(value)
        (path / "critic.th").write_text(value)
    return save


def test_retains_only_latest_complete_checkpoint_and_preserves_other_artifacts(tmp_path):
    current = tmp_path / "models/run"
    current.mkdir(parents=True)
    (current / "metadata.json").write_text("keep")
    (current / "plots").mkdir()
    other = tmp_path / "models/other_run/100"
    other.mkdir(parents=True)
    (other / "agent.th").write_text("other")
    save_latest_checkpoint(writer("first"), current, 100)
    save_latest_checkpoint(writer("second"), current, 200)
    result = save_latest_checkpoint(writer("final"), current, 250)
    assert result == current / "250"
    assert sorted(p.name for p in current.iterdir()) == ["250", "metadata.json", "plots"]
    assert (result / "agent.th").read_text() == "final"
    assert (result / "critic.th").read_text() == "final"
    assert (other / "agent.th").read_text() == "other"


@pytest.mark.parametrize("failure", [OSError("disk full"), KeyboardInterrupt()])
def test_failed_partial_save_preserves_previous_checkpoint(tmp_path, failure):
    save_latest_checkpoint(writer("previous"), tmp_path, 100)
    def partial(directory):
        (Path(directory) / "agent.th").write_text("partial")
        raise failure
    with pytest.raises(type(failure)):
        save_latest_checkpoint(partial, tmp_path, 200)
    assert [p.name for p in tmp_path.iterdir()] == ["100"]
    assert (tmp_path / "100/agent.th").read_text() == "previous"


def test_failed_publication_and_empty_save_preserve_old_model(tmp_path, monkeypatch):
    save_latest_checkpoint(writer("previous"), tmp_path, 100)
    with pytest.raises(RuntimeError, match="no files"):
        save_latest_checkpoint(lambda directory: None, tmp_path, 200)
    def fail(*args):
        raise OSError("rename failed")
    monkeypatch.setattr("utils.checkpointing.os.replace", fail)
    with pytest.raises(OSError, match="rename failed"):
        save_latest_checkpoint(writer("new"), tmp_path, 200)
    assert [p.name for p in tmp_path.iterdir()] == ["100"]


def test_rejects_replacement_of_existing_or_newer_checkpoint(tmp_path):
    save_latest_checkpoint(writer("latest"), tmp_path, 200)
    with pytest.raises(FileExistsError):
        save_latest_checkpoint(writer("replacement"), tmp_path, 200)
    with pytest.raises(ValueError, match="newer checkpoint"):
        save_latest_checkpoint(writer("older"), tmp_path, 100)
    assert (tmp_path / "200/agent.th").read_text() == "latest"


def test_does_not_follow_numeric_directory_symlinks_when_pruning(tmp_path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (external / "agent.th").write_text("external")
    (root / "50").symlink_to(external, target_is_directory=True)
    save_latest_checkpoint(writer("latest"), root, 100)
    assert (root / "50").is_symlink()
    assert (external / "agent.th").read_text() == "external"


def test_local_wandb_mirror_also_keeps_only_latest(tmp_path):
    args = SimpleNamespace(local_results_path=str(tmp_path / "results"), unique_token="run",
                           use_wandb=True, wandb_save_model=True)
    logger = SimpleNamespace(console_logger=SimpleNamespace(info=lambda *args: None),
                             wandb=SimpleNamespace(dir=str(tmp_path / "wandb")))
    learner = SimpleNamespace(save_models=writer("model"))
    training.save_checkpoint(args, learner, logger, 100)
    training.save_checkpoint(args, learner, logger, 200)
    for root in [tmp_path / "results/models/run", tmp_path / "wandb/models/run"]:
        assert [p.name for p in root.iterdir()] == ["200"]
        assert (root / "200/agent.th").read_text() == "model"


@pytest.mark.parametrize("save_enabled,interval", [(True, 100), (True, 1), (False, 100)])
def test_shared_training_loop_saves_final_state_and_skips_duplicate_final_save(tmp_path, monkeypatch, save_enabled, interval):
    instances = {}
    class Sample:
        device = "cpu"
        def max_t_filled(self):
            return 2
        def __getitem__(self, key):
            return self
    class Buffer:
        def __init__(self, scheme, groups, *args, **kwargs):
            self.scheme, self.groups = scheme, groups
        def insert_episode_batch(self, batch):
            pass
        def can_sample(self, size):
            return True
        def sample(self, size):
            return Sample()
    class Runner:
        batch_size = 1
        t_env = 0
        def __init__(self, **kwargs):
            instances["runner"] = self
        def get_env_info(self):
            return {"n_agents": 1, "n_actions": 2, "state_shape": 2, "obs_shape": 2, "episode_limit": 1}
        def setup(self, **kwargs):
            pass
        def run(self, test_mode=False):
            if not test_mode:
                self.t_env += 1
            return object()
        def close_env(self):
            self.closed = True
    class Learner:
        updates = 0
        def __init__(self, *args):
            instances["learner"] = self
            self.saved_updates = []
        def train(self, *args):
            self.updates += 1
        def save_models(self, directory):
            self.saved_updates.append(self.updates)
            writer(str(self.updates))(directory)
    monkeypatch.setattr(training, "ReplayBuffer", Buffer)
    monkeypatch.setitem(training.r_REGISTRY, "retention_test", Runner)
    monkeypatch.setitem(training.mac_REGISTRY, "retention_test", lambda *args: object())
    monkeypatch.setitem(training.le_REGISTRY, "retention_test", Learner)
    args = SimpleNamespace(runner="retention_test", mac="retention_test", learner="retention_test",
        common_reward=True, buffer_size=1, buffer_cpu_only=True, batch_size=1, batch_size_run=1,
        use_cuda=False, checkpoint_path="", device="cpu", test_nepisode=1, test_interval=1000,
        t_max=3, save_model=save_enabled, save_model_interval=interval,
        local_results_path=str(tmp_path), unique_token="run", use_wandb=False, log_interval=1000)
    logger = SimpleNamespace(console_logger=SimpleNamespace(info=lambda *args: None),
                             log_stat=lambda *args: None, print_recent_stats=lambda: None)
    training.run_sequential(args, logger)
    learner = instances["learner"]
    assert learner.updates == 4 and instances["runner"].closed
    if save_enabled:
        root = tmp_path / "models/run"
        assert [p.name for p in root.iterdir()] == ["4"]
        assert (root / "4/agent.th").read_text() == "4"
        assert learner.saved_updates == ([1, 4] if interval == 100 else [1, 2, 3, 4])
    else:
        assert not learner.saved_updates
        assert not (tmp_path / "models").exists()


def test_full_retention_keeps_every_published_checkpoint(tmp_path):
    for step, value in ((0, "init"), (100, "mid"), (250, "final")):
        save_latest_checkpoint(writer(value), tmp_path, step, keep_previous=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0", "100", "250"]
    assert (tmp_path / "0/agent.th").read_text() == "init"
    with pytest.raises(ValueError, match="newer"):
        save_latest_checkpoint(writer("old"), tmp_path, 200, keep_previous=True)


def test_checkpoint_retention_defaults_to_latest_and_rejects_unknown_modes():
    assert training.checkpoint_retention(SimpleNamespace()) == "latest"
    assert training.checkpoint_retention(SimpleNamespace(checkpoint_retention="all")) == "all"
    with pytest.raises(ValueError, match="latest or all"):
        training.checkpoint_retention(SimpleNamespace(checkpoint_retention="some"))


def test_full_retention_slims_only_older_snapshots(tmp_path):
    slimmed = []

    class FakeLearner:
        def save_models(self, directory):
            (Path(directory) / "maca_state.th").write_text("full")

        def slim_checkpoint(self, directory):
            slimmed.append(Path(directory).name)

    args = SimpleNamespace(local_results_path=str(tmp_path), unique_token="run", use_wandb=False,
                           checkpoint_retention="all")
    logger = SimpleNamespace(console_logger=SimpleNamespace(info=lambda *a: None))
    for step in (0, 100, 200):
        training.save_checkpoint(args, FakeLearner(), logger, step)
    assert sorted(set(slimmed)) == ["0", "100"]  # the newest stays complete and resumable
    args.checkpoint_retention = "latest"
    slimmed.clear()
    training.save_checkpoint(args, FakeLearner(), logger, 300)
    assert slimmed == []


def test_slim_snapshot_keeps_analysis_state_and_refuses_training_resume(tmp_path):
    import torch
    from learners.maca_ppo_learner import SLIM_MARKER, slim_checkpoint
    from test_maca_integration import arguments, rollout_batch, learner
    args = arguments(tmp_path, token="slim", shared=True)
    batch = rollout_batch(args)
    model = learner(args, batch)
    for step in range(26):
        model.adapter.prepare(batch, step)
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    model.save_models(checkpoint)
    assert slim_checkpoint(checkpoint) and (checkpoint / SLIM_MARKER).exists()
    assert not slim_checkpoint(checkpoint)  # idempotent
    fresh = learner(arguments(tmp_path, token="resume", shared=True), batch)
    with pytest.raises(ValueError, match="cannot resume training"):
        fresh.load_models(checkpoint)
    analysis = learner(arguments(tmp_path, token="analysis", shared=True), batch)
    analysis.allow_slim_checkpoint = True
    analysis.load_models(checkpoint)
    a, b = analysis.adapter.pipeline, model.adapter.pipeline
    assert len(a.buffer.win_buffer) == len(b.buffer.win_buffer)
    assert len(a.buffer.loss_buffer) == len(b.buffer.loss_buffer)
    assert a.shaper.running_max_abs == b.shaper.running_max_abs and a.fit_version == b.fit_version
    for x, y in zip(a.reducer.net.state_dict().values(), b.reducer.net.state_dict().values()):
        assert torch.equal(x, y)
