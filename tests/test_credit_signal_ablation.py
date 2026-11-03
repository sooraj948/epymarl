import numpy as np
import pytest
import torch

from modules.maca_adapter import MACAAdapter
from modules.maca_signal_adapter import SignalMACAAdapter, adapter_class, random_derangement
from test_maca_integration import arguments, rollout_batch, learner, rng_snapshot, assert_rng_equal


def trained(tmp_path, signal, token, steps=26, **extra):
    args = arguments(tmp_path, token=token, shared=True)
    if signal is not None:
        args.maca["intrinsic_signal"] = signal
    args.maca.update(extra)
    batch = rollout_batch(args)
    torch.manual_seed(21)
    model = learner(args, batch)
    ledgers = []
    for step in range(steps):
        model.adapter.prepare(batch, step)
        ledgers.extend(model.adapter.last_ledgers)
    return model, batch, ledgers


def test_default_runs_keep_the_original_adapter(tmp_path):
    assert adapter_class({"beta": 0.1}) is MACAAdapter
    model, _, _ = trained(tmp_path, None, "default", steps=1)
    assert type(model.adapter) is MACAAdapter
    assert adapter_class({"intrinsic_signal": "cf_credit", "occupancy_level_input": None}) is MACAAdapter
    assert adapter_class({"intrinsic_signal": "factual_score"}) is SignalMACAAdapter
    assert adapter_class({"occupancy_level_input": False}) is SignalMACAAdapter
    args = arguments(tmp_path, token="yaml_defaults", shared=True)
    assert args.maca["intrinsic_signal"] == "cf_credit" and args.maca["occupancy_level_input"] is None
    batch = rollout_batch(args)
    yaml_default = learner(args, batch)
    assert type(yaml_default.adapter) is MACAAdapter
    assert "intrinsic_signal" not in vars(yaml_default.adapter.config)
    assert yaml_default.adapter.config.occupancy_level_input is True  # unchanged current default


def test_signals_share_scoring_and_change_only_applied_credit(tmp_path):
    cf, _, cf_rows = trained(tmp_path, "cf_credit", "cf")
    direct, _, direct_rows = trained(tmp_path, "factual_score", "direct")
    shuffled, _, shuffled_rows = trained(tmp_path, "shuffled_cf_credit", "shuffled")
    scored = 0
    for a, b, c in zip(cf_rows, direct_rows, shuffled_rows):
        for key in ("scored", "factual_score", "cf_means", "running_scale", "fit_version", "effective_weight"):
            assert a.get(key) == b.get(key) == c.get(key)
        if not a["scored"]:
            continue
        scored += 1
        cf_credit = np.asarray(a["normalized_credit"])
        np.testing.assert_allclose(b["cf_normalized_credit"], cf_credit)
        expected = a["factual_score"] / max(1e-8, a["running_scale"])
        np.testing.assert_allclose(b["normalized_credit"], [expected] * len(cf_credit))
        np.testing.assert_allclose(b["applied_credit"], np.asarray(b["normalized_credit"]) * b["effective_weight"])
        perm = c["shuffle_permutation"]
        assert all(p != i for i, p in enumerate(perm))  # no agent keeps its own credit
        np.testing.assert_allclose(c["normalized_credit"], cf_credit[perm])
        np.testing.assert_allclose(sorted(c["normalized_credit"]), sorted(cf_credit))
    assert scored > 0


def test_shuffle_rng_is_isolated_and_checkpointed(tmp_path):
    before = rng_snapshot()
    cf, batch, _ = trained(tmp_path, "cf_credit", "cf_rng")
    after_cf = rng_snapshot()
    _set(before)
    shuffled, _, _ = trained(tmp_path, "shuffled_cf_credit", "sh_rng")
    assert_rng_equal(after_cf, rng_snapshot())  # the ablation consumes no shared stream
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    shuffled.save_models(checkpoint)
    args = arguments(tmp_path, token="sh_restored", shared=True)
    args.maca["intrinsic_signal"] = "shuffled_cf_credit"
    restored = learner(args, batch)
    restored.load_models(checkpoint)
    assert (restored.adapter.pipeline.signal_rng.bit_generator.state
            == shuffled.adapter.pipeline.signal_rng.bit_generator.state)
    torch.testing.assert_close(restored.adapter.prepare(batch, 99), shuffled.adapter.prepare(batch, 99), rtol=0, atol=0)
    assert restored.adapter.last_ledgers == shuffled.adapter.last_ledgers


def _set(snapshot):
    import random
    np.random.set_state(snapshot[0])
    torch.random.set_rng_state(snapshot[1])
    random.setstate(snapshot[2])


def test_signal_mode_mismatch_and_legacy_checkpoints(tmp_path):
    shuffled, batch, _ = trained(tmp_path, "shuffled_cf_credit", "mismatch", steps=1)
    default = learner(arguments(tmp_path, token="plain", shared=True), batch)
    with pytest.raises(ValueError, match="configuration"):
        default.adapter.load_state_dict(shuffled.adapter.state_dict())
    legacy = default.adapter.state_dict()  # default (legacy) checkpoints still load as before
    default.adapter.load_state_dict(legacy)
    with pytest.raises(ValueError, match="configuration"):
        shuffled.adapter.load_state_dict(legacy)


def test_legacy_representation_and_invalid_settings(tmp_path):
    model, _, _ = trained(tmp_path, "factual_score", "nolevel", steps=1, occupancy_level_input=False)
    assert model.adapter.config.occupancy_level_input is False
    args = arguments(tmp_path, token="bad", shared=True)
    args.maca["intrinsic_signal"] = "random"
    with pytest.raises(ValueError, match="intrinsic_signal"):
        learner(args, rollout_batch(args))


def test_derangements_are_uniform_without_fixed_points():
    rng = np.random.default_rng(3)
    assert random_derangement(2, rng).tolist() == [1, 0]
    counts = {}
    for _ in range(3600):
        perm = tuple(random_derangement(4, rng))
        assert all(p != i for i, p in enumerate(perm))
        counts[perm] = counts.get(perm, 0) + 1
    assert len(counts) == 9 and min(counts.values()) > 300
