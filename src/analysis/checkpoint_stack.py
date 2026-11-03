"""Rebuild a run's EPyMARL stack from its Sacred config and load a checkpoint for analysis only.

The stack lives in an analysis-owned directory (the adapter writes its manifest
and donor cache there), never in the historical run directory. Optimizer
``step``/``zero_grad``, mixer ``fit`` and moment ``update`` are patched to raise,
so analysis cannot change any model or normalizer.
"""

from contextlib import contextmanager
from hashlib import sha256
import copy
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import torch as th

from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from controllers import REGISTRY as mac_REGISTRY
from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY


class QuietLogger:
    """Learner/runner logger that keeps statistics local and writes nothing."""

    def __init__(self):
        self.console_logger = logging.getLogger("gradient_alignment")
        self.stats = {}

    def log_stat(self, key, value, t):
        self.stats.setdefault(key, []).append((t, value))

    def print_recent_stats(self):
        pass


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_hashes(directory):
    return {p.name: file_sha256(p) for p in sorted(Path(directory).iterdir()) if p.is_file()}


def build_args(config, workdir, env_seed, batch_size_run=None):
    config = copy.deepcopy(config)
    config["env_args"] = dict(config["env_args"], seed=int(env_seed))
    config.update(use_cuda=False, use_wandb=False, use_tensorboard=False, save_model=False,
                  local_results_path=str(workdir), checkpoint_path="", evaluate=False)
    if batch_size_run is not None:
        # MACA requires buffer_size = batch_size = batch_size_run; keep them tied.
        config.update(batch_size_run=batch_size_run, batch_size=batch_size_run, buffer_size=batch_size_run)
    args = SimpleNamespace(**config)
    args.device = "cpu"
    args.unique_token = f"analysis_seed{config['seed']}"
    return args


# Fields added to MACAConfig after older checkpoints were written, with the value
# those checkpoints were trained under. Applied only when the checkpoint omits them.
LEGACY_MACA_DEFAULTS = {"global_critic_state": False, "occupancy_level_input": False}
# Fields set unconditionally by MACAAdapter._configure_algorithm that older
# checkpoints recorded differently; the recorded value defines the representation.
REPRESENTATION_FIELDS = ("occupancy_level_input",)


@contextmanager
def checkpoint_representation(recorded):
    """Build the adapter with the checkpoint's recorded representation and legacy fields."""
    from modules.maca_adapter import MACAAdapter
    original_configure, original_load = MACAAdapter._configure_algorithm, MACAAdapter.load_state_dict
    complete = {**{k: v for k, v in LEGACY_MACA_DEFAULTS.items() if k not in recorded}, **recorded}

    def configure(self, c, args):
        original_configure(self, c, args)
        for name in REPRESENTATION_FIELDS:
            setattr(c, name, complete[name])

    def load(self, state):
        state = dict(state, config={**complete, **state["config"]})
        return original_load(self, state)

    MACAAdapter._configure_algorithm, MACAAdapter.load_state_dict = configure, load
    try:
        yield complete
    finally:
        MACAAdapter._configure_algorithm, MACAAdapter.load_state_dict = original_configure, original_load


def recorded_maca_config(checkpoint_dir):
    path = Path(checkpoint_dir) / "maca_state.th"
    if not path.exists():
        return None
    state = th.load(path, map_location="cpu", weights_only=False)
    return None if state.get("adapter") is None else dict(state["adapter"]["config"])


def build_stack(config, workdir, env_seed, batch_size_run=None):
    """Runner, MAC and learner exactly as ``run_sequential`` builds them."""
    args = build_args(config, workdir, env_seed, batch_size_run)
    logger = QuietLogger()
    runner = r_REGISTRY[args.runner](args=args, logger=logger)
    info = runner.get_env_info()
    args.n_agents, args.n_actions, args.state_shape = info["n_agents"], info["n_actions"], info["state_shape"]
    scheme = {
        "state": {"vshape": info["state_shape"]},
        "obs": {"vshape": info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (info["n_actions"],), "group": "agents", "dtype": th.int},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "reward": {"vshape": (1,)} if args.common_reward else {"vshape": (args.n_agents,)},
    }
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    learner_class = le_REGISTRY[args.learner]
    if hasattr(learner_class, "extend_scheme"):
        learner_class.extend_scheme(args, scheme)
    buffer = ReplayBuffer(scheme, groups, args.buffer_size, info["episode_limit"] + 1,
                          preprocess=preprocess, device="cpu")
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)
    learner = learner_class(mac, buffer.scheme, logger, args)
    return SimpleNamespace(args=args, runner=runner, mac=mac, learner=learner, scheme=buffer.scheme,
                           episode_limit=info["episode_limit"], logger=logger)


def _forbid(owner, name, label):
    def blocked(*args, **kwargs):
        raise RuntimeError(f"Analysis must not call {label}")
    setattr(owner, name, blocked)


def freeze(stack):
    """Disable every state-changing path used by training."""
    learner = stack.learner
    for opt_name in ("agent_optimiser", "critic_optimiser"):
        opt = getattr(learner, opt_name)
        _forbid(opt, "step", f"{opt_name}.step")
    _forbid(learner, "train", "learner.train")
    _forbid(learner, "train_critic_sequential", "learner.train_critic_sequential")
    if getattr(learner, "rew_ms", None) is not None:
        _forbid(learner.rew_ms, "update", "reward moment update")
    adapter = getattr(learner, "adapter", None)
    if adapter is not None:
        _forbid(adapter, "prepare", "MACAAdapter.prepare")
        _forbid(adapter.pipeline, "process", "CreditPipeline.process")
        if adapter.pipeline.mixer:
            _forbid(adapter.pipeline.reducer, "fit", "mixer fit")
    for module in (learner.critic, learner.target_critic):
        module.eval().requires_grad_(False)
    return stack


def load_checkpoint(config, checkpoint_dir, workdir, env_seed, batch_size_run=None):
    recorded = recorded_maca_config(checkpoint_dir)
    if recorded is None:
        stack = build_stack(config, workdir, env_seed, batch_size_run)
        stack.learner.allow_slim_checkpoint = True  # analysis never trains
        stack.learner.load_models(str(checkpoint_dir))
        stack.legacy_fields = {}
    else:
        with checkpoint_representation(recorded) as complete:
            stack = build_stack(config, workdir, env_seed, batch_size_run)
            stack.learner.allow_slim_checkpoint = True  # analysis never trains
            stack.learner.load_models(str(checkpoint_dir))
        stack.legacy_fields = {k: complete[k] for k in LEGACY_MACA_DEFAULTS if k not in recorded}
    stack.checkpoint_dir = Path(checkpoint_dir)
    stack.checkpoint_step = int(Path(checkpoint_dir).name)
    return freeze(stack)


def model_fingerprint(stack):
    """Hash of every tensor/state that analysis must leave untouched."""
    learner = stack.learner
    digest = sha256()

    def add(name, value):
        digest.update(name.encode())
        if th.is_tensor(value):
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            digest.update(repr(value).encode())

    for prefix, module in (("agent", stack.mac.agent), ("critic", learner.critic),
                           ("target", learner.target_critic)):
        for key, value in module.state_dict().items():
            add(f"{prefix}.{key}", value)
    if getattr(learner, "rew_ms", None) is not None:
        for key in ("mean", "var", "count"):
            add(f"rew_ms.{key}", getattr(learner.rew_ms, key))
    adapter = getattr(learner, "adapter", None)
    if adapter is not None:
        p = adapter.pipeline
        add("adapter.episodes", adapter.episodes)
        add("adapter.returns", list(adapter.returns))
        add("shaper.scale", p.shaper.running_max_abs)
        add("pipeline.fit_version", p.fit_version)
        add("pipeline.score_divisor", p.score_divisor)
        add("buffer.len", len(p.buffer.win_buffer) + len(p.buffer.loss_buffer))
        if p.mixer:
            for key, value in p.reducer.net.state_dict().items():
                add(f"mixer.{key}", value)
    return digest.hexdigest()


@contextmanager
def seeded(seed):
    """Seed global torch RNG (categorical sampling) for one pool, restoring afterwards."""
    state = th.random.get_rng_state()
    th.manual_seed(int(seed))
    try:
        yield
    finally:
        th.random.set_rng_state(state)


def load_sacred_config(sacred_dir):
    return json.loads((Path(sacred_dir) / "config.json").read_text())
