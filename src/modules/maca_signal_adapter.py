"""Opt-in intrinsic-signal ablations for MACA (walkthroughs 111-113).

``maca.intrinsic_signal``:
- ``cf_credit`` (default): unchanged factual-minus-mean-CF credit.
- ``factual_score``: every agent receives the same factual score, divided by the
  same running CF scale (updated once, by the unchanged CF computation that still
  runs in the shadow), clipped only if the CF path clips.
- ``shuffled_cf_credit``: the normalized CF credits are reassigned between agents by
  a uniform per-episode derangement from a separate, checkpointed generator.

``maca.occupancy_level_input`` (optional) reproduces controls trained before level
inputs became the default. This adapter is only used when one of these keys is set,
so default runs keep the original adapter, RNG streams and outputs exactly.
"""

import numpy as np

from maca.credit_pipelines import CreditPipeline
from .maca_adapter import DEFAULT_ABLATION_SETTINGS, MACAAdapter, without_default_ablation_settings

SIGNALS = ("cf_credit", "factual_score", "shuffled_cf_credit")
SIGNAL_OPTIONS = {"intrinsic_signal", "occupancy_level_input"}
SHUFFLE_SEED_OFFSET = 5_000_011


def random_derangement(n, rng):
    """Uniform permutation with no fixed points (rejection sampling); n >= 2."""
    if n < 2:
        raise ValueError("A derangement needs at least two agents")
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


class SignalCreditPipeline(CreditPipeline):
    """Applies the configured signal after the unchanged scoring/normalization."""

    def process(self, *args, **kwargs):
        credit, ledger = super().process(*args, **kwargs)
        if self.intrinsic_signal == "cf_credit" or not ledger.get("scored"):
            return credit, ledger
        credit = np.asarray(credit, dtype=np.float64)
        ledger["cf_normalized_credit"] = credit.tolist()
        if self.intrinsic_signal == "factual_score":
            scale = max(1e-8, float(self.shaper.running_max_abs))
            direct = float(ledger["factual_score"]) / scale
            if self.shaper.clip_val is not None:
                direct = float(np.clip(direct, -self.shaper.clip_val, self.shaper.clip_val))
            applied = np.full_like(credit, direct)
            ledger["direct_score_normalized"] = direct
        else:
            perm = random_derangement(len(credit), self.signal_rng)
            applied = credit[perm]
            ledger["shuffle_permutation"] = perm.tolist()
            ledger["shuffle_numerically_unchanged"] = bool(np.allclose(applied, credit))
        ledger["intrinsic_signal"] = self.intrinsic_signal
        ledger["normalized_credit"] = applied.tolist()
        return applied, ledger


class SignalMACAAdapter(MACAAdapter):
    options = MACAAdapter.options | SIGNAL_OPTIONS

    def __init__(self, args, scheme, critic, logger, policy_mac=None):
        signal = args.maca.get("intrinsic_signal", "cf_credit")
        if signal not in SIGNALS:
            raise ValueError(f"maca.intrinsic_signal must be one of {SIGNALS}")
        if "occupancy_level_input" in args.maca and not isinstance(args.maca["occupancy_level_input"], bool):
            raise ValueError("maca.occupancy_level_input must be a boolean")
        super().__init__(args, scheme, critic, logger, policy_mac=policy_mac)
        p = self.pipeline
        p.__class__ = SignalCreditPipeline
        # Stored on the pipeline so the existing state_dict/load_state_dict round-trips it.
        p.intrinsic_signal = signal
        p.signal_rng = np.random.default_rng(args.seed + SHUFFLE_SEED_OFFSET)

    def _configure_algorithm(self, c, args):
        super()._configure_algorithm(c, args)
        if "occupancy_level_input" in args.maca:
            c.occupancy_level_input = bool(args.maca["occupancy_level_input"])

    def _manifest_details(self, args):
        details = super()._manifest_details(args)
        details["intrinsic_signal"] = args.maca.get("intrinsic_signal", "cf_credit")
        details["intrinsic_signal_rng"] = f"numpy default_rng(seed + {SHUFFLE_SEED_OFFSET}), checkpointed"
        return details


def opt_in_settings(maca_settings):
    """Drop signal keys left at their defaults so default runs see the historical settings exactly."""
    return without_default_ablation_settings(maca_settings)


def adapter_class(maca_settings):
    return SignalMACAAdapter if SIGNAL_OPTIONS & set(opt_in_settings(maca_settings)) else MACAAdapter
