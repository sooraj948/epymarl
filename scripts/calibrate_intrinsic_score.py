"""Offline beta calibration for the common-factual-score ablation.

Matches the RMS of injected, policy-normalized intrinsic increments at unit beta
cap between CF credit and the broadcast factual score, using recorded ledgers of
the pinned control runs. No rollouts; reads only Sacred configs and ledgers.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_paths import open_ledger, resolve_result_path  # noqa: E402

DEFAULT_MANIFEST = ROOT / "scripts/manifests/credit_signal_controls.json"


def find_ledger(sacred_dir, seed):
    config = json.loads((sacred_dir / "config.json").read_text())
    if int(config["seed"]) != int(seed):
        raise ValueError(f"{sacred_dir}: config seed {config['seed']} != manifest seed {seed}")
    base = resolve_result_path(config["local_results_path"]) / "maca"
    matches = sorted(base.glob(f"{config['name']}_seed{seed}_*/credit_episodes.jsonl*"))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one ledger for {config['name']} seed {seed}, found {len(matches)}")
    return config, matches[0]


def episode_increments(record, beta, clip_limit, standardised):
    """Per-agent per-transition increments at unit beta cap for one scored episode."""
    fraction = float(record["effective_weight"]) / beta
    length = int(record["episode_length"])
    sigma = float(record["reward_std"]) if standardised else 1.0
    if not (length > 0 and sigma > 0 and math.isfinite(sigma)):
        raise ValueError(f"Invalid episode length or reward std in episode {record['episode']}")
    scale = float(record["running_scale"])
    cf = np.asarray(record["normalized_credit"], dtype=np.float64)
    direct = float(record["factual_score"]) / max(1e-8, scale)
    if clip_limit is not None:
        direct = float(np.clip(direct, -clip_limit, clip_limit))
    factor = fraction / (length * sigma)
    return factor * cf, factor * np.full_like(cf, direct), length


def seed_mean_squares(ledger, beta, clip_limit, standardised):
    num_cf = num_direct = weight = 0.0
    scored = total = 0
    with open_ledger(ledger) as stream:
        for line in stream:
            record = json.loads(line)
            total += 1
            if not record.get("scored"):
                continue
            scored += 1
            cf, direct, length = episode_increments(record, beta, clip_limit, standardised)
            num_cf += length * float(np.sum(cf ** 2))
            num_direct += length * float(np.sum(direct ** 2))
            weight += length * cf.size
    if weight == 0:
        raise ValueError(f"{ledger}: no scored episodes")
    return {"ms_cf": num_cf / weight, "ms_direct": num_direct / weight,
            "scored_episodes": scored, "ledger_episodes": total}


def calibrate_task(task, spec, clip_limit, verify_hashes=True):
    beta = float(spec["beta"])
    seeds = []
    for run in spec["runs"]:
        config, ledger = find_ledger(ROOT / run["sacred"], run["seed"])
        with open_ledger(ledger, "rb") as stream:
            digest = sha256(stream.read()).hexdigest()
        if verify_hashes and digest != run["ledger_sha256"]:
            raise ValueError(f"Ledger hash mismatch for {ledger}")
        if config["env_args"]["key"] != task or abs(float(config["maca"]["beta"]) - beta) > 1e-12:
            raise ValueError(f"{run['sacred']} does not match task {task} / beta {beta}")
        stats = seed_mean_squares(ledger, beta, clip_limit, bool(config["standardise_rewards"]))
        seeds.append({"seed": run["seed"], "sacred": run["sacred"], "ledger": str(ledger),
                      "ledger_sha256": digest, **stats})
    ms_cf = float(np.mean([s["ms_cf"] for s in seeds]))
    ms_direct = float(np.mean([s["ms_direct"] for s in seeds]))
    if not (ms_direct > 0 and math.isfinite(ms_direct)):
        raise ValueError(f"{task}: direct-score RMS is zero or nonfinite; calibration fails")
    k = math.sqrt(ms_cf / ms_direct) if ms_cf > 0 else float("nan")
    return {"task": task, "control": spec["control"], "cf_beta": beta,
            "rms_ratio_k": k, "direct_beta": beta * min(1.0, k) if math.isfinite(k) else beta,
            "exact_match_beta": beta * k if math.isfinite(k) else None,
            "reduction_only_binds": bool(math.isfinite(k) and k > 1),
            "cf_signal_measurable": ms_cf > 0, "rms_cf": math.sqrt(ms_cf), "rms_direct": math.sqrt(ms_direct),
            "convention": "unit-beta-cap increments f_e*credit_norm/(T_e*sigma_e); transition-weighted within seed, "
                          "seeds averaged equally; direct = S_factual / M_CF, clipped only if the CF path clips",
            "clip_limit": clip_limit, "seeds": seeds}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, help="calibration JSON (default: print only)")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    clip = manifest.get("clip_limit")
    results = {task: calibrate_task(task, spec, None if clip is None else float(clip))
               for task, spec in manifest["tasks"].items()}
    payload = {"schema_version": 1, "manifest": str(args.manifest.resolve()),
               "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(), "tasks": results}
    for task, r in results.items():
        print(f"{task}: k={r['rms_ratio_k']:.10f} cf_beta={r['cf_beta']} direct_beta={r['direct_beta']:.10f}"
              f"{' (reduction-only cap binds)' if r['reduction_only_binds'] else ''}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    main()
