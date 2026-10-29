"""Offline augmented-target mixer refits and the archived eight-scenario probe.

Only regressors are trained. No environment is instantiated or stepped. Frozen
critics and all factual episodes, donors and evaluation cases come from disk.
"""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiment_paths import ROOT, create_run_directory, describe_jobs, resolve_result_path
from diagnose_mixer_fit_limits import split_indices
from probe_frozen_scenarios import frozen_models

sys.path.insert(0, str(ROOT / "src"))
from maca.credit_pipelines import occupancy_goal_context
from maca.encoders import StateActionOccupancyEncoder
from maca.reducers import TrajectoryReturnRegressor


PROBES = ROOT / "results/scenario_probes"
SOURCES = (
    ("8x8_3p2f", "8x8_3p2f__frozen-critic+saved-mixer-probe__reward-norm__1902154__1seeds__20261028T182939Z_097lfw62"),
    ("10x10_3p3f", "lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r"),
)
PATTERNS = (
    "all_near_no_load", "pair_collect_a2_wanders", "essential_a2_missing", "split_insufficient",
    "one_per_food_insufficient", "all_load_pair_suffices", "pair_plus_solo_collect", "a1_bridges_two_coalitions",
)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def board_id(state):
    public = dict(food_grid=np.asarray(state["food_grid"]).tolist(), players=[
        dict(position=list(map(int, p["position"])), level=int(p["level"])) for p in state["players"]])
    return hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()


def augmented_score(values, rewards, reward_mean, reward_std):
    """Mean pre-action V plus prior, undiscounted standardized rewards."""
    values = np.asarray(values, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)
    if values.ndim != 1 or values.shape != rewards.shape or not len(values):
        raise ValueError("One value and reward are required per pre-action state")
    standardized = (rewards - reward_mean) / reward_std
    # Excludes r[t]: V(s[t]) already predicts that transition's future reward.
    collected = np.r_[0., np.cumsum(standardized[:-1])]
    result = float(np.mean(values + collected))
    assert np.isfinite(result)
    return result


def reconstructed_rewards(record):
    food = np.asarray([np.sum(state["food_grid"]) for state in record.states]
                      + [np.sum(record.final_state["food_grid"])], dtype=np.float64)
    rewards = -np.diff(food) / food[0]
    assert np.all(rewards >= 0)
    assert np.isclose(rewards.sum(), record.env_reward, atol=1e-6)
    return rewards


def signature(record, encoder, config):
    blocks = encoder.encode_per_agent(record["trajectories"], config.n_agents, config)
    context = occupancy_goal_context(record["states"], record["final_state"], config)
    return blocks, context


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(x, y, indices, seed, config, path):
    torch.manual_seed(seed)
    model = TrajectoryReturnRegressor(x.shape[1], epochs=config.mixer_epochs,
        batch_size=config.mixer_batch_size, seed=seed)
    model.fit(x[indices], y[indices])
    torch.save(dict(weights=model.net.state_dict(), input_dim=x.shape[1], seed=seed,
                    epochs=model.epochs, batch_size=model.batch_size, train_indices=indices), path)
    return model


def process_task(task, folder, output):
    source = resolve_result_path(PROBES / folder)
    metadata = json.loads((source / "metadata.json").read_text())
    selected = next(s for s in metadata["selected"] if task.split("_")[0] in s["task"])
    selected = json.loads(json.dumps(selected))
    selected["checkpoint"] = str(resolve_result_path(selected["checkpoint"]))
    selected["config"] = str(resolve_result_path(selected["config"]))
    checkpoint = Path(selected["checkpoint"])
    protected = [checkpoint / name for name in ("critic.th", "agent.th", "maca_state.th")]
    hashes = {str(path): digest(path) for path in protected}
    config, args, scorer, actor, original_mixer, adapter = frozen_models(selected)
    config.mixer_epochs = int(adapter["config"].get("mixer_epochs", 20))
    config.mixer_batch_size = int(adapter["config"].get("mixer_batch_size", 64))
    encoder = StateActionOccupancyEncoder(config.grid_size, config.action_dim)
    records = list(adapter["buffer"].loss_buffer) + list(adapter["buffer"].win_buffer)
    x, y, returns, boards = [], [], [], []
    for record in records:
        rewards = reconstructed_rewards(record)
        blocks = encoder.encode_per_agent(record.raw_trajectories, config.n_agents, config)
        context = occupancy_goal_context(record.states, record.final_state, config)
        rebuilt = np.concatenate([*blocks, context])
        np.testing.assert_allclose(rebuilt, record.joint_signature, atol=1e-7)
        x.append(record.joint_signature)
        y.append(augmented_score(scorer.values(record.states), rewards,
                                 scorer.reward_mean, scorer.reward_std))
        returns.append(record.env_reward)
        boards.append(board_id(record.states[0]))
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    returns = np.asarray(returns)
    train, test = split_indices(returns, boards)
    assert len(train) + len(test) == len(records) == 1000
    assert not set(train) & set(test)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    print(task, "dataset", len(records), "split", len(train), len(test), "target range",
          float(y.min()), float(y.max()), flush=True)

    # The table is evaluated on archived scripted factual episodes, never on CF
    # rollouts or on episodes used to train the regressor.
    cases, eval_x, case_info = [], [], []
    donors = adapter["pipeline"]["random_donor_trajectories"]
    assert len(donors) == 16
    with gzip.open(source / "trajectories.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            result, record = row["result"], row["factual"]
            if result["task"] != config.env_name:
                continue
            assert board_id(record["states"][0]) not in set(boards), "Probe board appears in fit buffer"
            blocks, context = signature(record, encoder, config)
            first = len(eval_x)
            eval_x.append(np.concatenate([*blocks, context]))
            for ego in range(config.n_agents):
                for donor in donors:
                    hybrid = list(blocks)
                    hybrid[ego] = encoder._create_behavioral_signature(
                        donor[ego][:len(record["states"])], ego, config)
                    sig = np.concatenate([*hybrid, context])
                    # Only the selected occupancy block changes; context is factual.
                    np.testing.assert_array_equal(sig[-len(context):], context)
                    eval_x.append(sig)
            teacher = augmented_score(scorer.values(record["states"]), record["rewards"],
                                      scorer.reward_mean, scorer.reward_std)
            info = dict(task=task, pattern=result["pattern"], control=result["control"],
                        reset_seed=result["reset_seed"], env_return=result["env_return"],
                        teacher_factual=teacher, offset=first)
            for ego in range(3):
                info[f"old_mixer_credit_a{ego}"] = result["saved_mixer"]["raw_credit"][ego]
            case_info.append(info)
    eval_x = np.asarray(eval_x, dtype=np.float32)
    assert eval_x.shape[1] == x.shape[1]
    np.savez_compressed(output / f"{task}_dataset.npz", x=x, target=y, env_return=returns,
        train=train, test=test, boards=np.asarray(boards), evaluation_signatures=eval_x)
    (output / f"{task}_evaluation_cases.json").write_text(json.dumps(case_info, indent=2) + "\n")

    fits = []
    for seed in (0, 1, 2):
        # Independent diagnostics; test labels do not select epochs or weights.
        diagnostic = fit(x, y, train, seed, config, output / f"{task}_holdout_seed{seed}.th")
        predictions = diagnostic.transform(x).ravel()
        row = dict(task=task, seed=seed, fit="held_out", train_n=len(train), test_n=len(test),
                   train_mse=float(np.mean((predictions[train] - y[train]) ** 2)),
                   test_mse=float(np.mean((predictions[test] - y[test]) ** 2)),
                   test_mae=float(np.mean(abs(predictions[test] - y[test]))),
                   test_mean_baseline_mse=float(np.mean((y[test] - y[train].mean()) ** 2)))
        fits.append(row)
        # Final independent fits use the complete saved buffer, as online refits do.
        model = fit(x, y, np.arange(len(x)), seed, config, output / f"{task}_full_seed{seed}.th")
        pred = model.transform(eval_x).ravel().astype(np.float64)
        np.save(output / f"{task}_predictions_seed{seed}.npy", pred)
        for info in case_info:
            start = info["offset"]
            factual = float(pred[start])
            cf = pred[start + 1:start + 49].reshape(3, 16).mean(axis=1)
            case = dict(info, seed=seed, mixer_factual=factual)
            for ego in range(3):
                case[f"mixer_cf_a{ego}"] = float(cf[ego])
                case[f"credit_a{ego}"] = float(factual - cf[ego])
            cases.append(case)
        print(task, "fit seed", seed, "heldout MSE", row["test_mse"],
              "full-buffer MSE", float(np.mean((model.transform(x).ravel() - y) ** 2)), flush=True)
    for path in protected:
        assert digest(path) == hashes[str(path)], f"Source checkpoint changed: {path}"
    source_info = dict(task=task, probe_source=str(source), selected=selected,
        source_hashes=hashes, archive_sha256=digest(source / "trajectories.jsonl.gz"),
        buffered_records=len(records), return_counts=dict(Counter(
            "zero" if r <= 0 else "full" if r >= 1 - 1e-6 else "partial" for r in returns)),
        epochs=config.mixer_epochs, batch_size=config.mixer_batch_size,
        occupancy_level_input=config.occupancy_level_input, input_dim=x.shape[1],
        heldout_train_n=len(train), heldout_test_n=len(test))
    return cases, fits, source_info


def summarize(cases):
    summary = []
    for task in dict.fromkeys(r["task"] for r in cases):
        for pattern in PATTERNS:
            rows = [r for r in cases if r["task"] == task and r["pattern"] == pattern and not r["control"]]
            if not rows:
                continue
            assert len(rows) == 15  # Five layouts, three independent full-buffer fits.
            result = dict(task=task, pattern=pattern, layouts=5, mixer_initializations=3)
            keys = ["env_return", "teacher_factual", "mixer_factual"]
            keys += [f"{name}_a{i}" for name in ("mixer_cf", "credit", "old_mixer_credit") for i in range(3)]
            for key in keys:
                result[key] = float(np.mean([r[key] for r in rows]))
            for i in range(3):
                per_seed = [np.mean([r[f"credit_a{i}"] for r in rows if r["seed"] == seed]) for seed in (0, 1, 2)]
                result[f"credit_init_sd_a{i}"] = float(np.std(per_seed, ddof=1))
                np.testing.assert_allclose(result[f"credit_a{i}"], result["mixer_factual"] - result[f"mixer_cf_a{i}"], atol=1e-7)
            summary.append(result)
    assert len(summary) == 8
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    cli = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs = [dict(method="augmented-mixer-splice-offline", seed=seed, budget_steps=step,
                 command=["--config=maca_mappo", "standardise_rewards=True"])
            for seed, step in ((2875, 1902154), (1587, 3805140))]
    output = cli.output or create_run_directory(ROOT / "results/augmented_mixer_scenarios",
        describe_jobs(jobs, [task for task, _ in SOURCES]))
    output.mkdir(parents=True, exist_ok=True)
    cases, fits, sources = [], [], []
    for task, folder in SOURCES:
        task_cases, task_fits, source = process_task(task, folder, output)
        cases.extend(task_cases); fits.extend(task_fits); sources.append(source)
        write_csv(output / "case_predictions.csv", cases)
        write_csv(output / "fit_diagnostics.csv", fits)
    summary = summarize(cases)
    write_csv(output / "scenario_summary.csv", summary)
    metadata = dict(sources=sources, mixer_initializations=[0, 1, 2], split_seed=42,
        target="mean_t[V_frozen(s_t) + sum_{k<t}(r_k-reward_mean)/reward_std]",
        discount="Augmentation is undiscounted, as discussed; frozen V was trained with gamma=.99",
        architecture="Original 128/64 Linear-BatchNorm-ReLU regressor; Adam lr=.001, 20 epochs, batch 64",
        table_fit="Fresh independent full-buffer fits; mean across three initializations and five layouts",
        heldout_diagnostics="Separate board-disjoint outcome-stratified 80/20 fits; no hyperparameter selection",
        counterfactual="Original 16 donor occupancy blocks; factual partners and all food/level context held fixed; no zero-reward assumption",
        outputs="Raw differences only, before original eligibility, beta, normalization or injection",
        source_checkpoints_unchanged=True, environment_rollouts=0, policy_critic_training=False,
        limitations="Factual holdout error does not validate splice predictions. Marginal occupancies omit order; partial outcomes are sparse in saved training buffers. Tasks use different reward units and historical feature schemas.")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for row in summary:
        print(row["task"], row["pattern"], "S", round(row["mixer_factual"], 4),
              "CF", [round(row[f"mixer_cf_a{i}"], 4) for i in range(3)],
              "C", [round(row[f"credit_a{i}"], 4) for i in range(3)], flush=True)
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
