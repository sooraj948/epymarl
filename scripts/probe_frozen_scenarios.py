"""Probe three-player LBF scenarios with the best available frozen MAPPO critic.

No training: native sampled boards, scripted factual behavior, native random-ego
action replays, and the checkpoint's original mixer/donor shaping calculation.
"""

import argparse
from collections import deque
from copy import deepcopy
import csv
import gzip
import hashlib
from itertools import permutations, product
import json
import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

import gymnasium as gym
import lbforaging  # noqa: F401
import numpy as np
import torch

from experiment_paths import ROOT, create_run_directory, describe_jobs

sys.path.insert(0, str(ROOT / "src"))
from maca.action_replay import action_replay_counterfactuals, reconstruct_initial_board
from maca.config import MACAConfig
from maca.credit_pipelines import observations_from_state, occupancy_goal_context
from maca.encoders import StateActionOccupancyEncoder
from maca.reducers import TrajectoryReturnRegressor
from maca.trajectory_logging import capture_lbf_state, to_jsonable
from modules.agents.rnn_agent import RNNAgent
from modules.critics.centralV import CentralVCritic
from modules.maca_adapter import EPyMARLScorer


TASKS = ("lbforaging:Foraging-8x8-3p-2f-v3", "lbforaging:Foraging-10x10-3p-3f-v3")
MOVES = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}


def checkpoint_candidates():
    models = {}
    for directory, _, files in os.walk(ROOT / "results"):
        if "critic.th" in files or "mixer.th" in files:
            p = Path(directory)
            if p.name.isdigit():
                models.setdefault(p.parent.name, []).append(p)
    rows, unreadable = [], []
    for p in (ROOT / "results/sacred").glob("*/*/*/config.json"):
        try:
            config = json.loads(p.read_text())
            task = config.get("env_args", {}).get("key")
            if task not in TASKS:
                continue
            metrics = json.loads((p.parent / "metrics.json").read_text())
        except (OSError, ValueError):
            unreadable.append(str(p))
            continue
        test = metrics.get("test_return_mean", {})
        steps, values = test.get("steps", []), test.get("values", [])
        if not steps:
            continue
        prefix = f"{config['name']}_seed{config['seed']}_{task}_"
        for token, paths in models.items():
            if not token.startswith(prefix):
                continue
            for path in paths:
                step = int(path.name)
                index = min(range(len(steps)), key=lambda i: abs(steps[i] - step))
                recent = values[max(0, index - 4):index + 1]
                rows.append(dict(task=task, algorithm=p.parts[-4], sacred_run=p.parent.name,
                    seed=config["seed"], checkpoint=str(path), step=step,
                    test_step=steps[index], test_return=values[index],
                    test_gap=abs(steps[index] - step), test_last5=float(np.mean(recent)),
                    config=str(p), critic_type=config.get("critic_type")))
    return rows, unreadable


def ranking(row):
    return (row.get("common_evaluation", {}).get("mean_return", -1),
            row["test_return"], row["test_last5"], -row["test_gap"])


def evaluate_candidate(payload):
    row, episodes = payload
    torch.set_num_threads(1)
    args = json.loads(Path(row["config"]).read_text())
    args.update(n_agents=3, n_actions=6, device="cpu")
    args = SimpleNamespace(**args)
    c = MACAConfig.from_env_name(row["task"])
    c.max_ep_len = args.env_args["time_limit"]
    actor = RNNAgent(c.obs_dim_flat + (3 if args.obs_agent_id else 0), args)
    actor.load_state_dict(torch.load(Path(row["checkpoint"])/"agent.th", map_location="cpu", weights_only=True))
    actor.eval().requires_grad_(False)
    result = deepcopy(row)
    result["common_evaluation"] = evaluate_actor(actor, args, c, episodes)
    return result


def frozen_models(selected):
    args = json.loads(Path(selected["config"]).read_text())
    args.update(n_agents=3, n_actions=6, device="cpu")
    args = SimpleNamespace(**args)
    c = MACAConfig.from_env_name(selected["task"])
    c.seed, c.gamma, c.max_ep_len = args.seed, args.gamma, args.env_args["time_limit"]
    c.mean_advantage_score = c.gae_advantage_score = c.negate_mean_advantage_score = True
    c.ppo_gae_lambda = getattr(args, "maca", {}).get("ppo_gae_lambda", .95)
    path = Path(selected["checkpoint"])
    critic = CentralVCritic({"state": {"vshape": c.n_agents * c.obs_dim_flat}}, args)
    critic.load_state_dict(torch.load(path / "critic.th", map_location="cpu", weights_only=True))
    critic.eval().requires_grad_(False)
    scorer = EPyMARLScorer(critic, c)
    if not (path / "maca_state.th").exists():
        actor = RNNAgent(c.obs_dim_flat + (3 if args.obs_agent_id else 0), args)
        actor.load_state_dict(torch.load(path / "agent.th", map_location="cpu", weights_only=True))
        actor.eval().requires_grad_(False)
        selected.update(reward_mean=None, reward_std=None, intrinsic_scale=None,
            occupancy_level_input=None, beta=None, running_return=None,
            critic_sha256=hashlib.sha256((path / "critic.th").read_bytes()).hexdigest())
        return c, args, scorer, actor, None, None
    state = torch.load(path / "maca_state.th", map_location="cpu", weights_only=False)
    mean, std = state["adapter"]["reward_moments"]
    scorer.set_reward_normalization(mean, std)
    adapter = state["adapter"]
    c.occupancy_goal_input = True
    c.occupancy_level_input = adapter["config"].get("occupancy_level_input", False)
    mixer = TrajectoryReturnRegressor(adapter["mixer"]["0.weight"].shape[1], seed=c.seed)
    mixer.net.load_state_dict(adapter["mixer"])
    mixer.net.eval().requires_grad_(False)
    actor = RNNAgent(c.obs_dim_flat + (3 if args.obs_agent_id else 0), args)
    actor.load_state_dict(torch.load(path / "agent.th", map_location="cpu", weights_only=True))
    actor.eval().requires_grad_(False)
    selected.update(reward_mean=mean, reward_std=std,
        intrinsic_scale=adapter["shaper"]["running_max_abs"],
        occupancy_level_input=c.occupancy_level_input,
        beta=args.maca["beta"], running_return=float(np.mean(adapter["returns"])),
        critic_sha256=hashlib.sha256((path / "critic.th").read_bytes()).hexdigest())
    return c, args, scorer, actor, mixer, adapter


def evaluate_actor(actor, args, c, episodes):
    """Greedy evaluation on common new seeds, preserving native Gymma inputs."""
    env = None
    returns = []
    try:
        for seed in range(10_000, 10_000 + episodes):
            if env is not None:
                env.close()
            env = gym.make(c.env_name)
            obs, _ = env.reset(seed=seed)
            hidden = actor.init_hidden().expand(3, -1).clone()
            total = 0.
            for _ in range(c.max_ep_len):
                x = torch.as_tensor(np.asarray(obs).reshape(3, -1), dtype=torch.float32)
                if args.obs_agent_id:
                    x = torch.cat((x, torch.eye(3)), dim=-1)
                with torch.no_grad():
                    logits, hidden = actor(x, hidden)
                obs, rewards, terminated, truncated, _ = env.step(logits.argmax(-1).tolist())
                total += sum(rewards)
                if np.all(terminated) or np.all(truncated):
                    break
            returns.append(float(total))
    finally:
        if env is not None:
            env.close()
    return dict(episodes=episodes, first_reset_seed=10_000, mean_return=float(np.mean(returns)),
                perfect_fraction=float(np.mean(np.isclose(returns, 1))), returns=returns)


def distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


def route(start, goal, blocked, size):
    parents = {start: None}
    queue = deque([start])
    while queue:
        point = queue.popleft()
        if point == goal:
            path = []
            while parents[point] is not None:
                point, action = parents[point]
                path.append(action)
            return path[::-1]
        for action, (dy, dx) in MOVES.items():
            new = point[0] + dy, point[1] + dx
            if (0 <= new[0] < size and 0 <= new[1] < size
                    and new not in blocked and new not in parents):
                parents[new] = point, action
                queue.append(new)
    return None


class ScriptedEpisode:
    def __init__(self, env, config, seed, initial):
        self.env, self.config, self.seed = env, config, seed
        self.obs = reconstruct_initial_board(env, initial, seed=seed)
        self.initial = capture_lbf_state(env)
        self.foods = [tuple(map(int, p)) for p in np.argwhere(env.unwrapped.field)]
        self.states, self.actions, self.rewards = [], [], []
        self.trajectories = [[], [], []]

    def step(self, actions):
        if len(self.states) >= self.config.max_ep_len:
            raise ValueError("Script exceeds episode horizon")
        self.states.append(capture_lbf_state(self.env))
        assert np.array_equal(np.asarray(self.obs).reshape(3, -1),
                              np.asarray(observations_from_state(self.states[-1], self.config)))
        for ego in range(3):
            self.trajectories[ego].append((np.asarray(self.obs[ego]).flatten(), int(actions[ego])))
        self.actions.append(list(actions))
        self.obs, reward, terminated, truncated, _ = self.env.step(actions)
        self.rewards.append(float(sum(reward)))
        if (np.all(terminated) or np.all(truncated)) and len(self.states) < self.config.max_ep_len:
            raise ValueError("Probe unexpectedly ended early")

    def positions(self):
        return [tuple(p.position) for p in self.env.unwrapped.players]

    def navigate(self, assignments):
        """Assign distinct near-food/far cells and execute collision-free routes."""
        positions = self.positions()
        field = self.env.unwrapped.field
        size = self.config.grid_size
        food_cells = set(map(tuple, np.argwhere(field)))
        options = []
        for ego, target in enumerate(assignments):
            if target == "stay":
                candidates = [positions[ego]]
            elif target == "far":
                cells = [(y, x) for y in range(size) for x in range(size)
                         if (y, x) not in food_cells and
                         min(distance((y, x), f) for f in self.foods) >= 3]
                candidates = sorted(cells, key=lambda p: (-min(distance(p, f) for f in self.foods),
                                                         distance(p, positions[ego]), p))[:6]
            else:
                food = self.foods[target]
                candidates = [(food[0] + dy, food[1] + dx) for dy, dx in MOVES.values()
                              if 0 <= food[0] + dy < size and 0 <= food[1] + dx < size
                              and (food[0] + dy, food[1] + dx) not in food_cells]
            options.append(candidates)
        choices = [goals for goals in product(*options) if len(set(goals)) == 3]
        choices.sort(key=lambda goals: sum(distance(p, g) for p, g in zip(positions, goals)))
        for goals in choices:
            for order in permutations(range(3)):
                simulated = positions.copy()
                actions = []
                for ego in order:
                    blocked = food_cells | {p for j, p in enumerate(simulated) if j != ego}
                    path = route(simulated[ego], goals[ego], blocked, size)
                    if path is None:
                        break
                    for action in path:
                        joint = [0, 0, 0]
                        joint[ego] = action
                        actions.append(joint)
                    simulated[ego] = goals[ego]
                else:
                    if len(self.states) + len(actions) > self.config.max_ep_len - 2:
                        continue
                    for joint in actions:
                        before = self.positions()
                        self.step(joint)
                        for ego, action in enumerate(joint):
                            dy, dx = MOVES.get(action, (0, 0))
                            assert self.positions()[ego] == (before[ego][0]+dy, before[ego][1]+dx)
                    assert self.positions() == list(goals)
                    return
        raise ValueError("No short collision-free script for this layout")

    def finish(self, loaders=(), wanderer=None):
        rng = np.random.default_rng(500_000 + self.seed)
        while len(self.states) < self.config.max_ep_len:
            joint = [5 if ego in loaders else 0 for ego in range(3)]
            if wanderer is not None:
                current = self.positions()[wanderer]
                available = []
                for action, (dy, dx) in MOVES.items():
                    point = current[0]+dy, current[1]+dx
                    if (0 <= point[0] < self.config.grid_size and 0 <= point[1] < self.config.grid_size
                            and point not in self.positions() and
                            min(distance(point, food) for food in self.foods) >= 3
                            and self.env.unwrapped.field[point] == 0):
                        available.append(action)
                joint[wanderer] = int(rng.choice(available)) if available else 0
            self.step(joint)

    def record(self, pattern, control, food_ids):
        assert len(self.states) == 50
        return dict(pattern=pattern, control=control, reset_seed=self.seed, food_ids=food_ids,
                    states=self.states, actions=self.actions, rewards=self.rewards,
                    trajectories=self.trajectories, final_state=capture_lbf_state(self.env),
                    env_return=float(sum(self.rewards)))


def choose_foods(initial, kind):
    foods = list(map(tuple, np.argwhere(initial["food_grid"])))
    grid = np.asarray(initial["food_grid"])
    levels = [p["level"] for p in initial["players"]]
    for order in permutations(range(len(foods))):
        f = [int(grid[foods[i]]) for i in order]
        if kind == "all_required" and f[0] > sum(levels)-min(levels) and f[1] > levels[2]:
            return order
        if kind == "pair" and max(levels[:2]) < f[0] <= sum(levels[:2]):
            return order
        if kind == "scatter" and all(food > level for food, level in zip(f, levels)):
            return order
        if kind == "redundant" and max(levels) < f[0] <= sum(levels)-max(levels):
            return order
        if kind == "parallel" and max(levels[:2]) < f[0] <= sum(levels[:2]) and f[1] <= levels[2]:
            return order
        if kind == "bridge" and (max(levels[:2]) < f[0] <= sum(levels[:2])
                                  and max(levels[1:]) < f[1] <= sum(levels[1:])):
            return order
    return None


def build_family(env, c, seed, kind, order, initial):
    records = []
    def new():
        ep = ScriptedEpisode(env, c, seed, initial)
        ep.foods = [ep.foods[i] for i in order]
        return ep
    def add(ep, name, control=False):
        records.append(ep.record(name, control, order))
    if kind == "all_required":
        ep = new(); ep.navigate([0, 0, 0]); ep.finish(); add(ep, "all_near_no_load")
        ep = new(); ep.navigate([0, 0, 0]); ep.finish((0, 1, 2)); add(ep, "all_join_load", True)
        ep = new(); ep.navigate([0, 0, "far"]); ep.finish((0, 1), wanderer=2)
        add(ep, "essential_a2_missing")
        ep = new(); ep.navigate([0, 0, 1]); ep.finish((0, 1, 2)); add(ep, "split_insufficient")
        ep = new(); ep.navigate([0, 0, 1]);
        for _ in range(3): ep.step([5, 5, 5])
        ep.navigate(["stay", "stay", 0]); ep.finish((0, 1, 2)); add(ep, "split_reunite", True)
    elif kind == "pair":
        ep = new(); ep.navigate([0, 0, "far"]); ep.finish((0, 1), wanderer=2)
        add(ep, "pair_collect_a2_wanders")
    elif kind == "scatter":
        ep = new(); ep.navigate([0, 1, 2]); ep.finish((0, 1, 2)); add(ep, "one_per_food_insufficient")
        ep = new(); ep.navigate([0, 0, 0]); ep.finish((0, 1, 2)); add(ep, "scatter_gather_load", True)
    elif kind == "redundant":
        ep = new(); ep.navigate([0, 0, 0]); ep.finish((0, 1, 2)); add(ep, "all_load_pair_suffices")
        ep = new(); ep.navigate([0, 0, 0]); ep.finish((0, 1)); add(ep, "a2_present_no_load", True)
    elif kind == "parallel":
        ep = new(); ep.navigate([0, 0, 1]); ep.finish((0, 1, 2)); add(ep, "pair_plus_solo_collect")
        ep = new(); ep.navigate([0, 0, 1]); ep.finish(); add(ep, "parallel_no_load", True)
    elif kind == "bridge":
        ep = new(); ep.navigate([0, 0, 1]); ep.step([5, 5, 5])
        assert ep.rewards[-1] > 0 and ep.env.unwrapped.field[ep.foods[1]] > 0
        ep.navigate(["stay", 1, "stay"]); ep.finish((1, 2)); add(ep, "a1_bridges_two_coalitions")
        ep = new(); ep.navigate([0, 0, 1]); ep.finish((0, 1, 2)); add(ep, "a1_never_joins_a2", True)
    return records


def factual_records(c, count):
    kinds = ("all_required", "pair") if c.n_food == 2 else ("scatter", "redundant", "parallel", "bridge")
    records, selection = [], []
    env = gym.make(c.env_name)
    try:
        for kind in kinds:
            kept = 0
            for seed in range(10_000):
                env.close()
                env = gym.make(c.env_name)
                env.reset(seed=seed)
                initial = capture_lbf_state(env)
                order = choose_foods(initial, kind)
                if order is None:
                    continue
                try:
                    family = build_family(env, c, seed, kind, order, initial)
                except ValueError:
                    continue
                # These controls have known task-level outcomes, independent of critic.
                for record in family:
                    food = np.asarray(initial["food_grid"])
                    f = [food[tuple(p)] for p in np.argwhere(food)[list(order)]]
                    expected = (0. if record["pattern"] in {
                        "all_near_no_load", "essential_a2_missing", "split_insufficient",
                        "one_per_food_insufficient", "parallel_no_load"} else
                        float(sum(f[:2])/food.sum()) if record["pattern"] in {
                            "pair_plus_solo_collect", "a1_bridges_two_coalitions"} else float(f[0]/food.sum()))
                    assert np.isclose(record["env_return"], expected), (record["pattern"], record["env_return"], expected)
                records.extend(family)
                selection.append(dict(kind=kind, reset_seed=seed, food_ids=order,
                                      player_levels=[p["level"] for p in initial["players"]]))
                kept += 1
                if kept == count:
                    break
            if kept != count:
                raise RuntimeError(f"Insufficient feasible native boards for {kind}")
    finally:
        env.close()
    return records, selection


def saved_mixer_scores(record, c, args, mixer, adapter):
    encoder = StateActionOccupancyEncoder(c.grid_size, c.action_dim)
    occupancy = encoder.encode_per_agent(record["trajectories"], 3, c)
    context = occupancy_goal_context(record["states"], record["final_state"], c)
    signatures = [np.concatenate([*occupancy, context])]
    donors = adapter["pipeline"]["random_donor_trajectories"]
    assert len(donors) == 16
    for ego in range(3):
        for donor in donors:
            replacement = encoder._create_behavioral_signature(donor[ego][:len(record["states"])], ego, c)
            hybrid = list(occupancy)
            hybrid[ego] = replacement
            signatures.append(np.concatenate([*hybrid, context]))
    scores = mixer.transform(np.asarray(signatures)).ravel()
    # Production converts individual float32 predictions to Python floats before
    # averaging. Preserve that float64 reduction for small credit differences.
    means = scores[1:].reshape(3, -1).astype(np.float64).mean(axis=1)
    raw = float(scores[0]) - means
    # Each case is a separate one-episode branch from the same saved snapshot.
    # No refit, buffer insertion, or dependence on probe ordering.
    eligible = record["env_return"] <= 0
    settings = args.maca
    if settings.get("shape_wins", False): eligible = True
    if settings.get("shape_nonperfect", False): eligible = record["env_return"] < 1-1e-6
    scale = .99 * adapter["shaper"]["running_max_abs"] + .01 * float(np.max(np.abs(raw)))
    history = deque(adapter["returns"], maxlen=100)
    history.append(record["env_return"])
    avg = np.mean(history)
    ramp = settings["beta_ramp"]
    fraction = (float(avg > settings["beta_threshold"]) if ramp == 0 else
                float(np.clip((avg-settings["beta_threshold"])/ramp, 0, 1)))
    beta = settings["beta"] * fraction
    applied = beta * raw / max(1e-8, scale) if eligible else np.zeros(3)
    return dict(factual=float(scores[0]), cf=means.tolist(), raw_credit=raw.tolist(),
                cf_samples=scores[1:].reshape(3, -1).tolist(), eligible=eligible,
                scale_after=float(scale), effective_beta=float(beta), applied_credit=applied.tolist())


def verify_factual_replay(record, c):
    env = gym.make(c.env_name)
    try:
        reconstruct_initial_board(env, record["states"][0], seed=987_654)
        for expected, actions, expected_reward in zip(record["states"], record["actions"], record["rewards"]):
            current = capture_lbf_state(env)
            assert current["food_grid"] == expected["food_grid"]
            assert [(p["position"], p["level"]) for p in current["players"]] == [
                (p["position"], p["level"]) for p in expected["players"]]
            _, rewards, _, _, _ = env.step(actions)
            assert np.isclose(sum(rewards), expected_reward)
        assert capture_lbf_state(env)["food_grid"] == record["final_state"]["food_grid"]
    finally:
        env.close()


def run_probe(record, c, args, scorer, mixer, adapter, samples, index):
    verify_factual_replay(record, c)
    # Mean pre-action V is defined directly for every frozen value critic.
    # Vanilla PPO did not save reward moments, so its exact negative-GAE score
    # cannot be recovered. Never mix raw rewards with standardized values.
    factual = float(np.mean(scorer.values(record["states"])))
    negative_gae_factual = scorer.advantage_score(record["states"], record["rewards"]) if adapter else None
    native, diagnostics = action_replay_counterfactuals(
        c, record["states"], record["trajectories"], np.random.default_rng(700_000+index), samples)
    cf_scores, cf_returns, native_mixer, negative_gae_samples = [], [], [], []
    sample_rows = []
    for ego, group in enumerate(native):
        scores, returns, mixer_scores, negative_gae_group = [], [], [], []
        for sample, rollout in enumerate(group):
            value = float(np.mean(scorer.values(rollout["states"])))
            scores.append(value); returns.append(sum(rollout["rewards"]))
            if mixer is not None:
                encoder = StateActionOccupancyEncoder(c.grid_size, c.action_dim)
                enc = encoder.encode_per_agent(rollout["trajectories"], 3, c)
                goal = occupancy_goal_context(rollout["states"], rollout["final_state"], c)
                mixer_scores.append(float(mixer.transform(np.concatenate([*enc, goal])[None]).ravel()[0]))
                negative_gae_group.append(scorer.advantage_score(rollout["states"], rollout["rewards"]))
            sample_rows.append(dict(ego=ego, sample=sample, critic_score=value,
                mixer_score=mixer_scores[-1] if mixer_scores else None, env_return=float(returns[-1]),
                actions=[[step[1] for step in parts] for parts in zip(*rollout["trajectories"])],
                states=rollout["states"], final_state=rollout["final_state"], rewards=rollout["rewards"]))
        cf_scores.append(scores); cf_returns.append(returns); native_mixer.append(mixer_scores)
        negative_gae_samples.append(negative_gae_group)
    cf = np.mean(cf_scores, axis=1)
    raw = factual-cf
    saved = saved_mixer_scores(record, c, args, mixer, adapter) if adapter else None
    result = dict(task=c.env_name, pattern=record["pattern"], control=record["control"],
        reset_seed=record["reset_seed"], env_return=record["env_return"],
        critic_factual=factual, critic_mean_value=float(np.mean(scorer.values(record["states"]))),
        critic_cf=cf.tolist(), critic_raw_credit=raw.tolist(),
        critic_cf_se=(np.std(cf_scores, axis=1, ddof=1)/np.sqrt(samples)).tolist(),
        cf_return=np.mean(cf_returns, axis=1).tolist(),
        return_credit=(record["env_return"]-np.mean(cf_returns, axis=1)).tolist(),
        native_mixer_cf=np.mean(native_mixer, axis=1).tolist() if adapter else None,
        negative_gae_factual=negative_gae_factual,
        negative_gae_cf=np.mean(negative_gae_samples, axis=1).tolist() if adapter else None,
        negative_gae_credit=(negative_gae_factual-np.mean(negative_gae_samples, axis=1)).tolist() if adapter else None,
        saved_mixer=saved)
    assert np.allclose(result["critic_raw_credit"], result["critic_factual"]-np.asarray(result["critic_cf"]))
    if saved:
        assert np.allclose(saved["raw_credit"], saved["factual"]-np.asarray(saved["cf"]))
    return result, sample_rows, diagnostics


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(results):
    rows = []
    for task, pattern in dict.fromkeys((r["task"], r["pattern"]) for r in results):
        group = [r for r in results if r["task"] == task and r["pattern"] == pattern]
        row = dict(task=task, pattern=pattern, control=group[0]["control"], layouts=len(group),
                   env_return=float(np.mean([r["env_return"] for r in group])),
                   critic_factual=float(np.mean([r["critic_factual"] for r in group])),
                   mixer_factual=float(np.mean([r["saved_mixer"]["factual"] for r in group])) if group[0]["saved_mixer"] else None,
                   negative_gae_factual=float(np.mean([r["negative_gae_factual"] for r in group])) if group[0]["saved_mixer"] else None)
        for ego in range(3):
            for key in ("critic_cf", "critic_raw_credit", "cf_return", "return_credit", "native_mixer_cf", "negative_gae_cf", "negative_gae_credit"):
                if group[0][key] is None:
                    row[f"{key}_a{ego}"] = None
                    continue
                row[f"{key}_a{ego}"] = float(np.mean([r[key][ego] for r in group]))
            credits = [r["critic_raw_credit"][ego] for r in group]
            row[f"critic_credit_layout_se_a{ego}"] = float(np.std(credits, ddof=1)/np.sqrt(len(group))) if len(group)>1 else 0.
            for key in ("cf", "raw_credit", "applied_credit"):
                row[f"mixer_{key}_a{ego}"] = float(np.mean([r["saved_mixer"][key][ego] for r in group])) if group[0]["saved_mixer"] else None
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", type=int, default=5)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--candidates", type=Path, help="Reuse a saved checkpoint inventory")
    parser.add_argument("--rank-only", action="store_true", help="Evaluate every saved value-critic policy on common new seeds")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--require-maca", action="store_true", help="Restrict to checkpoints that also preserve mixer and reward moments")
    parser.add_argument("--tasks", nargs="+", choices=["8x8_3p2f", "10x10_3p3f"], default=["8x8_3p2f", "10x10_3p3f"])
    parser.add_argument("--output", type=Path)
    cli = parser.parse_args()
    torch.set_num_threads(1)
    candidates, unreadable = ((json.loads(cli.candidates.read_text()), []) if cli.candidates else checkpoint_candidates())
    if cli.rank_only:
        eligible = [r for r in candidates if r["critic_type"] == "cv_critic"]
        jobs = [dict(method="checkpoint-evaluation", seed=r["seed"], budget_steps=r["step"],
                     command=["--config=maca_mappo", "standardise_rewards=True"]) for r in eligible]
        output = cli.output or create_run_directory(ROOT/"results/scenario_probes", describe_jobs(jobs, ["8x8_3p2f", "10x10_3p3f"]))
        output.mkdir(parents=True, exist_ok=True)
        evaluated = []
        with ProcessPoolExecutor(max_workers=cli.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for row in pool.map(evaluate_candidate, [(r, cli.evaluation_episodes) for r in eligible]):
                evaluated.append(row)
                print("EVALUATED", row["task"], row.get("run", row.get("sacred_run")), row["step"],
                      row["common_evaluation"]["mean_return"], flush=True)
                (output/"ranked_candidates.json").write_text(json.dumps(evaluated, indent=2)+"\n")
        for task in TASKS:
            print("BEST", json.dumps(max((r for r in evaluated if r["task"]==task), key=ranking)), flush=True)
        print("OUTPUT", output, flush=True)
        return
    requested_tasks = [TASKS[["8x8_3p2f", "10x10_3p3f"].index(task)] for task in cli.tasks]
    selected = [deepcopy(max((r for r in candidates if r["task"] == task and r["critic_type"] == "cv_critic"
                            and (not cli.require_maca or (Path(r["checkpoint"])/"maca_state.th").exists())), key=ranking)) for task in requested_tasks]
    # Earlier ad-hoc inventory used a different name for the same Sacred identifier.
    for row in selected:
        if "run" in row: row["sacred_run"] = row.pop("run")
    jobs = [dict(method="frozen-critic+saved-mixer-probe", seed=r["seed"], budget_steps=r["step"],
                 command=["--config=maca_mappo", "standardise_rewards=True", f"env_args.key={r['task']}"]) for r in selected]
    output = cli.output or create_run_directory(ROOT / "results/scenario_probes", describe_jobs(jobs, cli.tasks))
    output.mkdir(parents=True, exist_ok=True)
    (output/"checkpoint_candidates.json").write_text(json.dumps(candidates, indent=2)+"\n")
    results, selections = [], {}
    with gzip.open(output/"trajectories.jsonl.gz", "wt") as archive:
        for chosen in selected:
            c, args, scorer, actor, mixer, adapter = frozen_models(chosen)
            print("SELECTED", c.env_name, chosen["checkpoint"], flush=True)
            chosen["selection_evaluation_replay"] = evaluate_actor(actor, args, c, cli.evaluation_episodes)
            if "common_evaluation" in chosen:
                assert np.allclose(chosen["selection_evaluation_replay"]["returns"],
                                   chosen["common_evaluation"]["returns"])
            print("EVALUATION REPLAY", chosen["selection_evaluation_replay"]["mean_return"], flush=True)
            records, selection = factual_records(c, cli.layouts)
            selections[c.env_name] = selection
            critic_before = {k:v.clone() for k,v in scorer.critic.state_dict().items()}
            mixer_before = {k:v.clone() for k,v in mixer.net.state_dict().items()} if mixer else None
            for index, record in enumerate(records):
                result, rollouts, diagnostics = run_probe(record, c, args, scorer, mixer, adapter, cli.samples,
                                                           index + (1000 if c.n_food == 3 else 0))
                results.append(result)
                archive.write(json.dumps(to_jsonable(dict(result=result, factual=record, counterfactuals=rollouts,
                                                         replay_diagnostics=diagnostics)))+"\n")
                print(c.env_name, record["pattern"], record["reset_seed"], "G", round(result["env_return"], 4),
                      "critic", np.round(result["critic_raw_credit"], 4).tolist(),
                      "mixer", np.round(result["saved_mixer"]["raw_credit"], 4).tolist() if mixer else None, flush=True)
            assert all(torch.equal(v, critic_before[k]) for k,v in scorer.critic.state_dict().items())
            if mixer:
                assert all(torch.equal(v, mixer_before[k]) for k,v in mixer.net.state_dict().items())
    summary = summarize(results)
    (output/"cases.json").write_text(json.dumps(to_jsonable(results), indent=2)+"\n")
    write_csv(output/"scenario_summary.csv", summary)
    metadata = dict(selected=selected, unreadable_inventory_records=unreadable, board_selection=selections,
        layouts=cli.layouts, native_cf_samples_per_agent=cli.samples, factual_cases=len(results),
        native_cf_rollouts=len(results)*3*cli.samples, critic_score="mean pre-action mean-agent V, in each critic's native training units",
        secondary_score="negative mean GAE with fixed saved reward normalization, only where moments were saved",
        critic_cf="uniform ego actions, native reset of factual initial board, recorded teammate actions",
        saved_mixer_cf="original 16 donor occupancies, factual teammate occupancy and food/level context",
        applied_credit="independent one-episode branch from saved scale/return window; eligibility, beta and EMA update match checkpoint settings",
        frozen_parameters_unchanged=True, training_performed=False)
    (output/"metadata.json").write_text(json.dumps(to_jsonable(metadata), indent=2)+"\n")
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
